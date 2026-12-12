/**
 * Matrix-vector / matrix-matrix product  Y[t, outCol0 + r] (+)= sum_c W[r, c] * X[t, c]
 * for weight dtypes f32 | f16 | bf16 | q8_0 | q4_0.
 *
 * GPU weight layout (repacked at upload by src/gpu/matrix.ts, all u32/f32 aligned):
 *   f32  : W = array<vec4<f32>>, 8 vec4 per 32-column block
 *   f16  : W = array<vec4<u32>>, 4 vec4 per block (raw little-endian half pairs)
 *   bf16 : W = array<vec4<u32>>, 4 vec4 per block
 *   q8_0 : W = array<vec4<u32>>, 2 vec4 per block (the 32 int8 quants); SC = array<f32> one scale per block
 *   q4_0 : W = array<vec4<u32>>, 1 vec4 per block (the 16 nibble bytes);  SC = array<f32> one scale per block
 *
 * Work split. A workgroup is LANES x RG threads. Each thread owns RPT consecutive output rows and a
 * tile of TT tokens. Lane l handles the 32-column blocks b = l, l+LANES, l+2·LANES, … of its rows, so
 * the lanes of a row read adjacent blocks (coalesced weight reads). Per block it loads the raw weight
 * words of its RPT rows once and the x block of each of its TT tokens once, and forms all RPT·TT block
 * dot products: x is reused across rows and weights across tokens from registers. The code is fully
 * unrolled by the generator (scalar accumulators, no dynamically indexed private arrays — those spill
 * to scratch memory on D3D12 and made a TT=8 tile 6x slower than TT=1).
 *
 * Arithmetic per (row, token) — identical in every variant:
 *   s   = dot(w[0..3], x[0..3]) + dot(w[4..7], x[4..7]) + … (8 vec4 dots, left to right)   one 32-block
 *   acc = acc + d * s            (d = block scale; float dtypes: acc = acc + s)          blocks b ≡ lane (mod LANES)
 *   out = fixed binary tree over the LANES partial sums in workgroup memory
 * Only LANES influences the result, never RG / RPT / TT / T, so the decode variant (TT=1) and the
 * prefill variant give bit-identical rows: prefill == incremental decode, and row splits/fusion of
 * matrices never change a bit. LANES is therefore a single global constant.
 *
 * Dispatch: x/y = row groups (RG·RPT rows each), folded as wg = wid.x + 32768·wid.y so more than
 * 65535 groups work (vocab 151936 and beyond); z = token tiles of TT tokens. Out-of-range rows/tokens
 * read clamped (valid) addresses and are never written.
 */
import type { WeightDType } from '../../model/config.js';
import { DECODE_FNS, STEP_STRUCT } from './common.js';

export interface MatmulVariant {
  /** row-threads per workgroup (workgroup = LANES x RG) */
  rg: number;
  /** rows per thread */
  rpt: number;
  /** tokens per tile */
  tt: number;
  /**
   * stage the x tile of every block iteration in workgroup memory, loaded once per workgroup and shared by its RG
   * row-threads (T > 1 only). Without it every row-thread re-reads x of its TT tokens from global memory: for a
   * 21504 x 3072 matrix and 8 tokens that is ~0.5 GB of x reads per matmul against 39 MB of weights.
   */
  slm?: boolean;
}

export interface MatmulTuning {
  /** lanes splitting the K dimension; determines the numerics (keep constant). */
  lanes: number;
  /** used when T == 1 */
  decode: MatmulVariant;
  /** used when T == 1 and the matrix (part) has at least `wideElems` weights (enough workgroups: more rows per thread pay off) */
  decodeWide: MatmulVariant;
  wideElems: number;
  /** used when 1 < T <= smallT (speculative verification batches, short prefill chunks) */
  small: MatmulVariant;
  smallT: number;
  /** used when T > smallT */
  prefill: MatmulVariant;
}

/**
 * Tuned on Intel Iris Xe / Dawn D3D12 with tools/bench-gpu.ts (GPU-only microbench, 50 dispatches/submit):
 *   q8_0 4096x1024 T=1 : 310 us (15 GB/s) with the first 1-row-per-thread kernel -> 144 us (33 GB/s)
 *   q8_0 6144x1024 T=1 : 454 us -> 190 us (36-39 GB/s);  f32 reaches 46-48 GB/s (≈ DRAM bound)
 *   q8_0 4096x1024 T=64: 14.2 ms -> 4.8 ms (register-tiled prefill; larger tiles spill and get slower)
 * Sweeps of rg ∈ {1,2,4}, rpt ∈ {2,4,8}, lanes ∈ {16,32,64} put (32, 2, 4) at or near the best for decode.
 * Measured (q4_0, real model shapes, 20 dispatches per pass, timestamp-query): with K >= 3072 every lane loops over
 * >= 3 blocks and 8 rows per thread keep more loads in flight —
 *   21504x3072 (Nanbeige gate/up) 34.7 -> 46.7 GB/s, 3072x10752 (down) 30.0 -> 37.1, 8192x3072 (qkv) 34.0 -> 38.7,
 *   3072x6144 (o) 29.5 -> 36.4; with K = 1024 (one block per lane) 8 rows per thread starve the GPU
 *   (4096x1024: 26.7 -> 11.9 GB/s). What matters is the size of the matrix: 2560-wide Qwen3.5-4B gate/up 18432x2560 31.8 -> 42.7,
 *   its head 248320x2560 32.4 -> 47.8, the Qwen3-0.6B head 151936x1024 35.9 -> 50.1, 6144x1024 28.6 -> 30.8, while
 *   4096x1024 and 2560x4096 lose or stay equal -> the wide variant from 5 Mi weights on. Rows per thread never change numerics.
 */
export const MATMUL_TUNING: MatmulTuning = {
  lanes: 32,
  decode: { rg: 2, rpt: 4, tt: 1 },
  decodeWide: { rg: 2, rpt: 8, tt: 1 },
  wideElems: 5 * 2 ** 20,
  // x tile in workgroup memory (slm). Per-matmul times on Iris Xe, 21504x3072 q4_0 (old rg2/rpt4/tt4 -> new):
  //   T=2 3811 -> 1072 us, T=5 7556 -> 5390 us (3072x10752: 3686 -> 1606 us), T=16 14628 -> 9644 us, T=64 61915 -> 38774 us
  small: { rg: 4, rpt: 4, tt: 2, slm: true },
  smallT: 8,
  prefill: { rg: 8, rpt: 2, tt: 4, slm: true },
};

/** Override the tuning (benchmarks only; call before any executor is created). LANES changes numerics. */
export function setMatmulTuning(t: Partial<MatmulTuning>): void {
  Object.assign(MATMUL_TUNING, t);
}

export const MATMUL_FOLD = 32768;
/** Uniform layout (u32 words): rows, nb, inStride4, outStride, outCol0, accumulate, _, _. */
export const MATMUL_PARAM_WORDS = 8;

export function isQuantDType(dt: WeightDType): boolean {
  return dt === 'q8_0' || dt === 'q4_0';
}

/** Index of the pipeline variant for a chunk of T tokens: 0 decode, 1 small batch, 2 prefill (Dispatch.pipelines). */
export function matmulVariantIndex(T: number): 0 | 1 | 2 {
  return T <= 1 ? 0 : T <= MATMUL_TUNING.smallT ? 1 : 2;
}

/** Workgroup memory of a variant (bytes): the reduction buffer plus the x tile of slm variants. */
export function matmulSharedBytes(v: MatmulVariant, lanes = MATMUL_TUNING.lanes): number {
  return v.rg * v.rpt * v.tt * lanes * 4 + (v.slm ? v.tt * lanes * 8 * 16 : 0);
}

export function matmulVariant(T: number, rows = 0, cols = 0): MatmulVariant {
  if (T > 1) return T <= MATMUL_TUNING.smallT ? MATMUL_TUNING.small : MATMUL_TUNING.prefill;
  return rows * cols >= MATMUL_TUNING.wideElems ? MATMUL_TUNING.decodeWide : MATMUL_TUNING.decode;
}

export function matmulVariantKey(dt: WeightDType, v: MatmulVariant): string {
  return `${dt}/L${MATMUL_TUNING.lanes}/rg${v.rg}/rpt${v.rpt}/tt${v.tt}${v.slm ? '/slm' : ''}`;
}

/** Workgroup grid for `rows` output rows and T tokens. */
export function matmulWorkgroups(rows: number, T: number, cols = 0): [number, number, number] {
  const v = matmulVariant(T, rows, cols);
  const groups = Math.ceil(rows / (v.rg * v.rpt));
  const z = Math.ceil(T / v.tt);
  if (groups <= 65535) return [groups, 1, z];
  return [MATMUL_FOLD, Math.ceil(groups / MATMUL_FOLD), z];
}

const C = ['x', 'y', 'z', 'w'];

/** WGSL statements that make raw weight words of row k available (names u{k}_{i}). */
export function rawLoads(dt: WeightDType, k: number): string {
  const g = `g${k}`;
  switch (dt) {
    case 'f32':
      return '';
    case 'f16':
    case 'bf16':
      return [0, 1, 2, 3].map((i) => `let u${k}_${i} = W[${g} * 4u + ${i}u];`).join(' ');
    case 'q8_0':
      return `let u${k}_0 = W[${g} * 2u]; let u${k}_1 = W[${g} * 2u + 1u]; let d${k} = SC[${g}];`;
    case 'q4_0':
      return `let u${k}_0 = W[${g}]; let d${k} = SC[${g}];`;
  }
}

/** WGSL expression for the j-th vec4 (columns 4j..4j+3 of the block) of row k. */
export function wExpr(dt: WeightDType, k: number, j: number): string {
  switch (dt) {
    case 'f32':
      return `W[g${k} * 8u + ${j}u]`;
    case 'f16':
    case 'bf16': {
      const f = dt === 'f16' ? 'f16x2' : 'bf16x2';
      const u = `u${k}_${j >> 1}`;
      return j % 2 === 0 ? `${f}(${u}.x, ${u}.y)` : `${f}(${u}.z, ${u}.w)`;
    }
    case 'q8_0':
      return `q8x4(u${k}_${j >> 2}.${C[j & 3]})`;
    case 'q4_0':
      return j < 4 ? `q4lo(u${k}_0.${C[j]})` : `q4hi(u${k}_0.${C[j - 4]})`;
  }
}

export function matmulWGSL(dt: WeightDType, v: MatmulVariant, lanes = MATMUL_TUNING.lanes): string {
  const { rg, rpt, tt } = v;
  const slm = !!v.slm;
  if (rpt * tt > 64) throw new Error('matmul variant too large');
  const q = isQuantDType(dt);
  const wElem = dt === 'f32' ? 'vec4<f32>' : 'vec4<u32>';
  const K = [...Array(rpt).keys()];
  const T = [...Array(tt).keys()];
  const lines: string[] = [];
  for (const k of K) lines.push(`let r${k} = min(rowA + ${k}u, rmax);`);
  for (const t of T) lines.push(`let xs${t} = min(t0 + ${t}u, tmax) * P.inStride4;`);
  for (const k of K) for (const t of T) lines.push(`var a${k}_${t} = 0.0;`);
  const head = lines.join('\n  ');
  const body: string[] = [];
  body.push('let b8 = b * 8u;');
  for (const k of K) body.push(`let g${k} = r${k} * P.nb + b; ${rawLoads(dt, k)}`);
  for (let j = 0; j < 8; j++) {
    for (const t of T) body.push(slm ? `let x${j}_${t} = XT[(${t}u * LANES + lane) * 8u + ${j}u];` : `let x${j}_${t} = X[xs${t} + b8 + ${j}u];`);
    for (const k of K) body.push(`let w${j}_${k} = ${wExpr(dt, k, j)};`);
    for (const k of K)
      for (const t of T) body.push(j === 0 ? `var s${k}_${t} = dot(w0_${k}, x0_${t});` : `s${k}_${t} = s${k}_${t} + dot(w${j}_${k}, x${j}_${t});`);
  }
  for (const k of K) for (const t of T) body.push(q ? `a${k}_${t} = a${k}_${t} + d${k} * s${k}_${t};` : `a${k}_${t} = a${k}_${t} + s${k}_${t};`);
  const store: string[] = [];
  for (const k of K) for (const t of T) store.push(`red[(slot0 + ${k * tt + t}u) * LANES + lane] = a${k}_${t};`);
  const NS = rpt * tt;
  return /* wgsl */ `
struct MP { rows: u32, nb: u32, inStride4: u32, outStride: u32, outCol0: u32, accumulate: u32, _a: u32, _b: u32 };
@group(0) @binding(0) var<uniform> P: MP;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<storage, read> W: array<${wElem}>;
${q ? '@group(0) @binding(4) var<storage, read> SC: array<f32>;' : ''}
${STEP_STRUCT}
${DECODE_FNS}
const LANES: u32 = ${lanes}u;
const RG: u32 = ${rg}u;
const RPT: u32 = ${rpt}u;
const TT: u32 = ${tt}u;
const NS: u32 = ${NS}u;
var<workgroup> red: array<f32, ${rg * NS * lanes}>;
${slm ? `var<workgroup> XT: array<vec4<f32>, ${tt * lanes * 8}>;` : ''}

@compute @workgroup_size(${lanes}, ${rg}, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let lane = lid.x;
  let ly = lid.y;
  let wg = wid.x + wid.y * ${MATMUL_FOLD}u;
  let rowA = (wg * RG + ly) * RPT;
  let t0 = wid.z * TT;
  let rmax = P.rows - 1u;
  let tmax = S.T - 1u;
  let slot0 = ly * NS;
  ${head}
  ${
    slm
      ? `let rounds = (P.nb + LANES - 1u) / LANES;
  for (var it = 0u; it < rounds; it = it + 1u) {
    let b = it * LANES + lane;
    let bc = min(b, P.nb - 1u);
    // cooperative load of the x tile of this round: TT tokens x LANES blocks x 8 vec4, split over the RG row-threads
    for (var q = ly; q < TT * 8u; q = q + RG) {
      let tq = q / 8u;
      let jq = q % 8u;
      XT[(tq * LANES + lane) * 8u + jq] = X[min(t0 + tq, tmax) * P.inStride4 + bc * 8u + jq];
    }
    workgroupBarrier();
    if (b < P.nb) {
      ${body.join('\n      ')}
    }
    workgroupBarrier();
  }`
      : `for (var b = lane; b < P.nb; b = b + LANES) {
    ${body.join('\n    ')}
  }`
  }
  ${store.join('\n  ')}
  workgroupBarrier();
  for (var st = LANES / 2u; st > 0u; st = st >> 1u) {
    if (lane < st) {
      for (var q = 0u; q < NS; q = q + 1u) {
        let i = (slot0 + q) * LANES + lane;
        red[i] = red[i] + red[i + st];
      }
    }
    workgroupBarrier();
  }
  for (var o = lane; o < NS; o = o + LANES) {
    let r = rowA + o / TT;
    let t = t0 + o % TT;
    if (r < P.rows && t < S.T) {
      let v = red[(slot0 + o) * LANES];
      let oi = t * P.outStride + P.outCol0 + r;
      if (P.accumulate != 0u) { Y[oi] = Y[oi] + v; } else { Y[oi] = v; }
    }
  }
}
`;
}
