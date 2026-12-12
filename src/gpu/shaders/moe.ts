/**
 * Mixture-of-experts kernels (CPU ground truth: moeFfn / topkRoute in src/cpu/kernels.ts).
 *
 *  TOPK     router logits R [T, E] (f32 matmul output) -> SEL: expert ids [T*k] (u32) then weights [T*k] (f32 bits,
 *           at offset wOff). One thread per token. Selection order = descending logit, ties -> lower index (the
 *           same order as the CPU's descending p with ties to the lower index, softmax being monotonic);
 *           w_j = exp(l_j - max) / Σ_e exp(l_e - max), divided by Σ_j w_j when normTopk.
 *  GATHER   gathered matvec: slot s = t*k + j multiplies the rows of expert SEL[s] of a row-stacked expert matrix
 *           (gate/up [E·Ie, H], down [E·H, Ie]) with its own input row (x row = s / xDiv). Per row the arithmetic is
 *           exactly the tt=1 matmul kernel (same lanes, same block order, same tree), and every slot is independent,
 *           so the result of a token never depends on the batch. A matrix may be split into several binding-sized
 *           parts (expert aligned, see uploadMatrix rowAlign): a slot whose expert is not inside the part computes
 *           clamped rows and never stores (no early return: barriers need uniform control flow).
 *  COMBINE  x[t] += Σ_j w_j * contrib[t*k + j]   (j ascending, f32)  [+ sigmoid(h2 · shared_gate) * shared[t]]
 *           one 256-thread workgroup per token; the gate dot product is a fixed tree.
 */
import type { WeightDType } from '../../model/config.js';
import { DECODE_FNS, STEP_STRUCT } from './common.js';
import { MATMUL_TUNING, isQuantDType, rawLoads, wExpr } from './matmul.js';

export const GATHER_RG = 2;
export const GATHER_RPT = 4;
/** Uniform words: E, k, normTopk, wOff. */
export const TOPK_PARAM_WORDS = 4;
export const TOPK_WG = 64;

export const TOPK_WGSL = /* wgsl */ `
struct TP { E: u32, k: u32, norm: u32, wOff: u32 };
@group(0) @binding(0) var<uniform> P: TP;
@group(0) @binding(1) var<storage, read> R: array<f32>;
@group(0) @binding(2) var<storage, read_write> SEL: array<u32>;
${STEP_STRUCT}

@compute @workgroup_size(${TOPK_WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let t = gid.x;
  if (t >= S.T) { return; }
  let base = t * P.E;
  var mx = R[base];
  for (var e = 1u; e < P.E; e = e + 1u) { mx = max(mx, R[base + e]); }
  var sum = 0.0;
  for (var e = 0u; e < P.E; e = e + 1u) { sum = sum + exp(R[base + e] - mx); }
  var pl = 0.0;
  var pi = 0u;
  var selSum = 0.0;
  for (var j = 0u; j < P.k; j = j + 1u) {
    var found = false;
    var bl = 0.0;
    var bi = 0u;
    for (var e = 0u; e < P.E; e = e + 1u) {
      let l = R[base + e];
      var ok = true;
      if (j > 0u) { ok = (l < pl) || (l == pl && e > pi); }
      if (ok && (!found || l > bl)) { found = true; bl = l; bi = e; }
    }
    pl = bl;
    pi = bi;
    let p = exp(bl - mx) / sum;
    selSum = selSum + p;
    SEL[t * P.k + j] = bi;
    SEL[P.wOff + t * P.k + j] = bitcast<u32>(p);
  }
  if (P.norm != 0u) {
    for (var j = 0u; j < P.k; j = j + 1u) {
      let i = P.wOff + t * P.k + j;
      SEL[i] = bitcast<u32>(bitcast<f32>(SEL[i]) / selSum);
    }
  }
}
`;

/** Uniform words: rows, nb, inStride4, outStride, outCol0, rpe (rows per expert), rowBase (first logical row of this part), xDiv. */
export const GATHER_PARAM_WORDS = 8;

export function gatherVariantKey(dt: WeightDType): string {
  return `${dt}/L${MATMUL_TUNING.lanes}/rg${GATHER_RG}/rpt${GATHER_RPT}`;
}

export function gatherWGSL(dt: WeightDType, lanes = MATMUL_TUNING.lanes): string {
  const rg = GATHER_RG;
  const rpt = GATHER_RPT;
  const q = isQuantDType(dt);
  const wElem = dt === 'f32' ? 'vec4<f32>' : 'vec4<u32>';
  const K = [...Array(rpt).keys()];
  const head: string[] = [];
  for (const k of K) head.push(`let r${k} = min(rowL + min(rowA + ${k}u, P.rpe - 1u), rmax);`);
  for (const k of K) head.push(`var a${k} = 0.0;`);
  const body: string[] = ['let b8 = b * 8u;'];
  for (const k of K) body.push(`let g${k} = r${k} * P.nb + b; ${rawLoads(dt, k)}`);
  for (let j = 0; j < 8; j++) {
    body.push(`let x${j} = X[xs + b8 + ${j}u];`);
    for (const k of K) body.push(`let w${j}_${k} = ${wExpr(dt, k, j)};`);
    for (const k of K) body.push(j === 0 ? `var s${k} = dot(w0_${k}, x0);` : `s${k} = s${k} + dot(w${j}_${k}, x${j});`);
  }
  for (const k of K) body.push(q ? `a${k} = a${k} + d${k} * s${k};` : `a${k} = a${k} + s${k};`);
  const store = K.map((k) => `red[(slot0 + ${k}u) * LANES + lane] = a${k};`);
  return /* wgsl */ `
struct GP { rows: u32, nb: u32, inStride4: u32, outStride: u32, outCol0: u32, rpe: u32, rowBase: u32, xDiv: u32 };
@group(0) @binding(0) var<uniform> P: GP;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<storage, read> W: array<${wElem}>;
@group(0) @binding(4) var<storage, read> SC: array<f32>;
@group(0) @binding(5) var<storage, read> SEL: array<u32>;
${STEP_STRUCT}
${DECODE_FNS}
const LANES: u32 = ${lanes}u;
const RG: u32 = ${rg}u;
const RPT: u32 = ${rpt}u;
var<workgroup> red: array<f32, ${rg * rpt * lanes}>;

@compute @workgroup_size(${lanes}, ${rg}, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let lane = lid.x;
  let ly = lid.y;
  let s = wid.y;
  let e = SEL[s];
  let g0 = e * P.rpe;
  let inPart = g0 >= P.rowBase && (g0 - P.rowBase) < P.rows;
  let rowL = select(0u, g0 - P.rowBase, inPart);
  let rowA = (wid.x * RG + ly) * RPT;
  let rmax = P.rows - 1u;
  let xs = (s / P.xDiv) * P.inStride4;
  let slot0 = ly * RPT;
  ${head.join('\n  ')}
  for (var b = lane; b < P.nb; b = b + LANES) {
    ${body.join('\n    ')}
  }
  ${store.join('\n  ')}
  workgroupBarrier();
  for (var st = LANES / 2u; st > 0u; st = st >> 1u) {
    if (lane < st) {
      for (var q = 0u; q < RPT; q = q + 1u) {
        let i = (slot0 + q) * LANES + lane;
        red[i] = red[i] + red[i + st];
      }
    }
    workgroupBarrier();
  }
  for (var o = lane; o < RPT; o = o + LANES) {
    let r = rowA + o;
    if (inPart && r < P.rpe) {
      Y[s * P.outStride + P.outCol0 + r] = red[(slot0 + o) * LANES];
    }
  }
}
`;
}

/** Workgroups of a gathered matvec: row groups x (T*k slots). */
export function gatherWorkgroups(rpe: number, slots: number): [number, number, number] {
  return [Math.ceil(rpe / (GATHER_RG * GATHER_RPT)), slots, 1];
}

export const COMBINE_WG = 256;
/** Uniform words: H, k, wOff, flags (bit0 shared expert present, bit1 shared gate present). */
export const COMBINE_PARAM_WORDS = 4;

export const MOE_COMBINE_WGSL = /* wgsl */ `
struct CP { H: u32, k: u32, wOff: u32, flags: u32 };
@group(0) @binding(0) var<uniform> P: CP;
@group(0) @binding(1) var<storage, read_write> X: array<f32>;
@group(0) @binding(2) var<storage, read> H2: array<f32>;
@group(0) @binding(3) var<storage, read> CONTRIB: array<f32>;
@group(0) @binding(4) var<storage, read> SEL: array<u32>;
@group(0) @binding(5) var<storage, read> SH: array<f32>;
@group(0) @binding(6) var<storage, read> SG: array<f32>;
${STEP_STRUCT}
const WG: u32 = ${COMBINE_WG}u;
var<workgroup> red: array<f32, ${COMBINE_WG}>;

@compute @workgroup_size(${COMBINE_WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let t = wid.x;
  let l = lid.x;
  var sc = 1.0;
  if ((P.flags & 2u) != 0u) {
    var d = 0.0;
    for (var c = l; c < P.H; c = c + WG) { d = d + H2[t * P.H + c] * SG[c]; }
    red[l] = d;
    workgroupBarrier();
    for (var st = WG / 2u; st > 0u; st = st >> 1u) {
      if (l < st) { red[l] = red[l] + red[l + st]; }
      workgroupBarrier();
    }
    let v = red[0];
    let e = exp(-abs(v));
    sc = select(e / (1.0 + e), 1.0 / (1.0 + e), v >= 0.0);
  }
  for (var c = l; c < P.H; c = c + WG) {
    var y = 0.0;
    for (var j = 0u; j < P.k; j = j + 1u) {
      y = y + bitcast<f32>(SEL[P.wOff + t * P.k + j]) * CONTRIB[(t * P.k + j) * P.H + c];
    }
    var delta = y;
    if ((P.flags & 1u) != 0u) { delta = y + sc * SH[t * P.H + c]; }
    X[t * P.H + c] = X[t * P.H + c] + delta;
  }
}
`;
