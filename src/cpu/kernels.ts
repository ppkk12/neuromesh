/**
 * CPU reference kernels — the numerical ground truth for every other backend.
 * Straightforward loops, accumulation in float64 (JS numbers), results stored as float32.
 */
import { F16_TABLE, f32ToF16, Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK, rowBytes } from '../model/quant.js';
import type { WeightDType } from '../model/config.js';
import type { WeightTensor } from '../model/weights.js';
import type { RopeTable } from '../model/rope.js';

/** A weight matrix prepared for fast repeated CPU matmuls (aligned typed views, decoded block scales). */
export interface CpuMatrix {
  name: string;
  dtype: WeightDType;
  rows: number;
  cols: number;
  f32?: Float32Array;
  u16?: Uint16Array;
  i8?: Int8Array;
  u8?: Uint8Array;
  /** decoded per-block scales (q8_0 / q4_0), [rows * cols/32] */
  scales?: Float32Array;
}

function aligned(data: Uint8Array, align: number): Uint8Array {
  if (data.byteOffset % align === 0) return data;
  return data.slice();
}

export function prepareMatrix(t: WeightTensor): CpuMatrix {
  if (t.shape.length !== 2) throw new Error(`${t.name}: not a matrix`);
  const [rows, cols] = t.shape;
  const m: CpuMatrix = { name: t.name, dtype: t.dtype, rows, cols };
  switch (t.dtype) {
    case 'f32': {
      const d = aligned(t.data, 4);
      m.f32 = new Float32Array(d.buffer, d.byteOffset, rows * cols);
      break;
    }
    case 'f16':
    case 'bf16': {
      const d = aligned(t.data, 2);
      m.u16 = new Uint16Array(d.buffer, d.byteOffset, rows * cols);
      break;
    }
    case 'q8_0':
    case 'q4_0': {
      const nb = rows * (cols / QK);
      const bb = t.dtype === 'q8_0' ? Q8_0_BLOCK_BYTES : Q4_0_BLOCK_BYTES;
      m.scales = new Float32Array(nb);
      for (let b = 0; b < nb; b++) m.scales[b] = F16_TABLE[t.data[b * bb] | (t.data[b * bb + 1] << 8)];
      m.u8 = t.data;
      if (t.dtype === 'q8_0') m.i8 = new Int8Array(t.data.buffer, t.data.byteOffset, t.data.byteLength);
      break;
    }
  }
  if (t.data.byteLength !== rows * rowBytes(t.dtype, cols)) throw new Error(`${t.name}: byte size mismatch`);
  return m;
}

const bf16Scratch = new Float32Array(1);
const bf16Bits = new Uint32Array(bf16Scratch.buffer);

/** out[t, r] = sum_c W[r, c] * x[t, c].   x: [T, cols], out: [T, rows]. */
export function matmul(w: CpuMatrix, x: Float32Array, T: number, out: Float32Array = new Float32Array(T * w.rows)): Float32Array {
  const { rows, cols } = w;
  if (x.length < T * cols) throw new Error(`matmul ${w.name}: x too short`);
  const nb = cols / QK;
  const tmp = new Float64Array(QK);
  const acc = new Float64Array(T);
  for (let r = 0; r < rows; r++) {
    acc.fill(0);
    switch (w.dtype) {
      case 'f32': {
        const W = w.f32!;
        const o = r * cols;
        for (let t = 0; t < T; t++) {
          let s = 0;
          const xo = t * cols;
          for (let c = 0; c < cols; c++) s += W[o + c] * x[xo + c];
          acc[t] = s;
        }
        break;
      }
      case 'f16': {
        const W = w.u16!;
        const o = r * cols;
        for (let b = 0; b < nb; b++) {
          for (let j = 0; j < QK; j++) tmp[j] = F16_TABLE[W[o + b * QK + j]];
          for (let t = 0; t < T; t++) {
            const xo = t * cols + b * QK;
            let s = 0;
            for (let j = 0; j < QK; j++) s += tmp[j] * x[xo + j];
            acc[t] += s;
          }
        }
        break;
      }
      case 'bf16': {
        const W = w.u16!;
        const o = r * cols;
        for (let b = 0; b < nb; b++) {
          for (let j = 0; j < QK; j++) {
            bf16Bits[0] = W[o + b * QK + j] << 16;
            tmp[j] = bf16Scratch[0];
          }
          for (let t = 0; t < T; t++) {
            const xo = t * cols + b * QK;
            let s = 0;
            for (let j = 0; j < QK; j++) s += tmp[j] * x[xo + j];
            acc[t] += s;
          }
        }
        break;
      }
      case 'q8_0': {
        const q = w.i8!;
        const sc = w.scales!;
        for (let b = 0; b < nb; b++) {
          const bi = r * nb + b;
          const o = bi * Q8_0_BLOCK_BYTES + 2;
          const d = sc[bi];
          for (let t = 0; t < T; t++) {
            const xo = t * cols + b * QK;
            let s = 0;
            for (let j = 0; j < QK; j++) s += q[o + j] * x[xo + j];
            acc[t] += d * s;
          }
        }
        break;
      }
      case 'q4_0': {
        const q = w.u8!;
        const sc = w.scales!;
        for (let b = 0; b < nb; b++) {
          const bi = r * nb + b;
          const o = bi * Q4_0_BLOCK_BYTES + 2;
          const d = sc[bi];
          for (let j = 0; j < 16; j++) {
            const v = q[o + j];
            tmp[j] = (v & 15) - 8;
            tmp[j + 16] = (v >> 4) - 8;
          }
          for (let t = 0; t < T; t++) {
            const xo = t * cols + b * QK;
            let s = 0;
            for (let j = 0; j < QK; j++) s += tmp[j] * x[xo + j];
            acc[t] += d * s;
          }
        }
        break;
      }
    }
    for (let t = 0; t < T; t++) out[t * rows + r] = acc[t];
  }
  return out;
}

/** y = x / sqrt(mean(x^2) + eps) * w, for `rows` rows of length n. In-place allowed. */
export function rmsnorm(x: Float32Array, rows: number, n: number, w: Float32Array, eps: number, out: Float32Array = new Float32Array(rows * n)): Float32Array {
  for (let r = 0; r < rows; r++) {
    const o = r * n;
    let ss = 0;
    for (let i = 0; i < n; i++) ss += x[o + i] * x[o + i];
    const inv = 1 / Math.sqrt(ss / n + eps);
    for (let i = 0; i < n; i++) out[o + i] = x[o + i] * inv * w[i];
  }
  return out;
}

/**
 * Rotate `x` [T, nHeads, headDim] in place; token t sits at position pos0 + t.
 * 'neox' pairs (i, i+half); 'normal' pairs (2i, 2i+1). Partial rotary: only the first `rotDim` dims of a head
 * are rotated (half = rotDim/2 = table.half), the rest pass through.
 */
export function rope(x: Float32Array, T: number, nHeads: number, headDim: number, pos0: number, table: RopeTable, style: 'neox' | 'normal', rotDim = headDim): void {
  const half = rotDim / 2;
  if (table.half !== half) throw new Error(`rope: table half ${table.half} != rotDim/2 ${half}`);
  for (let t = 0; t < T; t++) {
    const p = pos0 + t;
    if (p >= table.maxSeq) throw new Error(`rope: position ${p} >= table ${table.maxSeq}`);
    for (let h = 0; h < nHeads; h++) {
      const o = (t * nHeads + h) * headDim;
      for (let i = 0; i < half; i++) {
        const c = table.cos[p * half + i];
        const s = table.sin[p * half + i];
        const ia = style === 'neox' ? o + i : o + 2 * i;
        const ib = style === 'neox' ? o + i + half : o + 2 * i + 1;
        const a = x[ia];
        const b = x[ib];
        x[ia] = a * c - b * s;
        x[ib] = b * c + a * s;
      }
    }
  }
}

/**
 * KV cache storage accepted by `attention`: f16 bits (Uint16Array, what the executors store — see
 * src/core/executor.ts) or plain f32 values. f16 entries are widened exactly with F16_TABLE.
 */
export type KvCacheData = Uint16Array | Float32Array;

/** dst[0..n) = cache[off .. off+n) as numbers (f16 bits decoded exactly). */
function loadRow(src: KvCacheData, off: number, n: number, dst: Float64Array): void {
  if (src instanceof Uint16Array) for (let d = 0; d < n; d++) dst[d] = F16_TABLE[src[off + d]];
  else for (let d = 0; d < n; d++) dst[d] = src[off + d];
}

/** Round every value to f16 (RNE) bits — the KV-cache write of every backend. */
export function toF16Bits(src: Float32Array, out: Uint16Array = new Uint16Array(src.length)): Uint16Array {
  for (let i = 0; i < src.length; i++) out[i] = f32ToF16(src[i]);
  return out;
}

/** Widen f16 bits to f32 (exact). */
export function fromF16Bits(src: Uint16Array, out: Float32Array = new Float32Array(src.length)): Float32Array {
  for (let i = 0; i < src.length; i++) out[i] = F16_TABLE[src[i]];
  return out;
}

/**
 * Causal GQA attention against a KV cache.
 * q: [T, nHeads, hd]; kCache/vCache: [maxSeq, nKv, hd] with positions 0 .. pos0+T-1 filled
 * (f16 bits or f32 values, see KvCacheData).
 * Token t attends to positions 0 .. pos0+t. Returns [T, nHeads*hd].
 *
 * Each cache row is decoded once per (token, kv head) and shared by the nHeads/nKv query heads of the
 * group; per head the arithmetic (f64 dot over d in order, max, exp, sum, weighted V sum over j in
 * order) is the plain softmax(q k^T / sqrt(hd)) v.
 */
export function attention(
  q: Float32Array,
  T: number,
  nHeads: number,
  nKv: number,
  hd: number,
  kCache: KvCacheData,
  vCache: KvCacheData,
  pos0: number,
  out = new Float32Array(T * nHeads * hd),
): Float32Array {
  const group = nHeads / nKv;
  const scale = 1 / Math.sqrt(hd);
  const N = pos0 + T;
  const scores = new Float64Array(group * N);
  const acc = new Float64Array(group * hd);
  const mx = new Float64Array(group);
  const sum = new Float64Array(group);
  const row = new Float64Array(hd);
  for (let t = 0; t < T; t++) {
    const n = pos0 + t + 1;
    for (let kvh = 0; kvh < nKv; kvh++) {
      mx.fill(-Infinity);
      for (let j = 0; j < n; j++) {
        loadRow(kCache, (j * nKv + kvh) * hd, hd, row);
        for (let g = 0; g < group; g++) {
          const qo = (t * nHeads + kvh * group + g) * hd;
          let s = 0;
          for (let d = 0; d < hd; d++) s += q[qo + d] * row[d];
          s *= scale;
          scores[g * N + j] = s;
          if (s > mx[g]) mx[g] = s;
        }
      }
      for (let g = 0; g < group; g++) {
        let sm = 0;
        for (let j = 0; j < n; j++) {
          const e = Math.exp(scores[g * N + j] - mx[g]);
          scores[g * N + j] = e;
          sm += e;
        }
        sum[g] = sm;
      }
      acc.fill(0);
      for (let j = 0; j < n; j++) {
        loadRow(vCache, (j * nKv + kvh) * hd, hd, row);
        for (let g = 0; g < group; g++) {
          const p = scores[g * N + j] / sum[g];
          const ao = g * hd;
          for (let d = 0; d < hd; d++) acc[ao + d] += p * row[d];
        }
      }
      for (let g = 0; g < group; g++) {
        const qo = (t * nHeads + kvh * group + g) * hd;
        for (let d = 0; d < hd; d++) out[qo + d] = acc[g * hd + d];
      }
    }
  }
  return out;
}

/** out = silu(g) * u, elementwise. */
export function siluMul(g: Float32Array, u: Float32Array, out: Float32Array = new Float32Array(g.length)): Float32Array {
  for (let i = 0; i < g.length; i++) {
    const v = g[i];
    out[i] = (v / (1 + Math.exp(-v))) * u[i];
  }
  return out;
}

export function addInPlace(x: Float32Array, y: Float32Array): void {
  for (let i = 0; i < x.length; i++) x[i] += y[i];
}

// ---------------------------------------------------------------------------------------------
// Mixture-of-Experts FFN and Gated DeltaNet (the numeric ground truth for the other backends)
// ---------------------------------------------------------------------------------------------

/** A view of rows [r0, r0+n) of a prepared matrix (shares the underlying storage). */
export function sliceRows(m: CpuMatrix, r0: number, n: number): CpuMatrix {
  if (r0 < 0 || n < 0 || r0 + n > m.rows) throw new Error(`sliceRows ${m.name}: [${r0}, ${r0 + n}) outside ${m.rows} rows`);
  const out: CpuMatrix = { name: `${m.name}[${r0}:${r0 + n}]`, dtype: m.dtype, rows: n, cols: m.cols };
  const nb = m.cols / QK;
  if (m.f32) out.f32 = m.f32.subarray(r0 * m.cols, (r0 + n) * m.cols);
  if (m.u16) out.u16 = m.u16.subarray(r0 * m.cols, (r0 + n) * m.cols);
  if (m.scales) out.scales = m.scales.subarray(r0 * nb, (r0 + n) * nb);
  if (m.u8) {
    const bb = m.dtype === 'q8_0' ? Q8_0_BLOCK_BYTES : Q4_0_BLOCK_BYTES;
    out.u8 = m.u8.subarray(r0 * nb * bb, (r0 + n) * nb * bb);
    if (m.dtype === 'q8_0') out.i8 = new Int8Array(out.u8.buffer, out.u8.byteOffset, out.u8.byteLength);
  }
  return out;
}

export const sigmoid = (x: number): number => 1 / (1 + Math.exp(-x));
export const silu = (x: number): number => x / (1 + Math.exp(-x));
export const softplus = (x: number): number => (x > 20 ? x : Math.log1p(Math.exp(x)));

/**
 * Router decision of one token: p = softmax(logits) (f64, max-subtracted), top-k by p with ties going to the
 * lower expert index, w_j = p[e_j] (divided by their sum when normTopk). Experts are returned in selection
 * order (descending p, ties ascending index) — the expert outputs are summed in that order.
 */
export function topkRoute(logits: ArrayLike<number>, k: number, normTopk: boolean): { idx: Int32Array; w: Float64Array } {
  const E = logits.length;
  if (k < 1 || k > E) throw new Error(`topkRoute: k=${k} for ${E} experts`);
  let mx = -Infinity;
  for (let e = 0; e < E; e++) if (logits[e] > mx) mx = logits[e];
  const p = new Float64Array(E);
  let sum = 0;
  for (let e = 0; e < E; e++) {
    p[e] = Math.exp(logits[e] - mx);
    sum += p[e];
  }
  for (let e = 0; e < E; e++) p[e] /= sum;
  const idx = new Int32Array(k);
  const w = new Float64Array(k);
  const taken = new Uint8Array(E);
  let ws = 0;
  for (let j = 0; j < k; j++) {
    let best = -1;
    for (let e = 0; e < E; e++) if (!taken[e] && (best < 0 || p[e] > p[best])) best = e; // strict > keeps the lower index on ties
    taken[best] = 1;
    idx[j] = best;
    w[j] = p[best];
    ws += p[best];
  }
  if (normTopk) for (let j = 0; j < k; j++) w[j] /= ws;
  return { idx, w };
}

/** Prepared weights of one MoE FFN layer. */
export interface CpuMoe {
  router: CpuMatrix;
  /** per expert row slices of experts.gate / experts.up ([Ie, H]) and experts.down ([H, Ie]) */
  gate: CpuMatrix[];
  up: CpuMatrix[];
  down: CpuMatrix[];
  shGate?: CpuMatrix;
  shUp?: CpuMatrix;
  shDown?: CpuMatrix;
  /** [H] f32 */
  shScale?: Float32Array;
  topK: number;
  normTopk: boolean;
}

/**
 * MoE FFN delta for h2 = rmsnorm(x, ffn_norm) [nTok, H]; returns delta [nTok, H] to add to x:
 *   delta = f32( f32(Σ_j w_j * expert_j(h2)) + f32(sigmoid(h2·shared_gate) * shared(h2)) )
 * (j ascending over the selected experts; sums in f64). Every op is per token, so the result of a row
 * does not depend on how many other tokens are in the batch (prefill == token-by-token, bit for bit).
 */
export function moeFfn(h2: Float32Array, nTok: number, H: number, m: CpuMoe): Float32Array {
  const E = m.router.rows;
  const k = m.topK;
  const r = matmul(m.router, h2, nTok);
  const sel = new Int32Array(nTok * k);
  const wts = new Float64Array(nTok * k);
  const byExpert: number[][] = Array.from({ length: E }, () => []); // entries t*k + j
  for (let t = 0; t < nTok; t++) {
    const { idx, w } = topkRoute(r.subarray(t * E, (t + 1) * E), k, m.normTopk);
    for (let j = 0; j < k; j++) {
      sel[t * k + j] = idx[j];
      wts[t * k + j] = w[j];
      byExpert[idx[j]].push(t * k + j);
    }
  }
  // expert outputs per (token, j), computed expert by expert on the gathered rows
  const contrib = new Float32Array(nTok * k * H);
  for (let e = 0; e < E; e++) {
    const ents = byExpert[e];
    if (ents.length === 0) continue;
    const n = ents.length;
    const xin = new Float32Array(n * H);
    ents.forEach((en, i) => xin.set(h2.subarray(Math.floor(en / k) * H, (Math.floor(en / k) + 1) * H), i * H));
    const g = matmul(m.gate[e], xin, n);
    const u = matmul(m.up[e], xin, n);
    const o = matmul(m.down[e], siluMul(g, u), n);
    ents.forEach((en, i) => contrib.set(o.subarray(i * H, (i + 1) * H), en * H));
  }
  const delta = new Float32Array(nTok * H);
  for (let t = 0; t < nTok; t++) {
    for (let c = 0; c < H; c++) {
      let s = 0;
      for (let j = 0; j < k; j++) s += wts[t * k + j] * contrib[(t * k + j) * H + c];
      delta[t * H + c] = s;
    }
  }
  if (m.shGate && m.shUp && m.shDown) {
    const sh = matmul(m.shDown, siluMul(matmul(m.shGate, h2, nTok), matmul(m.shUp, h2, nTok)), nTok);
    for (let t = 0; t < nTok; t++) {
      let sc = 1;
      if (m.shScale) {
        let d = 0;
        for (let c = 0; c < H; c++) d += h2[t * H + c] * m.shScale[c];
        sc = sigmoid(d);
      }
      for (let c = 0; c < H; c++) {
        const sv = Math.fround(sc * sh[t * H + c]);
        delta[t * H + c] = delta[t * H + c] + sv;
      }
    }
  }
  return delta;
}

/** Prepared weights of one Gated DeltaNet layer. */
export interface CpuDeltaNet {
  qkv: CpuMatrix;
  z: CpuMatrix;
  b: CpuMatrix;
  a: CpuMatrix;
  out: CpuMatrix;
  /** [convDim, K] f32 */
  conv: Float32Array;
  aLog: Float32Array;
  dtBias: Float32Array;
  /** [dV] */
  norm: Float32Array;
  nK: number;
  nV: number;
  dK: number;
  dV: number;
  K: number;
  /** rmsNormEps of the model (used by the output RMSNorm) */
  eps: number;
  /** output gate activation (default silu) */
  gateAct?: 'silu' | 'sigmoid';
}

/** f32 values of one layer's recurrent state: S [nV, dK, dV] then conv history [K-1, convDim]. */
export function deltaNetStateLen(d: { nV: number; dK: number; dV: number; K: number; nK: number }): number {
  return d.nV * d.dK * d.dV + (d.K - 1) * (2 * d.nK * d.dK + d.nV * d.dV);
}

/**
 * Gated DeltaNet mixer for h = rmsnorm(x, attn_norm) [nTok, H]; returns the mixer output o Wout^T [nTok, H],
 * ready to be added to x. `state` (length deltaNetStateLen)
 * is read and updated in place. If `snaps` is given, snaps[t] receives a copy of the state before token t.
 * Sequential recurrence per token, so any split of the same tokens into forward() calls is bit-identical.
 */
export function deltaNetMixer(h: Float32Array, nTok: number, m: CpuDeltaNet, state: Float32Array, snaps?: Float32Array[]): Float32Array {
  const { nK, nV, dK, dV, K } = m;
  const convDim = 2 * nK * dK + nV * dV;
  const sLen = nV * dK * dV;
  const S = state.subarray(0, sLen);
  const hist = state.subarray(sLen);
  const c = matmul(m.qkv, h, nTok);
  const z = matmul(m.z, h, nTok);
  const bb = matmul(m.b, h, nTok);
  const aa = matmul(m.a, h, nTok);
  const oRaw = new Float32Array(nTok * nV * dV);
  const y = new Float32Array(convDim);
  const kv = new Float64Array(dV);
  const u = new Float64Array(dV);
  const o = new Float64Array(dV);
  const invSqrtDk = Math.sqrt(dK);
  const kOff = nK * dK;
  const vOff = 2 * nK * dK;
  for (let t = 0; t < nTok; t++) {
    if (snaps) snaps[t].set(state);
    // causal depthwise conv + silu over q|k|v channels; taps 0..K-2 read the history, tap K-1 the current input
    for (let ch = 0; ch < convDim; ch++) {
      let acc = 0;
      for (let j = 0; j < K - 1; j++) acc += m.conv[ch * K + j] * hist[j * convDim + ch];
      acc += m.conv[ch * K + K - 1] * c[t * convDim + ch];
      y[ch] = silu(acc);
    }
    if (K > 1) {
      hist.copyWithin(0, convDim, (K - 1) * convDim);
      hist.set(c.subarray(t * convDim, (t + 1) * convDim), (K - 2) * convDim);
    }
    // l2norm per head (q additionally / sqrt(dK))
    for (let hh = 0; hh < nK; hh++) {
      for (const [off, extra] of [[0, invSqrtDk], [kOff, 1]] as const) {
        const base = off + hh * dK;
        let ss = 0;
        for (let i = 0; i < dK; i++) ss += y[base + i] * y[base + i];
        const den = Math.sqrt(ss + 1e-6);
        for (let i = 0; i < dK; i++) y[base + i] = y[base + i] / den / extra;
      }
    }
    for (let j = 0; j < nV; j++) {
      const kh = Math.floor((j * nK) / nV);
      const beta = sigmoid(bb[t * nV + j]);
      const g = -Math.exp(m.aLog[j]) * softplus(aa[t * nV + j] + m.dtBias[j]);
      const decay = Math.exp(g);
      const sj = j * dK * dV;
      for (let i = 0; i < dK * dV; i++) S[sj + i] = S[sj + i] * decay;
      kv.fill(0);
      for (let i = 0; i < dK; i++) {
        const ki = y[kOff + kh * dK + i];
        for (let d = 0; d < dV; d++) kv[d] += S[sj + i * dV + d] * ki;
      }
      for (let d = 0; d < dV; d++) u[d] = (y[vOff + j * dV + d] - kv[d]) * beta;
      o.fill(0);
      for (let i = 0; i < dK; i++) {
        const ki = y[kOff + kh * dK + i];
        const qi = y[kh * dK + i];
        for (let d = 0; d < dV; d++) {
          S[sj + i * dV + d] = S[sj + i * dV + d] + ki * u[d];
          o[d] += S[sj + i * dV + d] * qi;
        }
      }
      for (let d = 0; d < dV; d++) oRaw[(t * nV + j) * dV + d] = o[d];
    }
  }
  const on = rmsnorm(oRaw, nTok * nV, dV, m.norm, m.eps);
  if (m.gateAct === 'sigmoid') for (let i = 0; i < on.length; i++) on[i] = on[i] * sigmoid(z[i]);
  else for (let i = 0; i < on.length; i++) on[i] = on[i] * silu(z[i]);
  return matmul(m.out, on, nTok);
}
