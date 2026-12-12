/**
 * CPU reference of the Qwen4 hyper-connections and the per-layer n-gram embedding (formulas: HyperConnConfig and
 * PleConfig in src/model/config.ts). x is the residual stream [T, c·H] (c copies of the hidden state).
 */
import { matmul, rmsnorm, sigmoid, silu, type CpuMatrix } from './kernels.js';

/** rmsnorm of every H-wide copy of every row of x [T, c·H] with per-copy weights w [c·H]. */
export function rmsnormCopies(x: Float32Array, T: number, c: number, H: number, w: Float32Array, eps: number, out: Float32Array = new Float32Array(T * c * H)): Float32Array {
  for (let s = 0; s < c; s++) {
    const ws = w.subarray(s * H, (s + 1) * H);
    for (let t = 0; t < T; t++) {
      const o = (t * c + s) * H;
      rmsnorm(x.subarray(o, o + H), 1, H, ws, eps, out.subarray(o, o + H));
    }
  }
  return out;
}

export interface CpuHyper {
  norm: Float32Array;
  down: CpuMatrix;
  up: CpuMatrix;
  /** [c, c·H] f32 rows (absent for the head mix) */
  inject?: Float32Array;
}

/**
 * Block input of a hyper-connection: returns the mixed input [T, H] and the injection weights [T, c]
 * (2·sigmoid(inject · n / c); empty without `inject`).
 */
export function hyperMix(x: Float32Array, T: number, c: number, H: number, hc: CpuHyper, eps: number): { input: Float32Array; inj: Float32Array } {
  const cH = c * H;
  const n = rmsnormCopies(x, T, c, H, hc.norm, eps);
  const d = matmul(hc.down, n, T);
  for (let i = 0; i < d.length; i++) d[i] = silu(d[i] / c);
  const m = matmul(hc.up, d, T);
  const input = new Float32Array(T * H);
  for (let t = 0; t < T; t++) {
    for (let i = 0; i < H; i++) {
      let acc = 0;
      for (let s = 0; s < c; s++) {
        const k = t * cH + s * H + i;
        acc += sigmoid(m[k]) * n[k];
      }
      input[t * H + i] = acc / c;
    }
  }
  const inj = new Float32Array(hc.inject ? T * c : 0);
  if (hc.inject) {
    for (let t = 0; t < T; t++) {
      for (let s = 0; s < c; s++) {
        let acc = 0;
        const w = hc.inject.subarray(s * cH, (s + 1) * cH);
        for (let k = 0; k < cH; k++) acc += w[k] * n[t * cH + k];
        inj[t * c + s] = 2 * sigmoid(acc / c);
      }
    }
  }
  return { input, inj };
}

/** x[t, s·H + i] += y[t, i] · inj[t, s] */
export function hyperInject(x: Float32Array, y: Float32Array, inj: Float32Array, T: number, c: number, H: number): void {
  for (let t = 0; t < T; t++) {
    for (let s = 0; s < c; s++) {
      const g = inj[t * c + s];
      const o = (t * c + s) * H;
      for (let i = 0; i < H; i++) x[o + i] = x[o + i] + y[t * H + i] * g;
    }
  }
}

export interface CpuPle {
  key: CpuMatrix;
  value: CpuMatrix;
  normKey: Float32Array;
  normQuery: Float32Array;
  normConv: Float32Array;
  /** [c·H, K] f32 */
  conv: Float32Array;
  K: number;
  /** conv dilation (= ngramSize) */
  dil: number;
}

/**
 * Per-layer n-gram embedding for the rows at positions pos0 .. pos0+T-1: x += v + silu(conv(c)) (PleConfig).
 * `emb` [T, embedDim] are the n-gram embeddings; `hist` [maxSeq, c·H] keeps the normalized conv inputs of every
 * position (the dilated conv reads positions p, p-dil, ..., p-(K-1)·dil; zero before position 0).
 */
export function pleApply(x: Float32Array, T: number, pos0: number, c: number, H: number, emb: Float32Array, p: CpuPle, hist: Float32Array, eps: number): void {
  const cH = c * H;
  const key = rmsnormCopies(matmul(p.key, emb, T), T, c, H, p.normKey, eps);
  const val = matmul(p.value, emb, T);
  const q = rmsnormCopies(x, T, c, H, p.normQuery, eps);
  const v = new Float32Array(T * cH);
  const inv = 1 / Math.sqrt(H);
  for (let t = 0; t < T; t++) {
    for (let s = 0; s < c; s++) {
      const o = t * cH + s * H;
      let g = 0;
      for (let i = 0; i < H; i++) g += key[o + i] * q[o + i];
      g *= inv;
      g = Math.sign(g) * Math.sqrt(Math.max(Math.abs(g), 1e-6));
      const sg = sigmoid(g);
      for (let i = 0; i < H; i++) v[o + i] = sg * val[t * H + i];
    }
  }
  rmsnormCopies(v, T, c, H, p.normConv, eps, hist.subarray(pos0 * cH, (pos0 + T) * cH));
  for (let t = 0; t < T; t++) {
    const pos = pos0 + t;
    for (let ch = 0; ch < cH; ch++) {
      let acc = 0;
      for (let j = 0; j < p.K; j++) {
        const src = pos - (p.K - 1 - j) * p.dil;
        if (src >= 0) acc += p.conv[ch * p.K + j] * hist[src * cH + ch];
      }
      const k = t * cH + ch;
      x[k] = x[k] + (v[k] + silu(acc));
    }
  }
}
