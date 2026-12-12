/**
 * RoPE cos/sin tables, computed exactly the way HF transformers does in float32:
 *   inv_freq[i] = 1 / (theta ** (f32(2i) / dim)),  angle = f32(pos) * inv_freq[i],  cos/sin in f32.
 * Every backend (CPU, WGSL, native) uses these tables instead of evaluating sin/cos itself, so the
 * rotation is bit-identical across backends (WGSL sin/cos accuracy is unspecified outside [-pi, pi]).
 */
export interface RopeTable {
  half: number;
  maxSeq: number;
  /** [maxSeq, half] */
  cos: Float32Array;
  /** [maxSeq, half] */
  sin: Float32Array;
}

const cache = new Map<string, RopeTable>();

/** `headDim` = rotated dims (ropeDim for partial rotary): inv_freq[i] = theta^(-2i/ropeDim), i < ropeDim/2. */
export function ropeTable(theta: number, headDim: number, maxSeq: number): RopeTable {
  const key = `${theta}/${headDim}/${maxSeq}`;
  const hit = cache.get(key);
  if (hit) return hit;
  const half = headDim / 2;
  const f = Math.fround;
  const inv = new Float32Array(half);
  for (let i = 0; i < half; i++) inv[i] = f(1 / f(Math.pow(theta, f(f(2 * i) / headDim))));
  const cos = new Float32Array(maxSeq * half);
  const sin = new Float32Array(maxSeq * half);
  for (let p = 0; p < maxSeq; p++) {
    for (let i = 0; i < half; i++) {
      const a = f(p * inv[i]);
      cos[p * half + i] = Math.cos(a);
      sin[p * half + i] = Math.sin(a);
    }
  }
  const t = { half, maxSeq, cos, sin };
  cache.set(key, t);
  return t;
}
