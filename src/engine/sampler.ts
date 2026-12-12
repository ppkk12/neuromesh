/**
 * Token sampling. Runs only on the asking device (Node 0). Deterministic for a given seed so
 * single-node and distributed runs can be compared token-for-token even when sampling.
 */
import { argmax } from '../core/math.js';

export interface SamplerOptions {
  /** 0 (default) = greedy */
  temperature?: number;
  topK?: number;
  topP?: number;
  seed?: number;
}

/** mulberry32: tiny deterministic PRNG. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class Sampler {
  private readonly rand: () => number;
  constructor(readonly opts: SamplerOptions = {}) {
    this.rand = mulberry32(opts.seed ?? 0);
  }

  get greedy(): boolean {
    return !this.opts.temperature || this.opts.temperature <= 0;
  }

  /** Next uniform [0,1) from the sampler's stream (speculative verification draws its accept/residual randoms here). */
  random(): number {
    return this.rand();
  }

  /**
   * Sampling candidates of one logits row, exactly as sample() builds them: top-k by logit (ties -> lower
   * index), unnormalised weights exp((l - max)/T) and the number `cut` of leading candidates kept by top-p.
   */
  private candidates(logits: Float32Array): { idx: number[]; p: number[]; cut: number; sum: number } {
    const T = this.opts.temperature!;
    const n = logits.length;
    const k = Math.min(this.opts.topK && this.opts.topK > 0 ? this.opts.topK : n, n);
    // candidate set: top-k by logit (partial selection via sort of indices; k is small in practice)
    let idx: number[];
    if (k < n) {
      idx = Array.from({ length: n }, (_, i) => i);
      idx.sort((a, b) => logits[b] - logits[a] || a - b);
      idx = idx.slice(0, k);
    } else {
      idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => logits[b] - logits[a] || a - b);
    }
    const mx = logits[idx[0]];
    const p = idx.map((i) => Math.exp((logits[i] - mx) / T));
    let sum = p.reduce((s, v) => s + v, 0);
    const topP = this.opts.topP ?? 1;
    let cut = p.length;
    if (topP < 1) {
      let c = 0;
      for (let i = 0; i < p.length; i++) {
        c += p[i] / sum;
        if (c >= topP) {
          cut = i + 1;
          break;
        }
      }
      sum = p.slice(0, cut).reduce((s, v) => s + v, 0);
    }
    return { idx, p, cut, sum };
  }

  /**
   * The distribution sample() draws from, over the whole vocabulary (length = logits.length, sums to 1;
   * zero outside the top-k / top-p set). Greedy: one-hot at argmax. Consumes no randomness.
   */
  probs(logits: Float32Array): Float64Array {
    const out = new Float64Array(logits.length);
    if (this.greedy) {
      out[argmax(logits)] = 1;
      return out;
    }
    const { idx, p, cut, sum } = this.candidates(logits);
    for (let i = 0; i < cut; i++) out[idx[i]] = p[i] / sum;
    return out;
  }

  /** Pick the next token from one row of logits. */
  sample(logits: Float32Array): number {
    if (this.greedy) return argmax(logits);
    const { idx, p, cut, sum } = this.candidates(logits);
    let r = this.random() * sum;
    for (let i = 0; i < cut; i++) {
      r -= p[i];
      if (r <= 0) return idx[i];
    }
    return idx[cut - 1];
  }
}
