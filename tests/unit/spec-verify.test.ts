/**
 * Speculative verification (pure functions): exhaustive checks of verifyGreedy on a small vocabulary,
 * and verifySampled by exact enumeration of the random inputs and by chi-square against the exact
 * distribution of plain sampling. Also pins Sampler.sample() to the pre-refactor algorithm.
 */
import { describe, expect, it } from 'vitest';
import { Sampler, type SamplerOptions } from '../../src/engine/sampler.js';
import { verifyGreedy, verifySampled } from '../../src/engine/speculative.js';
import { argmax } from '../../src/core/math.js';
import { Rng } from '../../src/model/synthetic.js';

describe('verifyGreedy', () => {
  it('exhaustive: V=3, k=0..3, every argmax pattern x every draft sequence', () => {
    const V = 3;
    let cases = 0;
    for (let k = 0; k <= 3; k++) {
      const nAm = V ** (k + 1);
      const nDr = V ** k;
      for (let a = 0; a < nAm; a++) {
        const am: number[] = [];
        for (let i = 0, x = a; i <= k; i++, x = Math.floor(x / V)) am.push(x % V);
        const rows = new Float32Array((k + 1) * V).fill(-1);
        am.forEach((t, i) => (rows[i * V + t] = 2));
        for (let d = 0; d < nDr; d++) {
          const drafts: number[] = [];
          for (let i = 0, x = d; i < k; i++, x = Math.floor(x / V)) drafts.push(x % V);
          // independent expectation
          let acc = 0;
          while (acc < k && drafts[acc] === am[acc]) acc++;
          expect(verifyGreedy(rows, drafts, V)).toEqual({ accepted: acc, next: am[acc] });
          cases++;
        }
      }
    }
    expect(cases).toBe(3 + 9 * 3 + 27 * 9 + 81 * 27);
  });

  it('ties resolve to the lowest index; empty drafts give the argmax of row 0', () => {
    const rows = new Float32Array([1, 1, 0, 5, 5, 5]);
    expect(verifyGreedy(rows, [], 3)).toEqual({ accepted: 0, next: 0 });
    expect(verifyGreedy(rows, [0], 3)).toEqual({ accepted: 1, next: 0 });
    expect(verifyGreedy(rows, [1], 3)).toEqual({ accepted: 0, next: 0 });
  });

  it('rejects malformed input', () => {
    expect(() => verifyGreedy(new Float32Array(5), [0], 3)).toThrow();
    expect(() => verifyGreedy(new Float32Array(6), [3], 3)).toThrow();
  });
});

/** The sample() implementation before the probs()/random() refactor, verbatim. */
function legacySample(opts: SamplerOptions, logits: Float32Array, rand: () => number): number {
  if (!opts.temperature || opts.temperature <= 0) return argmax(logits);
  const T = opts.temperature;
  const n = logits.length;
  const k = Math.min(opts.topK && opts.topK > 0 ? opts.topK : n, n);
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
  const topP = opts.topP ?? 1;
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
  let r = rand() * sum;
  for (let i = 0; i < cut; i++) {
    r -= p[i];
    if (r <= 0) return idx[i];
  }
  return idx[cut - 1];
}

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

function randLogits(rng: Rng, V: number, scale = 2): Float32Array {
  const a = new Float32Array(V);
  for (let i = 0; i < V; i++) a[i] = rng.normal() * scale;
  return a;
}

describe('Sampler', () => {
  const configs: SamplerOptions[] = [
    { temperature: 1, seed: 7 },
    { temperature: 0.7, topK: 5, seed: 8 },
    { temperature: 1.3, topP: 0.8, seed: 9 },
    { temperature: 0.9, topK: 10, topP: 0.9, seed: 10 },
    { temperature: 0, seed: 11 },
  ];
  it('sample() keeps its exact behaviour and random stream (vs the pre-refactor algorithm)', () => {
    const rng = new Rng(5);
    for (const o of configs) {
      const s = new Sampler(o);
      const rand = mulberry32(o.seed!);
      for (let i = 0; i < 300; i++) {
        const l = randLogits(rng, 50);
        expect(s.sample(l)).toBe(legacySample(o, l, rand));
      }
    }
  });

  it('probs() sums to 1, is zero outside top-k / top-p, and matches the empirical frequency of sample()', () => {
    const rng = new Rng(6);
    for (const o of configs.slice(0, 4)) {
      const l = randLogits(rng, 8, 1.5);
      const s = new Sampler(o);
      const p = s.probs(l);
      expect(p.length).toBe(8);
      expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
      if (o.topK) expect(p.filter((x) => x > 0).length).toBeLessThanOrEqual(o.topK);
      const N = 40000;
      const cnt = new Array(8).fill(0);
      for (let i = 0; i < N; i++) cnt[s.sample(l)]++;
      for (let v = 0; v < 8; v++) expect(Math.abs(cnt[v] / N - p[v])).toBeLessThan(0.012);
      for (let v = 0; v < 8; v++) if (p[v] === 0) expect(cnt[v]).toBe(0);
    }
    const g = new Sampler({ temperature: 0 }).probs(new Float32Array([0, 3, 1]));
    expect(Array.from(g)).toEqual([0, 1, 0]);
  });

  it('probs() does not consume randomness', () => {
    const a = new Sampler({ temperature: 1, seed: 3 });
    const b = new Sampler({ temperature: 1, seed: 3 });
    a.probs(new Float32Array([1, 2, 3]));
    expect(a.random()).toBe(b.random());
  });
});

/** Sampler whose uniform draws come from a script (exact enumeration of the random inputs). */
class ScriptedSampler extends Sampler {
  i = 0;
  constructor(opts: SamplerOptions, private readonly script: number[]) {
    super(opts);
  }
  override random(): number {
    return this.script[this.i++ % this.script.length];
  }
}

describe('verifySampled', () => {
  it('k=1, exact enumeration of (u_accept, u_residual): emitted first token has distribution p', () => {
    const V = 4;
    const logits = new Float32Array([0.3, 1.4, -0.5, 0.9]);
    for (const opts of [{ temperature: 1 }, { temperature: 0.6, topK: 3 }, { temperature: 1, topP: 0.7 }] as SamplerOptions[]) {
      const p = new Sampler(opts).probs(logits);
      for (const d of [0, 1, 2, 3]) {
        const rows = new Float32Array(2 * V);
        rows.set(logits, 0);
        rows.set(logits, V);
        const G = 300;
        const mass = new Float64Array(V);
        for (let a = 0; a < G; a++) {
          for (let b = 0; b < G; b++) {
            const s = new ScriptedSampler(opts, [(a + 0.5) / G, (b + 0.5) / G]);
            const r = verifySampled(rows, [d], V, s);
            mass[r.accepted === 1 ? d : r.next] += 1 / (G * G);
            if (r.accepted === 0) expect(r.next).not.toBe(d);
          }
        }
        for (let v = 0; v < V; v++) expect(Math.abs(mass[v] - p[v])).toBeLessThan(6e-3);
      }
    }
  }, 120_000);

  it('a draft outside the top-k / top-p set is never accepted; a sure draft is always accepted', () => {
    const V = 5;
    const l = new Float32Array([5, 0, 0, 0, -3]);
    const rows = new Float32Array(2 * V);
    rows.set(l, 0);
    rows.set(l, V);
    const s = new Sampler({ temperature: 1, topK: 1, seed: 1 });
    for (let i = 0; i < 200; i++) {
      expect(verifySampled(rows, [3], V, s)).toEqual({ accepted: 0, next: 0 });
      expect(verifySampled(rows, [0], V, s)).toEqual({ accepted: 1, next: 0 });
    }
  });

  it('greedy sampler = verifyGreedy', () => {
    const rng = new Rng(21);
    const V = 6;
    const s = new Sampler({ temperature: 0 });
    for (let t = 0; t < 200; t++) {
      const k = t % 4;
      const rows = new Float32Array((k + 1) * V).map(() => rng.normal());
      const drafts = Array.from({ length: k }, (_, i) => (t + i) % V);
      expect(verifySampled(rows, drafts, V, s)).toEqual(verifyGreedy(rows, drafts, V));
    }
  });

  // chi-square: the first two tokens generated by repeated verify steps against a first-order Markov target
  const V = 4;
  const rng = new Rng(99);
  const table: Float32Array[] = Array.from({ length: V }, () => randLogits(rng, V, 1.2));
  /** chi-square critical value at p = 0.001 (Wilson-Hilferty approximation) */
  const crit = (df: number) => df * (1 - 2 / (9 * df) + 3.09 * Math.sqrt(2 / (9 * df))) ** 3;
  const drafters: [string, (last: number, k: number) => number[]][] = [
    ['mode-chain', (last, k) => { const o: number[] = []; let c = last; for (let i = 0; i < k; i++) { c = argmax(table[c]); o.push(c); } return o; }],
    ['adversarial', (last, k) => Array.from({ length: k }, (_, i) => (last + i + 2) % V)],
    ['constant', (_l, k) => new Array(k).fill(2)],
  ];
  for (const opts of [{ temperature: 1 }, { temperature: 0.8, topK: 3 }, { temperature: 1.2, topP: 0.85 }] as SamplerOptions[]) {
    for (const [name, draft] of drafters) {
      for (const k of [1, 3]) {
        it(`first two generated tokens follow plain sampling: ${JSON.stringify(opts)}, drafter ${name}, k=${k}`, () => {
          const s = new Sampler({ ...opts, seed: 4242 });
          const pr = (prev: number) => s.probs(table[prev]);
          const last0 = 1;
          const N = 50000;
          const cnt = new Float64Array(V * V);
          let accTot = 0;
          let propTot = 0;
          for (let n = 0; n < N; n++) {
            const out: number[] = [];
            let last = last0;
            while (out.length < 2) {
              const drafts = draft(last, k);
              const rows = new Float32Array((k + 1) * V);
              let prev = last;
              for (let i = 0; i <= k; i++) {
                rows.set(table[prev], i * V);
                prev = drafts[i];
              }
              const r = verifySampled(rows, drafts, V, s);
              accTot += r.accepted;
              propTot += k;
              for (let i = 0; i < r.accepted; i++) out.push(drafts[i]);
              out.push(r.next);
              last = out[out.length - 1];
            }
            cnt[out[0] * V + out[1]]++;
          }
          let chi2 = 0;
          let dof = -1;
          for (let a = 0; a < V; a++) {
            const pa = pr(last0)[a];
            for (let b = 0; b < V; b++) {
              const e = N * pa * pr(a)[b];
              if (e === 0) {
                expect(cnt[a * V + b]).toBe(0);
                continue;
              }
              chi2 += (cnt[a * V + b] - e) ** 2 / e;
              dof++;
            }
          }
          expect(chi2).toBeLessThan(crit(dof));
          if (name === 'mode-chain') expect(accTot / propTot).toBeGreaterThan(0.1); // the accept path is exercised
        }, 120_000);
      }
    }
  }
});
