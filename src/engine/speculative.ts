/**
 * Speculative-decoding verification (pure functions, run on the asking device only).
 *
 * One verify step feeds [lastCommitted, d_0 .. d_{k-1}] to the target in a single batched forward and
 * gets k+1 logit rows: row i = target logits after consuming drafts d_0..d_{i-1} (row 0 = the distribution
 * of the token that follows lastCommitted, which d_0 claims to be).
 *
 * Metrics (definitions used everywhere):
 *   acceptance rate            = accepted drafts / proposed drafts
 *   mean accepted length/step  = accepted + 1   (the bonus / correction token is always emitted)
 */
import type { Sampler } from './sampler.js';
import { argmax } from '../core/math.js';

export interface VerifyResult {
  /** number of leading drafts accepted */
  accepted: number;
  /** the token the target emits after the accepted prefix: the correction (when drafts[accepted] was rejected) or the bonus (all accepted) */
  next: number;
}

function checkShape(rows: Float32Array, drafts: readonly number[], V: number): void {
  if (rows.length < (drafts.length + 1) * V) throw new Error(`verify: rows has ${rows.length} values, need ${(drafts.length + 1) * V} ([k+1, V])`);
  for (const d of drafts) if (!Number.isInteger(d) || d < 0 || d >= V) throw new Error(`verify: draft token ${d} out of range`);
}

/** Greedy verification: accept d_i while it equals argmax of row i; `next` = argmax of the first row that disagrees (or of row k). */
export function verifyGreedy(rows: Float32Array, drafts: readonly number[], V: number): VerifyResult {
  checkShape(rows, drafts, V);
  let i = 0;
  for (; i < drafts.length; i++) {
    const t = argmax(rows, i * V, V);
    if (t !== drafts[i]) return { accepted: i, next: t };
  }
  return { accepted: i, next: argmax(rows, i * V, V) };
}

/**
 * Speculative sampling for deterministic (one-hot) drafts. With target distribution p (the sampler's
 * temperature/top-k/top-p applied to row i) and a draft that proposes token d with probability 1:
 * accept with probability min(1, p(d)/1) = p(d); on rejection emit a sample from the residual
 * max(p - onehot(d), 0) / (1 - p(d)) = p with d removed, renormalised. Then P(emitted = x) = p(x) for
 * every x, so the output distribution equals plain sampling from p; the bonus (all accepted) is sampled
 * from the last row with sampler.sample(). Greedy samplers reduce to verifyGreedy and draw no randoms.
 */
export function verifySampled(rows: Float32Array, drafts: readonly number[], V: number, sampler: Sampler): VerifyResult {
  checkShape(rows, drafts, V);
  if (sampler.greedy) return verifyGreedy(rows, drafts, V);
  for (let i = 0; i < drafts.length; i++) {
    const d = drafts[i];
    const p = sampler.probs(rows.subarray(i * V, (i + 1) * V));
    if (sampler.random() < p[d]) continue;
    // rejected: sample the residual (p without d)
    let s = 0;
    for (let v = 0; v < V; v++) if (v !== d) s += p[v];
    if (!(s > 0)) return { accepted: i, next: d }; // p is one-hot at d (cannot be rejected except by rounding): keep d
    let r = sampler.random() * s;
    let last = -1;
    for (let v = 0; v < V; v++) {
      if (v === d || p[v] === 0) continue;
      last = v;
      r -= p[v];
      if (r <= 0) return { accepted: i, next: v };
    }
    return { accepted: i, next: last };
  }
  return { accepted: drafts.length, next: sampler.sample(rows.subarray(drafts.length * V, (drafts.length + 1) * V)) };
}

/**
 * Chooses how many drafts to verify in the next step (0 = a plain one-token step) from what was measured
 * in this generation:
 *
 *   a   = per-draft acceptance probability (EMA over accept/reject events; a draft is a "trial" until
 *         the first rejection of its batch),
 *   t1  = time of a 1-row pipeline step, m = extra time per extra row (EMA),
 *
 * and picks k in [0, maxK] maximizing expected tokens per unit time  (1 + a + … + a^k) / (t1 + k·m).
 * When verification is nearly free (latency-bound mesh: m ≪ t1) it drafts the maximum; when every extra
 * row costs about as much as a step (compute-bound, batch-invariant kernels) it drafts only while the
 * drafter is accurate. With k = 0 the caller still asks for one draft and reports whether it matched
 * (`shadow`), so a drafter that becomes accurate again is noticed without paying for verification.
 * The choice never changes the output: it only decides how many drafts are verified.
 */
export class AdaptiveDraftLength {
  private succ = 0.6;
  private trials = 1;
  private t1 = NaN;
  private m = NaN;
  /** steps where k = 0 was chosen */
  plainSteps = 0;

  constructor(
    readonly maxK: number,
    private readonly alpha = 0.2,
  ) {}

  /** current acceptance estimate */
  get acceptance(): number {
    return this.succ / this.trials;
  }

  /** drafts to verify next, given that at most `available` may be emitted */
  choose(available: number): number {
    const kmax = Math.max(0, Math.min(this.maxK, available));
    if (kmax === 0) return 0;
    if (!Number.isFinite(this.t1)) return 0; // measure a plain step first
    if (!Number.isFinite(this.m)) return kmax; // then one verify step
    const a = Math.min(0.999, this.acceptance);
    let best = 0;
    let bestRate = 1 / this.t1;
    let expect = 1;
    let pow = 1;
    for (let k = 1; k <= kmax; k++) {
      pow *= a;
      expect += pow;
      const rate = expect / (this.t1 + k * this.m);
      if (rate > bestRate * 1.02) {
        best = k;
        bestRate = rate;
      }
    }
    return best;
  }

  /** a pipeline step with `k` drafts (k + 1 rows) took `ms` */
  observeTime(k: number, ms: number): void {
    const ema = (old: number, x: number) => (Number.isFinite(old) ? old + this.alpha * (x - old) : x);
    if (k === 0) this.t1 = ema(this.t1, ms);
    else if (Number.isFinite(this.t1)) this.m = ema(this.m, Math.max(0, (ms - this.t1) / k));
  }

  /** `accepted` of `proposed` drafts were accepted (k = 0 steps: the shadow draft, proposed = 1) */
  observeAccept(proposed: number, accepted: number): void {
    if (proposed <= 0) return;
    const trials = accepted + (accepted < proposed ? 1 : 0);
    this.succ += this.alpha * (accepted - this.succ);
    this.trials += this.alpha * (trials - this.trials);
  }
}
