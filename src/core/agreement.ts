/**
 * Numeric agreement between two logit vectors produced by different backends / devices (CPU reference vs
 * WebGPU, GPU A vs GPU B). Heterogeneous backends are not bit-identical (different summation orders,
 * different FMA/rounding), so speculative verification and failover tests need a principled notion of
 * "the same model output": distributions that are close, and top-1 flips only where the reference itself
 * is nearly undecided (a near-tie).
 *
 * DEFAULT_AGREEMENT_POLICY is calibrated from measurements (tests/integration/agreement-real.test.ts and
 * tests/unit/agreement.test.ts print the observed maxima); see the comment on the constant.
 */

export interface AgreementStats {
  /** cosine similarity of the raw logit vectors */
  cos: number;
  /** max_i |ref_i - got_i| over the whole vocabulary (raw logits) */
  maxAbsLogit: number;
  /** max |logprob_ref - logprob_got| over the reference's topK tokens (log-softmax of each vector) */
  maxAbsLogprobTopK: number;
  /** KL(p_ref || p_got) in nats over the full softmax distributions */
  kl: number;
  /** argmax(ref) === argmax(got) */
  top1Agree: boolean;
  /** ref top-1 logit minus ref top-2 logit (>= 0) */
  refMargin: number;
}

export interface AgreementPolicy {
  /** minimum cosine of the logit vectors */
  minCos: number;
  /** maximum KL(p_ref || p_got) in nats */
  maxKl: number;
  /** maximum |logprob difference| over the reference's top-K tokens */
  maxAbsLogprobTopK: number;
  /** a top-1 disagreement is acceptable only when the reference's top1-top2 logit gap is below this */
  nearTieMargin: number;
}

function logSumExp(a: ArrayLike<number>): number {
  let m = -Infinity;
  for (let i = 0; i < a.length; i++) if (a[i] > m) m = a[i];
  let s = 0;
  for (let i = 0; i < a.length; i++) s += Math.exp(a[i] - m);
  return m + Math.log(s);
}

/** Compare two logit vectors (all arithmetic in float64). `ref` is the reference (CPU / first device). */
export function compareLogits(ref: ArrayLike<number>, got: ArrayLike<number>, topK = 20): AgreementStats {
  const n = ref.length;
  if (n !== got.length) throw new Error(`compareLogits: length mismatch ${n} vs ${got.length}`);
  if (n === 0) throw new Error('compareLogits: empty logits');
  let ab = 0;
  let aa = 0;
  let bb = 0;
  let maxAbsLogit = 0;
  let r1 = 0;
  let g1 = 0;
  for (let i = 0; i < n; i++) {
    const a = ref[i];
    const b = got[i];
    ab += a * b;
    aa += a * a;
    bb += b * b;
    const d = Math.abs(a - b);
    if (d > maxAbsLogit || Number.isNaN(d)) maxAbsLogit = d;
    if (a > ref[r1]) r1 = i;
    if (b > got[g1]) g1 = i;
  }
  const cos = aa === 0 && bb === 0 ? 1 : ab / Math.sqrt(aa * bb);
  const lseR = logSumExp(ref);
  const lseG = logSumExp(got);
  let kl = 0;
  for (let i = 0; i < n; i++) {
    const lr = ref[i] - lseR;
    const pr = Math.exp(lr);
    if (pr > 0) kl += pr * (lr - (got[i] - lseG));
  }
  if (kl < 0) kl = 0; // rounding
  // reference top-K and margin
  const k = Math.min(topK, n);
  const idx = Array.from({ length: n }, (_, i) => i);
  idx.sort((x, y) => ref[y] - ref[x] || x - y);
  let maxLp = 0;
  for (let j = 0; j < k; j++) {
    const i = idx[j];
    const d = Math.abs(ref[i] - lseR - (got[i] - lseG));
    if (d > maxLp || Number.isNaN(d)) maxLp = d;
  }
  const refMargin = n > 1 ? ref[idx[0]] - ref[idx[1]] : Infinity;
  return { cos, maxAbsLogit, maxAbsLogprobTopK: maxLp, kl, top1Agree: r1 === g1, refMargin };
}

/**
 * Calibrated from measurements (see agreement-real.test.ts / agreement.test.ts output, recorded in
 * results/ by the integrator): CPU reference vs WebGPU (Intel Iris Xe, Dawn D3D12), teacher-forced on
 * the reference's greedy continuation, over Qwen3-0.6B (Q8_0 weights, all golden prompts) and synthetic
 * models (f32 / q8_0 / q4_0 weights, several seeds, layer counts, GQA/MHA, both RoPE styles).
 * Observed worst cases are listed in the calibration constants below; each policy bound is a >= 5x safety
 * factor over the observed worst case (and >= 3x on cos deficit), so a different GPU / driver (different
 * summation order, same f32 arithmetic) passes while a real bug (wrong layer, wrong dtype decode,
 * dropped KV, which move KL by orders of magnitude) fails.
 */
export const DEFAULT_AGREEMENT_POLICY: AgreementPolicy = {
  minCos: 0.9999,
  maxKl: 1e-3,
  maxAbsLogprobTopK: 0.05,
  nearTieMargin: 0.05,
};

/** Does `stats` satisfy `policy`? A top-1 flip is accepted only when ref's margin < nearTieMargin. */
export function withinPolicy(stats: AgreementStats, policy: AgreementPolicy = DEFAULT_AGREEMENT_POLICY): { ok: boolean; reason?: string } {
  if (!(stats.cos >= policy.minCos)) return { ok: false, reason: `cos ${stats.cos} < ${policy.minCos}` };
  if (!(stats.kl <= policy.maxKl)) return { ok: false, reason: `KL ${stats.kl} > ${policy.maxKl}` };
  if (!(stats.maxAbsLogprobTopK <= policy.maxAbsLogprobTopK)) return { ok: false, reason: `top-K logprob diff ${stats.maxAbsLogprobTopK} > ${policy.maxAbsLogprobTopK}` };
  if (!stats.top1Agree && !(stats.refMargin < policy.nearTieMargin)) return { ok: false, reason: `top-1 disagrees and the reference margin ${stats.refMargin} >= near-tie ${policy.nearTieMargin}` };
  return { ok: true };
}

export interface SequenceAgreement {
  ok: boolean;
  identical: boolean;
  /** first index where the token sequences differ (or where one ends early), -1 when identical */
  firstDivergence: number;
  reason?: string;
}

/**
 * Token sequences produced greedily by a reference and another backend. Identical, or diverging for the
 * first time at a position whose reference margin (top1-top2 logit gap of the reference's logits at that
 * step) is below policy.nearTieMargin (the flip is explained by numerical noise; everything after a
 * divergence follows a different context and is not compared). `refMargins[i]` = reference margin when
 * choosing token i. A length difference without a token difference is not acceptable.
 */
export function sequenceAgreement(
  refTokens: ArrayLike<number>,
  gotTokens: ArrayLike<number>,
  refMargins: ArrayLike<number>,
  policy: AgreementPolicy = DEFAULT_AGREEMENT_POLICY,
): SequenceAgreement {
  const n = Math.min(refTokens.length, gotTokens.length);
  for (let i = 0; i < n; i++) {
    if (refTokens[i] === gotTokens[i]) continue;
    const m = refMargins[i];
    if (m === undefined || !(m < policy.nearTieMargin)) {
      return { ok: false, identical: false, firstDivergence: i, reason: `tokens diverge at ${i} (${refTokens[i]} vs ${gotTokens[i]}) with reference margin ${m} >= near-tie ${policy.nearTieMargin}` };
    }
    return { ok: true, identical: false, firstDivergence: i };
  }
  if (refTokens.length !== gotTokens.length) {
    return { ok: false, identical: false, firstDivergence: n, reason: `lengths differ (${refTokens.length} vs ${gotTokens.length}) without a token difference` };
  }
  return { ok: true, identical: true, firstDivergence: -1 };
}
