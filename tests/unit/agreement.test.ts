/**
 * Agreement metrics (compareLogits / withinPolicy / sequenceAgreement) on hand-computed cases, and the
 * calibration run behind DEFAULT_AGREEMENT_POLICY: CPU reference vs WebGPU on synthetic models,
 * teacher-forced on the reference's greedy continuation. The observed maxima are printed
 * ("[agreement-calibration] ...") and the policy must hold with the documented safety factor.
 */
import { describe, expect, it } from 'vitest';
import { compareLogits, DEFAULT_AGREEMENT_POLICY, sequenceAgreement, withinPolicy, type AgreementStats } from '../../src/core/agreement.js';
import { createHeadExecutor, createLayerExecutor } from '../../src/engine/backend.js';
import { embedTokens } from '../../src/core/embed.js';
import { argmax } from '../../src/core/math.js';
import { syntheticModel } from '../../src/model/synthetic.js';
import type { ModelConfig, WeightDType } from '../../src/model/config.js';

describe('compareLogits', () => {
  it('identical vectors: cos 1, no differences, KL 0', () => {
    const a = Float32Array.from({ length: 50 }, (_, i) => Math.sin(i) * 3);
    const s = compareLogits(a, a);
    expect(s.cos).toBeCloseTo(1, 14);
    expect(s.maxAbsLogit).toBe(0);
    expect(s.maxAbsLogprobTopK).toBe(0);
    expect(s.kl).toBe(0);
    expect(s.top1Agree).toBe(true);
  });
  it('adding a constant changes cos and logits but not the distribution (KL 0, logprobs equal)', () => {
    const a = Float32Array.from({ length: 30 }, (_, i) => Math.cos(i * 1.7) * 2);
    const b = a.map((v) => v + 5);
    const s = compareLogits(a, b);
    expect(s.maxAbsLogit).toBeCloseTo(5, 6);
    expect(s.kl).toBeLessThan(1e-12);
    expect(s.maxAbsLogprobTopK).toBeLessThan(1e-6);
    expect(s.cos).toBeLessThan(1);
  });
  it('two-token example with a known KL and margin', () => {
    // p_ref = softmax([ln 3, 0]) = [.75, .25]; p_got = softmax([0, 0]) = [.5, .5]
    const ref = [Math.log(3), 0];
    const got = [0, 0];
    const s = compareLogits(ref, got);
    const kl = 0.75 * Math.log(0.75 / 0.5) + 0.25 * Math.log(0.25 / 0.5);
    expect(s.kl).toBeCloseTo(kl, 12);
    expect(s.refMargin).toBeCloseTo(Math.log(3), 12);
    expect(s.top1Agree).toBe(true); // tie in got -> lowest index = 0 = ref's top-1
    // logprob diffs: ln.75 - ln.5 and ln.25 - ln.5
    expect(s.maxAbsLogprobTopK).toBeCloseTo(Math.max(Math.abs(Math.log(1.5)), Math.abs(Math.log(0.5))), 12);
    expect(compareLogits(ref, [0, 1]).top1Agree).toBe(false);
  });
  it('topK limits the logprob comparison to the reference top tokens', () => {
    const ref = Float32Array.from([10, 9, 0, 0, 0]);
    const got = Float32Array.from([10, 9, 0, 0, -6]);
    expect(compareLogits(ref, got, 2).maxAbsLogprobTopK).toBeLessThan(1e-3);
    expect(compareLogits(ref, got, 5).maxAbsLogprobTopK).toBeGreaterThan(5);
  });
  it('length mismatch / empty throw', () => {
    expect(() => compareLogits([1, 2], [1])).toThrow();
    expect(() => compareLogits([], [])).toThrow();
  });
});

describe('withinPolicy / sequenceAgreement', () => {
  const p = DEFAULT_AGREEMENT_POLICY;
  const good: AgreementStats = { cos: 0.99999, maxAbsLogit: 1e-3, maxAbsLogprobTopK: 1e-3, kl: 1e-6, top1Agree: true, refMargin: 3 };
  it('accepts good stats and names the violated bound', () => {
    expect(withinPolicy(good, p).ok).toBe(true);
    expect(withinPolicy({ ...good, cos: 0.99 }, p).reason).toMatch(/cos/);
    expect(withinPolicy({ ...good, kl: 1 }, p).reason).toMatch(/KL/);
    expect(withinPolicy({ ...good, maxAbsLogprobTopK: 1 }, p).reason).toMatch(/logprob/);
    expect(withinPolicy({ ...good, cos: NaN }, p).ok).toBe(false);
  });
  it('a top-1 flip is fine only for a near-tie reference', () => {
    expect(withinPolicy({ ...good, top1Agree: false, refMargin: p.nearTieMargin / 2 }, p).ok).toBe(true);
    expect(withinPolicy({ ...good, top1Agree: false, refMargin: p.nearTieMargin * 2 }, p).ok).toBe(false);
  });
  it('sequenceAgreement: identical / explained near-tie / unexplained / length', () => {
    const m = [3, 3, 0.01, 3];
    expect(sequenceAgreement([1, 2, 3, 4], [1, 2, 3, 4], m)).toEqual({ ok: true, identical: true, firstDivergence: -1 });
    const nt = sequenceAgreement([1, 2, 3, 4], [1, 2, 9, 7], m);
    expect(nt).toMatchObject({ ok: true, identical: false, firstDivergence: 2 });
    expect(sequenceAgreement([1, 2, 3, 4], [1, 9, 3, 4], m)).toMatchObject({ ok: false, firstDivergence: 1 });
    expect(sequenceAgreement([1, 2, 3], [1, 2], m)).toMatchObject({ ok: false, firstDivergence: 2 });
  });
});

describe('calibration: CPU reference vs WebGPU on synthetic models (teacher-forced)', () => {
  interface Case { name: string; dtype: WeightDType; seed: number; config: Partial<ModelConfig> }
  const cases: Case[] = [
    { name: 'f32 6L', dtype: 'f32', seed: 1, config: {} },
    { name: 'f32 6L seed2', dtype: 'f32', seed: 2, config: {} },
    { name: 'q8_0 6L', dtype: 'q8_0', seed: 3, config: {} },
    { name: 'q4_0 6L', dtype: 'q4_0', seed: 4, config: {} },
    { name: 'f16 12L GQA', dtype: 'f16', seed: 5, config: { numLayers: 12, numHeads: 8, numKvHeads: 2 } },
    { name: 'q8_0 8L MHA normal-rope', dtype: 'q8_0', seed: 6, config: { numLayers: 8, numKvHeads: 4, ropeStyle: 'normal' } },
    { name: 'bf16 4L big vocab', dtype: 'bf16', seed: 7, config: { numLayers: 4, vocabSize: 4096 } },
  ];

  it('measures the observed maxima and the default policy holds with its safety factor', async () => {
    let minCos = 1;
    let maxKl = 0;
    let maxLp = 0;
    let maxLogit = 0;
    let n = 0;
    let flips = 0;
    for (const c of cases) {
      const w = syntheticModel({ seed: c.seed, dtype: c.dtype, config: c.config });
      const L = w.config.numLayers;
      const H = w.config.hiddenSize;
      const run = async (backend: 'cpu' | 'webgpu', forced: number[] | null, prompt: number[], steps: number) => {
        const ex = await createLayerExecutor(backend, w, { start: 0, end: L }, 128);
        const head = await createHeadExecutor(backend, w);
        const rows: Float32Array[] = [];
        const toks: number[] = [];
        let feed = prompt;
        let pos = 0;
        for (let i = 0; i < steps; i++) {
          const x = await ex.forward(embedTokens(w, feed), feed.length, pos);
          pos += feed.length;
          const lg = await head.logits(x.subarray((feed.length - 1) * H), 1);
          rows.push(lg);
          const t = forced ? forced[i] : argmax(lg);
          toks.push(t);
          feed = [t];
        }
        ex.dispose();
        head.dispose();
        return { rows, toks };
      };
      for (const pl of [5, 23]) {
        const prompt = Array.from({ length: pl }, (_, i) => (i * 37 + c.seed * 11) % w.config.vocabSize);
        const ref = await run('cpu', null, prompt, 24);
        const got = await run('webgpu', ref.toks, prompt, 24);
        for (let i = 0; i < ref.rows.length; i++) {
          const s = compareLogits(ref.rows[i], got.rows[i]);
          minCos = Math.min(minCos, s.cos);
          maxKl = Math.max(maxKl, s.kl);
          maxLp = Math.max(maxLp, s.maxAbsLogprobTopK);
          maxLogit = Math.max(maxLogit, s.maxAbsLogit);
          if (!s.top1Agree) flips++;
          n++;
          const v = withinPolicy(s);
          expect(v.ok, `${c.name} prompt ${pl} step ${i}: ${v.reason}`).toBe(true);
        }
      }
    }
    console.log(`[agreement-calibration] synthetic CPU vs WebGPU: ${n} logit rows, min cos ${minCos}, max KL ${maxKl.toExponential(3)}, max |dlogprob| top20 ${maxLp.toExponential(3)}, max |dlogit| ${maxLogit.toExponential(3)}, top-1 flips ${flips}`);
    const P = DEFAULT_AGREEMENT_POLICY;
    expect(1 - minCos).toBeLessThan((1 - P.minCos) / 3);
    expect(maxKl).toBeLessThan(P.maxKl / 5);
    expect(maxLp).toBeLessThan(P.maxAbsLogprobTopK / 5);
  }, 600_000);
});
