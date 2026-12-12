/**
 * AdaptiveDraftLength: how many drafts to verify per step (0 = plain step) from measured acceptance and
 * step costs, and that adaptive speculative decoding still yields exactly the plain greedy output.
 */
import { describe, expect, it } from 'vitest';
import { AdaptiveDraftLength } from '../../src/engine/speculative.js';
import { syntheticModel } from '../../src/model/synthetic.js';
import { LocalSegment, Pipeline } from '../../src/engine/pipeline.js';
import { createHeadExecutor, createLayerExecutor } from '../../src/engine/backend.js';
import { NgramDrafter, OracleDrafter, type DraftProposer } from '../../src/engine/draft.js';

function warm(c: AdaptiveDraftLength, t1: number, perRow: number, acc: number, n = 40): void {
  c.observeTime(0, t1);
  for (let i = 0; i < n; i++) {
    c.observeTime(4, t1 + 4 * perRow);
    const accepted = Math.round(acc * 4);
    c.observeAccept(4, accepted);
  }
}

describe('AdaptiveDraftLength', () => {
  it('starts with one plain step (measures it), then one full verify step', () => {
    const c = new AdaptiveDraftLength(4);
    expect(c.choose(10)).toBe(0);
    c.observeTime(0, 30);
    expect(c.choose(10)).toBe(4);
    expect(c.choose(2)).toBe(2); // never more than may be emitted
    expect(c.choose(0)).toBe(0);
  });

  it('compute-bound (each extra row ~ a step) and inaccurate drafts -> plain steps', () => {
    const c = new AdaptiveDraftLength(4);
    warm(c, 30, 25, 0); // nothing accepted
    expect(c.choose(10)).toBe(0);
  });

  it('compute-bound but accurate drafts -> drafts', () => {
    const c = new AdaptiveDraftLength(4);
    warm(c, 30, 15, 1);
    expect(c.choose(10)).toBe(4);
  });

  it('latency-bound (extra rows nearly free) -> drafts even at moderate acceptance', () => {
    const c = new AdaptiveDraftLength(4);
    warm(c, 50, 1, 0.25);
    expect(c.choose(10)).toBeGreaterThanOrEqual(3);
  });

  it('shadow drafts during plain steps bring drafting back when the drafter becomes accurate', () => {
    const c = new AdaptiveDraftLength(4);
    warm(c, 30, 15, 0);
    expect(c.choose(10)).toBe(0);
    for (let i = 0; i < 30; i++) c.observeAccept(1, 1);
    expect(c.choose(10)).toBeGreaterThan(0);
  });
});

describe('adaptive speculative decoding == plain greedy', () => {
  const PROMPT = [5, 77, 301, 12, 9, 140, 33, 7, 5, 77, 301, 12];
  for (const preset of [undefined, 'hybrid'] as const) {
    it(`cpu · ${preset ?? 'dense'}: n-gram and oracle-with-mistakes drafters, tokens + bit-identical logits`, async () => {
      const w = preset ? syntheticModel({ seed: 9, preset }) : syntheticModel({ seed: 9, config: { tieWordEmbeddings: false } });
      const L = w.config.numLayers;
      const p = new Pipeline(w, [new LocalSegment(await createLayerExecutor('cpu', w, { start: 0, end: 2 }, 256)), new LocalSegment(await createLayerExecutor('cpu', w, { start: 2, end: L }, 256))], await createHeadExecutor('cpu', w));
      const plain = await p.generate(PROMPT, { maxNewTokens: 32, temperature: 0, keepLogits: true });
      const drafters: DraftProposer[] = [new NgramDrafter(), new OracleDrafter([...PROMPT, ...plain.tokens], { mistakes: { [PROMPT.length + 6]: 1, [PROMPT.length + 15]: 2 } })];
      for (const d of drafters) {
        await p.reset();
        const r = await p.generate(PROMPT, { maxNewTokens: 32, temperature: 0, keepLogits: true, draft: d, draftK: 4, draftAdaptive: true });
        expect(r.tokens).toEqual(plain.tokens);
        r.logits.forEach((row, i) => expect(row.every((x, j) => Object.is(x, plain.logits[i][j]))).toBe(true));
        expect(r.spec!.verifySteps + (r.spec!.plainSteps ?? 0)).toBeGreaterThan(0);
      }
      await p.dispose();
    });
  }
});

describe('speculative decoding: review regressions', () => {
  const PROMPT = [5, 77, 301, 12, 9, 140, 33, 7, 5, 77, 301, 12];

  it('sampled + seeded with draftAdaptive repeats exactly (adaptive is greedy-only: k must not depend on timing)', async () => {
    const w = syntheticModel({ seed: 9, config: { tieWordEmbeddings: false } });
    const L = w.config.numLayers;
    const p = new Pipeline(w, [new LocalSegment(await createLayerExecutor('cpu', w, { start: 0, end: L }, 256))], await createHeadExecutor('cpu', w));
    const runs: number[][] = [];
    for (let i = 0; i < 3; i++) {
      await p.reset();
      const r = await p.generate(PROMPT, { maxNewTokens: 24, temperature: 0.8, topP: 0.95, seed: 1234, draft: new NgramDrafter(), draftK: 4, draftAdaptive: true });
      runs.push(r.tokens);
      expect(r.spec!.plainSteps ?? 0).toBe(0); // fixed k: every step verifies
    }
    expect(runs[1]).toEqual(runs[0]);
    expect(runs[2]).toEqual(runs[0]);
    await p.dispose();
  });

  it('a verify batch never runs past the context the stages hold (plain decoding would have fit)', async () => {
    const w = syntheticModel({ seed: 9, config: { tieWordEmbeddings: false } });
    const L = w.config.numLayers;
    const maxSeq = PROMPT.length + 10;
    const mk = async () => new Pipeline(w, [new LocalSegment(await createLayerExecutor('cpu', w, { start: 0, end: L }, maxSeq))], await createHeadExecutor('cpu', w));
    const p = await mk();
    // plain: prompt + 10 tokens fill the context exactly (the last token is sampled, not fed)
    const plain = await p.generate(PROMPT, { maxNewTokens: 10, temperature: 0 });
    await p.reset();
    // a drafter that always proposes 4 tokens would push [cur, d1..d4] past maxSeq near the end
    const always: DraftProposer = { name: 'always', propose: async (_ctx, k) => Array.from({ length: k }, () => 1) };
    const spec = await p.generate(PROMPT, { maxNewTokens: 10, temperature: 0, draft: always, draftK: 4 });
    expect(spec.tokens).toEqual(plain.tokens);
    await p.dispose();
  });

  it('a generation that started at a non-zero position fails before recover() heals anything', async () => {
    const w = syntheticModel({ seed: 9, config: { tieWordEmbeddings: false } });
    const L = w.config.numLayers;
    const p = new Pipeline(w, [new LocalSegment(await createLayerExecutor('cpu', w, { start: 0, end: L }, 256))], await createHeadExecutor('cpu', w));
    await p.generate(PROMPT, { maxNewTokens: 2, temperature: 0 });
    // continue the same sequence (base > 0) with a stage that fails
    const seg = p.segments[0];
    const orig = seg.forward.bind(seg);
    let fail = true;
    (seg as { forward: typeof seg.forward }).forward = (x, n, pos0) => (fail ? Promise.reject(new Error('stage died')) : orig(x, n, pos0));
    let healed = 0;
    await expect(
      p.generate([3, 4], {
        maxNewTokens: 2,
        temperature: 0,
        recover: async () => {
          healed++;
          return false;
        },
      }),
    ).rejects.toThrow('stage died');
    expect(healed).toBe(0);
    fail = false;
    await p.dispose();
  });
});
