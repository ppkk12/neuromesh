/**
 * Speculative decoding through Pipeline.generate (batched verify + lazy rollback):
 *  - greedy output with any drafter (oracle with forced rejections at chosen positions, n-gram) has the
 *    SAME tokens and bit-identical logit rows as plain greedy decoding — dense, MoE, Gated DeltaNet hybrid
 *    (DeltaNet rollback through per-token state snapshots), one or two segments;
 *  - committedTokens is the single source of truth: a segment failing while a verify batch is in
 *    flight is healed by replaying only the committed tokens; the batch is discarded and the output is
 *    still identical;
 *  - sampled (temperature > 0) speculative decoding draws tokens with the target's distribution
 *    (verified exhaustively in spec-verify.test.ts); here: it runs, reports stats, stays in range.
 */
import { describe, expect, it } from 'vitest';
import { syntheticModel, SYNTHETIC_PRESETS } from '../../src/model/synthetic.js';
import { LocalSegment, Pipeline, type Segment } from '../../src/engine/pipeline.js';
import { createHeadExecutor, createLayerExecutor, type ComputeBackend } from '../../src/engine/backend.js';
import { NgramDrafter, OracleDrafter } from '../../src/engine/draft.js';
import { getGpuContext } from '../../src/gpu/device.js';
import type { ModelWeights } from '../../src/model/weights.js';
import type { LayerRange } from '../../src/core/executor.js';

const MAXSEQ = 256;
const PROMPT = [5, 77, 301, 12, 9, 140, 33, 7];
const N = 28;

async function pipeline(w: ModelWeights, backend: ComputeBackend, cuts: number[] = []): Promise<Pipeline> {
  const L = w.config.numLayers;
  const bounds = [0, ...cuts, L];
  const segs: Segment[] = [];
  for (let i = 0; i + 1 < bounds.length; i++) segs.push(new LocalSegment(await createLayerExecutor(backend, w, { start: bounds[i], end: bounds[i + 1] }, MAXSEQ)));
  return new Pipeline(w, segs, await createHeadExecutor(backend, w));
}

function sameRows(a: Float32Array[], b: Float32Array[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i].length !== b[i].length) return false;
    for (let j = 0; j < a[i].length; j++) if (!Object.is(a[i][j], b[i][j])) return false;
  }
  return true;
}

const gpu = await getGpuContext().catch(() => null);
const backends: ComputeBackend[] = gpu ? ['cpu', 'webgpu'] : ['cpu'];
const models: [string, () => ModelWeights, number[]][] = [
  ['dense', () => syntheticModel({ seed: 7, config: { tieWordEmbeddings: false } }), [3]],
  ['moe', () => syntheticModel({ seed: 7, preset: 'moe' }), [2, 4]],
  ['hybrid (DeltaNet x3 + attention)', () => syntheticModel({ seed: 7, preset: 'hybrid' }), [2]],
  ['hybrid + MoE', () => syntheticModel({ seed: 7, preset: 'hybridMoe' }), [1, 3]],
];

describe('speculative decoding through the pipeline', () => {
  for (const backend of backends) {
    for (const [name, make, cuts] of models) {
      it(`${backend} · ${name}: greedy spec output == plain greedy (tokens + bit-identical logits), 1 and ${cuts.length + 1} segments`, async (ctx) => {
        const w = make();
        if (backend === 'webgpu' && (w.config.moe || w.config.layerTypes)) {
          // the WGSL MoE / DeltaNet kernels are checked here once they exist
          const p = await pipeline(w, backend).catch((e: Error) => e);
          if (p instanceof Error) return ctx.skip();
          await p.dispose();
        }
        const plainP = await pipeline(w, backend);
        const plain = await plainP.generate(PROMPT, { maxNewTokens: N, temperature: 0, keepLogits: true });
        await plainP.dispose();
        expect(plain.tokens.length).toBe(N);
        expect(new Set(plain.tokens).size).toBeGreaterThanOrEqual(3); // not a single repeated token
        const reference = [...PROMPT, ...plain.tokens];
        // forced rejections: at the first draft of a batch, in the middle, and twice in a row
        const wrong = (p: number) => (reference[p] + 1) % w.config.vocabSize;
        const mistakes = new Map([10, 13, 14, 20, 27].map((p) => [p, wrong(p)]));
        for (const segs of [[], cuts]) {
          for (const k of [1, 4, 7]) {
            const p = await pipeline(w, backend, segs);
            const r = await p.generate(PROMPT, { maxNewTokens: N, temperature: 0, keepLogits: true, draft: new OracleDrafter(reference, { mistakes }), draftK: k });
            expect(r.tokens).toEqual(plain.tokens);
            expect(sameRows(r.logits, plain.logits)).toBe(true);
            expect(r.spec!.verifySteps).toBeGreaterThan(0);
            expect(r.spec!.accepted).toBeLessThan(r.spec!.proposed); // some rejections happened
            expect(r.spec!.meanAccepted).toBeGreaterThan(1);
            if (k === 4) expect(r.steps.length).toBeLessThan(N); // fewer pipeline steps than tokens
            await p.dispose();
          }
        }
        const p = await pipeline(w, backend, cuts);
        const r = await p.generate(PROMPT, { maxNewTokens: N, temperature: 0, keepLogits: true, draft: new NgramDrafter(), draftK: 4 });
        expect(r.tokens).toEqual(plain.tokens);
        expect(sameRows(r.logits, plain.logits)).toBe(true);
        await p.dispose();
      });
    }
  }

  it('a segment failing while a verify batch is in flight: the batch is discarded, only committed tokens are replayed, output identical', async () => {
    const w = syntheticModel({ seed: 7, preset: 'hybrid' });
    const plainP = await pipeline(w, 'cpu');
    const plain = await plainP.generate(PROMPT, { maxNewTokens: N, temperature: 0, keepLogits: true });
    await plainP.dispose();
    const reference = [...PROMPT, ...plain.tokens];

    /** layers [2, 4) on a segment that dies on its 3rd multi-token batch after the prefill */
    class Flaky implements Segment {
      readonly where = 'flaky';
      batches = 0;
      dead = false;
      constructor(readonly inner: LocalSegment) {}
      get range(): LayerRange {
        return this.inner.range;
      }
      async forward(x: Float32Array, nTok: number, pos0: number): Promise<Float32Array> {
        if (this.dead) throw new Error('link closed');
        if (nTok > 1 && pos0 > 0 && ++this.batches === 3) {
          this.dead = true;
          throw new Error('link closed');
        }
        return this.inner.forward(x, nTok, pos0);
      }
      truncate(len: number): Promise<void> {
        return this.inner.truncate(len);
      }
      dispose(): Promise<void> {
        return this.inner.dispose();
      }
    }
    const a = new LocalSegment(await createLayerExecutor('cpu', w, { start: 0, end: 2 }, MAXSEQ));
    const flaky = new Flaky(new LocalSegment(await createLayerExecutor('cpu', w, { start: 2, end: 4 }, MAXSEQ)));
    const p = new Pipeline(w, [a, flaky], await createHeadExecutor('cpu', w));
    let healedAt = -1;
    const r = await p.generate(PROMPT, {
      maxNewTokens: N,
      temperature: 0,
      keepLogits: true,
      draft: new OracleDrafter(reference, { mistakes: new Map([[12, 0]]) }),
      draftK: 4,
      recover: async () => {
        // the replacement holds no state: everything committed is replayed through it
        healedAt = p.length;
        await a.truncate(0);
        p.replaceSegments([a, new LocalSegment(await createLayerExecutor('cpu', w, { start: 2, end: 4 }, MAXSEQ))]);
        return true;
      },
    });
    expect(healedAt).toBeGreaterThan(PROMPT.length);
    expect(r.recoveries.length).toBe(1);
    expect(r.spec!.discardedBatches).toBe(1);
    expect(r.tokens).toEqual(plain.tokens);
    expect(sameRows(r.logits, plain.logits)).toBe(true);
    await p.dispose();
    await flaky.inner.dispose();
  });

  it('sampled speculative decoding runs with an n-gram drafter and reports its counters', async () => {
    const w = syntheticModel({ seed: 7, preset: 'moe' });
    const p = await pipeline(w, 'cpu', [3]);
    // repetitive prompt so the n-gram drafter has something to propose
    const prompt = [...PROMPT, ...PROMPT, ...PROMPT];
    const r = await p.generate(prompt, { maxNewTokens: 24, temperature: 0.8, topK: 20, seed: 3, draft: new NgramDrafter(), draftK: 4 });
    expect(r.tokens.length).toBeGreaterThan(0);
    for (const t of r.tokens) expect(t >= 0 && t < w.config.vocabSize).toBe(true);
    expect(r.spec!.proposed).toBeGreaterThanOrEqual(r.spec!.accepted);
    expect(r.spec!.acceptRate).toBeGreaterThanOrEqual(0);
    await p.dispose();
  });

  it('SYNTHETIC_PRESETS used here exist', () => {
    expect(Object.keys(SYNTHETIC_PRESETS)).toEqual(expect.arrayContaining(['moe', 'hybrid', 'hybridMoe']));
  });
});
