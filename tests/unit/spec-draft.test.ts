/**
 * Drafters: NgramDrafter (prompt lookup), OracleDrafter, LayerSkipDrafter and ModelDrafter with real
 * executors on synthetic models. The sub-model drafters are checked against an independent computation
 * (fresh executors, whole sequence recomputed from scratch for every generated token), including cache
 * sync after rejections, and with recurrent (Gated DeltaNet) layers where truncation can be non-restorable.
 */
import { afterAll, describe, expect, it } from 'vitest';
import { LayerSkipDrafter, ModelDrafter, NgramDrafter, OracleDrafter, type DraftContext } from '../../src/engine/draft.js';
import { createHeadExecutor, createLayerExecutor, type ComputeBackend } from '../../src/engine/backend.js';
import { embedTokens } from '../../src/core/embed.js';
import { argmax } from '../../src/core/math.js';
import { syntheticModel } from '../../src/model/synthetic.js';
import type { ModelWeights } from '../../src/model/weights.js';
import type { LayerRange } from '../../src/core/executor.js';

const ctx = (tokens: number[]): DraftContext => ({ tokens });

describe('NgramDrafter', () => {
  it('proposes what followed the most recent match of the longest suffix', async () => {
    const d = new NgramDrafter({ maxN: 3, minN: 1 });
    // ... 5 6 7 8 9 ... 5 6 7 | -> 8 9
    expect(await d.propose(ctx([1, 5, 6, 7, 8, 9, 2, 5, 6, 7]), 4)).toEqual([8, 9, 2, 5]);
    expect(await d.propose(ctx([1, 5, 6, 7, 8, 9, 2, 5, 6, 7]), 2)).toEqual([8, 9]);
  });
  it('prefers a longer suffix over a more recent shorter one, and the most recent among equals', async () => {
    const d = new NgramDrafter({ maxN: 3, minN: 1 });
    // suffix [2,3]: earlier "1 2 3 -> 4" (len-3 match "1 2 3") vs more recent "9 2 3 -> 7"
    expect(await d.propose(ctx([1, 2, 3, 4, 9, 2, 3, 7, 1, 2, 3]), 1)).toEqual([4]);
    // two equal matches: most recent wins
    expect(await d.propose(ctx([4, 5, 1, 4, 5, 2, 4, 5]), 1)).toEqual([2]);
  });
  it('falls back to shorter n, respects minN, and proposes nothing without a match', async () => {
    expect(await new NgramDrafter({ maxN: 3, minN: 1 }).propose(ctx([1, 2, 7, 3, 9, 3]), 2)).toEqual([9, 3]);
    expect(await new NgramDrafter({ maxN: 3, minN: 2 }).propose(ctx([1, 2, 7, 3, 9, 3]), 2)).toEqual([]);
    expect(await new NgramDrafter().propose(ctx([1, 2, 3, 4]), 3)).toEqual([]);
    expect(await new NgramDrafter().propose(ctx([]), 3)).toEqual([]);
    expect(await new NgramDrafter().propose(ctx([5]), 3)).toEqual([]);
    expect(await new NgramDrafter().propose(ctx([5, 5]), 0)).toEqual([]);
  });
  it('a match may run into the suffix itself (repeating pattern)', async () => {
    expect(await new NgramDrafter({ maxN: 2 }).propose(ctx([1, 2, 1, 2, 1, 2]), 5)).toEqual([1, 2]);
  });
  it('rejects a bad n range', () => {
    expect(() => new NgramDrafter({ minN: 3, maxN: 2 })).toThrow();
  });
});

describe('OracleDrafter', () => {
  const ref = [10, 11, 12, 13, 14, 15, 16];
  it('proposes the reference continuation, clipped at its end', async () => {
    const d = new OracleDrafter(ref);
    expect(await d.propose(ctx([10, 11, 12]), 3)).toEqual([13, 14, 15]);
    expect(await d.propose(ctx([10, 11, 12, 13, 14]), 5)).toEqual([15, 16]);
    expect(await d.propose(ctx(ref), 3)).toEqual([]);
  });
  it('deliberate mistakes at absolute positions (Map or object); proposals past a mistake continue the reference', async () => {
    const d = new OracleDrafter(ref, { mistakes: { 4: 99 } });
    expect(await d.propose(ctx([10, 11, 12]), 4)).toEqual([13, 99, 15, 16]);
    expect(await d.propose(ctx([10, 11, 12, 13]), 2)).toEqual([99, 15]);
    expect(await d.propose(ctx([10, 11, 12, 13, 14]), 2)).toEqual([15, 16]); // position 4 already committed
    const m = new OracleDrafter(ref, { mistakes: new Map([[3, 7]]) });
    expect(await m.propose(ctx([10, 11, 12]), 2)).toEqual([7, 14]);
  });
  it('proposes nothing when the context left the reference', async () => {
    expect(await new OracleDrafter(ref).propose(ctx([10, 11, 77]), 3)).toEqual([]);
  });
});

// ---------------------------------------------------------------------------------------------------------

/** Greedy k tokens of the sub-model [ranges] + head, recomputing the whole sequence with fresh executors each step. */
async function freshGreedy(w: ModelWeights, ranges: LayerRange[], tokens: number[], k: number, backend: ComputeBackend = 'cpu'): Promise<number[]> {
  const H = w.config.hiddenSize;
  const seq = [...tokens];
  const out: number[] = [];
  const head = await createHeadExecutor(backend, w);
  for (let i = 0; i < k; i++) {
    let x = embedTokens(w, seq);
    const execs = [];
    for (const r of ranges) {
      const e = await createLayerExecutor(backend, w, r, 256);
      execs.push(e);
      x = await e.forward(x, seq.length, 0);
    }
    const logits = await head.logits(x.subarray((seq.length - 1) * H), 1);
    const t = argmax(logits);
    out.push(t);
    seq.push(t);
    execs.forEach((e) => e.dispose());
  }
  head.dispose();
  return out;
}

function rngTokens(n: number, V: number, seed: number): number[] {
  let s = seed >>> 0;
  return Array.from({ length: n }, () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s >>> 8) % V;
  });
}

describe('LayerSkipDrafter (full-attention synthetic model, CPU)', () => {
  const w = syntheticModel({ seed: 31, dtype: 'q8_0', config: { numLayers: 6, vocabSize: 300 } });
  const ranges: LayerRange[] = [{ start: 0, end: 2 }, { start: 5, end: 6 }];
  const toDispose: { dispose?: () => void }[] = [];
  afterAll(() => toDispose.forEach((d) => d.dispose?.()));

  it('proposals equal running only those layers greedily (from-scratch recomputation); cache is rolled back', async () => {
    const d = await LayerSkipDrafter.create({ weights: w, backend: 'cpu', ranges, maxSeq: 128 });
    toDispose.push(d);
    const prompt = rngTokens(11, 300, 1);
    const got = await d.propose(ctx(prompt), 4);
    expect(got).toEqual(await freshGreedy(w, ranges, prompt, 4));
    expect(got.length).toBe(4);
    expect(d.cacheLength).toBe(prompt.length); // rolled back to the committed tokens (last one fed)
  });

  it('cache stays exact across accept / reject / partial-accept / unrelated-context calls', async () => {
    const d = await LayerSkipDrafter.create({ weights: w, backend: 'cpu', ranges, maxSeq: 128 });
    toDispose.push(d);
    let seq = rngTokens(9, 300, 2);
    const check = async (k: number) => {
      const got = await d.propose(ctx(seq), k);
      expect(got).toEqual(await freshGreedy(w, ranges, seq, k));
      expect(d.cacheLength).toBe(seq.length);
      return got;
    };
    let g = await check(4);
    seq = [...seq, ...g]; // all drafts accepted (+ a bonus token the drafter did not propose)
    seq.push(7);
    g = await check(3);
    seq = [...seq, g[0], 5]; // first draft accepted, second rejected -> correction 5
    g = await check(4);
    seq = [...seq.slice(0, seq.length - 4), 1, 2, 3]; // history rewritten from earlier (e.g. new turn)
    g = await check(2);
    seq = rngTokens(20, 300, 3); // completely unrelated
    g = await check(5);
    seq = seq.slice(0, 1); // shrink to one token
    await check(2);
    d.reset();
    expect(d.cacheLength).toBe(0);
    await check(3);
  });

  it('k is clipped to maxSeq; empty context proposes nothing', async () => {
    const d = await LayerSkipDrafter.create({ weights: w, backend: 'cpu', ranges: [{ start: 0, end: 3 }], maxSeq: 12 });
    toDispose.push(d);
    expect(await d.propose(ctx([]), 3)).toEqual([]);
    const seq = rngTokens(10, 300, 4);
    expect((await d.propose(ctx(seq), 6)).length).toBe(2);
    expect(await d.propose(ctx(rngTokens(12, 300, 4)), 6)).toEqual([]);
  });

  it('validates layer ranges', async () => {
    await expect(LayerSkipDrafter.create({ weights: w, backend: 'cpu', ranges: [], maxSeq: 16 })).rejects.toThrow();
    await expect(LayerSkipDrafter.create({ weights: w, backend: 'cpu', ranges: [{ start: 3, end: 5 }, { start: 1, end: 2 }], maxSeq: 16 })).rejects.toThrow();
    await expect(LayerSkipDrafter.create({ weights: w, backend: 'cpu', ranges: [{ start: 4, end: 9 }], maxSeq: 16 })).rejects.toThrow();
  });

  it('all layers = the target itself: the draft is the target greedy continuation', async () => {
    const d = await LayerSkipDrafter.create({ weights: w, backend: 'cpu', ranges: [{ start: 0, end: 6 }], maxSeq: 64 });
    toDispose.push(d);
    const prompt = rngTokens(7, 300, 9);
    expect(await d.propose(ctx(prompt), 5)).toEqual(await freshGreedy(w, [{ start: 0, end: 6 }], prompt, 5));
  });
});

describe('ModelDrafter (independent smaller model, CPU)', () => {
  const target = syntheticModel({ seed: 40, config: { numLayers: 4, vocabSize: 256 } });
  const small = syntheticModel({ seed: 41, dtype: 'f16', config: { numLayers: 2, vocabSize: 256, hiddenSize: 128, intermediateSize: 320, numHeads: 2, numKvHeads: 1, headDim: 64 } });
  const toDispose: { dispose?: () => void }[] = [];
  afterAll(() => toDispose.forEach((d) => d.dispose?.()));

  it('proposals equal the small model\'s own greedy continuation, cache synced after rejections', async () => {
    const d = await ModelDrafter.create({ weights: small, backend: 'cpu', maxSeq: 96, targetVocabSize: target.config.vocabSize });
    toDispose.push(d);
    const all = [{ start: 0, end: 2 }];
    let seq = rngTokens(8, 256, 5);
    for (let round = 0; round < 5; round++) {
      const g = await d.propose(ctx(seq), 4);
      expect(g).toEqual(await freshGreedy(small, all, seq, 4));
      expect(d.cacheLength).toBe(seq.length);
      // accept a prefix of the draft of varying length, then the target's own (different) token
      const acc = round % 4;
      seq = [...seq, ...g.slice(0, acc), (g[acc] + 1) % 256];
    }
  });

  it('refuses a draft model with a different vocabulary', async () => {
    await expect(ModelDrafter.create({ weights: small, backend: 'cpu', maxSeq: 16, targetVocabSize: 999 })).rejects.toThrow(/vocabulary/);
  });
});

describe('sub-model drafters with recurrent (Gated DeltaNet) layers', () => {
  const w = syntheticModel({ seed: 50, preset: 'hybrid', config: { vocabSize: 200 } });
  const L = w.config.numLayers;
  const all = [{ start: 0, end: L }];
  const toDispose: { dispose?: () => void }[] = [];
  afterAll(() => toDispose.forEach((d) => d.dispose?.()));

  it('NonRestorable truncation falls back to replaying from 0 and stays exact', async () => {
    const d = await LayerSkipDrafter.create({ weights: w, backend: 'cpu', ranges: all, maxSeq: 128 });
    toDispose.push(d);
    let seq = rngTokens(10, 200, 6);
    for (let round = 0; round < 5; round++) {
      const g = await d.propose(ctx(seq), 4);
      expect(g).toEqual(await freshGreedy(w, all, seq, 4));
      const acc = [4, 0, 2, 1, 3][round];
      seq = [...seq, ...g.slice(0, acc), (g[Math.min(acc, 3)] + 3) % 200];
    }
    expect(d.replays).toBeGreaterThan(0);
  });

  it('a long committed prefix beyond ROLLBACK_WINDOW is replayed and still exact', async () => {
    const d = await LayerSkipDrafter.create({ weights: w, backend: 'cpu', ranges: all, maxSeq: 128 });
    toDispose.push(d);
    let seq = rngTokens(40, 200, 7);
    let g = await d.propose(ctx(seq), 3);
    expect(g).toEqual(await freshGreedy(w, all, seq, 3));
    seq = [...seq.slice(0, 25), 4, 4, 4];
    g = await d.propose(ctx(seq), 3);
    expect(g).toEqual(await freshGreedy(w, all, seq, 3));
  });
});

describe('LayerSkipDrafter on WebGPU', () => {
  it('proposals equal the from-scratch WebGPU greedy continuation of the same layers; cache sync after a rejection', async () => {
    const w = syntheticModel({ seed: 61, dtype: 'q8_0', config: { numLayers: 4, vocabSize: 256 } });
    const ranges: LayerRange[] = [{ start: 0, end: 1 }, { start: 3, end: 4 }];
    const d = await LayerSkipDrafter.create({ weights: w, backend: 'webgpu', ranges, maxSeq: 64 });
    try {
      let seq = rngTokens(9, 256, 8);
      for (let round = 0; round < 3; round++) {
        const g = await d.propose(ctx(seq), 4);
        expect(g).toEqual(await freshGreedy(w, ranges, seq, 4, 'webgpu'));
        expect(d.cacheLength).toBe(seq.length);
        seq = [...seq, ...g.slice(0, round), (g[round] + 1) % 256];
      }
    } finally {
      d.dispose();
    }
  });
});
