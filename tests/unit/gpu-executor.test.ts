/**
 * Full WebGPU executors vs the CPU reference executors on synthetic Qwen3-architecture models,
 * plus the determinism properties the distributed pipeline relies on:
 *   - splitting [0, L) into 2-3 GPU executors is bit-identical to one executor,
 *   - prefill == incremental decode == chunked prefill (bit-identical; kernels are batch invariant),
 *   - truncate / rollback and exportKV -> importKV continue bit-identically,
 *   - the KV cache is f16 (RNE) like the CPU's: exported values are f16-exact, the 'f16' KV codec is lossless,
 *   - the same forward twice is bit-identical.
 */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { getGpuContext, type GpuContext } from '../../src/gpu/device.js';
import { GpuHeadExecutor, GpuLayerExecutor } from '../../src/gpu/executor.js';
import { CpuHeadExecutor, CpuLayerExecutor } from '../../src/cpu/executor.js';
import { syntheticModel } from '../../src/model/synthetic.js';
import { f16ToF32, f32ToF16 } from '../../src/model/quant.js';
import { decodeKvPayload, encodeKvPayload } from '../../src/protocol/kv.js';
import { embedTokens } from '../../src/core/embed.js';
import { argmax, bitEqual, cosineSimilarity, maxAbsDiff } from '../../src/core/math.js';
import type { ModelConfig, RopeStyle, WeightDType } from '../../src/model/config.js';
import type { ModelWeights } from '../../src/model/weights.js';
import { kvCacheBytes, type LayerExecutor } from '../../src/core/executor.js';

let ctx: GpuContext;
const toDispose: { dispose(): void }[] = [];
beforeAll(async () => {
  ctx = await getGpuContext();
});
afterAll(() => {
  toDispose.forEach((d) => d.dispose());
});

async function gpuLayers(w: ModelWeights, start: number, end: number, maxSeq: number, chunk?: number): Promise<GpuLayerExecutor> {
  const e = await GpuLayerExecutor.create(ctx, w, { start, end }, maxSeq, { chunk });
  toDispose.push(e);
  return e;
}

async function gpuHead(w: ModelWeights, opts?: { chunk?: number; maxBindingBytes?: number }): Promise<GpuHeadExecutor> {
  const h = await GpuHeadExecutor.create(ctx, w, opts);
  toDispose.push(h);
  return h;
}

/** Run stages in order (a pipeline). */
async function runStages(stages: LayerExecutor[], x: Float32Array, nTok: number, pos0: number): Promise<Float32Array> {
  let y = x;
  for (const s of stages) y = await s.forward(y, nTok, pos0);
  return y;
}

function concat(parts: Float32Array[]): Float32Array {
  const out = new Float32Array(parts.reduce((s, p) => s + p.length, 0));
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.length;
  }
  return out;
}

const PROMPT = [5, 17, 300, 42, 9, 128];

describe('GPU executors vs CPU reference (prefill + incremental decode)', () => {
  const dtypes: WeightDType[] = ['f32', 'f16', 'bf16', 'q8_0', 'q4_0'];
  const styles: RopeStyle[] = ['neox', 'normal'];
  for (const dtype of dtypes) {
    for (const ropeStyle of styles) {
      for (const qkNorm of [true, false]) {
        it(`${dtype} rope=${ropeStyle} qkNorm=${qkNorm}`, async () => {
          const config: Partial<ModelConfig> = { ropeStyle, qkNorm };
          const w = syntheticModel({ seed: 101, dtype, config });
          const L = w.config.numLayers;
          const H = w.config.hiddenSize;
          const cpu = new CpuLayerExecutor(w, { start: 0, end: L }, 32);
          const cpuHead = new CpuHeadExecutor(w);
          const gpu = await gpuLayers(w, 0, L, 32);
          const head = await gpuHead(w);

          // prefill: logits of every prompt position
          const x = embedTokens(w, PROMPT);
          const yc = await cpu.forward(x, PROMPT.length, 0);
          const yg = await gpu.forward(x, PROMPT.length, 0);
          const lc = await cpuHead.logits(yc, PROMPT.length);
          const lg = await head.logits(yg, PROMPT.length);
          const V = w.config.vocabSize;
          for (let t = 0; t < PROMPT.length; t++) {
            const a = lc.subarray(t * V, (t + 1) * V);
            const b = lg.subarray(t * V, (t + 1) * V);
            expect(cosineSimilarity(a, b)).toBeGreaterThan(0.99999);
            expect(argmax(b)).toBe(argmax(a));
          }
          // greedy decode 4 steps, each side feeding its own token (they must agree)
          let tokC = argmax(lc, (PROMPT.length - 1) * V, V);
          let tokG = argmax(lg, (PROMPT.length - 1) * V, V);
          for (let step = 0; step < 4; step++) {
            expect(tokG).toBe(tokC);
            const pos = PROMPT.length + step;
            const hc = await cpu.forward(embedTokens(w, [tokC]), 1, pos);
            const hg = await gpu.forward(embedTokens(w, [tokG]), 1, pos);
            expect(cosineSimilarity(hc, hg)).toBeGreaterThan(0.99999);
            const l1 = await cpuHead.logits(hc, 1);
            const l2 = await head.logits(hg, 1);
            expect(cosineSimilarity(l1, l2)).toBeGreaterThan(0.99999);
            tokC = argmax(l1);
            tokG = argmax(l2);
          }
          expect(gpu.length).toBe(PROMPT.length + 4);
          expect(H).toBe(256);
          gpu.dispose();
          head.dispose();
        });
      }
    }
  }
});

describe('determinism properties', () => {
  it('2- and 3-way layer splits are bit-identical to one executor (prefill + decode)', async () => {
    for (const dtype of ['q8_0', 'q4_0', 'f16'] as WeightDType[]) {
      const w = syntheticModel({ seed: 7, dtype });
      const L = w.config.numLayers;
      const x = embedTokens(w, PROMPT);
      const one = [await gpuLayers(w, 0, L, 32)];
      const two = [await gpuLayers(w, 0, 2, 32), await gpuLayers(w, 2, L, 32)];
      const three = [await gpuLayers(w, 0, 1, 32), await gpuLayers(w, 1, 4, 32), await gpuLayers(w, 4, L, 32)];
      const y1 = await runStages(one, x, PROMPT.length, 0);
      const y2 = await runStages(two, x, PROMPT.length, 0);
      const y3 = await runStages(three, x, PROMPT.length, 0);
      expect(bitEqual(y1, y2), `${dtype} 2-way prefill`).toBe(true);
      expect(bitEqual(y1, y3), `${dtype} 3-way prefill`).toBe(true);
      const xd = embedTokens(w, [77]);
      const d1 = await runStages(one, xd, 1, PROMPT.length);
      const d2 = await runStages(two, xd, 1, PROMPT.length);
      const d3 = await runStages(three, xd, 1, PROMPT.length);
      expect(bitEqual(d1, d2), `${dtype} 2-way decode`).toBe(true);
      expect(bitEqual(d1, d3), `${dtype} 3-way decode`).toBe(true);
      [...one, ...two, ...three].forEach((e) => e.dispose());
    }
  });

  it('prefill, incremental decode and chunked prefill are bit-identical (batch invariance)', async () => {
    const w = syntheticModel({ seed: 9, dtype: 'q8_0' });
    const L = w.config.numLayers;
    const H = w.config.hiddenSize;
    const toks = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];
    const x = embedTokens(w, toks);
    const full = await (await gpuLayers(w, 0, L, 64)).forward(x, toks.length, 0);
    const chunked = await (await gpuLayers(w, 0, L, 64, 4)).forward(x, toks.length, 0);
    expect(bitEqual(full, chunked)).toBe(true);
    const inc = await gpuLayers(w, 0, L, 64);
    const parts = [await inc.forward(x.subarray(0, 3 * H), 3, 0)];
    for (let t = 3; t < toks.length; t++) parts.push(await inc.forward(x.subarray(t * H, (t + 1) * H), 1, t));
    expect(bitEqual(full, concat(parts))).toBe(true);
  });

  it('the same forward twice is bit-identical (fresh executors and re-run after rollback)', async () => {
    const w = syntheticModel({ seed: 13, dtype: 'q4_0' });
    const L = w.config.numLayers;
    const x = embedTokens(w, PROMPT);
    const a = await gpuLayers(w, 0, L, 32);
    const b = await gpuLayers(w, 0, L, 32);
    const ya = await a.forward(x, PROMPT.length, 0);
    const yb = await b.forward(x, PROMPT.length, 0);
    expect(bitEqual(ya, yb)).toBe(true);
    const ya2 = await a.forward(x, PROMPT.length, 0); // pos0 0 < length -> truncate + re-run
    expect(bitEqual(ya, ya2)).toBe(true);
  });

  it('truncate / rollback continues bit-identically (speculative-decode rollback)', async () => {
    const w = syntheticModel({ seed: 5, dtype: 'q8_0' });
    const L = w.config.numLayers;
    const H = w.config.hiddenSize;
    const toks = [10, 20, 30, 40, 50, 60, 70, 80];
    const x = embedTokens(w, toks);
    const ex = await gpuLayers(w, 0, L, 32);
    const y = await ex.forward(x, 8, 0);
    // implicit truncate via pos0 < length
    const y2 = await ex.forward(x.subarray(5 * H), 3, 5);
    expect(bitEqual(y.subarray(5 * H), y2)).toBe(true);
    // explicit truncate, then a different continuation, then roll back again to the original one
    ex.truncate(6);
    expect(ex.length).toBe(6);
    const alt = await ex.forward(embedTokens(w, [99, 98]), 2, 6);
    expect(maxAbsDiff(alt, y.subarray(6 * H))).toBeGreaterThan(0);
    const back = await ex.forward(x.subarray(6 * H), 2, 6);
    expect(bitEqual(back, y.subarray(6 * H))).toBe(true);
    await expect(ex.forward(x.subarray(0, H), 1, 20)).rejects.toThrow(/pos0/);
    await expect(ex.forward(new Float32Array(40 * H), 40, 0)).rejects.toThrow(/maxSeq/);
    expect(() => ex.truncate(100)).toThrow();
  });

  it('exportKV -> importKV into a fresh executor continues bit-identically and matches the CPU cache', async () => {
    const w = syntheticModel({ seed: 17, dtype: 'q4_0', config: { ropeStyle: 'normal' } });
    const H = w.config.hiddenSize;
    const x = embedTokens(w, PROMPT);
    const src = await gpuLayers(w, 2, 5, 32);
    const cpu = new CpuLayerExecutor(w, { start: 2, end: 5 }, 32);
    // stage input for layers 2..5 = output of layers 0..2 (CPU, any deterministic input works)
    const pre = await new CpuLayerExecutor(w, { start: 0, end: 2 }, 32).forward(x, PROMPT.length, 0);
    await src.forward(pre, PROMPT.length, 0);
    await cpu.forward(pre, PROMPT.length, 0);
    const snap = await src.exportKV();
    const cpuSnap = await cpu.exportKV();
    expect(snap.length).toBe(PROMPT.length);
    expect(snap.range).toEqual({ start: 2, end: 5 });
    expect(snap.k.length).toBe(3);
    const f16Exact = (a: Float32Array) => a.every((x) => f16ToF32(f32ToF16(x)) === x);
    let kvDiff = 0;
    let kvTotal = 0;
    for (let i = 0; i < 3; i++) {
      expect(cosineSimilarity(snap.k[i], cpuSnap.k[i])).toBeGreaterThan(0.99999);
      expect(cosineSimilarity(snap.v[i], cpuSnap.v[i])).toBeGreaterThan(0.99999);
      // both caches are f16: every exported value is an exact half, and GPU and CPU halves agree except
      // for rare 1-ulp rounding-boundary crossings caused by f32-vs-f64 arithmetic before the rounding
      expect(f16Exact(snap.k[i]) && f16Exact(snap.v[i]) && f16Exact(cpuSnap.k[i]) && f16Exact(cpuSnap.v[i])).toBe(true);
      for (const [g, c] of [[snap.k[i], cpuSnap.k[i]], [snap.v[i], cpuSnap.v[i]]]) {
        for (let j = 0; j < g.length; j++) {
          kvTotal++;
          if (g[j] === c[j]) continue;
          kvDiff++;
          expect(Math.abs(f32ToF16(g[j]) - f32ToF16(c[j]))).toBe(1);
        }
      }
    }
    expect(kvDiff).toBeLessThanOrEqual(kvTotal * 0.01);
    // f16 cache => the 'f16' KV wire codec is lossless; f32 too
    for (const codec of ['f16', 'f32'] as const) {
      const back = decodeKvPayload(encodeKvPayload(snap, codec));
      for (let i = 0; i < 3; i++) expect(bitEqual(back.k[i], snap.k[i]) && bitEqual(back.v[i], snap.v[i]), codec).toBe(true);
    }
    const dst = await gpuLayers(w, 2, 5, 32);
    await dst.importKV(snap);
    expect(dst.length).toBe(PROMPT.length);
    const next = pre.subarray(0, H).map((v, i) => v * 0.5 + i * 1e-3);
    const a = await src.forward(next, 1, PROMPT.length);
    const b = await dst.forward(next, 1, PROMPT.length);
    expect(bitEqual(a, b)).toBe(true);
    // import -> export is the identity on exported snapshots (f32ToF16 is exact on halves)
    const again = await (async () => {
      const e = await gpuLayers(w, 2, 5, 32);
      await e.importKV(snap);
      return e.exportKV();
    })();
    for (let i = 0; i < 3; i++) expect(bitEqual(again.k[i], snap.k[i]) && bitEqual(again.v[i], snap.v[i])).toBe(true);
    // CPU snapshot imported into a GPU executor also continues (approximately, different backend)
    const dst2 = await gpuLayers(w, 2, 5, 32);
    await dst2.importKV(cpuSnap);
    const c = await dst2.forward(next, 1, PROMPT.length);
    expect(cosineSimilarity(a, c)).toBeGreaterThan(0.99999);
    await expect(dst.importKV({ ...snap, range: { start: 0, end: 3 } })).rejects.toThrow(/range/);
  });
});

describe('long sequences and head variants', () => {
  it('650-token chunked prefill + decode at position 650 matches CPU', async () => {
    const w = syntheticModel({ seed: 23, dtype: 'q8_0', config: { numLayers: 2 } });
    const H = w.config.hiddenSize;
    const V = w.config.vocabSize;
    const n = 650;
    const toks = Array.from({ length: n }, (_, i) => (i * 37 + 11) % V);
    const x = embedTokens(w, toks);
    const cpu = new CpuLayerExecutor(w, { start: 0, end: 2 }, 700);
    const gpu = await gpuLayers(w, 0, 2, 700); // default chunk 128 -> 6 chunks in one submit
    const yc = await cpu.forward(x, n, 0);
    const yg = await gpu.forward(x, n, 0);
    expect(cosineSimilarity(yc.subarray((n - 1) * H), yg.subarray((n - 1) * H))).toBeGreaterThan(0.99999);
    const head = await gpuHead(w);
    const cpuHead = new CpuHeadExecutor(w);
    const xd = embedTokens(w, [42]);
    const dc = await cpu.forward(xd, 1, n);
    const dg = await gpu.forward(xd, 1, n);
    const lc = await cpuHead.logits(dc, 1);
    const lg = await head.logits(dg, 1);
    expect(cosineSimilarity(lc, lg)).toBeGreaterThan(0.99999);
    expect(argmax(lg)).toBe(argmax(lc));
  });

  it('head: chunking and LM-head row splitting are bit-identical; untied lm_head works', async () => {
    const w = syntheticModel({ seed: 29, dtype: 'q8_0', config: { tieWordEmbeddings: false, vocabSize: 1000 } });
    const H = w.config.hiddenSize;
    const ys = embedTokens(w, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]).map((v) => v * 0.3);
    const a = await (await gpuHead(w)).logits(ys, 11);
    const b = await (await gpuHead(w, { chunk: 3 })).logits(ys, 11);
    const c = await (await gpuHead(w, { maxBindingBytes: 64 * H })).logits(ys, 11); // 16 rows of q8_0 quants per part
    expect(bitEqual(a, b)).toBe(true);
    expect(bitEqual(a, c)).toBe(true);
    const ref = await new CpuHeadExecutor(w).logits(ys, 11);
    expect(cosineSimilarity(a, ref)).toBeGreaterThan(0.99999);
    // logits() accepts a longer buffer and uses the first nTok rows (CPU semantics)
    const one = await (await gpuHead(w)).logits(ys, 1);
    expect(bitEqual(one, a.subarray(0, 1000))).toBe(true);
  });

  it('KV cache is sized f16 (2 bytes/element) and checked against the storage binding limit', async () => {
    const w = syntheticModel({ seed: 37, config: { numLayers: 2 } });
    const c = w.config;
    expect(kvCacheBytes(c, 1, 100)).toBe(2 * 100 * c.numKvHeads * c.headDim * 2);
    // the per-binding (K or V of one layer) limit uses the f16 size: a maxSeq that fits as f16 but not
    // as f32 is accepted, one that does not fit as f16 is refused
    const lim = ctx.limits.maxStorageBufferBindingSize;
    const perPos = kvCacheBytes(c, 1, 1) / 2;
    const fitsF16Only = Math.floor(lim / perPos);
    expect(fitsF16Only * c.numKvHeads * c.headDim * 4).toBeGreaterThan(lim);
    await expect(GpuLayerExecutor.create(ctx, w, { start: 0, end: 1 }, fitsF16Only + 1)).rejects.toThrow(/f16 KV cache/);
  });

  it('empty layer range is the identity and tracks length', async () => {
    const w = syntheticModel({ seed: 31 });
    const e = await gpuLayers(w, 3, 3, 16);
    const x = embedTokens(w, [1, 2]);
    const y = await e.forward(x, 2, 0);
    expect(bitEqual(x, y)).toBe(true);
    expect(e.length).toBe(2);
    const s = await e.exportKV();
    expect(s.k.length).toBe(0);
  });
});
