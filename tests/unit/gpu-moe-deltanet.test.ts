/**
 * WebGPU MoE FFN + Gated DeltaNet + attention output gate vs the CPU reference (src/cpu), on the synthetic presets
 * moe / hybrid / hybridMoe:
 *   - per-step logits cos >= 0.9999 and identical greedy tokens over 24 decode steps (f32 and q8_0 weights),
 *   - GPU prefill == chunked prefill == token-by-token decode, bit for bit (batch invariance),
 *   - rollback inside the DeltaNet snapshot window is bit-identical to never having fed the rejected tokens;
 *     NonRestorableError outside; export -> import round trip (also through the wire codecs),
 *   - split into several executors == one executor; row-split (tiny binding limit) expert matrices == unsplit.
 */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { getGpuContext, type GpuContext } from '../../src/gpu/device.js';
import { GpuHeadExecutor, GpuLayerExecutor } from '../../src/gpu/executor.js';
import { CpuHeadExecutor, CpuLayerExecutor } from '../../src/cpu/executor.js';
import { syntheticModel, type SyntheticOptions } from '../../src/model/synthetic.js';
import { decodeKvPayload, encodeKvPayload } from '../../src/protocol/kv.js';
import { embedTokens } from '../../src/core/embed.js';
import { argmax, bitEqual, cosineSimilarity } from '../../src/core/math.js';
import { NonRestorableError, ROLLBACK_WINDOW, type LayerExecutor } from '../../src/core/executor.js';
import type { WeightDType } from '../../src/model/config.js';
import type { ModelWeights } from '../../src/model/weights.js';

let ctx: GpuContext;
const toDispose: { dispose(): void }[] = [];
beforeAll(async () => {
  ctx = await getGpuContext();
});
afterAll(() => toDispose.forEach((d) => d.dispose()));

async function gpuLayers(w: ModelWeights, start: number, end: number, maxSeq: number, opts: { chunk?: number; maxBindingBytes?: number } = {}): Promise<GpuLayerExecutor> {
  const e = await GpuLayerExecutor.create(ctx, w, { start, end }, maxSeq, opts);
  toDispose.push(e);
  return e;
}
async function gpuHead(w: ModelWeights): Promise<GpuHeadExecutor> {
  const h = await GpuHeadExecutor.create(ctx, w);
  toDispose.push(h);
  return h;
}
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

const PRESETS = ['moe', 'hybrid', 'hybridMoe'] as const;
const PROMPT = [5, 17, 300, 42, 9, 128, 77, 3];
const STEPS = 24;

function model(preset: (typeof PRESETS)[number], dtype: WeightDType, seed = 11): ModelWeights {
  const opts: SyntheticOptions = { preset, dtype, seed };
  return syntheticModel(opts);
}

describe('GPU MoE / DeltaNet / output gate vs CPU reference', () => {
  for (const preset of PRESETS) {
    for (const dtype of ['f32', 'q8_0'] as WeightDType[]) {
      it(`${preset} ${dtype}: prefill + ${STEPS} greedy decode steps, logits cos >= 0.9999, identical tokens`, async () => {
        const w = model(preset, dtype);
        const L = w.config.numLayers;
        const V = w.config.vocabSize;
        const cpu = new CpuLayerExecutor(w, { start: 0, end: L }, 64);
        const cpuHead = new CpuHeadExecutor(w);
        const gpu = await gpuLayers(w, 0, L, 64);
        const head = await gpuHead(w);
        const x = embedTokens(w, PROMPT);
        const lc = await cpuHead.logits(await cpu.forward(x, PROMPT.length, 0), PROMPT.length);
        const lg = await head.logits(await gpu.forward(x, PROMPT.length, 0), PROMPT.length);
        let minCos = 1;
        for (let t = 0; t < PROMPT.length; t++) {
          const c = cosineSimilarity(lc.subarray(t * V, (t + 1) * V), lg.subarray(t * V, (t + 1) * V));
          minCos = Math.min(minCos, c);
          expect(c).toBeGreaterThanOrEqual(0.9999);
        }
        let tok = argmax(lc, (PROMPT.length - 1) * V, V);
        expect(argmax(lg, (PROMPT.length - 1) * V, V)).toBe(tok);
        const seen = new Set<number>();
        for (let step = 0; step < STEPS; step++) {
          seen.add(tok);
          const pos = PROMPT.length + step;
          const e = embedTokens(w, [tok]);
          const l1 = await cpuHead.logits(await cpu.forward(e, 1, pos), 1);
          const l2 = await head.logits(await gpu.forward(e, 1, pos), 1);
          const c = cosineSimilarity(l1, l2);
          minCos = Math.min(minCos, c);
          expect(c, `step ${step}`).toBeGreaterThanOrEqual(0.9999);
          expect(argmax(l2), `step ${step}`).toBe(argmax(l1));
          tok = argmax(l1);
        }
        expect(seen.size).toBeGreaterThanOrEqual(4); // not a degenerate loop
        console.log(`[gpu-vs-cpu] ${preset} ${dtype}: 1 - min cos over ${PROMPT.length + STEPS} positions = ${(1 - minCos).toExponential(2)}, distinct tokens ${seen.size}`);
        expect(gpu.length).toBe(PROMPT.length + STEPS);
      }, 120_000);
    }
  }
});

describe('GPU batch invariance (prefill == chunked == token-by-token decode, bit-identical)', () => {
  for (const preset of PRESETS) {
    it(`${preset} q8_0`, async () => {
      const w = model(preset, 'q8_0', 23);
      const L = w.config.numLayers;
      const H = w.config.hiddenSize;
      const toks = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 97, 93, 23];
      const x = embedTokens(w, toks);
      const full = await (await gpuLayers(w, 0, L, 64)).forward(x, toks.length, 0);
      const chunked = await (await gpuLayers(w, 0, L, 64, { chunk: 4 })).forward(x, toks.length, 0);
      expect(bitEqual(full, chunked), 'chunked prefill').toBe(true);
      const inc = await gpuLayers(w, 0, L, 64);
      const parts = [await inc.forward(x.subarray(0, 5 * H), 5, 0)];
      for (let t = 5; t < toks.length; t++) parts.push(await inc.forward(x.subarray(t * H, (t + 1) * H), 1, t));
      expect(bitEqual(full, concat(parts)), 'incremental decode').toBe(true);
      const one = await gpuLayers(w, 0, L, 64);
      const single: Float32Array[] = [];
      for (let t = 0; t < toks.length; t++) single.push(await one.forward(x.subarray(t * H, (t + 1) * H), 1, t));
      expect(bitEqual(full, concat(single)), 'token-by-token').toBe(true);
    }, 120_000);
  }

  it('hybridMoe: prefill longer than the rollback window (snapshots off) is still bit-identical to decode', async () => {
    const w = model('hybridMoe', 'q8_0', 29);
    const L = w.config.numLayers;
    const H = w.config.hiddenSize;
    const n = ROLLBACK_WINDOW + 9;
    const toks = Array.from({ length: n }, (_, i) => (i * 37 + 11) % 500);
    const x = embedTokens(w, toks);
    const full = await (await gpuLayers(w, 0, L, 64)).forward(x, n, 0);
    const inc = await gpuLayers(w, 0, L, 64);
    const parts: Float32Array[] = [];
    for (let t = 0; t < n; t++) parts.push(await inc.forward(x.subarray(t * H, (t + 1) * H), 1, t));
    expect(bitEqual(full, concat(parts))).toBe(true);
  }, 120_000);

  it('2- and 3-way layer splits are bit-identical to one executor (hybridMoe, q8_0)', async () => {
    const w = model('hybridMoe', 'q8_0', 31);
    const L = w.config.numLayers;
    const x = embedTokens(w, PROMPT);
    const one = [await gpuLayers(w, 0, L, 32)];
    const two = [await gpuLayers(w, 0, 2, 32), await gpuLayers(w, 2, L, 32)];
    const three = [await gpuLayers(w, 0, 1, 32), await gpuLayers(w, 1, 3, 32), await gpuLayers(w, 3, L, 32)];
    const y1 = await runStages(one, x, PROMPT.length, 0);
    expect(bitEqual(y1, await runStages(two, x, PROMPT.length, 0))).toBe(true);
    expect(bitEqual(y1, await runStages(three, x, PROMPT.length, 0))).toBe(true);
    const xd = embedTokens(w, [77]);
    const d1 = await runStages(one, xd, 1, PROMPT.length);
    expect(bitEqual(d1, await runStages(two, xd, 1, PROMPT.length))).toBe(true);
    expect(bitEqual(d1, await runStages(three, xd, 1, PROMPT.length))).toBe(true);
  }, 120_000);

  it('MoE expert matrices split into binding-sized parts are bit-identical to unsplit (f32, q8_0)', async () => {
    for (const dtype of ['f32', 'q8_0'] as WeightDType[]) {
      const w = model('hybridMoe', dtype, 37);
      const L = w.config.numLayers;
      const x = embedTokens(w, PROMPT);
      const a = await (await gpuLayers(w, 0, L, 32)).forward(x, PROMPT.length, 0);
      // 3 experts' worth of the expert stacks per binding (and every other matrix split into several parts)
      const small = 3 * w.config.moe!.expertIntermediateSize * w.config.hiddenSize * (dtype === 'f32' ? 4 : 2);
      const b = await (await gpuLayers(w, 0, L, 32, { maxBindingBytes: small })).forward(x, PROMPT.length, 0);
      expect(bitEqual(a, b), dtype).toBe(true);
    }
  }, 120_000);
});

describe('GPU DeltaNet rollback / truncate / export / import', () => {
  for (const preset of PRESETS) {
    it(`${preset}: rollback inside the window is bit-identical to never having fed the rejected tokens`, async () => {
      const w = model(preset, 'q8_0', 41);
      const L = w.config.numLayers;
      const H = w.config.hiddenSize;
      const prompt = [11, 22, 33, 44, 55];
      const good = [101, 102, 103, 104, 105, 106, 107];
      const bad = [201, 202, 203, 204, 205, 206, 207, 208].slice(0, ROLLBACK_WINDOW); // one verify batch
      const xp = embedTokens(w, prompt);
      const ref = await gpuLayers(w, 0, L, 64);
      await ref.forward(xp, prompt.length, 0);
      const refOut = await ref.forward(embedTokens(w, good), good.length, prompt.length);
      for (let keep = 0; keep <= bad.length; keep++) {
        // feed `bad` as one forward after the prompt, then roll back to `keep` of them and continue with `good`
        const ex = await gpuLayers(w, 0, L, 64);
        await ex.forward(xp, prompt.length, 0);
        await ex.forward(embedTokens(w, bad), bad.length, prompt.length);
        const cut = prompt.length + keep;
        ex.truncate(cut);
        expect(ex.length).toBe(cut);
        // ground truth for this cut: the same keep tokens, then good
        const gt = await gpuLayers(w, 0, L, 64);
        await gt.forward(xp, prompt.length, 0);
        if (keep > 0) await gt.forward(embedTokens(w, bad.slice(0, keep)), keep, prompt.length);
        const a = await ex.forward(embedTokens(w, good), good.length, cut);
        const b = await gt.forward(embedTokens(w, good), good.length, cut);
        expect(bitEqual(a, b), `keep ${keep}`).toBe(true);
        if (keep === 0) expect(bitEqual(a, refOut), 'keep 0 == reference').toBe(true);
        // implicit truncate through pos0 < length is the same thing
        const ex2 = await gpuLayers(w, 0, L, 64);
        await ex2.forward(xp, prompt.length, 0);
        await ex2.forward(embedTokens(w, bad), bad.length, prompt.length);
        const c = await ex2.forward(embedTokens(w, good), good.length, cut);
        expect(bitEqual(c, b), `implicit keep ${keep}`).toBe(true);
      }
      expect(H).toBeGreaterThan(0);
    }, 180_000);
  }

  it('hybrid: truncate outside the window throws NonRestorableError; 0 and length always work; attention-only can truncate anywhere', async () => {
    const w = model('hybrid', 'f32', 43);
    const L = w.config.numLayers;
    const H = w.config.hiddenSize;
    const x = embedTokens(w, Array.from({ length: 12 }, (_, i) => i + 1));
    const ex = await gpuLayers(w, 0, L, 64);
    await ex.forward(x.subarray(0, 8 * H), 8, 0); // positions 0..7
    await ex.forward(x.subarray(8 * H), 4, 8); // last forward: pos0 = 8, 4 tokens -> window [8, 12)
    expect(() => ex.truncate(5)).toThrow(NonRestorableError);
    expect(ex.length).toBe(12); // a failed truncate changes nothing
    try {
      ex.truncate(5);
    } catch (e) {
      expect((e as NonRestorableError).code).toBe('not_restorable');
    }
    ex.truncate(10);
    expect(ex.length).toBe(10);
    expect(() => ex.truncate(9)).not.toThrow(); // still inside [8, 10)
    expect(() => ex.truncate(8)).not.toThrow();
    expect(() => ex.truncate(7)).toThrow(NonRestorableError);
    ex.truncate(0);
    expect(ex.length).toBe(0);
    // a fresh start after truncate(0) equals a fresh executor
    const fresh = await gpuLayers(w, 0, L, 64);
    expect(bitEqual(await ex.forward(x, 12, 0), await fresh.forward(x, 12, 0))).toBe(true);
    // a forward of more than ROLLBACK_WINDOW tokens only allows 0 or length
    const long = await gpuLayers(w, 0, L, 64);
    const xl = embedTokens(w, Array.from({ length: ROLLBACK_WINDOW + 4 }, (_, i) => (i * 7) % 400));
    await long.forward(xl, ROLLBACK_WINDOW + 4, 0);
    expect(() => long.truncate(ROLLBACK_WINDOW)).toThrow(NonRestorableError);
    expect(() => long.truncate(ROLLBACK_WINDOW + 4)).not.toThrow();
    // attention-only stage (layer 3 of the hybrid model) truncates anywhere
    const att = await gpuLayers(w, 3, 4, 64);
    await att.forward(x.subarray(0, 8 * H), 8, 0);
    att.truncate(2);
    expect(att.length).toBe(2);
    // a pure MoE model has no recurrent state: truncate anywhere
    const wm = model('moe', 'f32', 43);
    const m = await gpuLayers(wm, 0, wm.config.numLayers, 64);
    await m.forward(embedTokens(wm, [1, 2, 3, 4, 5, 6]), 6, 0);
    m.truncate(1);
    expect(m.length).toBe(1);
  }, 120_000);

  for (const preset of PRESETS) {
    for (const codec of ['f32', 'f16'] as const) {
      it(`${preset}: exportKV -> wire codec ${codec} -> importKV is exact and continues bit-identically`, async () => {
        const w = model(preset, 'q8_0', 47);
        const L = w.config.numLayers;
        const H = w.config.hiddenSize;
        const toks = [9, 8, 7, 6, 5, 4, 3, 2, 1, 10];
        const x = embedTokens(w, toks);
        const src = await gpuLayers(w, 0, L, 64);
        await src.forward(x, toks.length, 0);
        const snap = await src.exportKV();
        expect(snap.length).toBe(toks.length);
        const kinds = w.config.layerTypes;
        if (kinds) {
          expect(snap.states).toBeDefined();
          kinds.forEach((k, i) => {
            if (k === 'gated_delta_net') {
              expect(snap.states![i]).not.toBeNull();
              expect(snap.k[i].length).toBe(0);
            } else expect(snap.states![i]).toBeNull();
          });
        } else expect(snap.states).toBeUndefined();
        const wire = decodeKvPayload(encodeKvPayload(snap, codec));
        const dst = await gpuLayers(w, 0, L, 64);
        await dst.importKV(wire);
        expect(dst.length).toBe(toks.length);
        const again = await dst.exportKV();
        snap.k.forEach((k, i) => expect(bitEqual(k, again.k[i])).toBe(true));
        snap.states?.forEach((s, i) => s && expect(bitEqual(s, again.states![i]!)).toBe(true));
        const next = embedTokens(w, [55, 66, 77]);
        const a = await src.forward(next, 3, toks.length);
        const b = await dst.forward(next, 3, toks.length);
        expect(bitEqual(a, b)).toBe(true);
        // an imported stage can also be rolled back inside the *next* forward's window
        dst.truncate(toks.length + 1);
        src.truncate(toks.length + 1);
        const c = await src.forward(x.subarray(0, H), 1, toks.length + 1);
        const d = await dst.forward(x.subarray(0, H), 1, toks.length + 1);
        expect(bitEqual(c, d)).toBe(true);
      }, 120_000);
    }
  }

  it('importKV rejects a DeltaNet snapshot without states / with a wrong state size', async () => {
    const w = model('hybrid', 'f32', 53);
    const L = w.config.numLayers;
    const src = await gpuLayers(w, 0, L, 32);
    await src.forward(embedTokens(w, [1, 2, 3]), 3, 0);
    const snap = await src.exportKV();
    const dst = await gpuLayers(w, 0, L, 32);
    await expect(dst.importKV({ ...snap, states: undefined })).rejects.toThrow(/recurrent state/);
    await expect(dst.importKV({ ...snap, states: snap.states!.map((s) => (s ? s.subarray(1) : s)) })).rejects.toThrow(/recurrent state/);
    await dst.importKV(snap);
    expect(dst.length).toBe(3);
  });

  it('GPU snapshot states match the CPU executor state (cos > 0.9999) after a hybridMoe prefill', async () => {
    const w = model('hybridMoe', 'f32', 59);
    const L = w.config.numLayers;
    const x = embedTokens(w, PROMPT);
    const cpu = new CpuLayerExecutor(w, { start: 0, end: L }, 32);
    const gpu = await gpuLayers(w, 0, L, 32);
    await cpu.forward(x, PROMPT.length, 0);
    await gpu.forward(x, PROMPT.length, 0);
    const sc = await cpu.exportKV();
    const sg = await gpu.exportKV();
    for (let i = 0; i < L; i++) {
      if (sc.states![i]) expect(cosineSimilarity(sc.states![i]!, sg.states![i]!)).toBeGreaterThan(0.9999);
      else expect(cosineSimilarity(sc.k[i], sg.k[i])).toBeGreaterThan(0.9999);
    }
  });
});

describe('GPU decode speed on the synthetic models (measured, q8_0, this device)', () => {
  const cases: { name: string; make: () => ModelWeights }[] = [
    { name: 'dense (default synthetic, 6 layers)', make: () => syntheticModel({ seed: 3, dtype: 'q8_0', config: { tieWordEmbeddings: false } }) },
    { name: 'moe', make: () => model('moe', 'q8_0', 3) },
    { name: 'hybrid', make: () => model('hybrid', 'q8_0', 3) },
    { name: 'hybridMoe', make: () => model('hybridMoe', 'q8_0', 3) },
  ];
  for (const c of cases) {
    it(`${c.name}: ms per decode step (layers + head, one submit each)`, async () => {
      const w = c.make();
      const L = w.config.numLayers;
      const ex = await gpuLayers(w, 0, L, 128);
      const head = await gpuHead(w);
      const x = embedTokens(w, PROMPT);
      await head.logits(await ex.forward(x, PROMPT.length, 0), PROMPT.length);
      const times: number[] = [];
      let tok = 7;
      for (let i = 0; i < 4 + 40; i++) {
        const t0 = performance.now();
        const l = await head.logits(await ex.forward(embedTokens(w, [tok]), 1, PROMPT.length + i), 1);
        if (i >= 4) times.push(performance.now() - t0);
        tok = argmax(l);
      }
      times.sort((a, b) => a - b);
      const mean = times.reduce((s, v) => s + v, 0) / times.length;
      console.log(`[speed] ${c.name}: ${mean.toFixed(2)} ms/step mean, median ${times[times.length >> 1].toFixed(2)}, min ${times[0].toFixed(2)} (${ex.dispatchesPerChunk} dispatches/step in the layers)`);
      expect(mean).toBeGreaterThan(0);
    }, 120_000);
  }
});
