/**
 * The last local stage and the head in ONE WebGPU submission (GpuLayerExecutor.forwardWithHead) must give the same
 * logits, bit for bit, as forward() followed by head.logits() — decode steps, multi-chunk prefill, several logit rows
 * (speculative verification), every architecture family (dense, MoE, hybrid DeltaNet, looped) — and the wide decode
 * matmul variant (matrices of >= 5 Mi weights) must agree bit-for-bit with the prefill variant (prefill == incremental decode).
 */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { getGpuContext } from '../../src/gpu/device.js';
import { GpuHeadExecutor, GpuLayerExecutor } from '../../src/gpu/executor.js';
import { syntheticModel, SYNTHETIC_PRESETS } from '../../src/model/synthetic.js';
import { embedTokens } from '../../src/core/embed.js';
import { bitEqual } from '../../src/core/math.js';
import { LocalSegment, Pipeline } from '../../src/engine/pipeline.js';
import { residualWidth } from '../../src/model/config.js';

let gpu = false;
beforeAll(async () => {
  try {
    await getGpuContext();
    gpu = true;
  } catch {
    if (process.env.NEUROMESH_REQUIRE_GPU === '1') throw new Error('WebGPU required');
  }
});
afterAll(() => undefined);

const presets: (keyof typeof SYNTHETIC_PRESETS | undefined)[] = [undefined, 'moe', 'hybrid', 'looped'];

describe('fused stage + head submission', () => {
  for (const preset of presets) {
    if (preset && !(preset in SYNTHETIC_PRESETS)) continue;
    it(`${preset ?? 'dense'}: forwardWithHead == forward + logits (decode, prefill across chunks, multi-row)`, async (ctx) => {
      if (!gpu) ctx.skip();
      const w = syntheticModel({ seed: 7, dtype: 'q4_0', preset });
      const L = w.config.numLayers;
      const g = await getGpuContext();
      // chunk 8 so a 13-token prefill spans two chunks
      const mk = async () => ({ ex: await GpuLayerExecutor.create(g, w, { start: 0, end: L }, 64, { chunk: 8 }), head: await GpuHeadExecutor.create(g, w) });
      const a = await mk();
      const b = await mk();
      const fused = new Pipeline(w, [new LocalSegment(a.ex)], a.head);
      const plain = new Pipeline(w, [new LocalSegment(b.ex)], b.head);
      plain.noFuse = true;
      const prompt = Array.from({ length: 13 }, (_, i) => (i * 37 + 5) % w.config.vocabSize);
      // prefill (2 chunks, last 3 rows), then decode, then a 4-token verify batch
      for (const [toks, rows] of [
        [prompt, 3],
        [[11], 1],
        [[12], 1],
        [[1, 2, 3, 4], 4],
      ] as [number[], number][]) {
        const lf = await fused.step(toks, rows);
        const lp = await plain.step(toks, rows);
        expect(lf.length).toBe(rows * w.config.vocabSize);
        expect(bitEqual(lf, lp)).toBe(true);
      }
      // rows not all in the last chunk: falls back to two submissions (still correct)
      expect(a.ex.forwardWithHead(embedTokens(w, prompt.slice(0, 9)), 9, 0, a.head, 2)).toBeNull();
      await fused.dispose();
      await plain.dispose();
    });
  }

  it('wide decode variant (3072x3072 matrices): decode rows == prefill rows, bit for bit', async (ctx) => {
    if (!gpu) ctx.skip();
    const w = syntheticModel({ seed: 3, dtype: 'q4_0', config: { hiddenSize: 3072, intermediateSize: 3072, numLayers: 2, numHeads: 8, numKvHeads: 4, headDim: 64, vocabSize: 512 } });
    const g = await getGpuContext();
    const H = residualWidth(w.config);
    const ex1 = await GpuLayerExecutor.create(g, w, { start: 0, end: 2 }, 32);
    const ex2 = await GpuLayerExecutor.create(g, w, { start: 0, end: 2 }, 32);
    const toks = [1, 9, 4, 7, 2];
    const all = await ex1.forward(embedTokens(w, toks), toks.length, 0);
    for (let i = 0; i < toks.length; i++) {
      const one = await ex2.forward(embedTokens(w, [toks[i]]), 1, i);
      expect(bitEqual(one, all.subarray(i * H, (i + 1) * H))).toBe(true);
    }
    ex1.dispose();
    ex2.dispose();
  });
});
