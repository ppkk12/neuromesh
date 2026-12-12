import { describe, expect, it } from 'vitest';
import { syntheticModel } from '../../src/model/synthetic.js';
import { CpuHeadExecutor, CpuLayerExecutor } from '../../src/cpu/executor.js';
import { embedTokens } from '../../src/core/embed.js';
import { argmax, bitEqual, cosineSimilarity, maxAbsDiff } from '../../src/core/math.js';
import { decodeTensor, encodeTensor, f16ToF32, f32ToF16, f32ToBf16, bf16ToF32 } from '../../src/model/quant.js';
import { Rng } from '../../src/model/synthetic.js';
import { attention, fromF16Bits, toF16Bits } from '../../src/cpu/kernels.js';
import { kvCacheBytes } from '../../src/core/executor.js';
import { decodeKvPayload, encodeKvPayload } from '../../src/protocol/kv.js';
import type { WeightDType } from '../../src/model/config.js';

describe('quant formats', () => {
  it('f16 / bf16 round trips', () => {
    for (const v of [0, 1, -2.5, 65504, 1e-5, 3.14159, -0.0001]) {
      expect(Math.abs(f16ToF32(f32ToF16(v)) - v)).toBeLessThanOrEqual(Math.abs(v) * 2 ** -11 + 6e-8);
      expect(Math.abs(bf16ToF32(f32ToBf16(v)) - v)).toBeLessThanOrEqual(Math.abs(v) * 2 ** -8);
    }
    // every f16 bit pattern (non-NaN) survives f16 -> f32 -> f16
    for (let h = 0; h < 65536; h++) {
      const v = f16ToF32(h);
      if (Number.isNaN(v)) continue;
      expect(f32ToF16(v)).toBe(h);
    }
  });

  it.each<WeightDType>(['f32', 'f16', 'bf16', 'q8_0', 'q4_0'])('%s encode/decode error is bounded', (dt) => {
    const rng = new Rng(7);
    const rows = 8;
    const cols = 128;
    const src = new Float32Array(rows * cols).map(() => rng.normal());
    const back = decodeTensor(encodeTensor(src, rows, cols, dt), dt, [rows, cols]);
    const tol = { f32: 0, f16: 2e-3, bf16: 2e-2, q8_0: 2.5e-2, q4_0: 0.35 }[dt];
    expect(maxAbsDiff(src, back)).toBeLessThanOrEqual(tol);
    expect(cosineSimilarity(src, back)).toBeGreaterThan(dt === 'q4_0' ? 0.99 : 0.9999);
  });
});

describe('CPU reference model', () => {
  it('incremental decode equals one-shot prefill (KV cache correctness)', async () => {
    const w = syntheticModel({ seed: 11, dtype: 'q8_0' });
    const H = w.config.hiddenSize;
    const toks = [5, 17, 300, 42, 9, 128, 77];
    const x = embedTokens(w, toks);
    const a = new CpuLayerExecutor(w, { start: 0, end: w.config.numLayers }, 64);
    const full = await a.forward(x, toks.length, 0);
    const b = new CpuLayerExecutor(w, { start: 0, end: w.config.numLayers }, 64);
    const parts: Float32Array[] = [];
    parts.push(await b.forward(x.subarray(0, 3 * H), 3, 0));
    for (let t = 3; t < toks.length; t++) parts.push(await b.forward(x.subarray(t * H, (t + 1) * H), 1, t));
    const inc = new Float32Array(full.length);
    let o = 0;
    for (const p of parts) {
      inc.set(p, o);
      o += p.length;
    }
    expect(maxAbsDiff(full, inc)).toBeLessThan(1e-3);
    expect(cosineSimilarity(full, inc)).toBeGreaterThan(0.999999);
  });

  it('splitting layers across executors is exact (same math, same order)', async () => {
    const w = syntheticModel({ seed: 3, dtype: 'q4_0' });
    const L = w.config.numLayers;
    const toks = [1, 2, 3, 4, 5];
    const x = embedTokens(w, toks);
    const one = await new CpuLayerExecutor(w, { start: 0, end: L }, 32).forward(x, toks.length, 0);
    const s1 = new CpuLayerExecutor(w, { start: 0, end: 2 }, 32);
    const s2 = new CpuLayerExecutor(w, { start: 2, end: 5 }, 32);
    const s3 = new CpuLayerExecutor(w, { start: 5, end: L }, 32);
    const y = await s3.forward(await s2.forward(await s1.forward(x, 5, 0), 5, 0), 5, 0);
    expect(maxAbsDiff(one, y)).toBe(0);
  });

  it('truncate + re-run reproduces the same activations (rollback)', async () => {
    const w = syntheticModel({ seed: 5 });
    const H = w.config.hiddenSize;
    const ex = new CpuLayerExecutor(w, { start: 0, end: w.config.numLayers }, 32);
    const x = embedTokens(w, [10, 20, 30, 40]);
    const y1 = await ex.forward(x, 4, 0);
    const y2 = await ex.forward(x.subarray(2 * H), 2, 2); // implicit truncate to 2
    expect(maxAbsDiff(y1.subarray(2 * H), y2)).toBe(0);
  });

  it('quantized model tracks the f32 model and logits are peaked', async () => {
    const toks = [7, 99, 250, 31];
    const run = async (dtype: WeightDType) => {
      const w = syntheticModel({ seed: 21, dtype });
      const ex = new CpuLayerExecutor(w, { start: 0, end: w.config.numLayers }, 16);
      const y = await ex.forward(embedTokens(w, toks), toks.length, 0);
      return new CpuHeadExecutor(w).logits(y.subarray((toks.length - 1) * w.config.hiddenSize), 1);
    };
    const ref = await run('f32');
    const q8 = await run('q8_0');
    expect(cosineSimilarity(ref, q8)).toBeGreaterThan(0.999);
    expect(argmax(q8)).toBe(argmax(ref));
    const sorted = Float32Array.from(ref).sort().reverse();
    expect(sorted[0] - sorted[1]).toBeGreaterThan(0.05); // not a near-tie
  });

  it('KV cache is f16: exported values are halves, export/import round-trips, the f16 KV codec is lossless', async () => {
    const w = syntheticModel({ seed: 41, dtype: 'q8_0' });
    const L = w.config.numLayers;
    const H = w.config.hiddenSize;
    const x = embedTokens(w, [3, 14, 15, 92, 65]);
    const a = new CpuLayerExecutor(w, { start: 0, end: L }, 16);
    await a.forward(x, 5, 0);
    const snap = await a.exportKV();
    for (const arr of [...snap.k, ...snap.v]) expect(arr.every((v) => f16ToF32(f32ToF16(v)) === v)).toBe(true);
    for (const codec of ['f16', 'f32'] as const) {
      const back = decodeKvPayload(encodeKvPayload(snap, codec));
      for (let i = 0; i < L; i++) expect(bitEqual(back.k[i], snap.k[i]) && bitEqual(back.v[i], snap.v[i]), codec).toBe(true);
    }
    const b = new CpuLayerExecutor(w, { start: 0, end: L }, 16);
    await b.importKV(snap);
    const again = await b.exportKV();
    for (let i = 0; i < L; i++) expect(bitEqual(again.k[i], snap.k[i]) && bitEqual(again.v[i], snap.v[i])).toBe(true);
    const next = embedTokens(w, [7]);
    expect(maxAbsDiff(await a.forward(next, 1, 5), await b.forward(next, 1, 5))).toBe(0);
    // importKV rounds non-half values to f16 (RNE)
    const raw = { ...snap, k: snap.k.map((k) => k.map((v) => v * 1.0001)), v: snap.v };
    await b.importKV(raw);
    const rounded = await b.exportKV();
    expect(bitEqual(rounded.k[0], fromF16Bits(toF16Bits(raw.k[0])))).toBe(true);
    expect(H).toBe(256);
  });

  it('attention reads f16 caches exactly like the widened f32 values; kvCacheBytes is 2 bytes/element', () => {
    const rng = new Rng(3);
    const [T, nH, nKv, hd, pos0] = [3, 4, 2, 32, 9];
    const n = pos0 + T;
    const k = toF16Bits(new Float32Array(n * nKv * hd).map(() => rng.normal()));
    const v = toF16Bits(new Float32Array(n * nKv * hd).map(() => rng.normal()));
    const q = new Float32Array(T * nH * hd).map(() => rng.normal());
    const a = attention(q, T, nH, nKv, hd, k, v, pos0);
    const b = attention(q, T, nH, nKv, hd, fromF16Bits(k), fromF16Bits(v), pos0);
    expect(bitEqual(a, b)).toBe(true);
    // Qwen3-0.6B: 28 layers x 4096 positions x 8 kv heads x 128 = 448 MiB as f16 (was 896 MiB as f32)
    expect(kvCacheBytes({ numKvHeads: 8, headDim: 128 }, 28, 4096)).toBe(448 * 2 ** 20);
  });
});
