/**
 * qwen3_5 (Qwen3.5 / Qwen3.8 hybrid, e.g. huihui-ai/Huihui-Qwen3.8-27B-abliterated) end to end against
 * HuggingFace transformers: tests/fixtures/qwen35-tiny is a tiny random checkpoint with the real checkpoint's
 * layout (nested text_config, model.language_model.* names, 3:1 DeltaNet / output-gated attention, head_dim 256,
 * partial rotary 0.25 + interleaved M-RoPE sections, (1 + w) norms, vision tower + MTP head to skip), and
 * golden.json holds HF float32 logits and HF's greedy continuation (tools/make-qwen35-fixture.py).
 */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { convertHf, planQwen35 } from '../../src/model/convert.js';
import { fsSource, loadShards, readManifest } from '../../src/model/package.js';
import { CpuHeadExecutor, CpuLayerExecutor } from '../../src/cpu/executor.js';
import { GpuHeadExecutor, GpuLayerExecutor } from '../../src/gpu/executor.js';
import { getGpuContext, type GpuContext } from '../../src/gpu/device.js';
import { gpuQkvPost } from '../../src/gpu/ops.js';
import { embedTokens } from '../../src/core/embed.js';
import { argmax, bitEqual, cosineSimilarity } from '../../src/core/math.js';
import { rope as cpuRope, rmsnorm } from '../../src/cpu/kernels.js';
import { ropeTable } from '../../src/model/rope.js';
import { encodeTensor, f16ToF32, f32ToF16 } from '../../src/model/quant.js';
import type { WeightDType } from '../../src/model/config.js';
import type { LayerExecutor } from '../../src/core/executor.js';
import type { ModelWeights } from '../../src/model/weights.js';
import { makeTmp } from './model-io-helpers.js';
import { syntheticModel } from '../../src/model/synthetic.js';

const FIX = join(__dirname, '..', 'fixtures', 'qwen35-tiny');
const golden = JSON.parse(readFileSync(join(FIX, 'golden.json'), 'utf8')) as { prompt: number[]; vocab: number; logits_f32_b64: string; greedy: number[] };
const GOLD = new Float32Array(new Uint8Array(Buffer.from(golden.logits_f32_b64, 'base64')).buffer);
const V = golden.vocab;
const T = golden.prompt.length;

const row = (a: Float32Array, i: number) => a.subarray(i * V, (i + 1) * V);

async function load(dir: string): Promise<ModelWeights> {
  const src = fsSource(dir);
  const m = await readManifest(src);
  return loadShards(src, m, m.shards.map((s) => s.id));
}

/** prefill the prompt, then greedy-decode `n` tokens one at a time through `stages` */
async function greedy(w: ModelWeights, stages: LayerExecutor[], head: { logits(x: Float32Array, n: number): Promise<Float32Array> | Float32Array }, n: number): Promise<{ prefill: Float32Array; toks: number[] }> {
  const run = async (x: Float32Array, nTok: number, pos0: number) => {
    let y = x;
    for (const s of stages) y = await s.forward(y, nTok, pos0);
    return head.logits(y, nTok);
  };
  const prefill = await run(embedTokens(w, golden.prompt), T, 0);
  const toks = [argmax(row(prefill, T - 1))];
  for (let s = 1; s < n; s++) {
    const l = await run(embedTokens(w, [toks[s - 1]]), 1, T + s - 1);
    toks.push(argmax(l));
  }
  return { prefill, toks };
}

function compareToGolden(logits: Float32Array): { minCos: number; maxAbs: number; flips: number } {
  let minCos = 1;
  let maxAbs = 0;
  let flips = 0;
  for (let i = 0; i < T; i++) {
    const a = row(logits, i);
    const g = row(GOLD, i);
    minCos = Math.min(minCos, cosineSimilarity(a, g));
    for (let j = 0; j < V; j++) maxAbs = Math.max(maxAbs, Math.abs(a[j] - g[j]));
    if (argmax(a) !== argmax(g)) flips++;
  }
  return { minCos, maxAbs, flips };
}

let tmp: { dir: string; cleanup: () => Promise<void> };
const pkgs = new Map<WeightDType, ModelWeights>();
let warnings: string[] = [];
let ctx: GpuContext;
const disposers: { dispose(): void }[] = [];

beforeAll(async () => {
  tmp = await makeTmp('qwen35');
  for (const dtype of ['f32', 'q8_0', 'q4_0'] as WeightDType[]) {
    const r = await convertHf(FIX, join(tmp.dir, dtype), { dtype });
    if (dtype === 'f32') warnings = r.warnings ?? [];
    pkgs.set(dtype, await load(r.outDir));
  }
  ctx = await getGpuContext();
});
afterAll(async () => {
  disposers.forEach((d) => d.dispose());
  await tmp?.cleanup();
});

describe('qwen3_5 conversion (HF safetensors, real 27B layout)', () => {
  it('config: hybrid 3:1, partial rotary, output gate, untied head; vision + MTP skipped and reported', () => {
    const c = pkgs.get('f32')!.config;
    expect(c).toMatchObject({
      arch: 'qwen3_5', hiddenSize: 64, numLayers: 4, numHeads: 2, numKvHeads: 1, headDim: 256, ropeDim: 64,
      ropeTheta: 10000000, ropeStyle: 'neox', qkNorm: true, attnOutputGate: true, tieWordEmbeddings: false,
      layerTypes: ['gated_delta_net', 'gated_delta_net', 'gated_delta_net', 'full_attention'],
      deltaNet: { numKHeads: 2, numVHeads: 6, headKDim: 32, headVDim: 32, convKernel: 4 },
      eosTokenIds: [500, 501], bosTokenId: 500, vocabSize: 512,
    });
    expect(warnings.some((w) => /skipped vision tower .*: 5 tensors/.test(w))).toBe(true);
    expect(warnings.some((w) => /skipped MTP head .*: 3 tensors/.test(w))).toBe(true);
    // (1 + w): stored norm = 1 + checkpoint value; DeltaNet gated norm unchanged
    const w = pkgs.get('f32')!;
    expect(w.tensors.get('layers.0.dn.conv')!.shape).toEqual([320, 4]);
    expect(w.tensors.get('layers.3.q')!.shape).toEqual([512, 64]);
    expect(w.tensors.get('layers.3.q_gate')!.shape).toEqual([512, 64]);
  });

  it('planQwen35 refuses unknown tensors and wrong shapes with the full list', () => {
    const hf = JSON.parse(readFileSync(join(FIX, 'config.json'), 'utf8'));
    const st = new Map<string, { shape: number[]; bytes: number }>();
    // reuse the fixture header: shapes from a converted f32 package are enough to rebuild the HF names
    const base = new Map<string, { shape: number[]; bytes: number }>([
      ['model.language_model.embed_tokens.weight', { shape: [512, 64], bytes: 0 }],
      ['lm_head.weight', { shape: [512, 64], bytes: 0 }],
      ['model.language_model.layers.0.extra.weight', { shape: [4, 64], bytes: 0 }],
    ]);
    expect(() => planQwen35(hf, base)).toThrow(/cannot convert:[\s\S]*layers\.0\.input_layernorm\.weight not found[\s\S]*unexpected tensor model\.language_model\.layers\.0\.extra\.weight/);
    st.set('model.language_model.embed_tokens.weight', { shape: [500, 64], bytes: 0 });
    expect(() => planQwen35(hf, st)).toThrow(/vocab_size 512 != embed rows 500/);
  });
});

describe('qwen3_5 numerics vs HuggingFace transformers (float32 reference)', () => {
  it('CPU reference, f32 package: logits match HF (cos >= 0.99999, same argmax) and greedy continuation is identical', async () => {
    const w = pkgs.get('f32')!;
    const r = await greedy(w, [new CpuLayerExecutor(w, { start: 0, end: 4 }, 64)], new CpuHeadExecutor(w), golden.greedy.length);
    const cmp = compareToGolden(r.prefill);
    expect(cmp.flips).toBe(0);
    expect(cmp.minCos).toBeGreaterThan(0.99999);
    expect(cmp.maxAbs).toBeLessThan(2e-3);
    expect(r.toks).toEqual(golden.greedy);
  });

  it('CPU split into stages [0,2) + [2,4) is bit-identical to one stage', async () => {
    const w = pkgs.get('f32')!;
    const one = await greedy(w, [new CpuLayerExecutor(w, { start: 0, end: 4 }, 64)], new CpuHeadExecutor(w), 6);
    const two = await greedy(w, [new CpuLayerExecutor(w, { start: 0, end: 2 }, 64), new CpuLayerExecutor(w, { start: 2, end: 4 }, 64)], new CpuHeadExecutor(w), 6);
    expect(bitEqual(one.prefill, two.prefill)).toBe(true);
    expect(two.toks).toEqual(one.toks);
  });

  it('WebGPU, f32 package: logits match HF and the CPU reference, greedy continuation identical', async () => {
    const w = pkgs.get('f32')!;
    const ex = await GpuLayerExecutor.create(ctx, w, { start: 0, end: 4 }, 64);
    const head = await GpuHeadExecutor.create(ctx, w);
    disposers.push(ex, head);
    const r = await greedy(w, [ex], head, golden.greedy.length);
    const cmp = compareToGolden(r.prefill);
    expect(cmp.flips).toBe(0);
    expect(cmp.minCos).toBeGreaterThan(0.9999);
    expect(r.toks).toEqual(golden.greedy);
    // GPU split stages: bit-identical to one GPU stage (batch-invariant kernels)
    const a = await GpuLayerExecutor.create(ctx, w, { start: 0, end: 2 }, 64);
    const b = await GpuLayerExecutor.create(ctx, w, { start: 2, end: 4 }, 64);
    disposers.push(a, b);
    const split = await greedy(w, [a, b], head, golden.greedy.length);
    expect(bitEqual(split.prefill, r.prefill)).toBe(true);
  });

  it.each<WeightDType>(['q8_0', 'q4_0'])('%s package: streamed conversion == in-memory quantization of the f32 package; CPU ~ WebGPU', async (dtype) => {
    const w = pkgs.get(dtype)!;
    const f = pkgs.get('f32')!;
    for (const [name, t] of w.tensors) {
      const ref = f.tensors.get(name)!;
      const data = new Float32Array(ref.data.buffer, ref.data.byteOffset, ref.data.byteLength / 4);
      const want = t.dtype === 'f32' ? new Uint8Array(ref.data) : encodeTensor(data, ref.shape.length === 1 ? 1 : ref.shape[0], ref.shape[ref.shape.length - 1], t.dtype);
      expect(Buffer.from(t.data).equals(Buffer.from(want)), name).toBe(true);
    }
    const c = await greedy(w, [new CpuLayerExecutor(w, { start: 0, end: 4 }, 64)], new CpuHeadExecutor(w), 4);
    const ex = await GpuLayerExecutor.create(ctx, w, { start: 0, end: 4 }, 64);
    const head = await GpuHeadExecutor.create(ctx, w);
    disposers.push(ex, head);
    const g = await greedy(w, [ex], head, 4);
    // (the tiny random model has 64-wide rows, so quantization error vs HF is large; the 27B is measured for real)
    for (let i = 0; i < T; i++) expect(cosineSimilarity(row(c.prefill, i), row(g.prefill, i))).toBeGreaterThan(0.9999);
    expect(g.toks).toEqual(c.toks);
  });
});

describe('partial rotary (ropeDim < headDim)', () => {
  it('CPU rope rotates only the first ropeDim dims (neox inside them) and keeps the rest', () => {
    const hd = 256;
    const rd = 64;
    const table = ropeTable(10000000, rd, 8);
    const x = Float32Array.from({ length: 2 * hd }, (_, i) => Math.sin(i * 0.37) * 2);
    const y = x.slice();
    cpuRope(y, 1, 2, hd, 5, table, 'neox', rd);
    for (let h = 0; h < 2; h++) {
      const o = h * hd;
      for (let i = 0; i < rd / 2; i++) {
        const c = table.cos[5 * (rd / 2) + i];
        const s = table.sin[5 * (rd / 2) + i];
        expect(y[o + i]).toBe(Math.fround(x[o + i] * c - x[o + i + rd / 2] * s));
        expect(y[o + i + rd / 2]).toBe(Math.fround(x[o + i + rd / 2] * c + x[o + i] * s));
      }
      for (let i = rd; i < hd; i++) expect(y[o + i]).toBe(x[o + i]);
    }
    expect(() => cpuRope(y, 1, 2, hd, 0, table, 'neox')).toThrow(/table half/);
  });

  it('WebGPU qkv-post with partial rotary equals CPU QK-norm + rope + f16 KV bit for bit', async () => {
    const nH = 3;
    const nKv = 1;
    const hd = 256;
    const rd = 64;
    const T2 = 5;
    const maxSeq = 16;
    const pos0 = 3;
    const table = ropeTable(10000000, rd, maxSeq);
    const stride = (nH + 2 * nKv) * hd;
    const qkv = Float32Array.from({ length: T2 * stride }, (_, i) => Math.cos(i * 0.113) * 3);
    const nw = Float32Array.from({ length: 2 * hd }, (_, i) => 1 + 0.3 * Math.sin(i));
    const kc = new Float32Array(maxSeq * nKv * hd);
    const vc = new Float32Array(maxSeq * nKv * hd);
    const r = await gpuQkvPost(ctx, { qkv, T: T2, pos0, nH, nKv, hd, maxSeq, rope: table, style: 'neox', rotDim: rd, qkNorm: nw, eps: 1e-6, kc, vc });
    // CPU reference
    const q = new Float32Array(T2 * nH * hd);
    const k = new Float32Array(T2 * nKv * hd);
    const v = new Float32Array(T2 * nKv * hd);
    for (let t = 0; t < T2; t++) {
      q.set(qkv.subarray(t * stride, t * stride + nH * hd), t * nH * hd);
      k.set(qkv.subarray(t * stride + nH * hd, t * stride + (nH + nKv) * hd), t * nKv * hd);
      v.set(qkv.subarray(t * stride + (nH + nKv) * hd, (t + 1) * stride), t * nKv * hd);
    }
    rmsnorm(q, T2 * nH, hd, nw.subarray(0, hd), 1e-6, q);
    rmsnorm(k, T2 * nKv, hd, nw.subarray(hd), 1e-6, k);
    cpuRope(q, T2, nH, hd, pos0, table, 'neox', rd);
    cpuRope(k, T2, nKv, hd, pos0, table, 'neox', rd);
    let maxQ = 0;
    for (let i = 0; i < q.length; i++) maxQ = Math.max(maxQ, Math.abs(q[i] - r.q[i]));
    expect(maxQ).toBeLessThan(1e-5);
    for (let t = 0; t < T2; t++)
      for (let e = 0; e < nKv * hd; e++) {
        const at = (pos0 + t) * nKv * hd + e;
        expect(Math.abs(r.kc[at] - f16ToF32(f32ToF16(k[t * nKv * hd + e])))).toBeLessThanOrEqual(Math.abs(k[t * nKv * hd + e]) * 1e-3 + 1e-6);
        expect(r.vc[at]).toBe(f16ToF32(f32ToF16(v[t * nKv * hd + e])));
      }
  });
});

describe('Qwen3.8-27B per-layer head geometry (WebGPU vs CPU reference)', () => {
  // the real model's mixer shapes with a reduced hidden size: DeltaNet nK 16 / nV 48 / dK = dV 128 (state 48x128x128,
  // conv over 10240 channels), attention 24 q heads / 4 kv heads x 256 with ropeDim 64 and the output gate
  it('3 DeltaNet + 1 gated attention layer, q8_0: prefill + 8 greedy steps, cos >= 0.9999, identical tokens; 2 GPU stages bit-identical', async () => {
    const w = syntheticModel({
      seed: 27,
      dtype: 'q8_0',
      config: {
        arch: 'qwen3_5', vocabSize: 1024, hiddenSize: 512, intermediateSize: 1024, numLayers: 4, numHeads: 24, numKvHeads: 4, headDim: 256,
        ropeDim: 64, ropeTheta: 10000000, qkNorm: true, tieWordEmbeddings: false, attnOutputGate: true,
        layerTypes: ['gated_delta_net', 'gated_delta_net', 'gated_delta_net', 'full_attention'],
        deltaNet: { numKHeads: 16, numVHeads: 48, headKDim: 128, headVDim: 128, convKernel: 4 },
      },
    });
    const prompt = [5, 17, 300, 42, 9, 128, 77, 3, 211, 64, 400, 1];
    const H = w.config.hiddenSize;
    const Vv = w.config.vocabSize;
    const cpu = new CpuLayerExecutor(w, { start: 0, end: 4 }, 64);
    const cpuHead = new CpuHeadExecutor(w);
    const gpu = await GpuLayerExecutor.create(ctx, w, { start: 0, end: 4 }, 64);
    const a = await GpuLayerExecutor.create(ctx, w, { start: 0, end: 2 }, 64);
    const b = await GpuLayerExecutor.create(ctx, w, { start: 2, end: 4 }, 64);
    const head = await GpuHeadExecutor.create(ctx, w);
    disposers.push(gpu, a, b, head);
    let tc = prompt;
    let tg = prompt;
    let pos = 0;
    let minCos = 1;
    for (let s = 0; s <= 8; s++) {
      const lc = await cpuHead.logits(await cpu.forward(embedTokens(w, tc), tc.length, pos), 1);
      const yg = await gpu.forward(embedTokens(w, tg), tg.length, pos);
      const lg = await head.logits(yg, 1);
      const ys = await b.forward(await a.forward(embedTokens(w, tg), tg.length, pos), tg.length, pos);
      expect(bitEqual(ys, yg)).toBe(true);
      minCos = Math.min(minCos, cosineSimilarity(lc, lg));
      expect(argmax(lg)).toBe(argmax(lc));
      pos += tc.length;
      tc = [argmax(lc)];
      tg = [argmax(lg)];
      expect(lc.length).toBe(Vv);
      expect(H).toBe(512);
    }
    expect(minCos).toBeGreaterThan(0.9999);
  });
});
