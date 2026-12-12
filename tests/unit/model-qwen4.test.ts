/**
 * qwen4_moe (Qwen4-MoE, e.g. huihui-ai/Huihui-Qwen4-35B-A3B-abliterated) end to end against HuggingFace
 * transformers 5.27: tests/fixtures/qwen4-tiny is a tiny random checkpoint with the real checkpoint's layout
 * (hyper-connections x4, per-layer n-gram embedding at layer 1 with a split table, 3:1 DeltaNet with sigmoid gate /
 * gated attention with a QSA indexer, fused 16-expert top-4 MoE + shared expert, partial rotary + M-RoPE,
 * vision + MTP to skip); golden.json holds HF float32 logits and HF's cached greedy continuation
 * (tools/make-qwen4-fixture.py).
 */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { convertHf } from '../../src/model/convert.js';
import { planQwen4Moe, qwen4NgramLayout } from '../../src/model/convert-qwen4.js';
import { fsSource, loadShards, readManifest, type PackageSource } from '../../src/model/package.js';
import { CpuHeadExecutor, CpuLayerExecutor } from '../../src/cpu/executor.js';
import { GpuHeadExecutor, GpuLayerExecutor } from '../../src/gpu/executor.js';
import { getGpuContext, type GpuContext } from '../../src/gpu/device.js';
import { embedTokens } from '../../src/core/embed.js';
import { argmax, bitEqual, cosineSimilarity } from '../../src/core/math.js';
import { ngramRowIds } from '../../src/model/ngram.js';
import { SafetensorsReader } from '../../src/model/safetensors.js';
import { encodeTensor } from '../../src/model/quant.js';
import type { WeightDType } from '../../src/model/config.js';
import type { LayerExecutor } from '../../src/core/executor.js';
import type { ModelWeights } from '../../src/model/weights.js';
import { makeTmp } from './model-io-helpers.js';

const FIX = join(__dirname, '..', 'fixtures', 'qwen4-tiny');
const golden = JSON.parse(readFileSync(join(FIX, 'golden.json'), 'utf8')) as { prompt: number[]; vocab: number; logits_f32_b64: string; greedy: number[] };
const GOLD = new Float32Array(new Uint8Array(Buffer.from(golden.logits_f32_b64, 'base64')).buffer);
const V = golden.vocab;
const T = golden.prompt.length;
const MAXSEQ = 64;

const row = (a: Float32Array, i: number) => a.subarray(i * V, (i + 1) * V);

async function load(dir: string, src: PackageSource = fsSource(dir)): Promise<ModelWeights> {
  const m = await readManifest(src);
  return loadShards(src, m, m.shards.map((s) => s.id));
}

type Head = { logits(x: Float32Array, n: number): Promise<Float32Array> | Float32Array };

/** prefill the prompt, then greedy-decode `n` tokens one at a time through `stages` (token ids to every stage that asks) */
async function greedy(w: ModelWeights, stages: LayerExecutor[], head: Head, n: number): Promise<{ prefill: Float32Array; toks: number[] }> {
  const run = async (ids: number[], pos0: number) => {
    for (const s of stages) s.setTokenIds?.(ids, pos0);
    let y = embedTokens(w, ids);
    for (const s of stages) y = await s.forward(y, ids.length, pos0);
    return head.logits(y, ids.length);
  };
  const prefill = await run(golden.prompt, 0);
  const toks = [argmax(row(prefill, T - 1))];
  for (let s = 1; s < n; s++) toks.push(argmax(await run([toks[s - 1]], T + s - 1)));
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
const dirs = new Map<WeightDType, string>();
let warnings: string[] = [];
let ctx: GpuContext;
const disposers: { dispose(): void }[] = [];

beforeAll(async () => {
  tmp = await makeTmp('qwen4');
  for (const dtype of ['f32', 'q8_0', 'q4_0'] as WeightDType[]) {
    const r = await convertHf(FIX, join(tmp.dir, dtype), { dtype });
    if (dtype === 'f32') warnings = r.warnings ?? [];
    dirs.set(dtype, r.outDir);
    pkgs.set(dtype, await load(r.outDir));
  }
  ctx = await getGpuContext();
});
afterAll(async () => {
  disposers.forEach((d) => d.dispose());
  await tmp?.cleanup();
});

describe('qwen4_moe conversion (HF safetensors, real 35B-A3B layout)', () => {
  it('config: hyper-connections, PLE at layer 1, 16-expert top-4 MoE, sigmoid DeltaNet gate, context capped at the indexer budget', () => {
    const c = pkgs.get('f32')!.config;
    expect(c).toMatchObject({
      arch: 'qwen4_moe', hiddenSize: 64, numLayers: 4, numHeads: 2, numKvHeads: 1, headDim: 64, ropeDim: 16,
      attnOutputGate: true, tieWordEmbeddings: false, maxPositionEmbeddings: 64,
      layerTypes: ['gated_delta_net', 'gated_delta_net', 'gated_delta_net', 'full_attention'],
      deltaNet: { numKHeads: 2, numVHeads: 4, headKDim: 32, headVDim: 32, convKernel: 4, gateAct: 'sigmoid' },
      moe: { numExperts: 16, numExpertsPerTok: 4, expertIntermediateSize: 32, sharedExpertIntermediateSize: 32, sharedExpertGate: true, normTopkProb: true },
      hyper: { count: 4, lowRank: 32 },
      ple: { layer: 1, embedDim: 128, ngramSize: 3, headsPerNgram: 2, convKernel: 4, eosTokenId: 500, headVocabSizes: [53, 59, 61, 67], headOffsets: [0, 53, 112, 173], tableRows: 256 },
      eosTokenIds: [500, 502],
    });
    expect(warnings.some((w) => /skipped vision tower .*: 2 tensors/.test(w))).toBe(true);
    expect(warnings.some((w) => /skipped MTP head .*: 2 tensors/.test(w))).toBe(true);
    expect(warnings.some((w) => /skipped QSA indexer .*: 3 tensors/.test(w))).toBe(true);
    expect(warnings.some((w) => /skipped n-gram layout buffers .*: 3 tensors/.test(w))).toBe(true);
    const m = pkgs.get('f32')!;
    expect(m.tensors.get('layers.0.experts.gate')!.shape).toEqual([16 * 32, 64]);
    expect(m.tensors.get('layers.0.experts.down')!.shape).toEqual([16 * 64, 32]);
    expect(m.tensors.get('layers.1.ple.conv')!.shape).toEqual([256, 4]);
    expect(m.ngram!.rows).toBe(256);
  });

  it('the n-gram layout computed from the config equals the checkpoint buffers (also for the real 35B-A3B config)', async () => {
    // real Qwen4-35B-A3B: 16 heads, padded table 128 parts x 1,250,028 rows
    const real = qwen4NgramLayout({ ngram_size: 3, heads_per_ngram: 8, ngram_vocab_size_base: 10000000, make_ngram_vocab_size_divisible_by: 512, seed: 1234, vocab_size: 248320 }, 0);
    expect(real.sizes.length).toBe(16);
    expect(real.padded).toBe(128 * 1250028);
    // the tiny fixture's buffers are cross-checked by planQwen4Moe (it throws on a difference): tamper one
    const hf = JSON.parse(readFileSync(join(FIX, 'config.json'), 'utf8'));
    const lay = qwen4NgramLayout({ ...hf.text_config, seed: hf.text_config.seed ?? 1234 }, 0);
    const r = await SafetensorsReader.open(join(FIX, 'model.safetensors'));
    const shapes = new Map(r.names().map((n) => [n, { shape: r.info(n).shape, bytes: r.info(n).end - r.info(n).begin }]));
    await r.close();
    expect(() => planQwen4Moe(hf, shapes)).not.toThrow();
    const i64 = new Map<string, bigint[]>([['model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets', lay.offsets.map((v, k) => BigInt(v + (k === 2 ? 1 : 0)))]]);
    expect(() => planQwen4Moe(hf, shapes, undefined, i64)).toThrow(/ngram_heads_offsets = \[0,53,113,173\] differs/);
  });

  it('n-gram row ids: eos and the sequence start reset the context, exactly like HF _shift_right_ignore_eos', () => {
    const p = pkgs.get('f32')!.config.ple!;
    const ids = ngramRowIds(p, golden.prompt, 0, T);
    const heads = 4;
    // position 0: both previous tokens are "eos"; position 8 (after the eos at 7) too -> same 2-gram/3-gram mixes as for an eos history
    const eosHist = [500, 500, golden.prompt[0]];
    const ref0 = ngramRowIds(p, eosHist, 2, 1);
    expect([...ids.subarray(0, heads)]).toEqual([...ref0]);
    const ref8 = ngramRowIds(p, [500, 500, golden.prompt[8]], 2, 1);
    expect([...ids.subarray(8 * heads, 9 * heads)]).toEqual([...ref8]);
    // repeated bigram (42, 9 at 3-4 and 13-14): same 2-gram rows, different 3-gram rows (300 vs 1 before)
    expect([...ids.subarray(4 * heads, 4 * heads + 2)]).toEqual([...ids.subarray(14 * heads, 14 * heads + 2)]);
    expect([...ids.subarray(4 * heads + 2, 5 * heads)]).not.toEqual([...ids.subarray(14 * heads + 2, 15 * heads)]);
    for (const r of ids) expect(r >= 0 && r < p.tableRows).toBe(true);
  });
});

describe('qwen4_moe numerics vs HuggingFace transformers (float32 reference)', () => {
  it('CPU reference, f32 package: logits match HF (cos >= 0.99999, same argmax) and the cached greedy continuation is identical', async () => {
    const w = pkgs.get('f32')!;
    const r = await greedy(w, [new CpuLayerExecutor(w, { start: 0, end: 4 }, MAXSEQ)], new CpuHeadExecutor(w), golden.greedy.length);
    const cmp = compareToGolden(r.prefill);
    expect(cmp.flips).toBe(0);
    expect(cmp.minCos).toBeGreaterThan(0.99999);
    expect(r.toks).toEqual(golden.greedy);
  });

  it('CPU: stages [0,2) + [2,4) bit-identical to one stage; prefill == token-by-token; truncate + replay', async () => {
    const w = pkgs.get('f32')!;
    const one = await greedy(w, [new CpuLayerExecutor(w, { start: 0, end: 4 }, MAXSEQ)], new CpuHeadExecutor(w), 6);
    const two = await greedy(w, [new CpuLayerExecutor(w, { start: 0, end: 2 }, MAXSEQ), new CpuLayerExecutor(w, { start: 2, end: 4 }, MAXSEQ)], new CpuHeadExecutor(w), 6);
    expect(bitEqual(one.prefill, two.prefill)).toBe(true);
    expect(two.toks).toEqual(one.toks);
    // token by token
    const ex = new CpuLayerExecutor(w, { start: 0, end: 4 }, MAXSEQ);
    const head = new CpuHeadExecutor(w);
    for (let t = 0; t < T; t++) {
      ex.setTokenIds!([golden.prompt[t]], t);
      const l = await head.logits(await ex.forward(embedTokens(w, [golden.prompt[t]]), 1, t), 1);
      expect(cosineSimilarity(l, row(one.prefill, t))).toBeGreaterThan(0.999999);
      expect(argmax(l)).toBe(argmax(row(one.prefill, t)));
    }
    // a forward without token ids for its positions is refused (the PLE layer needs them)
    await expect(ex.forward(embedTokens(w, [1]), 1, T)).rejects.toThrow(/token ids/);
  });

  it('PLE layer refuses to run without the n-gram table', async () => {
    const w = pkgs.get('f32')!;
    expect(() => new CpuLayerExecutor({ ...w, ngram: undefined }, { start: 0, end: 2 }, MAXSEQ)).toThrow(/n-gram embedding table/);
    expect(() => new CpuLayerExecutor({ ...w, ngram: undefined }, { start: 2, end: 4 }, MAXSEQ)).not.toThrow();
  });

  it('n-gram table pages are verified: a corrupted page is detected when read', async () => {
    const dir = dirs.get('f32')!;
    const inner = fsSource(dir);
    const bad: PackageSource = {
      readFile: (p) => inner.readFile(p),
      async readRange(p, o, l) {
        const b = await inner.readRange!(p, o, l);
        if (p === 'ngram.bin') b[0] ^= 1;
        return b;
      },
    };
    const w = await load(dir, bad);
    await expect(w.ngram!.read([0])).rejects.toThrow(/SHA-256 mismatch/);
    // rows of other pages still read
    const good = await load(dir);
    const a = await good.ngram!.read([255]);
    expect(a.length).toBe(32);
  });

  it.each<WeightDType>(['q8_0', 'q4_0'])('%s package: streamed conversion == in-memory quantization of the f32 package; CPU greedy runs', async (dtype) => {
    const w = pkgs.get(dtype)!;
    const f = pkgs.get('f32')!;
    for (const [name, t] of w.tensors) {
      const ref = f.tensors.get(name)!;
      const data = new Float32Array(ref.data.buffer, ref.data.byteOffset, ref.data.byteLength / 4);
      const want = t.dtype === 'f32' ? new Uint8Array(ref.data) : encodeTensor(data, ref.shape.length === 1 ? 1 : ref.shape[0], ref.shape[ref.shape.length - 1], t.dtype);
      expect(Buffer.from(t.data).equals(Buffer.from(want)), name).toBe(true);
    }
    // routing / mixing matrices stay q8_0 in a q4_0 package
    if (dtype === 'q4_0') {
      expect(w.tensors.get('layers.0.router')!.dtype).toBe('q8_0');
      expect(w.tensors.get('layers.0.hc_attn.down')!.dtype).toBe('q8_0');
      expect(w.tensors.get('layers.0.experts.gate')!.dtype).toBe('q4_0');
    }
    const c = await greedy(w, [new CpuLayerExecutor(w, { start: 0, end: 4 }, MAXSEQ)], new CpuHeadExecutor(w), 4);
    expect(c.toks.length).toBe(4);
    if (ctx) {
      const ex = await GpuLayerExecutor.create(ctx, w, { start: 0, end: 4 }, MAXSEQ);
      const head = await GpuHeadExecutor.create(ctx, w);
      disposers.push(ex, head);
      const g = await greedy(w, [ex], head, 4);
      for (let i = 0; i < T; i++) expect(cosineSimilarity(row(c.prefill, i), row(g.prefill, i))).toBeGreaterThan(0.9999);
      expect(g.toks).toEqual(c.toks);
    }
  });

  it('WebGPU, f32 package: logits match HF and the CPU reference, greedy continuation identical, split stages bit-identical', async () => {
    const w = pkgs.get('f32')!;
    const ex = await GpuLayerExecutor.create(ctx, w, { start: 0, end: 4 }, MAXSEQ);
    const head = await GpuHeadExecutor.create(ctx, w);
    disposers.push(ex, head);
    const r = await greedy(w, [ex], head, golden.greedy.length);
    const cmp = compareToGolden(r.prefill);
    expect(cmp.flips).toBe(0);
    expect(cmp.minCos).toBeGreaterThan(0.9999);
    expect(r.toks).toEqual(golden.greedy);
    const a = await GpuLayerExecutor.create(ctx, w, { start: 0, end: 2 }, MAXSEQ);
    const b = await GpuLayerExecutor.create(ctx, w, { start: 2, end: 4 }, MAXSEQ);
    disposers.push(a, b);
    const split = await greedy(w, [a, b], head, golden.greedy.length);
    expect(bitEqual(split.prefill, r.prefill)).toBe(true);
  });
});

describe('qwen4_moe real dimensions (hidden 2048, 4 copies, low rank 256, PLE 16 heads x 128, DeltaNet 16/32 x 128)', () => {
  it('WebGPU == CPU reference on random q4_0/q8_0 weights (cos >= 0.9999 per row, same argmax), split stages bit-identical', async () => {
    const { Rng } = await import('../../src/model/synthetic.js');
    const { canonicalOrder } = await import('../../src/model/gguf.js');
    const { expectedShape, isF32Tensor, prefersQ8, validateConfig } = await import('../../src/model/config.js');
    const { memoryNgramTable } = await import('../../src/model/ngram.js');
    const cfg: import('../../src/model/config.js').ModelConfig = {
      arch: 'qwen4_moe', vocabSize: 512, hiddenSize: 2048, intermediateSize: 512, numLayers: 2, numHeads: 16, numKvHeads: 2,
      headDim: 256, ropeDim: 64, rmsNormEps: 1e-6, ropeTheta: 1e7, ropeStyle: 'neox', qkNorm: true, tieWordEmbeddings: false,
      maxPositionEmbeddings: 64, eosTokenIds: [500], layerTypes: ['gated_delta_net', 'gated_delta_net'], attnOutputGate: true,
      deltaNet: { numKHeads: 16, numVHeads: 32, headKDim: 128, headVDim: 128, convKernel: 4, gateAct: 'sigmoid' },
      moe: { numExperts: 8, numExpertsPerTok: 4, expertIntermediateSize: 512, sharedExpertIntermediateSize: 512, sharedExpertGate: true, normTopkProb: true },
      hyper: { count: 4, lowRank: 256 },
      ple: {
        layer: 1, embedDim: 2048, ngramSize: 3, headsPerNgram: 8, convKernel: 4, eosTokenId: 500,
        headVocabSizes: Array.from({ length: 16 }, (_, k) => 61 + 2 * k), headOffsets: [], multipliers: ['104729', '1299709', '15485863'], tableRows: 0,
      },
    };
    let off = 0;
    for (const v of cfg.ple!.headVocabSizes) {
      cfg.ple!.headOffsets.push(off);
      off += v;
    }
    cfg.ple!.tableRows = off;
    validateConfig(cfg);
    const rng = new Rng(99);
    const rand = (n: number, std: number) => Float32Array.from({ length: n }, () => std * rng.normal());
    const tensors = new Map<string, import('../../src/model/weights.js').WeightTensor>();
    for (const name of canonicalOrder(cfg)) {
      const shape = expectedShape(cfg, name);
      const rows = shape.length === 1 ? 1 : shape[0];
      const cols = shape[shape.length - 1];
      const f32 = shape.length === 1 || isF32Tensor(name);
      let v: Float32Array;
      if (/norm$/.test(name)) v = Float32Array.from({ length: rows * cols }, () => 1 + 0.1 * rng.normal());
      else if (name.endsWith('a_log')) v = Float32Array.from({ length: cols }, () => Math.log(0.05 + 0.45 * rng.next()));
      else if (name === 'embed') v = rand(rows * cols, 1);
      else v = rand(rows * cols, (f32 && /conv$/.test(name) ? 0.5 : 1) / Math.sqrt(cols));
      const dtype = f32 ? 'f32' : prefersQ8(name) ? 'q8_0' : 'q4_0';
      tensors.set(name, { name, dtype, shape, data: encodeTensor(v, rows, cols, dtype) });
    }
    const table = encodeTensor(rand(cfg.ple!.tableRows * 128, 1), cfg.ple!.tableRows, 128, 'q4_0');
    const w: ModelWeights = { config: cfg, tensors, ngram: memoryNgramTable(table, 'q4_0', cfg.ple!.tableRows, 128) };
    const prompt = [5, 17, 300, 42, 9, 128, 77, 500, 3, 211, 64, 400, 42, 9, 17, 300, 7, 8, 9, 10];
    const run = async (stages: LayerExecutor[], head: Head) => {
      const out: Float32Array[] = [];
      const step = async (ids: number[], pos0: number) => {
        for (const s of stages) s.setTokenIds?.(ids, pos0);
        let y = embedTokens(w, ids);
        for (const s of stages) y = await s.forward(y, ids.length, pos0);
        return head.logits(y, ids.length);
      };
      out.push(await step(prompt.slice(0, 16), 0));
      for (let t = 16; t < prompt.length; t++) out.push(await step([prompt[t]], t));
      const all = new Float32Array(prompt.length * 512);
      let o = 0;
      for (const a of out) {
        all.set(a, o);
        o += a.length;
      }
      return all;
    };
    const cpu = await run([new CpuLayerExecutor(w, { start: 0, end: 2 }, MAXSEQ)], new CpuHeadExecutor(w));
    const ex = await GpuLayerExecutor.create(ctx, w, { start: 0, end: 2 }, MAXSEQ, { chunk: 8 });
    const head = await GpuHeadExecutor.create(ctx, w);
    disposers.push(ex, head);
    const gpu = await run([ex], head);
    for (let t = 0; t < prompt.length; t++) {
      const a = cpu.subarray(t * 512, (t + 1) * 512);
      const b = gpu.subarray(t * 512, (t + 1) * 512);
      expect(cosineSimilarity(a, b), `row ${t}`).toBeGreaterThan(0.9999);
      expect(argmax(b), `row ${t}`).toBe(argmax(a));
    }
    const a = await GpuLayerExecutor.create(ctx, w, { start: 0, end: 1 }, MAXSEQ, { chunk: 8 });
    const b = await GpuLayerExecutor.create(ctx, w, { start: 1, end: 2 }, MAXSEQ, { chunk: 8 });
    disposers.push(a, b);
    expect(bitEqual(await run([a, b], head), gpu)).toBe(true);
  }, 300000);
});
