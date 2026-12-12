/**
 * Looped transformer (Nanbeige4.3-3B: 22 stored blocks run twice, the final norm applied after every loop) end to end:
 *
 *  - converter (HF safetensors, model_type nanbeige) -> package with one shard per PHYSICAL layer, config.loop,
 *    `layers.{P-1}.loop_norm` (copy of model.norm), clear rejections of everything the engine cannot run;
 *  - numerics vs HuggingFace transformers (the real modeling_nanbeige.py, use_cache=False so that every loop has its own
 *    attention state; tools/make-nanbeige-fixture.py): CPU cos > 0.99999 + identical greedy tokens, WebGPU cos > 0.9999;
 *  - the semantics proved independently of HF: a looped executor == two plain (non-looped) executors over the same weights
 *    with the norm applied by hand between them, bit for bit (CPU and WebGPU), with and without the loop norm;
 *  - prefill == step-by-step decode bit-identical; stage splits inside / across a loop / holding both copies of one physical
 *    layer are bit-identical to one stage; weights of a physical layer are uploaded once;
 *  - KV export/import, truncate and speculative-decoding rollback on stages holding looped layers.
 */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { convertHf, isNanbeige, planNanbeige } from '../../src/model/convert.js';
import { fsSource, loadShards, readManifest, shardIdsFor, validateManifest } from '../../src/model/package.js';
import { SafetensorsReader } from '../../src/model/safetensors.js';
import { endsLoop, expectedShape, layerTensorNames, numPhysicalLayers, physicalLayer, physicalLayersOf, validateConfig, type ModelConfig, type WeightDType } from '../../src/model/config.js';
import { stageStateBytes, type HeadExecutor, type LayerExecutor } from '../../src/core/executor.js';
import { CpuHeadExecutor, CpuLayerExecutor } from '../../src/cpu/executor.js';
import { GpuHeadExecutor, GpuLayerExecutor } from '../../src/gpu/executor.js';
import { getGpuContext, type GpuContext } from '../../src/gpu/device.js';
import { rmsnorm } from '../../src/cpu/kernels.js';
import { embedTokens } from '../../src/core/embed.js';
import { argmax, bitEqual, cosineSimilarity } from '../../src/core/math.js';
import { f32Vector, type ModelWeights } from '../../src/model/weights.js';
import { syntheticModel } from '../../src/model/synthetic.js';
import { LocalSegment, Pipeline, type Segment } from '../../src/engine/pipeline.js';
import { OracleDrafter } from '../../src/engine/draft.js';
import { decodeKvPayload, encodeKvPayload } from '../../src/protocol/kv.js';
import { makeTmp } from './model-io-helpers.js';

const FIX = join(__dirname, '..', 'fixtures', 'nanbeige-tiny');
const golden = JSON.parse(readFileSync(join(FIX, 'golden.json'), 'utf8')) as {
  prompt: number[];
  vocab: number;
  logits_f32_b64: string;
  full_logits_f32_b64: string;
  full_len: number;
  greedy: number[];
  one_loop_cos_distance: number;
};
const f32b64 = (s: string) => new Float32Array(new Uint8Array(Buffer.from(s, 'base64')).buffer);
const GOLD = f32b64(golden.logits_f32_b64);
const FULL = f32b64(golden.full_logits_f32_b64);
const V = golden.vocab;
const T = golden.prompt.length;
const SEQ = [...golden.prompt, ...golden.greedy]; // the teacher-forced sequence (greedy continuation of HF)
const MAXSEQ = 64;

const row = (a: Float32Array, i: number) => a.subarray(i * V, (i + 1) * V);

async function load(dir: string): Promise<ModelWeights> {
  const src = fsSource(dir);
  const m = await readManifest(src);
  return loadShards(src, m, m.shards.map((s) => s.id));
}

type Head = Pick<HeadExecutor, 'logits'>;

/** run `tokens` from `pos0` through the stages, return the logits rows */
async function run(w: ModelWeights, stages: LayerExecutor[], head: Head, tokens: number[], pos0: number): Promise<Float32Array> {
  let y = embedTokens(w, tokens);
  for (const s of stages) y = await s.forward(y, tokens.length, pos0);
  return head.logits(y, tokens.length);
}

/** prefill the prompt, then greedy-decode `n` tokens one at a time */
async function greedy(w: ModelWeights, stages: LayerExecutor[], head: Head, n: number): Promise<{ prefill: Float32Array; toks: number[] }> {
  const prefill = await run(w, stages, head, golden.prompt, 0);
  const toks = [argmax(row(prefill, T - 1))];
  for (let s = 1; s < n; s++) toks.push(argmax(await run(w, stages, head, [toks[s - 1]], T + s - 1)));
  return { prefill, toks };
}

function compare(logits: Float32Array, gold: Float32Array, rows: number): { minCos: number; maxAbs: number; flips: number } {
  let minCos = 1;
  let maxAbs = 0;
  let flips = 0;
  for (let i = 0; i < rows; i++) {
    const a = row(logits, i);
    const g = row(gold, i);
    minCos = Math.min(minCos, cosineSimilarity(a, g));
    for (let j = 0; j < V; j++) maxAbs = Math.max(maxAbs, Math.abs(a[j] - g[j]));
    if (argmax(a) !== argmax(g)) flips++;
  }
  return { minCos, maxAbs, flips };
}

let tmp: { dir: string; cleanup: () => Promise<void> };
const pkgs = new Map<WeightDType, ModelWeights>();
let notes: string[] = [];
let ctx: GpuContext;
const disposers: { dispose(): void }[] = [];
const track = <E extends { dispose(): void }>(e: E): E => {
  disposers.push(e);
  return e;
};

beforeAll(async () => {
  tmp = await makeTmp('nanbeige');
  for (const dtype of ['f32', 'q8_0', 'q4_0'] as WeightDType[]) {
    const r = await convertHf(FIX, join(tmp.dir, dtype), { dtype });
    if (dtype === 'f32') notes = r.warnings ?? [];
    pkgs.set(dtype, await load(r.outDir));
  }
  ctx = await getGpuContext();
});
afterAll(async () => {
  disposers.forEach((d) => d.dispose());
  await tmp?.cleanup();
});

describe('looped model helpers (config.ts)', () => {
  const cfg = syntheticModel({ preset: 'looped' }).config;

  it('logical -> physical layer mapping, loop boundaries, shard ids', () => {
    expect(cfg.numLayers).toBe(6);
    expect(numPhysicalLayers(cfg)).toBe(3);
    expect([0, 1, 2, 3, 4, 5].map((l) => physicalLayer(cfg, l))).toEqual([0, 1, 2, 0, 1, 2]);
    expect([0, 1, 2, 3, 4, 5].map((l) => endsLoop(cfg, l))).toEqual([false, false, true, false, false, false]); // the last loop ends in the head
    expect(physicalLayersOf(cfg, 1, 5)).toEqual([1, 2, 0]);
    expect(physicalLayersOf(cfg, 0, 3)).toEqual([0, 1, 2]);
    // non-looped models: identity, no loop norm
    const plain = syntheticModel().config;
    expect(physicalLayer(plain, 4)).toBe(4);
    expect(endsLoop(plain, 2)).toBe(false);
    expect(layerTensorNames(cfg, 2)).toContain('layers.2.loop_norm');
    expect(layerTensorNames(cfg, 1)).not.toContain('layers.1.loop_norm');
    expect(expectedShape(cfg, 'layers.2.loop_norm')).toEqual([cfg.hiddenSize]);
    expect(() => expectedShape(cfg, 'layers.1.loop_norm')).toThrow(/no loop norm/);
  });

  it('validateConfig: loop consistency', () => {
    const bad = (loop: unknown, extra: Partial<ModelConfig> = {}) => () => validateConfig({ ...cfg, loop, ...extra } as ModelConfig);
    expect(bad({ numLoops: 2, physicalLayers: 3, normBetweenLoops: true })).not.toThrow();
    expect(bad({ numLoops: 2, physicalLayers: 4, normBetweenLoops: true })).toThrow(/numLayers is the logical layer count/);
    expect(bad({ numLoops: 0, physicalLayers: 3, normBetweenLoops: true })).toThrow(/numLoops/);
    expect(bad({ numLoops: 2.5, physicalLayers: 3, normBetweenLoops: true })).toThrow(/numLoops/);
    expect(bad({ numLoops: 2, physicalLayers: 3, normBetweenLoops: 1 })).toThrow(/normBetweenLoops/);
    expect(bad({ numLoops: 2, physicalLayers: 3, normBetweenLoops: true }, { moe: { numExperts: 2, numExpertsPerTok: 1, expertIntermediateSize: 32, sharedExpertIntermediateSize: 0, sharedExpertGate: false, normTopkProb: true } })).toThrow(/cannot be combined/);
  });

  it('stage state: one KV cache per LOGICAL layer', () => {
    const per = stageStateBytes(cfg, { start: 0, end: 1 }, 100);
    expect(stageStateBytes(cfg, { start: 0, end: 6 }, 100)).toBe(6 * per);
    expect(stageStateBytes(cfg, { start: 1, end: 5 }, 100)).toBe(4 * per);
  });
});

describe('nanbeige conversion (HF safetensors, real checkpoint layout)', () => {
  it('config: loop 3 stored x 2, logical numLayers 6, untied head, no QK-norm, eos/bos from the checkpoint', () => {
    expect(pkgs.get('f32')!.config).toMatchObject({
      arch: 'nanbeige', hiddenSize: 64, numLayers: 6, numHeads: 4, numKvHeads: 2, headDim: 16, intermediateSize: 128, vocabSize: 512,
      ropeTheta: 120000000, ropeStyle: 'neox', qkNorm: false, tieWordEmbeddings: false, rmsNormEps: 1e-5,
      loop: { numLoops: 2, physicalLayers: 3, normBetweenLoops: true }, eosTokenIds: [501], bosTokenId: 500,
    });
    expect(notes.some((n) => /looped: 3 stored blocks x 2 loops = 6 logical layers; model\.norm applied after every loop/.test(n))).toBe(true);
  });

  it('package: one shard per PHYSICAL layer, loop_norm only on the last one and equal to final_norm', async () => {
    const src = fsSource(join(tmp.dir, 'f32'));
    const m = await readManifest(src);
    expect(m.shards.map((s) => s.id)).toEqual(['embed', 'layer.0', 'layer.1', 'layer.2', 'head']);
    const names = (id: string) => m.shards.find((s) => s.id === id)!.tensors.map((t) => t.name);
    expect(names('layer.2')).toContain('layers.2.loop_norm');
    expect(names('layer.0').some((n) => n.endsWith('loop_norm'))).toBe(false);
    expect(names('layer.1').some((n) => n.endsWith('loop_norm'))).toBe(false);
    const w = pkgs.get('f32')!;
    expect(Buffer.from(w.tensors.get('layers.2.loop_norm')!.data).equals(Buffer.from(w.tensors.get('final_norm')!.data))).toBe(true);
    // shardIdsFor takes LOGICAL ranges: unique physical shards, ascending
    expect(shardIdsFor(m, { layers: { start: 0, end: 6 } })).toEqual(['layer.0', 'layer.1', 'layer.2']);
    expect(shardIdsFor(m, { layers: { start: 1, end: 5 } })).toEqual(['layer.0', 'layer.1', 'layer.2']);
    expect(shardIdsFor(m, { layers: { start: 3, end: 5 } })).toEqual(['layer.0', 'layer.1']);
    expect(shardIdsFor(m, { layers: { start: 4, end: 5 }, head: true })).toEqual(['layer.1', 'head']);
    expect(() => shardIdsFor(m, { layers: { start: 0, end: 7 } })).toThrow(/bad layer range/);
    // a manifest that lacks a physical layer shard is rejected; one with a shard for a logical-only index is too
    expect(() => validateManifest({ ...m, shards: m.shards.filter((s) => s.id !== 'layer.1'), totalBytes: m.totalBytes - m.shards.find((s) => s.id === 'layer.1')!.bytes })).toThrow(/missing shard layer\.1/);
    const extra = { ...m.shards[2], id: 'layer.5', layer: 5, file: 'layer-005.nmw' };
    expect(() => validateManifest({ ...m, shards: [...m.shards, extra], totalBytes: m.totalBytes + extra.bytes })).toThrow(/bad layer/);
  });

  it('planNanbeige: rejects what the engine cannot run, with the reason', async () => {
    const hf = JSON.parse(readFileSync(join(FIX, 'config.json'), 'utf8'));
    const r = await SafetensorsReader.open(join(FIX, 'model.safetensors'));
    const tensors = new Map<string, { shape: number[]; bytes: number }>();
    for (const n of r.names()) {
      const i = r.info(n);
      tensors.set(n, { shape: i.shape, bytes: i.end - i.begin });
    }
    await r.close();
    expect(isNanbeige(hf)).toBe(true);
    expect(planNanbeige(hf, tensors).config.loop).toEqual({ numLoops: 2, physicalLayers: 3, normBetweenLoops: true });
    expect(() => planNanbeige({ ...hf, rope_scaling: { type: 'linear', factor: 2.0 } }, tensors)).toThrow(/rope_scaling .* unsupported/);
    expect(() => planNanbeige({ ...hf, attention_bias: true }, tensors)).toThrow(/attention_bias=true is unsupported/);
    expect(() => planNanbeige({ ...hf, mlp_bias: true }, tensors)).toThrow(/mlp_bias/);
    expect(() => planNanbeige({ ...hf, hidden_act: 'gelu' }, tensors)).toThrow(/hidden_act "gelu"/);
    expect(() => planNanbeige({ ...hf, partial_rotary_factor: 0.5 }, tensors)).toThrow(/partial_rotary_factor 0\.5/);
    expect(() => planNanbeige({ ...hf, num_loops: 0 }, tensors)).toThrow(/num_loops=0 must be an integer >= 1/);
    expect(() => planNanbeige({ ...hf, num_loops: 1.5 }, tensors)).toThrow(/num_loops/);
    const missing = new Map(tensors);
    missing.delete('model.layers.1.mlp.up_proj.weight');
    missing.set('model.layers.0.self_attn.q_proj.bias', { shape: [64], bytes: 0 });
    expect(() => planNanbeige(hf, missing)).toThrow(/cannot convert:[\s\S]*layers\.1\.mlp\.up_proj\.weight not found[\s\S]*unexpected tensor model\.layers\.0\.self_attn\.q_proj\.bias/);
    // loop_loss_weights non-empty: num_loops = len + 1 (HF _get_num_loops)
    expect(planNanbeige({ ...hf, loop_loss_weights: [0.5, 0.5, 1.0], num_loops: 2 }, tensors).config.loop).toMatchObject({ numLoops: 4, physicalLayers: 3 });
    // skip_loop_final_norm: no norm between the loops, no loop_norm tensor
    const skip = planNanbeige({ ...hf, skip_loop_final_norm: true }, tensors);
    expect(skip.config.loop).toEqual({ numLoops: 2, physicalLayers: 3, normBetweenLoops: false });
    expect(skip.recipes.some((x) => x.canonical.endsWith('loop_norm'))).toBe(false);
    expect(planNanbeige(hf, tensors).recipes.filter((x) => x.canonical.endsWith('loop_norm')).map((x) => x.source)).toEqual(['model.norm.weight']);
    // one loop: nothing to store either
    expect(planNanbeige({ ...hf, num_loops: 1 }, tensors).recipes.some((x) => x.canonical.endsWith('loop_norm'))).toBe(false);
  });
});

describe('numerics vs HuggingFace transformers (real modeling_nanbeige.py, float32, use_cache=False)', () => {
  it('the fixture exercises the loop (one loop alone is far from the two-loop logits)', () => {
    expect(golden.one_loop_cos_distance).toBeGreaterThan(0.05);
  });

  it('CPU reference, f32 package: prompt logits match HF (cos >= 0.99999, same argmax), greedy continuation identical', async () => {
    const w = pkgs.get('f32')!;
    const ex = new CpuLayerExecutor(w, { start: 0, end: 6 }, MAXSEQ);
    const head = new CpuHeadExecutor(w);
    const r = await greedy(w, [ex], head, golden.greedy.length);
    const cmp = compare(r.prefill, GOLD, T);
    console.log(`[nanbeige CPU vs HF] prompt logits: min cos ${cmp.minCos}, max |dlogit| ${cmp.maxAbs.toExponential(2)}; greedy ${r.toks.length} tokens equal`);
    expect(cmp.flips).toBe(0);
    expect(cmp.minCos).toBeGreaterThan(0.99999);
    expect(cmp.maxAbs).toBeLessThan(6e-3); // (logits span ~±30; the engine stores K/V as f16, HF keeps f32)
    expect(r.toks).toEqual(golden.greedy);
  });

  it('CPU: incremental decode (KV caches of both loops) reproduces HF teacher-forced logits at every position', async () => {
    const w = pkgs.get('f32')!;
    const ex = new CpuLayerExecutor(w, { start: 0, end: 6 }, MAXSEQ);
    const head = new CpuHeadExecutor(w);
    const rows: Float32Array[] = [];
    for (let p = 0; p < golden.full_len; p++) rows.push(await run(w, [ex], head, [SEQ[p]], p));
    let minCos = 1;
    for (let p = 0; p < golden.full_len; p++) minCos = Math.min(minCos, cosineSimilarity(rows[p], row(FULL, p)));
    console.log(`[nanbeige CPU decode vs HF] ${golden.full_len} positions one token at a time: min cos ${minCos}`);
    expect(minCos).toBeGreaterThan(0.99999);
  });

  it('WebGPU, f32 package: logits match HF and the CPU reference, greedy continuation identical', async () => {
    const w = pkgs.get('f32')!;
    const ex = track(await GpuLayerExecutor.create(ctx, w, { start: 0, end: 6 }, MAXSEQ));
    const head = track(await GpuHeadExecutor.create(ctx, w));
    const r = await greedy(w, [ex], head, golden.greedy.length);
    const cmp = compare(r.prefill, GOLD, T);
    const cpu = await run(w, [new CpuLayerExecutor(w, { start: 0, end: 6 }, MAXSEQ)], new CpuHeadExecutor(w), golden.prompt, 0);
    let cpuCos = 1;
    for (let i = 0; i < T; i++) cpuCos = Math.min(cpuCos, cosineSimilarity(row(r.prefill, i), row(cpu, i)));
    console.log(`[nanbeige WebGPU vs HF] min cos ${cmp.minCos}, max |dlogit| ${cmp.maxAbs.toExponential(2)}; vs CPU min cos ${cpuCos}`);
    expect(cmp.flips).toBe(0);
    expect(cmp.minCos).toBeGreaterThan(0.9999);
    expect(cpuCos).toBeGreaterThan(0.99999);
    expect(r.toks).toEqual(golden.greedy);
  });

  it.each<WeightDType>(['q8_0', 'q4_0'])('%s package: CPU ~ WebGPU (same tokens, cos > 0.9999)', async (dtype) => {
    const w = pkgs.get(dtype)!;
    const c = await greedy(w, [new CpuLayerExecutor(w, { start: 0, end: 6 }, MAXSEQ)], new CpuHeadExecutor(w), 6);
    const ex = track(await GpuLayerExecutor.create(ctx, w, { start: 0, end: 6 }, MAXSEQ));
    const head = track(await GpuHeadExecutor.create(ctx, w));
    const g = await greedy(w, [ex], head, 6);
    for (let i = 0; i < T; i++) expect(cosineSimilarity(row(c.prefill, i), row(g.prefill, i))).toBeGreaterThan(0.9999);
    expect(g.toks).toEqual(c.toks);
  });
});

/** a non-looped view of the same tensors: 3 plain layers (what one loop is) */
function plainView(w: ModelWeights): ModelWeights {
  const { loop: _loop, ...rest } = w.config;
  return { config: { ...rest, numLayers: w.config.loop!.physicalLayers }, tensors: w.tensors };
}

describe('semantics, independent of HF: looped == plain blocks run twice with the norm applied by hand', () => {
  // CPU: the hand-applied norm is the same kernel -> bit-identical. WebGPU: the looped stage normalizes with the WGSL rmsnorm
  // while the hand-made reference normalizes on the CPU: equal up to f32 rounding of that one kernel.
  const same = (backend: 'cpu' | 'webgpu', a: Float32Array, b: Float32Array, what: string) => {
    if (backend === 'cpu') expect(bitEqual(a, b), what).toBe(true);
    else {
      expect(cosineSimilarity(a, b), what).toBeGreaterThan(0.9999999);
      let m = 0;
      for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]) / (1 + Math.abs(b[i])));
      expect(m, what).toBeLessThan(2e-3); // (a last-bit difference of the norm can flip an f16 KV rounding downstream)
    }
  };
  /** loop 0 through a plain executor, then norm (or not), loop 1 through a second plain executor (own KV) */
  async function manual(w: ModelWeights, mk: unknown, tokens: number[], pos0: number, state: { a: LayerExecutor; b: LayerExecutor }, norm: boolean): Promise<Float32Array> {
    const H = w.config.hiddenSize;
    let x = embedTokens(w, tokens);
    x = await state.a.forward(x, tokens.length, pos0);
    if (norm) x = rmsnorm(x, tokens.length, H, f32Vector(w.tensors.get('layers.2.loop_norm')!), w.config.rmsNormEps);
    return state.b.forward(x, tokens.length, pos0);
  }

  for (const backend of ['cpu', 'webgpu'] as const) {
    for (const skip of [false, true]) {
      it(`${backend}, ${skip ? 'skip_loop_final_norm (no norm between loops)' : 'norm between loops'}: ${backend === 'cpu' ? 'bit-identical' : 'equal to f32 rounding'}, prefill and decode`, async () => {
        const base = syntheticModel({ preset: 'looped', seed: 21 });
        const w: ModelWeights = skip ? { config: { ...base.config, loop: { ...base.config.loop!, normBetweenLoops: false } }, tensors: new Map([...base.tensors].filter(([k]) => k !== 'layers.2.loop_norm')) } : base;
        const pw = plainView(w);
        const mk = async (ww: ModelWeights, range: { start: number; end: number }): Promise<LayerExecutor> =>
          track(backend === 'cpu' ? new CpuLayerExecutor(ww, range, 64) : await GpuLayerExecutor.create(ctx, ww, range, 64));
        const looped = await mk(w, { start: 0, end: 6 });
        const state = { a: await mk(pw, { start: 0, end: 3 }), b: await mk(pw, { start: 0, end: 3 }) };
        const toks = [11, 205, 37, 480, 3, 99, 150, 7, 64, 321];
        const norm = !skip;
        const H = w.config.hiddenSize;
        const pre = await looped.forward(embedTokens(w, toks), toks.length, 0);
        const man = await manual(w, mk, toks, 0, state, norm);
        same(backend, pre, man, 'prefill');
        for (let p = 0; p < 4; p++) {
          const t = [(p * 53 + 9) % 512];
          const a = await looped.forward(embedTokens(w, t), 1, toks.length + p);
          const b = await manual(w, mk, t, toks.length + p, state, norm);
          same(backend, a, b, `decode step ${p}`);
        }
        expect(looped.length).toBe(toks.length + 4);
        // the norm is not a no-op: the two variants really differ
        const other = await (async () => {
          const o: ModelWeights = skip ? base : { config: { ...base.config, loop: { ...base.config.loop!, normBetweenLoops: false } }, tensors: base.tensors };
          const e = await mk(o, { start: 0, end: 6 });
          return e.forward(embedTokens(o, toks), toks.length, 0);
        })();
        expect(bitEqual(pre, other)).toBe(false);
        expect(pre.length).toBe(toks.length * H);
      });
    }
  }
});

describe('prefill == decode, stage splits, shared physical weights', () => {
  const toks = [11, 205, 37, 480, 3, 99, 150, 7, 64, 321, 18, 2];
  const w = syntheticModel({ preset: 'looped', seed: 5 });

  for (const backend of ['cpu', 'webgpu'] as const) {
    const mk = async (range: { start: number; end: number }, chunk?: number): Promise<LayerExecutor> =>
      track(backend === 'cpu' ? new CpuLayerExecutor(w, range, 64) : await GpuLayerExecutor.create(ctx, w, range, 64, chunk ? { chunk } : {}));

    it(`${backend}: one-shot prefill == chunked prefill == token-by-token decode (bit-identical)`, async () => {
      const x = embedTokens(w, toks);
      const H = w.config.hiddenSize;
      const ref = await (await mk({ start: 0, end: 6 })).forward(x, toks.length, 0);
      const step = await mk({ start: 0, end: 6 });
      const rows: Float32Array[] = [];
      for (let i = 0; i < toks.length; i++) rows.push(await step.forward(x.subarray(i * H, (i + 1) * H), 1, i));
      expect(bitEqual(Float32Array.from(rows.flatMap((r) => [...r])), ref)).toBe(true);
      const chunks = await mk({ start: 0, end: 6 });
      const parts: number[] = [];
      for (const [a, b] of [[0, 3], [3, 7], [7, 12]]) parts.push(...(await chunks.forward(x.subarray(a * H, b * H), b - a, a)));
      expect(bitEqual(Float32Array.from(parts), ref)).toBe(true);
      if (backend === 'webgpu') {
        // a GPU chunk of 3 tokens (internal chunking inside one submit) changes no bit either
        const small = await mk({ start: 0, end: 6 }, 3);
        expect(bitEqual(await small.forward(x, toks.length, 0), ref)).toBe(true);
      }
    });

    it(`${backend}: stages cut inside a loop, across the loop boundary, or holding both copies of a physical layer == one stage (bit-identical)`, async () => {
      const x = embedTokens(w, toks);
      const ref = await (await mk({ start: 0, end: 6 })).forward(x, toks.length, 0);
      for (const cuts of [[1], [2], [3], [4], [1, 4], [2, 3, 5], [1, 2, 3, 4, 5]]) {
        const bounds = [0, ...cuts, 6];
        const stages: LayerExecutor[] = [];
        for (let i = 0; i + 1 < bounds.length; i++) stages.push(await mk({ start: bounds[i], end: bounds[i + 1] }));
        let y = x;
        for (const s of stages) y = await s.forward(y, toks.length, 0);
        expect(bitEqual(y, ref), `cuts ${cuts}`).toBe(true);
        // decode continues through the same stages
        let d = embedTokens(w, [77]);
        for (const s of stages) d = await s.forward(d, 1, toks.length);
        let dr = embedTokens(w, [77]);
        const whole = await mk({ start: 0, end: 6 });
        await whole.forward(x, toks.length, 0);
        dr = await whole.forward(dr, 1, toks.length);
        expect(bitEqual(d, dr), `cuts ${cuts} decode`).toBe(true);
      }
    });
  }

  it('WebGPU: a stage holding l and l+P uploads each physical layer ONCE (weights, norms, loop norm) but keeps one KV cache per logical layer', async () => {
    const one = track(await GpuLayerExecutor.create(ctx, w, { start: 0, end: 3 }, 64));
    const twice = track(await GpuLayerExecutor.create(ctx, w, { start: 0, end: 6 }, 64));
    const mid = track(await GpuLayerExecutor.create(ctx, w, { start: 1, end: 5 }, 64));
    const noDup = track(await GpuLayerExecutor.create(ctx, w, { start: 1, end: 3 }, 64));
    expect(one.uploadedPhysicalLayers).toEqual([0, 1, 2]);
    expect(twice.uploadedPhysicalLayers).toEqual([0, 1, 2]); // 6 logical layers, 3 uploads
    expect(twice.weightBytes).toBe(one.weightBytes);
    expect(mid.uploadedPhysicalLayers).toEqual([1, 2, 0]); // l=4 reuses layer 1's upload
    expect(mid.weightBytes).toBe(one.weightBytes);
    expect(noDup.uploadedPhysicalLayers).toEqual([1, 2]);
    expect(noDup.weightBytes).toBeLessThan(one.weightBytes);
    // KV: every logical layer has its own (export carries 6 entries, the loops disagree)
    const x = embedTokens(w, toks);
    await twice.forward(x, toks.length, 0);
    const snap = await twice.exportKV();
    expect(snap.k.length).toBe(6);
    expect(snap.k[0].length).toBe(toks.length * w.config.numKvHeads * w.config.headDim);
    expect(Buffer.from(snap.k[0].buffer).equals(Buffer.from(snap.k[3].buffer))).toBe(false); // layer 0 of loop 0 vs loop 1
    const cpu = new CpuLayerExecutor(w, { start: 0, end: 6 }, 64);
    await cpu.forward(x, toks.length, 0);
    expect((await cpu.exportKV()).k.length).toBe(6);
  });
});

describe('KV export / import / truncate on looped stages', () => {
  const toks = [11, 205, 37, 480, 3, 99, 150, 7, 64, 321, 18, 2];
  const w = syntheticModel({ preset: 'looped', seed: 9 });
  const range = { start: 1, end: 5 }; // layers 1,2 (loop 0) and 3,4 = physical 0,1 (loop 1): physical layer 1 twice

  for (const backend of ['cpu', 'webgpu'] as const) {
    const mk = async (r = range): Promise<LayerExecutor> => track(backend === 'cpu' ? new CpuLayerExecutor(w, r, 64) : await GpuLayerExecutor.create(ctx, w, r, 64));
    const H = w.config.hiddenSize;
    const inp = (n: number) => Float32Array.from({ length: n * H }, (_, i) => Math.sin(i * 0.37 + 1) * 1.5);

    it(`${backend}: export -> (f16 wire codec) -> import into a fresh stage continues bit-identically`, async () => {
      const a = await mk();
      await a.forward(inp(10), 10, 0);
      const snap = await a.exportKV();
      expect(snap.k.length).toBe(4);
      const wire = decodeKvPayload(encodeKvPayload(snap, 'f16')); // f16 codec is lossless for exportKV output
      const b = await mk();
      await b.importKV(wire);
      expect(b.length).toBe(10);
      const step = (n: number) => Float32Array.from({ length: n * H }, (_, i) => Math.cos(i * 0.11 + 3));
      const ya = await a.forward(step(3), 3, 10);
      const yb = await b.forward(step(3), 3, 10);
      expect(bitEqual(ya, yb)).toBe(true);
      await expect(b.importKV({ ...snap, range: { start: 0, end: 4 } })).rejects.toThrow(/range mismatch/);
      await expect(b.importKV({ ...snap, k: snap.k.slice(0, 3), v: snap.v.slice(0, 3) })).rejects.toThrow(/layer count/);
    });

    it(`${backend}: truncate (speculative rollback) re-run reproduces the same rows, also after an import`, async () => {
      const a = await mk();
      const full = await a.forward(inp(12), 12, 0);
      a.truncate(8);
      expect(a.length).toBe(8);
      const again = await a.forward(inp(12).subarray(8 * H), 4, 8);
      expect(bitEqual(again, full.subarray(8 * H))).toBe(true);
      // forward with pos0 < length truncates implicitly
      const re = await a.forward(inp(12).subarray(5 * H, 9 * H), 4, 5);
      expect(bitEqual(re, full.subarray(5 * H, 9 * H))).toBe(true);
      const c = await mk();
      await c.importKV(await a.exportKV());
      c.truncate(6);
      const again2 = await c.forward(inp(12).subarray(6 * H, 10 * H), 4, 6);
      expect(bitEqual(again2, full.subarray(6 * H, 10 * H))).toBe(true);
    });
  }
});

describe('speculative decoding on a looped model (rollback of every logical layer)', () => {
  const PROMPT = [5, 77, 301, 12, 9, 140, 33, 7];
  const N = 24;
  const w = syntheticModel({ preset: 'looped', seed: 7 });

  for (const backend of ['cpu', 'webgpu'] as const) {
    it(`${backend}: greedy spec output == plain greedy (tokens + bit-identical logits), one segment and a split inside / across the loops`, async () => {
      const build = async (cuts: number[]): Promise<Pipeline> => {
        const bounds = [0, ...cuts, 6];
        const segs: Segment[] = [];
        for (let i = 0; i + 1 < bounds.length; i++) {
          const r = { start: bounds[i], end: bounds[i + 1] };
          segs.push(new LocalSegment(backend === 'cpu' ? new CpuLayerExecutor(w, r, 128) : await GpuLayerExecutor.create(ctx, w, r, 128)));
        }
        const head = backend === 'cpu' ? new CpuHeadExecutor(w) : await GpuHeadExecutor.create(ctx, w);
        return new Pipeline(w, segs, head);
      };
      const plainP = await build([]);
      const plain = await plainP.generate(PROMPT, { maxNewTokens: N, temperature: 0, keepLogits: true });
      await plainP.dispose();
      expect(new Set(plain.tokens).size).toBeGreaterThanOrEqual(3);
      const reference = [...PROMPT, ...plain.tokens];
      const wrong = (p: number) => (reference[p] + 1) % w.config.vocabSize;
      const mistakes = new Map([10, 13, 14, 20].map((p) => [p, wrong(p)]));
      for (const cuts of [[], [1, 4], [3]]) {
        const p = await build(cuts);
        const r = await p.generate(PROMPT, { maxNewTokens: N, temperature: 0, keepLogits: true, draft: new OracleDrafter(reference, { mistakes }), draftK: 4 });
        expect(r.tokens).toEqual(plain.tokens);
        expect(r.logits.length).toBe(plain.logits.length);
        for (let i = 0; i < r.logits.length; i++) expect(bitEqual(r.logits[i], plain.logits[i]), `cuts ${cuts} row ${i}`).toBe(true);
        expect(r.spec!.accepted).toBeLessThan(r.spec!.proposed);
        expect(r.steps.length).toBeLessThan(N);
        await p.dispose();
      }
    });
  }
});
