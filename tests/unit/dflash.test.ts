/**
 * DFlash2 drafter vs an independent PyTorch reference (tools/make-dflash-fixture.py: the vLLM DFlash2 implementation's math in plain
 * torch, target features from forward hooks on the REAL modeling_nanbeige.py of the tiny looped fixture): converter, package
 * round trip, CPU backbone / selector / drafter (cos > 0.9999, identical top-k and greedy walk), WebGPU backbone vs CPU,
 * captured target features vs the HF hooks, and lossless speculative decoding with the drafter on the tiny looped target.
 */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { convertDflashHf, loadDflash, readDflashManifest, type DflashWeights } from '../../src/model/dflash.js';
import { fsSource, loadShards, readManifest } from '../../src/model/package.js';
import { convertHf } from '../../src/model/convert.js';
import type { ModelWeights } from '../../src/model/weights.js';
import { CpuDflashBackbone } from '../../src/cpu/dflash.js';
import { createDflashDrafter, DflashSelector, topKDesc } from '../../src/engine/dflash.js';
import { embedTokens } from '../../src/core/embed.js';
import { cosineSimilarity } from '../../src/core/math.js';
import { makeTmp } from './model-io-helpers.js';

const FIX = join(__dirname, '..', 'fixtures', 'dflash-tiny');
const TGT = join(__dirname, '..', 'fixtures', 'nanbeige-tiny');
const g = JSON.parse(readFileSync(join(FIX, 'golden.json'), 'utf8')) as Record<string, any>;
const f32b64 = (s: string) => new Float32Array(new Uint8Array(Buffer.from(s, 'base64')).buffer);
const FEATS = f32b64(g.feats_f32_b64);
const X = f32b64(g.x_f32_b64);
const LOGITS = f32b64(g.logits_f32_b64);
const SCORES = f32b64(g.scores_f32_b64);
const H: number = g.hidden;
const B: number = g.block;
const V: number = g.vocab;

let tmp: Awaited<ReturnType<typeof makeTmp>>;
let drafter: DflashWeights;
let target: ModelWeights;

async function loadTarget(dir: string): Promise<ModelWeights> {
  const src = fsSource(dir);
  const m = await readManifest(src);
  return loadShards(src, m, m.shards.map((s) => s.id));
}

beforeAll(async () => {
  tmp = await makeTmp('dflash');
  await convertDflashHf(FIX, join(tmp.dir, 'd'), { dtype: 'f32', codebookDtype: 'f32' });
  drafter = await loadDflash(fsSource(join(tmp.dir, 'd')));
  await convertHf(TGT, join(tmp.dir, 't'), { dtype: 'f32' });
  target = await loadTarget(join(tmp.dir, 't'));
});
afterAll(async () => {
  await tmp.cleanup();
});

describe('DFlash2 package', () => {
  it('round trips: manifest, SHA-256, shapes', async () => {
    const m = await readDflashManifest(fsSource(join(tmp.dir, 'd')));
    expect(m.config.blockSize).toBe(B);
    expect(m.config.targetLayerIds).toEqual(g.layer_ids);
    expect(m.shards.map((s) => s.id)).toEqual(['layer.0', 'layer.1', 'aux', 'codebook']);
    expect(drafter.tensors.size).toBe(2 * 15 + 4 + 2);
  });
  it('quantized packages load too (q8_0 matrices, f16 codebooks)', async () => {
    await convertDflashHf(FIX, join(tmp.dir, 'q'), { dtype: 'q8_0' });
    const w = await loadDflash(fsSource(join(tmp.dir, 'q')));
    expect(w.tensors.get('layers.0.q')!.dtype).toBe('q8_0');
    expect(w.tensors.get('selector.pred')!.dtype).toBe('f16');
    expect(w.tensors.get('layers.0.attn_conv_proj')!.dtype).toBe('f16');
  });
  it('rejects checkpoints of variants it cannot run', async () => {
    const { hfDflashConfig } = await import('../../src/model/dflash.js');
    const cfg = JSON.parse(readFileSync(join(FIX, 'config.json'), 'utf8'));
    expect(() => hfDflashConfig({ ...cfg, dflash_config: { ...cfg.dflash_config, use_swa: true } })).toThrow(/not supported/);
    expect(() => hfDflashConfig({ ...cfg, draft_vocab_size: 100 })).toThrow(/draft_vocab_size/);
  });
});

describe('DFlash2 CPU reference vs PyTorch', () => {
  it('topKDesc', () => {
    const r = topKDesc(Float32Array.from([1, 5, 3, 5, 2, 9]), 3);
    expect([...r.ids]).toEqual([5, 1, 3]);
  });

  it('backbone output stream matches', async () => {
    const bb = new CpuDflashBackbone(drafter, 64);
    await bb.appendContext(FEATS, g.p0, 0);
    expect(bb.length).toBe(g.p0);
    const ids = [g.seq[g.p0], ...Array(B - 1).fill(drafter.config.maskTokenId)];
    const x = await bb.block(embedTokens(target, ids));
    expect(cosineSimilarity(x, X)).toBeGreaterThan(0.99999);
    // the block is repeatable (its K/V slots are overwritten) and context append is incremental / rollback safe
    const x2 = await bb.block(embedTokens(target, ids));
    expect(Array.from(x2)).toEqual(Array.from(x));
    await bb.appendContext(FEATS.subarray(0, 5 * 3 * H), 5, 0);
    await bb.appendContext(FEATS.subarray(5 * 3 * H), g.p0 - 5, 5);
    const x3 = await bb.block(embedTokens(target, ids));
    expect(Array.from(x3)).toEqual(Array.from(x));
    await bb.appendContext(FEATS.subarray(3 * 3 * H, 4 * 3 * H), 1, 3); // rollback to 3 then re-append: still consistent after re-extension
    await bb.appendContext(FEATS.subarray(4 * 3 * H), g.p0 - 4, 4);
    expect(Array.from(await bb.block(embedTokens(target, ids)))).toEqual(Array.from(x));
  });

  it('selector walk reproduces the reference candidates and path', () => {
    const sel = new DflashSelector(drafter.config, drafter);
    const walk = sel.walk(X.subarray(H), LOGITS, B - 1, g.seq[g.p0]);
    expect(walk).toEqual(g.walk);
  });

  it('DflashDrafter.propose == reference walk (CPU)', async () => {
    const d = await createDflashDrafter('cpu', drafter, target, 64);
    expect(d.captureLayers).toEqual(g.layer_ids);
    d.observe(0, g.p0, FEATS);
    const out = await d.propose({ tokens: g.seq }, 3);
    expect(out).toEqual(g.walk);
    expect(await d.propose({ tokens: g.seq }, 2)).toEqual(g.walk.slice(0, 2));
    // features for fewer positions than the anchor needs: nothing to draft from
    d.reset();
    expect(await d.propose({ tokens: g.seq }, 3)).toEqual([]);
    d.dispose();
  });

  it('reference tables have the expected sizes', () => {
    expect(SCORES.length).toBe((B - 1) * g.topk * g.topk);
    expect(LOGITS.length).toBe((B - 1) * V);
  });
});

describe('DFlash2 WebGPU vs CPU / PyTorch', () => {
  it('backbone stream, drafter drafts', async () => {
    const { getGpuContext } = await import('../../src/gpu/device.js');
    const { GpuDflashBackbone } = await import('../../src/gpu/dflash.js');
    const gctx = await getGpuContext();
    const bb = await GpuDflashBackbone.create(gctx, drafter, 64);
    // chunked append (CTX_CHUNK 64 > p0, so also check a split append and a rollback re-append)
    await bb.appendContext(FEATS.subarray(0, 6 * 3 * H), 6, 0);
    await bb.appendContext(FEATS.subarray(6 * 3 * H), g.p0 - 6, 6);
    const ids = [g.seq[g.p0], ...Array(B - 1).fill(drafter.config.maskTokenId)];
    const emb = embedTokens(target, ids);
    const x = await bb.block(emb);
    expect(cosineSimilarity(x, X)).toBeGreaterThan(0.9999);
    const cpu = new CpuDflashBackbone(drafter, 64);
    await cpu.appendContext(FEATS, g.p0, 0);
    expect(cosineSimilarity(x, await cpu.block(emb))).toBeGreaterThan(0.99999);
    await bb.appendContext(FEATS.subarray(4 * 3 * H, 5 * 3 * H), 1, 4);
    await bb.appendContext(FEATS.subarray(5 * 3 * H), g.p0 - 5, 5);
    expect(cosineSimilarity(await bb.block(emb), X)).toBeGreaterThan(0.9999);
    bb.dispose();
    const d = await createDflashDrafter('webgpu', drafter, target, 64);
    d.observe(0, g.p0, FEATS);
    expect(await d.propose({ tokens: g.seq }, 3)).toEqual(g.walk);
    d.dispose();
  });
});

describe('target layer capture + speculative decoding with the drafter (tiny looped target)', () => {
  const LAYER_OUT = f32b64(g.layer_out_f32_b64); // [6, len, H] from forward hooks on the real modeling_nanbeige.py
  const LEN = g.seq.length;

  async function captureWith(backend: 'cpu' | 'webgpu') {
    const { createLayerExecutor } = await import('../../src/engine/backend.js');
    const exec = await createLayerExecutor(backend, target, { start: 0, end: 6 }, 64);
    expect(() => exec.setCapture!([2])).toThrow(/ends a loop/);
    exec.setCapture!(g.layer_ids);
    const x = await exec.forward(embedTokens(target, g.seq), LEN, 0);
    const cap = (await exec.takeCapture!())!;
    expect(cap.pos0).toBe(0);
    expect(cap.nTok).toBe(LEN);
    for (const l of g.layer_ids as number[]) expect(cosineSimilarity(cap.layers.get(l)!, LAYER_OUT.subarray(l * LEN * H, (l + 1) * LEN * H))).toBeGreaterThan(0.99999);
    expect(await exec.takeCapture!()).toBeNull(); // once
    // a second forward (decode step at a rolled-back position) records only its own rows
    await exec.forward(embedTokens(target, g.seq.slice(5, 8)), 3, 5);
    const c2 = (await exec.takeCapture!())!;
    expect([c2.pos0, c2.nTok]).toEqual([5, 3]);
    expect(cosineSimilarity(c2.layers.get(3)!, LAYER_OUT.subarray(3 * LEN * H + 5 * H, 3 * LEN * H + 8 * H))).toBeGreaterThan(0.99999);
    exec.setCapture!([]);
    await exec.forward(embedTokens(target, g.seq.slice(5, 8)), 3, 5);
    expect(await exec.takeCapture!()).toBeNull();
    exec.dispose();
    void x;
  }
  it('CPU executor captures the logical layer outputs of the looped model (== HF hooks)', () => captureWith('cpu'));
  it('WebGPU executor captures the same', () => captureWith('webgpu'));

  for (const backend of ['cpu', 'webgpu'] as const) {
    it(`greedy output with the DFlash2 drafter == without (${backend}), drafter fed by the captured features`, async () => {
      const { createLayerExecutor, createHeadExecutor } = await import('../../src/engine/backend.js');
      const { LocalSegment, Pipeline } = await import('../../src/engine/pipeline.js');
      const mk = async () => new Pipeline(target, [new LocalSegment(await createLayerExecutor(backend, target, { start: 0, end: 6 }, 64))], await createHeadExecutor(backend, target));
      const prompt = g.seq.slice(0, 9);
      const plainP = await mk();
      const plain = await plainP.generate(prompt, { maxNewTokens: 24, temperature: 0 });
      await plainP.dispose();
      const specP = await mk();
      const d = await createDflashDrafter(backend, drafter, target, 64);
      const r = await specP.generate(prompt, { maxNewTokens: 24, temperature: 0, draft: d, draftK: 3 });
      expect(r.tokens).toEqual(plain.tokens);
      expect(r.spec!.disabled).toBeUndefined();
      expect(r.spec!.verifySteps).toBeGreaterThan(0);
      expect(r.spec!.proposed).toBeGreaterThan(0);
      expect(d.draftCalls).toBeGreaterThan(0);
      // a second generation on the same drafter (new conversation) is still lossless
      await specP.reset();
      const r2 = await specP.generate(prompt, { maxNewTokens: 24, temperature: 0, draft: d, draftK: 3 });
      expect(r2.tokens).toEqual(plain.tokens);
      await specP.dispose();
      d.dispose();
    });
  }

  it('drafting is disabled (not silently wrong) when the captured layers run on remote stages', async () => {
    const { createLayerExecutor, createHeadExecutor } = await import('../../src/engine/backend.js');
    const { LocalSegment, Pipeline } = await import('../../src/engine/pipeline.js');
    const a = new LocalSegment(await createLayerExecutor('cpu', target, { start: 0, end: 2 }, 32));
    const rest = await createLayerExecutor('cpu', target, { start: 2, end: 6 }, 32);
    // a segment that looks remote: no capture support
    const remote = { range: rest.range, where: 'node-x', maxSeq: rest.maxSeq, forward: (x: Float32Array, n: number, p: number) => rest.forward(x, n, p), truncate: async (l: number) => rest.truncate(l), dispose: async () => rest.dispose() };
    const pipe = new Pipeline(target, [a, remote], await createHeadExecutor('cpu', target));
    const d = await createDflashDrafter('cpu', drafter, target, 32);
    const plain = await new Pipeline(target, [new LocalSegment(await createLayerExecutor('cpu', target, { start: 0, end: 6 }, 32))], await createHeadExecutor('cpu', target)).generate(g.seq.slice(0, 5), { maxNewTokens: 6, temperature: 0 });
    const r = await pipe.generate(g.seq.slice(0, 5), { maxNewTokens: 6, temperature: 0, draft: d });
    expect(r.tokens).toEqual(plain.tokens);
    expect(r.spec!.disabled).toMatch(/remote stages/);
    expect(r.spec!.verifySteps).toBe(0);
    d.dispose();
  });
});
