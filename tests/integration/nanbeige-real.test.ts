/**
 * Real model: Nanbeige4.3-3B Abliterated, Q4_0 NeuroMesh package (22 stored layers x 2 loops = 44 logical layers),
 * as published on Hugging Face (ppkk12/neuromesh-nanbeige43-3b-q4_0, converted on a Modal CPU container).
 *
 *  1. Tokenizer + chat template (SentencePiece-style BPE, 'nanbeige' template) on the real tokenizer.json.
 *  2. Single node greedy answer; single node vs Split-Privacy distributed (origin + 1 compute process whose stage
 *     crosses the loop boundary): f32 transport bit-identical, default q8o the same greedy tokens.
 *  3. WebGPU vs the CPU reference on the same Q4_0 weights, one token at a time over a short input (every row: cos,
 *     top-1). The JS CPU reference needs ~100 s per token for this model, so it runs last and short.
 * HF parity of the looped forward itself is proven on the tiny fixture (tests/unit/model-nanbeige.test.ts).
 *
 * NEUROMESH_NANBEIGE_BACKEND=cpu runs every part on the CPU reference (machines without a big enough GPU; the
 * CPU-vs-WebGPU comparison is then skipped). NEUROMESH_NANBEIGE_DIR points at another package directory.
 *
 * Requires models/nanbeige4.3-3b-q4_0 (huggingface-cli download ppkk12/neuromesh-nanbeige43-3b-q4_0 --local-dir ...).
 */
import fs from 'node:fs';
import path from 'node:path';
import { afterAll, describe, expect, it } from 'vitest';
import { fsSource, loadShards, readManifest, shardIdsFor } from '../../src/model/package.js';
import { createStaticServer } from '../../src/server/static.js';
import { Origin } from '../../src/node/origin.js';
import { createHeadExecutor, createLayerExecutor, type ComputeBackend } from '../../src/engine/backend.js';
import { LocalSegment, Pipeline, type GenerateResult } from '../../src/engine/pipeline.js';
import { argmax, bitEqual, cosineSimilarity } from '../../src/core/math.js';
import { tokenizerFromJson } from '../../src/tokenizer/index.js';
import { chatTemplateFor, encodeChat } from '../../src/tokenizer/chat.js';
import { modelPackage, spawnComputeNode, type SpawnedNode } from './helpers.js';

const dir = process.env.NEUROMESH_NANBEIGE_DIR || modelPackage('nanbeige4.3-3b-q4_0');
const BACKEND: ComputeBackend = process.env.NEUROMESH_NANBEIGE_BACKEND === 'cpu' ? 'cpu' : 'webgpu';
if (!dir) {
  const msg = 'nanbeige-real: models/nanbeige4.3-3b-q4_0 missing — download ppkk12/neuromesh-nanbeige43-3b-q4_0';
  if (process.env.NEUROMESH_REQUIRE_REAL === '1') throw new Error(msg);
  console.warn(msg);
}

const STEPS = 24;
const spawned: SpawnedNode[] = [];
afterAll(async () => {
  await Promise.all(spawned.map((n) => n.kill('SIGKILL')));
});

describe.runIf(!!dir)('Nanbeige4.3-3B Abliterated (real Q4_0 weights, looped 22 x 2)', () => {
  let ids: number[] = [];
  let ref: GenerateResult;
  const tok = dir ? tokenizerFromJson(JSON.parse(fs.readFileSync(path.join(dir, 'tokenizer.json'), 'utf8'))) : null;

  it('manifest: 44 logical layers over 22 stored layers; chat template and tokenizer', async () => {
    const m = await readManifest(fsSource(dir!));
    expect(m.config.arch).toBe('nanbeige');
    expect(m.config.numLayers).toBe(44);
    expect(m.config.loop).toEqual({ numLoops: 2, physicalLayers: 22, normBetweenLoops: true });
    expect(m.config.eosTokenIds).toEqual([166101]);
    expect(m.shards.filter((s) => s.kind === 'layer').length).toBe(22);
    expect(chatTemplateFor(m.config.arch)).toBe('nanbeige');
    ids = encodeChat(tok!, [{ role: 'user', content: '日本の首都はどこですか？一言で答えてください。' }], { addGenerationPrompt: true, enableThinking: false, template: 'nanbeige' });
    expect(ids[0]).toBe(166100); // <|im_start|>
    expect(ids.slice(-6)).toEqual(tok!.encode('<|im_start|>assistant\n<think>\n\n</think>\n\n', { addSpecialTokens: false }).slice(-6));
  });

  it(`${BACKEND} single node: greedy answer`, async () => {
    const src = fsSource(dir!);
    const m = await readManifest(src);
    const L = m.config.numLayers;
    const w = await loadShards(src, m, shardIdsFor(m, { embed: true, head: true, layers: { start: 0, end: L } }));
    const p = new Pipeline(w, [new LocalSegment(await createLayerExecutor(BACKEND, w, { start: 0, end: L }, 256))], await createHeadExecutor(BACKEND, w));
    ref = await p.generate(ids, { maxNewTokens: STEPS, keepLogits: true, stopTokens: m.config.eosTokenIds });
    await p.dispose();
    const text = tok!.decode(ref.tokens);
    console.log(`[nanbeige ${BACKEND}] prefill ${ref.prefillMs.toFixed(0)} ms, decode ${ref.decodeTokPerSec.toFixed(2)} tok/s: ${JSON.stringify(text)}`);
    expect(text).toMatch(/東京|东京|Tokyo/);
  }, 900_000);

  it(`origin + 1 compute process (${BACKEND}, stage across the loop boundary): f32 bit-identical, q8o same tokens`, async () => {
    const stat = await createStaticServer({ root: dir! });
    try {
      const node = await spawnComputeNode({ backend: BACKEND, name: 'NB' });
      spawned.push(node);
      const manifestUrl = `${stat.url.replace(/\/$/, '')}/manifest.json`;
      // origin [0,1) + node [1,43) (stored layers 1..21 then 0..20: both loops, every stored layer once) + origin [43,44)
      // (the smallest origin share: both processes must fit next to each other on an 8 GB machine)
      const plan = [{ nodeId: 'origin', start: 0, end: 1 }, { nodeId: node.id, start: 1, end: 43 }, { nodeId: 'origin', start: 43, end: 44 }];
      for (const codec of ['f32', 'q8o'] as const) {
        const origin = await Origin.create({ source: fsSource(dir!), manifestUrl, backend: BACKEND, peers: [{ url: node.url }], codec, maxSeq: 256, plan });
        const res = await origin.pipeline.generate(ids, { maxNewTokens: STEPS, keepLogits: true, stopTokens: [166101] });
        let minCos = 1;
        let bit = true;
        for (let i = 0; i < ref.logits.length; i++) {
          minCos = Math.min(minCos, cosineSimilarity(ref.logits[i], res.logits[i]));
          bit &&= bitEqual(ref.logits[i], res.logits[i]);
        }
        console.log(`[nanbeige distributed ${codec}] tokens equal=${JSON.stringify(res.tokens) === JSON.stringify(ref.tokens)} min cos ${minCos.toFixed(7)} bit-identical=${bit} decode ${res.decodeTokPerSec.toFixed(2)} tok/s`);
        expect(res.tokens).toEqual(ref.tokens);
        expect(minCos).toBeGreaterThan(0.999);
        if (codec === 'f32') expect(bit).toBe(true);
        await origin.close();
      }
    } finally {
      await stat.close();
      await Promise.all(spawned.splice(0).map((n) => n.kill('SIGKILL')));
    }
  }, 900_000);
  // the JS CPU reference needs ~100 s per token for 44 layers of a 3B model: compare a short input only, last
  it.runIf(BACKEND === 'webgpu')('WebGPU agrees with the CPU reference on the same Q4_0 weights (short input, every row)', async () => {
    const src = fsSource(dir!);
    const m = await readManifest(src);
    const L = m.config.numLayers;
    const short = [166100, ...tok!.encode('日本の首都は', { addSpecialTokens: false })];
    const w = await loadShards(src, m, shardIdsFor(m, { embed: true, head: true, layers: { start: 0, end: L } }));
    const rows = async (backend: ComputeBackend) => {
      const ex = await createLayerExecutor(backend, w, { start: 0, end: L }, 16);
      const head = await createHeadExecutor(backend, w);
      const out: Float32Array[] = [];
      // one token at a time: every position's logits (also exercises the per-loop KV caches)
      const p = new Pipeline(w, [new LocalSegment(ex)], head);
      for (let i = 0; i < short.length; i++) out.push(await p.step([short[i]]));
      await p.dispose();
      return out;
    };
    const gpu = await rows('webgpu');
    const t0 = performance.now();
    const cpu = await rows('cpu');
    let minCos = 1;
    for (let i = 0; i < short.length; i++) {
      minCos = Math.min(minCos, cosineSimilarity(cpu[i], gpu[i]));
      expect(argmax(cpu[i]), `row ${i} top-1`).toBe(argmax(gpu[i]));
    }
    console.log(`[nanbeige cpu vs webgpu] ${short.length} rows, min cos ${minCos.toFixed(7)}, top-1 equal (${((performance.now() - t0) / 1000).toFixed(0)} s on CPU)`);
    expect(minCos).toBeGreaterThan(0.9999);
  }, 1_800_000);
});
