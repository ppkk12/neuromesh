/**
 * Single node vs Split-Privacy distributed pipeline on a synthetic Qwen3-architecture model.
 *
 * Everything is real: the model package is written to disk and served over HTTP, compute nodes
 * are separate OS processes with their own WebGPU device, they register with the signaling
 * server, and activations travel over WebSocket links in the binary protocol.
 *
 * Claims proven here:
 *  - codec f32 (lossless): distributed logits are BIT-IDENTICAL to single-node logits at every step.
 *  - codec q8o (default, int8 + outliers): cos(logits) > 0.999 at every step and identical tokens.
 *  - 2 nodes (spec layout: Node 0 = embed + first half + head, Node 1 = second half) and 3 nodes.
 *  - KV-cache migration of a stage to another node mid-generation continues bit-identically.
 *  - Rollback (TRUNCATE) across nodes regenerates identical tokens.
 */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { syntheticModel } from '../../src/model/synthetic.js';
import { fsSource, writePackage } from '../../src/model/package.js';
import { createStaticServer } from '../../src/server/static.js';
import { createSignalingServer } from '../../src/server/signaling.js';
import { Origin } from '../../src/node/origin.js';
import { createHeadExecutor, createLayerExecutor, type ComputeBackend } from '../../src/engine/backend.js';
import { LocalSegment, Pipeline, type GenerateResult } from '../../src/engine/pipeline.js';
import { bitEqual, cosineSimilarity, topK } from '../../src/core/math.js';
import type { ActCodec } from '../../src/protocol/activation.js';
import { spawnComputeNode, tmpDir, type SpawnedNode } from './helpers.js';
import { connectWsLink } from '../../src/net/ws-link.js';
import { decodeFrame, MsgType, type Frame } from '../../src/protocol/frame.js';
import * as wire from '../../src/node/wire.js';

const L = 8;
const PROMPT = [11, 205, 37, 480, 3, 99, 150, 7, 64, 321, 18, 2];
const STEPS = 24;
const ROOM = 'synthetic-room-0123456789abcdef';

let dir = '';
let stat: { url: string; close(): Promise<void> };
let sig: { url: string; close(): Promise<void> };
let nodes: SpawnedNode[] = [];
const ref: Partial<Record<ComputeBackend, GenerateResult>> = {};

async function single(backend: ComputeBackend): Promise<GenerateResult> {
  const src = fsSource(dir);
  const { readManifest, loadShards, shardIdsFor } = await import('../../src/model/package.js');
  const m = await readManifest(src);
  const w = await loadShards(src, m, shardIdsFor(m, { embed: true, head: true, layers: { start: 0, end: L } }));
  const p = new Pipeline(w, [new LocalSegment(await createLayerExecutor(backend, w, { start: 0, end: L }, 256))], await createHeadExecutor(backend, w));
  const r = await p.generate(PROMPT, { maxNewTokens: STEPS, keepLogits: true });
  await p.dispose();
  return r;
}

async function distributed(opts: {
  backend: ComputeBackend;
  codec: ActCodec;
  plan: { nodeId: string; start: number; end: number }[];
  steps?: number;
}): Promise<{ origin: Origin; res: GenerateResult }> {
  const origin = await Origin.create({
    source: fsSource(dir),
    manifestUrl: `${stat.url.replace(/\/$/, '')}/manifest.json`,
    backend: opts.backend,
    peers: nodes.map((n) => ({ url: n.url })),
    codec: opts.codec,
    maxSeq: 256,
    plan: opts.plan,
  });
  const res = await origin.pipeline.generate(PROMPT, { maxNewTokens: opts.steps ?? STEPS, keepLogits: true });
  return { origin, res };
}

function compare(a: GenerateResult, b: GenerateResult, exact: boolean): { minCos: number } {
  expect(b.tokens).toEqual(a.tokens);
  let minCos = 1;
  for (let i = 0; i < a.logits.length; i++) {
    if (exact) expect(bitEqual(a.logits[i], b.logits[i]), `step ${i} logits must be bit-identical`).toBe(true);
    minCos = Math.min(minCos, cosineSimilarity(a.logits[i], b.logits[i]));
  }
  expect(minCos).toBeGreaterThan(0.999);
  return { minCos };
}

beforeAll(async () => {
  dir = tmpDir('nm-synth-');
  // untied head + suppressed massive channels in the final norm: varied greedy tokens with small
  // top1-top2 gaps (0.04 .. 0.9), so a lossy transport that perturbs logits would flip tokens.
  const w = syntheticModel({ seed: 42, dtype: 'q8_0', config: { numLayers: L, tieWordEmbeddings: false } });
  await writePackage(dir, w, { modelId: 'synthetic-q8_0' });
  stat = await createStaticServer({ root: dir });
  sig = await createSignalingServer({ port: 0 });
  nodes = await Promise.all(['A', 'B'].map((name) => spawnComputeNode({ backend: 'webgpu', signalingUrl: sig.url, room: ROOM, name })));
  ref.webgpu = await single('webgpu');
  ref.cpu = await single('cpu');
});

afterAll(async () => {
  await Promise.all(nodes.map((n) => n.kill()));
  await stat?.close();
  await sig?.close();
});

describe('synthetic model: single node vs Split-Privacy distributed', () => {
  it('the reference generation is non-degenerate (varied tokens, small logit margins)', () => {
    const r = ref.webgpu!;
    expect(new Set(r.tokens).size).toBeGreaterThanOrEqual(4);
    const margins = r.logits.map((l) => {
      const [a, b] = topK(l, 2);
      return l[a] - l[b];
    });
    expect(Math.min(...margins)).toBeLessThan(0.2);
  });

  it('WebGPU single node matches the CPU reference', () => {
    const a = ref.cpu!;
    const b = ref.webgpu!;
    expect(b.tokens).toEqual(a.tokens);
    for (let i = 0; i < a.logits.length; i++) expect(cosineSimilarity(a.logits[i], b.logits[i])).toBeGreaterThan(0.99999);
  });

  it('2 nodes, lossless f32 transport: bit-identical logits and tokens (Node 0 = embed + first half + head)', async () => {
    const { origin, res } = await distributed({ backend: 'webgpu', codec: 'f32', plan: [{ nodeId: 'origin', start: 0, end: 4 }, { nodeId: nodes[0].id, start: 4, end: L }] });
    compare(ref.webgpu!, res, true);
    const s = origin.stats();
    const tokens = PROMPT.length + res.tokens.length - 1;
    console.log(`[2-node f32] bytes/token (both directions): ${((s.bytesSent + s.bytesReceived) / tokens).toFixed(0)}  decode ${res.decodeTokPerSec.toFixed(1)} tok/s`);
    await origin.close();
  });

  it('2 nodes, int8+outlier (q8o) transport: cos > 0.999 and identical tokens', async () => {
    const { origin, res } = await distributed({ backend: 'webgpu', codec: 'q8o', plan: [{ nodeId: 'origin', start: 0, end: 4 }, { nodeId: nodes[0].id, start: 4, end: L }] });
    const { minCos } = compare(ref.webgpu!, res, false);
    const s = origin.stats();
    const tokens = PROMPT.length + res.tokens.length - 1;
    console.log(`[2-node q8o] min cos ${minCos.toFixed(6)}  bytes/token (both directions): ${((s.bytesSent + s.bytesReceived) / tokens).toFixed(0)}`);
    await origin.close();
  });

  it('3 nodes (origin keeps head + tail layers, A and B chain directly): f32 bit-identical, q8o cos > 0.999', async () => {
    const plan = [
      { nodeId: 'origin', start: 0, end: 2 },
      { nodeId: nodes[0].id, start: 2, end: 5 },
      { nodeId: nodes[1].id, start: 5, end: 7 },
      { nodeId: 'origin', start: 7, end: L },
    ];
    const lossless = await distributed({ backend: 'webgpu', codec: 'f32', plan });
    compare(ref.webgpu!, lossless.res, true);
    await lossless.origin.close();
    const q = await distributed({ backend: 'webgpu', codec: 'q8o', plan });
    const { minCos } = compare(ref.webgpu!, q.res, false);
    console.log(`[3-node q8o] min cos ${minCos.toFixed(6)}`);
    await q.origin.close();
  });

  it('planner-driven layout over the discovered nodes', async () => {
    const origin = await Origin.create({
      source: fsSource(dir),
      manifestUrl: `${stat.url.replace(/\/$/, '')}/manifest.json`,
      backend: 'webgpu',
      peers: nodes.map((n) => ({ url: n.url })),
      codec: 'f32',
      maxSeq: 256,
      headLocal: 1,
      tailLocal: 1,
    });
    expect(origin.plan[0]).toMatchObject({ nodeId: 'origin', start: 0, end: 1 });
    expect(origin.plan[origin.plan.length - 1]).toMatchObject({ nodeId: 'origin', start: L - 1, end: L });
    expect(origin.plan.filter((s) => s.nodeId !== 'origin').length).toBe(2);
    const res = await origin.pipeline.generate(PROMPT, { maxNewTokens: STEPS, keepLogits: true });
    compare(ref.webgpu!, res, true);
    await origin.close();
  });

  it('stage migration with KV-cache transfer mid-generation continues bit-identically', async () => {
    const plan = [{ nodeId: 'origin', start: 0, end: 3 }, { nodeId: nodes[0].id, start: 3, end: L }];
    const { origin, res: first } = await distributed({ backend: 'webgpu', codec: 'f32', plan, steps: 10 });
    // state after 10 generated tokens: prompt + 9 fed back tokens are in the caches
    await origin.migrateStage(nodes[0].id, nodes[1].id, 'f32');
    // continue: feed the 10th token and keep going
    const all = [...first.tokens];
    const logits = [...first.logits];
    let next = first.tokens[first.tokens.length - 1];
    for (let i = first.tokens.length; i < STEPS; i++) {
      const row = await origin.pipeline.step([next]);
      logits.push(Float32Array.from(row));
      next = (await import('../../src/core/math.js')).argmax(row);
      all.push(next);
    }
    expect(all).toEqual(ref.webgpu!.tokens);
    for (let i = 0; i < STEPS; i++) expect(bitEqual(logits[i], ref.webgpu!.logits[i])).toBe(true);
    await origin.close();
  });

  it('rollback (TRUNCATE on every stage) regenerates identical tokens', async () => {
    const plan = [{ nodeId: 'origin', start: 0, end: 2 }, { nodeId: nodes[0].id, start: 2, end: 6 }, { nodeId: nodes[1].id, start: 6, end: L }];
    const { origin, res } = await distributed({ backend: 'webgpu', codec: 'q8o', plan, steps: 12 });
    await origin.pipeline.reset();
    const again = await origin.pipeline.generate(PROMPT, { maxNewTokens: 12, keepLogits: true });
    expect(again.tokens).toEqual(res.tokens);
    for (let i = 0; i < res.logits.length; i++) expect(bitEqual(again.logits[i], res.logits[i])).toBe(true);
    await origin.close();
  });

  it('a stage only obeys the origin that assigned it (another peer cannot truncate, export KV, re-assign or inject FORWARD)', async () => {
    const plan = [{ nodeId: 'origin', start: 0, end: 4 }, { nodeId: nodes[0].id, start: 4, end: L }];
    const { origin, res } = await distributed({ backend: 'webgpu', codec: 'f32', plan, steps: 6 });
    const intruder = await connectWsLink(nodes[0].url, 'intruder');
    const replies: Frame[] = [];
    intruder.onFrame = (b) => replies.push(decodeFrame(b));
    const req = (frame: Uint8Array) => intruder.send(frame);
    req(wire.truncate(901, 1, 0));
    req(wire.kvExport(902, 1, 'f32'));
    req(wire.forward(903, 1, { pos0: 0, nTok: 1, hidden: 256, codec: 'f32', hop: 0, x: new Float32Array(256) }));
    req(wire.assign(904, { pipelineId: 'evil', modelId: 'x', manifestUrl: 'http://127.0.0.1:1/manifest.json', range: { start: 0, end: 1 }, maxSeq: 16, codec: 'f32', nextPeer: null, stageIndex: 1 }));
    const t0 = Date.now();
    while (replies.length < 4 && Date.now() - t0 < 10_000) await new Promise((r) => setTimeout(r, 50));
    // all four are refused with ERROR on the intruder's own link (the FORWARD belongs to no pipeline of
    // the intruder's, so its error is not routed to the legitimate origin either)
    expect(replies.map((f) => f.type)).toEqual([MsgType.ERROR, MsgType.ERROR, MsgType.ERROR, MsgType.ERROR]);
    expect(replies.map((f) => f.requestId).sort()).toEqual([901, 902, 903, 904]);
    intruder.close();
    // the stage is intact: the pipeline continues exactly where it was
    const row = await origin.pipeline.step([res.tokens[res.tokens.length - 1]]);
    expect(bitEqual(row, ref.webgpu!.logits[res.tokens.length])).toBe(true);
    await origin.close();
  });

  it('CPU backend everywhere (origin + CPU compute nodes) is bit-identical to the CPU single node', async () => {
    const cpuNode = await spawnComputeNode({ backend: 'cpu' });
    try {
      const origin = await Origin.create({
        source: fsSource(dir),
        manifestUrl: `${stat.url.replace(/\/$/, '')}/manifest.json`,
        backend: 'cpu',
        peers: [{ url: cpuNode.url }],
        codec: 'f32',
        maxSeq: 256,
        plan: [{ nodeId: 'origin', start: 0, end: 4 }, { nodeId: cpuNode.id, start: 4, end: L }],
      });
      const res = await origin.pipeline.generate(PROMPT, { maxNewTokens: 8, keepLogits: true });
      expect(res.tokens).toEqual(ref.cpu!.tokens.slice(0, 8));
      for (let i = 0; i < res.logits.length; i++) expect(bitEqual(res.logits[i], ref.cpu!.logits[i])).toBe(true);
      await origin.close();
    } finally {
      await cpuNode.kill();
    }
  });
});
