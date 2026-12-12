/**
 * Self-healing: a compute node is killed abruptly (SIGKILL: no BYE, no clean socket shutdown by the
 * process) in the middle of a distributed generation. The origin must notice, re-plan the layers
 * over the survivors (or itself), replay the committed history and finish — with exactly the tokens
 * of the single-node run (and, with the lossless f32 codec, bit-identical logits at every step).
 *
 * Everything is real: separate OS processes with their own WebGPU device, real sockets (direct
 * WebSocket, and WebRTC DataChannels negotiated through the signaling server).
 */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { syntheticModel } from '../../src/model/synthetic.js';
import { fsSource, loadShards, readManifest, shardIdsFor, writePackage } from '../../src/model/package.js';
import { createStaticServer } from '../../src/server/static.js';
import { createSignalingServer } from '../../src/server/signaling.js';
import { Origin, type OriginEvent } from '../../src/node/origin.js';
import { ComputeNode } from '../../src/node/compute-node.js';
import { createHeadExecutor, createLayerExecutor } from '../../src/engine/backend.js';
import { LocalSegment, Pipeline, type GenerateResult } from '../../src/engine/pipeline.js';
import { bitEqual, cosineSimilarity } from '../../src/core/math.js';
import type { ActCodec } from '../../src/protocol/activation.js';
import { SignalingClient } from '../../src/net/signaling-client.js';
import fs from 'node:fs';
import path from 'node:path';
import { ROOT, modelPackage, spawnComputeNode, tmpDir, type SpawnedNode } from './helpers.js';

const L = 8;
const PROMPT = [11, 205, 37, 480, 3, 99, 150, 7, 64, 321, 18, 2];
const STEPS = 24;

let dir = '';
let stat: { url: string; close(): Promise<void> };
let sig: { url: string; close(): Promise<void> };
let ref: GenerateResult;
const spawned: SpawnedNode[] = [];

beforeAll(async () => {
  dir = tmpDir('nm-failover-');
  const w = syntheticModel({ seed: 42, dtype: 'q8_0', config: { numLayers: L, tieWordEmbeddings: false } });
  await writePackage(dir, w, { modelId: 'synthetic-q8_0' });
  stat = await createStaticServer({ root: dir });
  sig = await createSignalingServer({ port: 0 });
  const src = fsSource(dir);
  const m = await readManifest(src);
  const wl = await loadShards(src, m, shardIdsFor(m, { embed: true, head: true, layers: { start: 0, end: L } }));
  const p = new Pipeline(wl, [new LocalSegment(await createLayerExecutor('webgpu', wl, { start: 0, end: L }, 256))], await createHeadExecutor('webgpu', wl));
  ref = await p.generate(PROMPT, { maxNewTokens: STEPS, keepLogits: true });
  await p.dispose();
});

afterAll(async () => {
  await Promise.all(spawned.map((n) => n.kill('SIGKILL')));
  await stat?.close();
  await sig?.close();
});

function check(res: GenerateResult, exact: boolean): number {
  expect(res.tokens).toEqual(ref.tokens);
  let minCos = 1;
  for (let i = 0; i < ref.logits.length; i++) {
    if (exact) expect(bitEqual(res.logits[i], ref.logits[i]), `step ${i} logits must be bit-identical`).toBe(true);
    minCos = Math.min(minCos, cosineSimilarity(res.logits[i], ref.logits[i]));
  }
  expect(minCos).toBeGreaterThan(0.999);
  return minCos;
}

async function runWithKill(opts: {
  origin: Origin;
  victims: SpawnedNode[];
  killAtStep: number;
}): Promise<{ res: GenerateResult; events: OriginEvent[] }> {
  const events: OriginEvent[] = [];
  const res = await opts.origin.generate(PROMPT, {
    maxNewTokens: STEPS,
    keepLogits: true,
    onToken: (_id, step) => {
      // abrupt loss right before the next step is sent
      if (step === opts.killAtStep) for (const v of opts.victims) void v.kill('SIGKILL');
    },
  });
  return { res, events };
}

describe('self-healing pipeline (compute node killed mid-generation)', () => {
  it('direct WebSocket, f32: Node 1 killed at step 8 -> re-planned over Node 2 + origin, bit-identical to single node', async () => {
    const [a, b] = await Promise.all(['A', 'B'].map((name) => spawnComputeNode({ backend: 'webgpu', name })));
    spawned.push(a, b);
    const events: OriginEvent[] = [];
    const origin = await Origin.create({
      source: fsSource(dir),
      manifestUrl: `${stat.url.replace(/\/$/, '')}/manifest.json`,
      backend: 'webgpu',
      peers: [{ url: a.url }, { url: b.url }],
      codec: 'f32',
      maxSeq: 256,
      headLocal: 1,
      tailLocal: 1,
      onEvent: (e) => events.push(e),
    });
    expect(origin.plan.map((s) => s.nodeId)).toEqual(['origin', a.id, b.id, 'origin']);
    const { res } = await runWithKill({ origin, victims: [a], killAtStep: 8 });
    check(res, true);
    expect(res.recoveries.length).toBe(1);
    expect(res.recoveries[0].step).toBeGreaterThanOrEqual(9);
    expect(origin.plan.map((s) => s.nodeId)).toEqual(['origin', b.id, 'origin']);
    expect(events.some((e) => e.type === 'peer-lost' && e.ids.includes(a.id))).toBe(true);
    expect(events.some((e) => e.type === 'healed')).toBe(true);
    console.log(`[failover ws f32] healed in ${res.recoveries[0].ms.toFixed(0)} ms at step ${res.recoveries[0].step}, replayed ${res.recoveries[0].replayed} tokens (${res.recoveries[0].reason})`);
    await origin.close();
    await b.kill();
  });

  it('direct WebSocket, q8o: the last remote stage dies at step 4 -> identical tokens, cos > 0.999', async () => {
    const [a, b] = await Promise.all(['A', 'B'].map((name) => spawnComputeNode({ backend: 'webgpu', name })));
    spawned.push(a, b);
    const origin = await Origin.create({
      source: fsSource(dir),
      manifestUrl: `${stat.url.replace(/\/$/, '')}/manifest.json`,
      backend: 'webgpu',
      peers: [{ url: a.url }, { url: b.url }],
      codec: 'q8o' as ActCodec,
      maxSeq: 256,
      headLocal: 1,
      tailLocal: 1,
    });
    const { res } = await runWithKill({ origin, victims: [b], killAtStep: 4 });
    const minCos = check(res, false);
    expect(res.recoveries.length).toBe(1);
    expect(origin.plan.map((s) => s.nodeId)).toEqual(['origin', a.id, 'origin']);
    console.log(`[failover ws q8o] min cos ${minCos.toFixed(7)}, healed in ${res.recoveries[0].ms.toFixed(0)} ms`);
    await origin.close();
    await a.kill();
  });

  it('every remote stage dies -> the origin runs all layers itself and finishes bit-identically', async () => {
    const [a, b] = await Promise.all(['A', 'B'].map((name) => spawnComputeNode({ backend: 'webgpu', name })));
    spawned.push(a, b);
    const origin = await Origin.create({
      source: fsSource(dir),
      manifestUrl: `${stat.url.replace(/\/$/, '')}/manifest.json`,
      backend: 'webgpu',
      peers: [{ url: a.url }, { url: b.url }],
      codec: 'f32',
      maxSeq: 256,
    });
    const { res } = await runWithKill({ origin, victims: [a, b], killAtStep: 2 });
    check(res, true);
    expect(origin.plan).toEqual([{ nodeId: 'origin', start: 0, end: L }]);
    await origin.close();
  });

  it('WebRTC mesh (signaling-negotiated DataChannels), q8o: Node 1 killed at step 10 -> identical tokens', async () => {
    const room = 'failover-rtc-room-0123456789';
    const [a, b] = await Promise.all(
      ['A', 'B'].map((name) => spawnComputeNode({ backend: 'webgpu', name, signalingUrl: sig.url, room, transport: 'rtc', noListen: true })),
    );
    spawned.push(a, b);
    const client = await SignalingClient.connect(sig.url, { room, role: 'origin' });
    const { MeshConnector } = await import('../../src/net/mesh.js');
    const mesh = await MeshConnector.create({ signaling: client, transport: 'rtc' });
    const events: OriginEvent[] = [];
    const origin = await Origin.create({
      source: fsSource(dir),
      manifestUrl: `${stat.url.replace(/\/$/, '')}/manifest.json`,
      backend: 'webgpu',
      peers: [{ id: a.id }, { id: b.id }],
      dialer: mesh,
      signaling: client,
      id: client.peerId,
      codec: 'q8o',
      maxSeq: 256,
      headLocal: 1,
      tailLocal: 1,
      onEvent: (e) => events.push(e),
    });
    expect(origin.peers().map((p) => p.transport)).toEqual(['rtc', 'rtc']);
    expect(origin.plan.map((s) => s.nodeId)).toEqual(['origin', a.id, b.id, 'origin']);
    const { res } = await runWithKill({ origin, victims: [a], killAtStep: 10 });
    const minCos = check(res, false);
    expect(res.recoveries.length).toBe(1);
    expect(origin.plan.map((s) => s.nodeId)).toEqual(['origin', b.id, 'origin']);
    console.log(`[failover rtc q8o] min cos ${minCos.toFixed(7)}, healed in ${res.recoveries[0].ms.toFixed(0)} ms (${res.recoveries[0].reason})`);
    await origin.close();
    mesh.close();
    client.close();
    await b.kill();
  });
});

describe('a dropped WebRTC link to a node that is still in the room', () => {
  it('auto mesh, f32: the link dies at step 8 -> the node is redialed over relay, keeps its layers, bit-identical', async () => {
    const room = 'failover-rtcdrop-room-0123456789';
    const [a, b] = await Promise.all(
      ['A', 'B'].map((name) => spawnComputeNode({ backend: 'webgpu', name, signalingUrl: sig.url, room, transport: 'auto', noListen: true })),
    );
    spawned.push(a, b);
    const client = await SignalingClient.connect(sig.url, { room, role: 'origin' });
    const { MeshConnector } = await import('../../src/net/mesh.js');
    const logs: string[] = [];
    const mesh = await MeshConnector.create({ signaling: client, transport: 'auto', iceServers: [], log: (m) => logs.push(m) });
    const events: OriginEvent[] = [];
    const origin = await Origin.create({
      source: fsSource(dir),
      manifestUrl: `${stat.url.replace(/\/$/, '')}/manifest.json`,
      backend: 'webgpu',
      peers: [{ id: a.id }, { id: b.id }],
      dialer: mesh,
      signaling: client,
      id: client.peerId,
      codec: 'f32',
      maxSeq: 256,
      headLocal: 1,
      tailLocal: 1,
      onEvent: (e) => events.push(e),
      log: (m) => logs.push(m),
    });
    expect(origin.peers().map((p) => p.transport)).toEqual(['rtc', 'rtc']);
    const shape = () => origin.plan.map((s) => `${s.nodeId === 'origin' ? 'origin' : 'remote'}:${s.end - s.start}`);
    const before = shape();
    const res = await origin.generate(PROMPT, {
      maxNewTokens: STEPS,
      keepLogits: true,
      // the WebRTC path to A dies (as ICE failing while A's tab was stalled); A itself stays in the room
      onToken: (_id, step) => {
        if (step === 8) for (const l of mesh.links(a.id)) l.close();
      },
    });
    check(res, true);
    expect(res.recoveries.length).toBe(1);
    // A was redialed (over relay, no second WebRTC attempt) instead of being left out: both remotes keep a
    // stage of the same size (the re-added node may come second in the chain)
    expect(shape()).toEqual(before);
    expect(new Set(origin.plan.map((s) => s.nodeId))).toEqual(new Set(['origin', a.id, b.id]));
    const tr = Object.fromEntries(origin.peers().map((p) => [p.id, p.transport]));
    expect(tr).toEqual({ [a.id]: 'relay', [b.id]: 'rtc' });
    expect(logs.some((m) => new RegExp(`reconnected ${a.id} \\(relay\\)`).test(m))).toBe(true);
    console.log(`[rtc drop -> relay] healed in ${res.recoveries[0].ms.toFixed(0)} ms (${res.recoveries[0].reason})`);
    await origin.close();
    mesh.close();
    client.close();
    await Promise.all([a.kill(), b.kill()]);
  });
});

describe('a node keeps the stage of an origin that reconnects (parked stage)', () => {
  it('the origin\'s link dies mid-generation -> redial, the node reuses its GPU layers (nothing fetched), bit-identical', async () => {
    const room = 'failover-park-room-0123456789ab';
    const { ComputeNode } = await import('../../src/node/compute-node.js');
    const { MeshConnector } = await import('../../src/net/mesh.js');
    const nodeEvents: { type: string; [k: string]: unknown }[] = [];
    const nodeLogs: string[] = [];
    const node = await ComputeNode.start({
      backend: 'webgpu', name: 'P', listen: false, signalingUrl: sig.url, room, transport: 'auto', iceServers: [],
      onEvent: (e) => nodeEvents.push(e as never), log: (m) => nodeLogs.push(m),
    });
    const client = await SignalingClient.connect(sig.url, { room, role: 'origin' });
    const mesh = await MeshConnector.create({ signaling: client, transport: 'auto', iceServers: [] });
    const logs: string[] = [];
    const origin = await Origin.create({
      source: fsSource(dir),
      manifestUrl: `${stat.url.replace(/\/$/, '')}/manifest.json`,
      backend: 'webgpu',
      peers: [{ id: node.id }],
      dialer: mesh,
      signaling: client,
      id: client.peerId,
      codec: 'f32',
      maxSeq: 256,
      headLocal: 1,
      tailLocal: 1,
      log: (m) => logs.push(m),
    });
    const assigned = () => nodeEvents.filter((e) => e.type === 'assigned') as unknown as { bytesFetched: number; reused: boolean; range: { start: number; end: number } }[];
    expect(assigned().length).toBe(1);
    expect(assigned()[0].bytesFetched).toBeGreaterThan(0);
    const res = await origin.generate(PROMPT, {
      maxNewTokens: STEPS,
      keepLogits: true,
      onToken: (_id, step) => {
        if (step === 6) for (const l of mesh.links(node.id)) l.close();
      },
    });
    check(res, true);
    expect(res.recoveries.length).toBe(1);
    expect(origin.plan.map((s) => s.nodeId)).toEqual(['origin', node.id, 'origin']);
    // the node parked its stage when the link died and took it back on the reconnect's ASSIGN: no download, no upload
    expect(nodeLogs.some((m) => /kept for \d+ s/.test(m))).toBe(true);
    expect(nodeLogs.some((m) => /reconnected: reusing \[1,7\)/.test(m))).toBe(true);
    expect(assigned().length).toBe(2);
    expect(assigned()[1]).toMatchObject({ bytesFetched: 0, reused: true, range: { start: 1, end: 7 } });
    expect(node.stages.length).toBe(1);
    await origin.close();
    mesh.close();
    client.close();
    await node.close();
  });

  it('a parked stage is freed when nobody reclaims it, and never handed to another origin', async () => {
    const room = 'failover-park2-room-0123456789a';
    const { ComputeNode } = await import('../../src/node/compute-node.js');
    const { MeshConnector } = await import('../../src/net/mesh.js');
    const nodeLogs: string[] = [];
    const node = await ComputeNode.start({ backend: 'webgpu', name: 'Q', listen: false, signalingUrl: sig.url, room, transport: 'auto', iceServers: [], parkMs: 1500, log: (m) => nodeLogs.push(m) });
    const start = async () => {
      const client = await SignalingClient.connect(sig.url, { room, role: 'origin' });
      const mesh = await MeshConnector.create({ signaling: client, transport: 'auto', iceServers: [] });
      const origin = await Origin.create({
        source: fsSource(dir), manifestUrl: `${stat.url.replace(/\/$/, '')}/manifest.json`, backend: 'webgpu', peers: [{ id: node.id }],
        dialer: mesh, signaling: client, id: client.peerId, codec: 'f32', maxSeq: 256, headLocal: 1, tailLocal: 1,
      });
      return { client, mesh, origin };
    };
    const first = await start();
    const firstId = first.client.peerId;
    for (const l of first.mesh.links(node.id)) l.close();
    await new Promise((r) => setTimeout(r, 300));
    expect(nodeLogs.some((m) => m.includes(`origin ${firstId}: disconnected`) && /kept for 2 s/.test(m))).toBe(true);
    // another origin (different signaling id) gets a fresh stage, not the parked one
    const second = await start();
    expect(nodeLogs.some((m) => /reconnected/.test(m))).toBe(false);
    const res = await second.origin.generate(PROMPT, { maxNewTokens: 8, keepLogits: true });
    expect(res.tokens).toEqual(ref.tokens.slice(0, 8));
    // nobody reclaims the first origin's stage: freed after parkMs
    const t0 = Date.now();
    while (!nodeLogs.some((m) => m.includes(`origin ${firstId}: parked stage freed (not reclaimed in time)`)) && Date.now() - t0 < 5000) await new Promise((r) => setTimeout(r, 50));
    expect(nodeLogs.some((m) => m.includes(`origin ${firstId}: parked stage freed (not reclaimed in time)`))).toBe(true);
    for (const x of [first, second]) {
      await x.origin.close();
      x.mesh.close();
      x.client.close();
    }
    await node.close();
  });
});

describe('self-healing on the real model (Qwen3-0.6B Q8_0, 3 nodes)', () => {
  const pkg = modelPackage('qwen3-0.6b-q8_0');
  const goldenPath = path.join(ROOT, 'models/golden/qwen3-0.6b.json');
  const strict = process.env.NEUROMESH_REQUIRE_REAL === '1';
  it('Node 1 killed mid-generation -> healed, 32 tokens identical to the single node', async (ctx) => {
    if (!pkg || !fs.existsSync(goldenPath)) {
      if (strict) throw new Error('models/qwen3-0.6b-q8_0 or models/golden missing');
      return ctx.skip();
    }
    const prompt = (JSON.parse(fs.readFileSync(goldenPath, 'utf8')) as { cases: { name: string; ids: number[] }[] }).cases.find((c) => c.name === 'ja')!.ids;
    const steps = 32;
    const src = fsSource(pkg);
    const m = await readManifest(src);
    const n = m.config.numLayers;
    const w = await loadShards(src, m, shardIdsFor(m, { embed: true, head: true, layers: { start: 0, end: n } }));
    const single = new Pipeline(w, [new LocalSegment(await createLayerExecutor('webgpu', w, { start: 0, end: n }, 512))], await createHeadExecutor('webgpu', w));
    const want = await single.generate(prompt, { maxNewTokens: steps, keepLogits: true });
    await single.dispose();

    const st = await createStaticServer({ root: pkg });
    const [a, b] = await Promise.all(['A', 'B'].map((name) => spawnComputeNode({ backend: 'webgpu', name })));
    spawned.push(a, b);
    try {
      const origin = await Origin.create({
        source: src,
        manifestUrl: `${st.url}/manifest.json`,
        backend: 'webgpu',
        peers: [{ url: a.url }, { url: b.url }],
        codec: 'q8o',
        maxSeq: 512,
      });
      // default layout: origin [0,1) -> A -> B -> origin [24,28)
      expect(origin.plan.map((s) => s.nodeId)).toEqual(['origin', a.id, b.id, 'origin']);
      const t0 = performance.now();
      const res = await origin.generate(prompt, {
        maxNewTokens: steps,
        keepLogits: true,
        onToken: (_id, step) => {
          if (step === 12) void a.kill('SIGKILL');
        },
      });
      const ms = performance.now() - t0;
      expect(res.tokens).toEqual(want.tokens);
      let minCos = 1;
      for (let i = 0; i < want.logits.length; i++) minCos = Math.min(minCos, cosineSimilarity(res.logits[i], want.logits[i]));
      expect(minCos).toBeGreaterThan(0.999);
      expect(res.recoveries.length).toBe(1);
      expect(origin.plan.map((s) => s.nodeId)).toEqual(['origin', b.id, 'origin']);
      const r = res.recoveries[0];
      console.log(
        `[failover qwen3 q8_0] ${steps} tokens identical, min cos ${minCos.toFixed(7)}; Node 1 killed after step 12, healed at step ${r.step} in ${r.ms.toFixed(0)} ms (re-assign + replay of ${r.replayed} tokens), total ${(ms / 1000).toFixed(1)} s`,
      );
      await origin.close();
    } finally {
      await b.kill();
      await st.close();
    }
  });
});

describe('layout failures and protocol hygiene (review regressions)', () => {
  it('a peer added later that refuses its ASSIGN is left out: the layout is rebuilt and the answer stays bit-identical', async () => {
    const [a, b] = await Promise.all(['A', 'B'].map((name) => spawnComputeNode({ backend: 'webgpu', name })));
    spawned.push(a, b);
    // C answers HELLO but fails every ASSIGN (its model source is unavailable)
    const c = await ComputeNode.start({
      backend: 'cpu',
      name: 'C',
      openSource: async () => {
        throw new Error('model source unavailable');
      },
    });
    const events: OriginEvent[] = [];
    const origin = await Origin.create({
      source: fsSource(dir),
      manifestUrl: `${stat.url.replace(/\/$/, '')}/manifest.json`,
      backend: 'webgpu',
      peers: [{ url: a.url }, { url: b.url }],
      codec: 'f32',
      maxSeq: 256,
      headLocal: 1,
      tailLocal: 1,
      onEvent: (e) => events.push(e),
    });
    await origin.addPeer({ url: c.url }); // added after create: its successor must still learn its URL
    await origin.rebalance(); // C refuses -> re-layout over A and B
    expect(origin.plan.map((s) => s.nodeId)).toEqual(['origin', a.id, b.id, 'origin']);
    expect(origin.peers().map((p) => p.id)).toContain(c.id); // alive, just not used
    const res = await origin.generate(PROMPT, { maxNewTokens: STEPS, keepLogits: true });
    check(res, true);
    expect(res.recoveries.length).toBe(0);
    await origin.close();
    await c.close();
    await Promise.all([a.kill(), b.kill()]);
  });

  it('start-up: a peer that refuses its first ASSIGN and a peer too small for any layer are left out; the origin starts anyway', async () => {
    const [a] = await Promise.all(['A'].map((name) => spawnComputeNode({ backend: 'webgpu', name })));
    spawned.push(a);
    const bad = await ComputeNode.start({
      backend: 'cpu',
      name: 'bad-source',
      openSource: async () => {
        throw new Error('model source unavailable');
      },
    });
    const tiny = await ComputeNode.start({ backend: 'cpu', name: 'tiny', memBudgetBytes: 1 });
    const events: OriginEvent[] = [];
    const origin = await Origin.create({
      source: fsSource(dir),
      manifestUrl: `${stat.url.replace(/\/$/, '')}/manifest.json`,
      backend: 'webgpu',
      peers: [{ url: a.url }, { url: bad.url }, { url: tiny.url }],
      codec: 'f32',
      maxSeq: 256,
      headLocal: 1,
      tailLocal: 1,
      onEvent: (e) => events.push(e),
    });
    const remotes = origin.plan.filter((s) => s.nodeId !== 'origin').map((s) => s.nodeId);
    expect(remotes).not.toContain(bad.id);
    expect(remotes).not.toContain(tiny.id);
    expect(events.some((e) => e.type === 'peer-refused' && e.id === bad.id)).toBe(true);
    check(await origin.generate(PROMPT, { maxNewTokens: STEPS, keepLogits: true }), true);
    await origin.close();
    await Promise.all([bad.close(), tiny.close(), a.kill()]);
  });

  it('mesh over WebSocket links (origin and stages dial ws): ids are proven over signaling, chain works, an impostor is refused', async () => {
    const room = 'failover-ws-vouch-room-0123456789';
    const [a, b] = await Promise.all(['A', 'B'].map((name) => spawnComputeNode({ backend: 'webgpu', name, signalingUrl: sig.url, room, transport: 'ws' })));
    spawned.push(a, b);
    const client = await SignalingClient.connect(sig.url, { room, role: 'origin' });
    const { MeshConnector } = await import('../../src/net/mesh.js');
    const mesh = await MeshConnector.create({ signaling: client, transport: 'ws' });
    const origin = await Origin.create({
      source: fsSource(dir),
      manifestUrl: `${stat.url.replace(/\/$/, '')}/manifest.json`,
      backend: 'webgpu',
      peers: [{ id: a.id }, { id: b.id }],
      dialer: mesh,
      signaling: client,
      id: client.peerId,
      codec: 'f32',
      maxSeq: 256,
      headLocal: 1,
      tailLocal: 1,
    });
    expect(origin.peers().map((p) => p.transport)).toEqual(['ws', 'ws']);
    expect(origin.plan.map((s) => s.nodeId)).toEqual(['origin', a.id, b.id, 'origin']);
    check(await origin.generate(PROMPT, { maxNewTokens: STEPS, keepLogits: true }), true);

    // a WS client that claims to be the origin (a room member) cannot prove it: its ASSIGN is refused
    const { connectWsLink } = await import('../../src/net/ws-link.js');
    const wire = await import('../../src/node/wire.js');
    const { MsgType } = await import('../../src/protocol/frame.js');
    const imp = await connectWsLink(b.url, client.peerId);
    let ready = false;
    const outcome = await new Promise<string>((resolve) => {
      imp.onFrame = (bytes) => {
        const f = wire.parse(bytes);
        if (f.type === MsgType.READY) ready = true;
        if (f.type === MsgType.ERROR) resolve(`error: ${wire.errorInfo(f).message}`);
      };
      imp.onClose = () => resolve('closed');
      imp.send(
        wire.assign(77, {
          pipelineId: 'pl-x',
          modelId: 'synthetic-q8_0',
          manifestUrl: `${stat.url.replace(/\/$/, '')}/manifest.json`,
          range: { start: 1, end: 2 },
          maxSeq: 16,
          codec: 'f32',
          nextPeer: client.peerId,
          prevPeer: client.peerId,
          stageIndex: 1,
        }),
      );
    });
    // the unproven link is closed and its ASSIGN dropped (never executed)
    expect(outcome).toMatch(/closed|not proven/);
    expect(ready).toBe(false);
    imp.close();
    // the real pipeline is untouched
    await origin.reset();
    check(await origin.generate(PROMPT, { maxNewTokens: STEPS, keepLogits: true }), true);
    await origin.close();
    mesh.close();
    client.close();
    await Promise.all([a.kill(), b.kill()]);
  });

  it('a stage answers an incoming ERROR with silence (no ERROR ping-pong between two nodes)', async () => {
    const errors: string[] = [];
    const n = await ComputeNode.start({ backend: 'cpu', name: 'N', onEvent: (e) => e.type === 'error' && errors.push(e.message) });
    const { connectWsLink } = await import('../../src/net/ws-link.js');
    const link = await connectWsLink(n.url, 'prober');
    let received = 0;
    link.onFrame = () => void received++;
    // a FORWARD without an assignment is answered with exactly one ERROR ...
    const wire = await import('../../src/node/wire.js');
    link.send(wire.forward(1, 1, { pos0: 0, nTok: 1, hidden: 64, codec: 'f32', hop: 0, x: new Float32Array(64) }));
    // ... and an ERROR is never answered
    link.send(wire.error(2, 1, 'x', 'unsolicited error'));
    await new Promise((r) => setTimeout(r, 500));
    expect(received).toBe(1);
    link.close();
    await n.close();
  });
});
