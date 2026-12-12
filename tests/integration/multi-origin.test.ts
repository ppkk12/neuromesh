/**
 * Mutual-aid mode: every device is an origin AND a compute node (paired on the signaling server), with
 * one contribution ledger per device. Real executors, real WebRTC DataChannels between the devices.
 *
 *  1. pairing is server-stamped; an origin never plans onto its own device's compute node;
 *  2. two origins generate CONCURRENTLY through the same compute node (one stage per origin, routed by
 *     the origins' sequence ids): both answers are identical to the single-node reference;
 *  3. the node's fair queue serves the origin whose device contributed compute to it first: with three
 *     origins competing for the node (each pipeline is lockstep, so the order only matters with 3+),
 *     the contributing origin wins most contended scheduling decisions, the others still progress.
 */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { syntheticModel } from '../../src/model/synthetic.js';
import { fsSource, loadShards, readManifest, shardIdsFor, writePackage } from '../../src/model/package.js';
import { createStaticServer } from '../../src/server/static.js';
import { createSignalingServer } from '../../src/server/signaling.js';
import { SignalingClient } from '../../src/net/signaling-client.js';
import { MeshConnector } from '../../src/net/mesh.js';
import { Origin } from '../../src/node/origin.js';
import { ComputeNode } from '../../src/node/compute-node.js';
import { ContributionLedger } from '../../src/node/ledger.js';
import { createHeadExecutor, createLayerExecutor } from '../../src/engine/backend.js';
import { LocalSegment, Pipeline, type GenerateResult } from '../../src/engine/pipeline.js';
import { tmpDir } from './helpers.js';

const L = 6;
const PROMPT = [11, 205, 37, 480, 3, 99, 150, 7];
const STEPS = 20;
const ROOM = 'multiOriginRoom_' + 'x'.repeat(8);

interface Device {
  name: string;
  ledger: ContributionLedger;
  node: ComputeNode;
  sig: SignalingClient;
  mesh: MeshConnector;
  origin?: Origin;
}

let manifestUrl = '';
let dir = '';
let ref: GenerateResult;
const closers: (() => Promise<void> | void)[] = [];

beforeAll(async () => {
  dir = tmpDir('nm-multi-');
  const w = syntheticModel({ seed: 42, config: { numLayers: L, tieWordEmbeddings: false } });
  await writePackage(dir, w, { modelId: 'synthetic-multi' });
  const stat = await createStaticServer({ root: dir });
  closers.push(() => stat.close());
  manifestUrl = `${stat.url.replace(/\/$/, '')}/manifest.json`;
  const src = fsSource(dir);
  const m = await readManifest(src);
  const wl = await loadShards(src, m, shardIdsFor(m, { embed: true, head: true, layers: { start: 0, end: L } }));
  const p = new Pipeline(wl, [new LocalSegment(await createLayerExecutor('cpu', wl, { start: 0, end: L }, 256))], await createHeadExecutor('cpu', wl));
  ref = await p.generate(PROMPT, { maxNewTokens: STEPS, temperature: 0 });
  await p.dispose();
});

afterAll(async () => {
  for (const c of closers.reverse()) await c();
});

async function device(sigUrl: string, name: string): Promise<Device> {
  // small credit unit: this test's short generations are enough to reach the maximum weight
  const ledger = new ContributionLedger(undefined, 200);
  const node = await ComputeNode.start({ backend: 'cpu', name: `${name}-compute`, listen: false, signalingUrl: sigUrl, room: ROOM, transport: 'rtc', iceServers: [], ledger });
  const sig = await SignalingClient.connect(sigUrl, { room: ROOM, role: 'origin', meta: { name } });
  const mesh = await MeshConnector.create({ signaling: sig, transport: 'rtc', iceServers: [] });
  // the device's two connections prove they belong together with a secret token
  const token = crypto.randomUUID().replace(/-/g, '');
  const [a, b] = await Promise.all([sig.pair(token), node.signaling!.pair(token)]);
  expect(a).toBe(node.id);
  expect(b).toBe(sig.peerId);
  ledger.pairedOf = (originId) => node.signaling!.peer(originId)?.paired;
  const d: Device = { name, ledger, node, sig, mesh };
  closers.push(async () => {
    await d.origin?.close();
    mesh.close();
    sig.close();
    await node.close();
  });
  return d;
}

async function originOf(d: Device, computeIds: string[]): Promise<Origin> {
  d.origin = await Origin.create({
    source: fsSource(dir),
    manifestUrl,
    backend: 'cpu',
    peers: computeIds.map((id) => ({ id })),
    dialer: d.mesh,
    signaling: d.sig,
    id: d.sig.peerId,
    codec: 'f32',
    maxSeq: 256,
    headLocal: 1,
    tailLocal: 1,
    ledger: d.ledger,
  });
  return d.origin;
}

describe('multi-origin mutual aid', () => {
  it('pairing, concurrent origins through one compute node (identical outputs), contribution-weighted fair queue', async () => {
    const sig = await createSignalingServer({ port: 0 });
    closers.push(() => sig.close());
    const [d1, d2, d3, d4] = [await device(sig.url, 'D1'), await device(sig.url, 'D2'), await device(sig.url, 'D3'), await device(sig.url, 'D4')];
    // other members see the server-stamped pairing (and nobody can set it through meta)
    expect(d3.sig.peer(d1.sig.peerId)?.paired).toBe(d1.node.id);
    expect(d3.sig.peer(d1.node.id)?.paired).toBe(d1.sig.peerId);

    // phase 1: D2's compute node works for D1's origin -> D1 owes D2 (credit for D2's origin at D1's node)
    const o1 = await originOf(d1, [d2.node.id]);
    expect(o1.plan.map((s) => s.nodeId)).toEqual(['origin', d2.node.id, 'origin']);
    for (let i = 0; i < 6; i++) {
      await o1.reset();
      const r = await o1.generate(PROMPT, { maxNewTokens: STEPS, temperature: 0 });
      expect(r.tokens).toEqual(ref.tokens);
    }
    expect(d1.ledger.received.get(d2.node.id)).toBeGreaterThan(0);
    expect(d2.ledger.given.get(d1.sig.peerId)).toBe(d1.ledger.received.get(d2.node.id)); // both sides counted the same work
    expect(d1.ledger.weight(d2.sig.peerId)).toBeGreaterThan(1);
    expect(d1.ledger.weight(d3.sig.peerId)).toBe(1);

    // an origin's own rediscovery never adds its own device's compute node
    await o1.rebalance();
    expect(o1.plan.some((s) => s.nodeId === d1.node.id)).toBe(false);

    // phase 2: D2, D3 and D4 all use D1's compute node, at the same time
    const o2 = await originOf(d2, [d1.node.id]);
    const o3 = await originOf(d3, [d1.node.id]);
    const o4 = await originOf(d4, [d1.node.id]);
    expect(d1.node.stages.map((s) => s.origin).sort()).toEqual([d2.sig.peerId, d3.sig.peerId, d4.sig.peerId].sort());
    const before = d1.node.scheduler.decisions.length;
    const runs = async (o: Origin) => {
      const out: GenerateResult[] = [];
      for (let i = 0; i < 3; i++) {
        await o.reset();
        out.push(await o.generate(PROMPT, { maxNewTokens: STEPS, temperature: 0 }));
      }
      return out;
    };
    const [r2, r3, r4] = await Promise.all([runs(o2), runs(o3), runs(o4)]);
    for (const r of [...r2, ...r3, ...r4]) expect(r.tokens).toEqual(ref.tokens);

    // flows are per link: `o:<peerId>#<n>`
    const isFlow2 = (f: string) => f.startsWith(`o:${d2.sig.peerId}#`);
    // decisions where the contributor's job competed with another origin's
    const contended = d1.node.scheduler.decisions.slice(before).filter((d) => d.waiting.some(isFlow2));
    const wins2 = contended.filter((d) => isFlow2(d.flow)).length;
    const others = d1.node.scheduler.decisions.slice(before).filter((d) => !isFlow2(d.flow)).length;
    console.log(
      `[multi-origin] D1's node: ${d1.node.scheduler.decisions.length - before} contended decisions; when D2 (contributor) was waiting it won ${wins2}/${contended.length}; D3/D4 won ${others} decisions in total`,
    );
    expect(contended.length).toBeGreaterThan(5);
    expect(wins2 / contended.length).toBeGreaterThan(0.85);
    expect(others).toBeGreaterThan(0); // the others are not starved
    // D1 gave work to both; D2's credit shrinks as D1 pays it back
    expect(d1.ledger.given.get(d2.sig.peerId)).toBeGreaterThan(0);
    expect(d1.ledger.given.get(d3.sig.peerId)).toBeGreaterThan(0);
    expect(d1.ledger.given.get(d4.sig.peerId)).toBeGreaterThan(0);
  }, 300_000);
});
