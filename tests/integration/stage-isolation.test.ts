/**
 * Regression tests from an adversarial review of a compute node that serves several origins:
 *  - an origin addresses only its own pipeline: FORWARD / TRUNCATE / KV_EXPORT with another sequence id
 *    are refused, and the stage stamps its own sequence id on what it forwards (no cross-origin injection);
 *  - a FORWARD whose hop does not fit the stage's place in the pipeline (a cycle built by a malicious
 *    plan) is refused instead of looping;
 *  - a stage cannot be its own neighbour;
 *  - BYE 'release' frees only that origin's stage and keeps the link;
 *  - the memory budget is checked on every ASSIGN (also a re-ASSIGN of the same layers with a larger
 *    context), and a failed ASSIGN leaves nothing of the origin behind.
 * Real executors (CPU), real WebSocket links, hand-built protocol frames.
 */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { syntheticModel } from '../../src/model/synthetic.js';
import { writePackage } from '../../src/model/package.js';
import { createStaticServer } from '../../src/server/static.js';
import { ComputeNode } from '../../src/node/compute-node.js';
import { connectWsLink } from '../../src/net/ws-link.js';
import { decodeFrame, MsgType, type Frame } from '../../src/protocol/frame.js';
import type { Link } from '../../src/net/link.js';
import * as wire from '../../src/node/wire.js';
import { tmpDir } from './helpers.js';
import { Origin } from '../../src/node/origin.js';
import { fsSource } from '../../src/model/package.js';

const L = 4;
let manifestUrl = '';
let hidden = 0;
let pkgDir = '';
const closers: (() => Promise<void> | void)[] = [];

beforeAll(async () => {
  const dir = (pkgDir = tmpDir('nm-iso-'));
  const w = syntheticModel({ seed: 7, config: { numLayers: L, tieWordEmbeddings: false } });
  hidden = w.config.hiddenSize;
  await writePackage(dir, w, { modelId: 'synthetic-iso' });
  const stat = await createStaticServer({ root: dir });
  closers.push(() => stat.close());
  manifestUrl = `${stat.url.replace(/\/$/, '')}/manifest.json`;
});

afterAll(async () => {
  for (const c of closers.reverse()) await c();
});

/** A raw protocol client: send a frame, wait for the reply with the same request id. */
async function client(url: string, id: string): Promise<{ link: Link; req(frame: Uint8Array, rid: number): Promise<Frame>; frames: Frame[] }> {
  const link = await connectWsLink(url, id);
  const frames: Frame[] = [];
  const waiters = new Map<number, (f: Frame) => void>();
  link.onFrame = (b) => {
    const f = decodeFrame(b);
    frames.push(f);
    waiters.get(f.requestId)?.(f);
  };
  closers.push(() => link.close());
  return {
    link,
    frames,
    req: (frame, rid) =>
      new Promise<Frame>((resolve, reject) => {
        const t = setTimeout(() => reject(new Error(`no reply to request ${rid}`)), 20_000);
        waiters.set(rid, (f) => {
          clearTimeout(t);
          waiters.delete(rid);
          resolve(f);
        });
        link.send(frame);
      }),
  };
}

const assignMsg = (range: { start: number; end: number }, maxSeq = 32, extra: Partial<{ nextPeer: string | null; prevPeer: string; stageIndex: number }> = {}) => ({
  pipelineId: 'pl-test',
  modelId: 'synthetic-iso',
  manifestUrl,
  range,
  maxSeq,
  codec: 'f32' as const,
  nextPeer: null,
  stageIndex: 1,
  ...extra,
});

const act = (pos0: number, hop: number) => ({ pos0, nTok: 1, hidden, codec: 'f32' as const, hop, x: new Float32Array(hidden).fill(0.01) });

async function node(memBudgetBytes = 0): Promise<ComputeNode> {
  const n = await ComputeNode.start({ backend: 'cpu', listen: true, host: '127.0.0.1', port: 0, memBudgetBytes });
  closers.push(() => n.close());
  return n;
}

describe('compute node: per-origin isolation', () => {
  it('sequence ids and hops are enforced; a stage forwards with its own sequence id', async () => {
    const n = await node();
    const a = await client(n.url, 'origin-a');
    const SA = 0x1234;
    const ready = await a.req(wire.assign(1, assignMsg({ start: 1, end: 3 }), SA), 1);
    expect(ready.type).toBe(MsgType.READY);

    // the origin's own pipeline: hop 0, its sequence id -> result comes back with that id and hop = stageIndex
    const ok = await a.req(wire.forward(2, SA, act(0, 0)), 2);
    expect(ok.type).toBe(MsgType.FORWARD);
    expect(ok.seqId).toBe(SA);
    expect(wire.activation(ok).hop).toBe(1);

    // another sequence id over the origin's own link (e.g. a pipeline it saw as a stage): refused
    const forged = await a.req(wire.forward(3, 0x9999, act(1, 0)), 3);
    expect(forged.type).toBe(MsgType.ERROR);
    // control messages with another sequence id: refused
    expect((await a.req(wire.truncate(4, 0x9999, 0), 4)).type).toBe(MsgType.ERROR);
    expect((await a.req(wire.kvExport(5, 0x9999, 'f32'), 5)).type).toBe(MsgType.ERROR);
    // a hop that does not fit the stage's place (stage 1 takes hop 0 only): refused, nothing computed
    const loop = await a.req(wire.forward(6, SA, act(1, 1)), 6);
    expect(loop.type).toBe(MsgType.ERROR);
    expect(wire.errorInfo(loop).message).toMatch(/hop/);
    // the stage is intact: TRUNCATE with its own id reports the one position computed so far
    const t = await a.req(wire.truncate(7, SA, 1), 7);
    expect(t.type).toBe(MsgType.ACK);
    expect(n.stages).toHaveLength(1);
  });

  it('a stage cannot be its own neighbour', async () => {
    const n = await node();
    const a = await client(n.url, 'origin-b');
    const r = await a.req(wire.assign(1, assignMsg({ start: 1, end: 3 }, 32, { nextPeer: n.id }), 77), 1);
    expect(r.type).toBe(MsgType.ERROR);
    expect(wire.errorInfo(r).message).toMatch(/own neighbour/);
    expect(n.stages).toHaveLength(0);
  });

  it("BYE 'release' frees only that origin's stage and keeps its link", async () => {
    const n = await node();
    const a = await client(n.url, 'origin-c');
    const b = await client(n.url, 'origin-d');
    expect((await a.req(wire.assign(1, assignMsg({ start: 1, end: 3 }), 11), 1)).type).toBe(MsgType.READY);
    expect((await b.req(wire.assign(1, assignMsg({ start: 0, end: 2 }), 22), 1)).type).toBe(MsgType.READY);
    expect(n.stages.map((s) => s.origin).sort()).toEqual(['origin-c', 'origin-d']);
    a.link.send(wire.bye(0, 'release'));
    for (let i = 0; i < 100 && n.stages.length > 1; i++) await new Promise((r) => setTimeout(r, 20));
    expect(n.stages.map((s) => s.origin)).toEqual(['origin-d']);
    expect(a.link.open).toBe(true);
    // the released origin is no longer served; the other one is
    expect((await a.req(wire.forward(2, 11, act(0, 0)), 2)).type).toBe(MsgType.ERROR);
    expect((await b.req(wire.forward(2, 22, act(0, 0)), 2)).type).toBe(MsgType.FORWARD);
    // and it can come back with a new ASSIGN on the same link
    expect((await a.req(wire.assign(3, assignMsg({ start: 1, end: 3 }), 11), 3)).type).toBe(MsgType.READY);
    expect(n.stages).toHaveLength(2);
  });

  it('the memory budget is checked on every ASSIGN; a failed ASSIGN leaves nothing behind', async () => {
    // a budget that holds layers [1,3) at maxSeq 32 but not at a much longer context
    const probe = await node();
    const p = await client(probe.url, 'probe');
    expect((await p.req(wire.assign(1, assignMsg({ start: 1, end: 3 }, 32), 5), 1)).type).toBe(MsgType.READY);
    const small = probe.stages.length; // 1
    expect(small).toBe(1);
    const { stageStateBytes } = await import('../../src/core/executor.js');
    const { readManifest, httpSource, shardIdsFor } = await import('../../src/model/package.js');
    const m = await readManifest(httpSource(manifestUrl.replace(/manifest\.json$/, '')));
    const weights = shardIdsFor(m, { layers: { start: 1, end: 3 } }).reduce((s, id) => s + m.shards.find((x) => x.id === id)!.bytes, 0);
    const fits = weights + stageStateBytes(m.config, { start: 1, end: 3 }, 32);
    const tooBig = weights + stageStateBytes(m.config, { start: 1, end: 3 }, 1024);
    expect(tooBig).toBeGreaterThan(fits);

    const n = await node(Math.floor((fits + tooBig) / 2));
    const a = await client(n.url, 'origin-e');
    expect((await a.req(wire.assign(1, assignMsg({ start: 1, end: 3 }, 32), 9), 1)).type).toBe(MsgType.READY);
    // same layers, longer context: over budget -> refused, and the old stage is gone too
    const r = await a.req(wire.assign(2, assignMsg({ start: 1, end: 3 }, 1024), 9), 2);
    expect(r.type).toBe(MsgType.ERROR);
    expect(wire.errorInfo(r).message).toMatch(/budget/);
    expect(n.stages).toHaveLength(0);
    // a second origin's stage counts against the same budget
    expect((await a.req(wire.assign(3, assignMsg({ start: 1, end: 3 }, 32), 9), 3)).type).toBe(MsgType.READY);
    const b = await client(n.url, 'origin-f');
    const rb = await b.req(wire.assign(1, assignMsg({ start: 1, end: 3 }, 32), 10), 1);
    expect(rb.type).toBe(MsgType.ERROR);
    expect(wire.errorInfo(rb).message).toMatch(/other origins/);
    expect(n.stages.map((s) => s.origin)).toEqual(['origin-e']);
  });

  it('an origin that moves its stage away releases it on the old node (which stays connected)', async () => {
    const n1 = await node();
    const n2 = await node();
    const o = await Origin.create({
      source: fsSource(pkgDir),
      manifestUrl,
      backend: 'cpu',
      peers: [{ url: n1.url }, { url: n2.url }],
      codec: 'f32',
      maxSeq: 64,
      plan: [{ nodeId: 'origin', start: 0, end: 1 }, { nodeId: n1.id, start: 1, end: 3 }, { nodeId: 'origin', start: 3, end: L }],
    });
    closers.push(() => o.close());
    const PROMPT = [3, 14, 15, 92, 65];
    const before = await o.pipeline.generate(PROMPT, { maxNewTokens: 4, temperature: 0 });
    await o.migrateStage(n1.id, n2.id, 'f32');
    for (let i = 0; i < 100 && n1.stages.length > 0; i++) await new Promise((r) => setTimeout(r, 20));
    expect(n1.stages).toHaveLength(0);
    expect(n2.stages).toHaveLength(1);
    expect(o.peers().find((p) => p.id === n1.id)).toBeDefined(); // still connected, may get a stage again
    // the moved stage continues the same sequence (its KV came along, with the origin's sequence id)
    const more = await o.pipeline.generate([before.tokens[before.tokens.length - 1]], { maxNewTokens: 3, temperature: 0 });
    await o.pipeline.reset();
    const whole = await o.pipeline.generate(PROMPT, { maxNewTokens: 8, temperature: 0 });
    expect([...before.tokens, ...more.tokens]).toEqual(whole.tokens.slice(0, 7));
  });
});
