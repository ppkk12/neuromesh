/**
 * Public pools + contribution credits over the real Node signaling server and real WebSocket clients:
 * GET /pools aggregation, server-side lent-GiB x time accrual (heartbeats, clamping, silent gaps, duplicate
 * connections), origin work reports (capped, self/paired refused), server-stamped tiers, and the compute node's
 * scheduler giving a higher-tier origin priority.
 */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { CREDIT_RULES, TIER_WEIGHT } from '../../src/net/credits.js';
import { SignalingClient, type CreditInfo } from '../../src/net/signaling-client.js';
import { createSignalingServer, type SignalingServer } from '../../src/server/signaling.js';
import { ComputeNode } from '../../src/node/compute-node.js';
import { FairScheduler } from '../../src/node/scheduler.js';

let t = 1_700_000_000_000;
let srv: SignalingServer;
let http = '';
const clients: SignalingClient[] = [];
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const tok = (c: string) => c.repeat(43);
let roomSeq = 0;
const newRoom = () => `credit-room-${Date.now().toString(36)}-${roomSeq++}`;

async function join(room: string, role: 'origin' | 'compute', credit?: string, lend?: number): Promise<SignalingClient> {
  const c = await SignalingClient.connect(srv.url, { room, role, ...(credit ? { credit } : {}), ...(lend !== undefined ? { lend } : {}) });
  clients.push(c);
  return c;
}
async function until<T>(f: () => T | undefined | null | false, what: string, ms = 5000): Promise<T> {
  const t0 = Date.now();
  for (;;) {
    const v = f();
    if (v) return v;
    if (Date.now() - t0 > ms) throw new Error(`timeout: ${what}`);
    await sleep(10);
  }
}
/** heartbeat and wait until the server answered it */
async function hb(c: SignalingClient, dt: number, lend?: number): Promise<CreditInfo> {
  t += dt;
  const got = new Promise<CreditInfo>((res) => {
    const off = c.on('credit', (x) => (off(), res(x)));
  });
  c.heartbeat(lend);
  return got;
}

beforeAll(async () => {
  srv = await createSignalingServer({ now: () => t });
  http = srv.url.replace(/^ws/, 'http');
});
afterAll(async () => {
  for (const c of clients) c.close();
  await srv.close();
});

describe('public pools + credits (Node signaling server)', () => {
  it('GET /pools: per-pool online devices and lent GiB (clamped), CORS, private rooms not listed', async () => {
    const a1 = await join('public-qwen35-4b', 'origin', tok('a'));
    const a2 = await join('public-qwen35-4b', 'compute', tok('a'), 4);
    await join('public-qwen35-4b', 'compute', tok('b'), 1e9);
    await join('public-nanbeige43-3b', 'compute', undefined, 2);
    await join(newRoom(), 'compute', tok('c'), 16); // a private room
    const pt = 'p'.repeat(30);
    await Promise.all([a1.pair(pt), a2.pair(pt)]);
    const r = await fetch(`${http}/pools`, { headers: { origin: 'https://neuromesh.example' } });
    expect(r.status).toBe(200);
    expect(r.headers.get('access-control-allow-origin')).toBe('*');
    const body = (await r.json()) as { pools: { id: string; devices: number; compute: number; lentGiB: number }[] };
    const byId = Object.fromEntries(body.pools.map((p) => [p.id, p]));
    expect(Object.keys(byId)).toEqual(['public-nanbeige43-3b', 'public-qwen35-4b', 'public-qwen38-27b', 'public-qwen4-35b-a3b']);
    expect(byId['public-qwen35-4b']).toEqual({ id: 'public-qwen35-4b', devices: 2, compute: 2, lentGiB: 4 + 16 });
    expect(byId['public-nanbeige43-3b']).toEqual({ id: 'public-nanbeige43-3b', devices: 1, compute: 1, lentGiB: 2 });
    expect(byId['public-qwen38-27b'].devices).toBe(0);
    expect(srv.pools().reduce((s, p) => s + p.devices, 0)).toBe(3);
    expect((await fetch(`${http}/pools`, { method: 'OPTIONS' })).status).toBe(204);
  });

  it('accrues lent GiB x time from heartbeats; clamps the amount, pays a silent gap at most the grace period', async () => {
    const room = newRoom();
    const c = await join(room, 'compute', tok('d'), 4);
    const first = await until(() => c.lastCredit, 'credit after join');
    expect(first).toMatchObject({ balance: 0, tier: 0, tierName: 'Standard', lend: 4, rate: 4 });
    let v!: CreditInfo;
    for (let i = 0; i < 15; i++) v = await hb(c, 20_000); // 5 min at 4 GiB
    expect(v.balance).toBeCloseTo(20, 1);
    // a declared 1e9 GiB is paid as 16
    v = await hb(c, 20_000, 1e9);
    expect(v.lend).toBe(16);
    const before = v.balance;
    v = await hb(c, 15_000);
    expect(v.balance - before).toBeCloseTo((15 / 60) * 16, 1);
    // ten silent minutes (frozen tab): only graceMs is paid
    const b2 = v.balance;
    v = await hb(c, 10 * 60_000);
    expect(v.balance - b2).toBeCloseTo((CREDIT_RULES.graceMs / 60_000) * 16, 1);
    // an origin's heartbeat earns nothing
    const o = await join(room, 'origin', tok('d'));
    const ob = await until(() => o.lastCredit, 'origin credit');
    t += 60_000;
    o.heartbeat(16);
    await sleep(100);
    expect(o.lastCredit!.balance).toBe(ob.balance);
  });

  it('two connections of one device do not earn time twice', async () => {
    const room = newRoom();
    const x = await join(room, 'compute', tok('e'), 8);
    const y = await join(room, 'compute', tok('e'), 8);
    for (let i = 0; i < 6; i++) {
      await hb(x, 10_000);
      await hb(y, 10_000);
    }
    // (every connection of the device is told the balance: wait for the last one)
    await sleep(100);
    const v = y.lastCredit!;
    // 2 minutes of wall time at 8 GiB, not 4 minutes
    expect(v.balance).toBeCloseTo(16, 1);
  });

  it('work reports pay the compute device (capped); self-reports and paired reports are ignored', async () => {
    const room = newRoom();
    const origin = await join(room, 'origin', tok('f'));
    const comp = await join(room, 'compute', tok('g'), 1);
    const own = await join(room, 'compute', tok('f'), 1); // origin's own device
    await until(() => comp.lastCredit && own.lastCredit, 'initial credits');
    t += 10_000;
    origin.reportWork(comp.peerId, 2000 * 10); // 10 credits
    const v1 = await until(() => (comp.lastCredit!.balance > 0 ? comp.lastCredit : null), 'work credit');
    expect(v1.balance).toBeCloseTo(10, 3);
    // a huge report 1 s later is capped at 1 s of maximum throughput
    t += 1000;
    origin.reportWork(comp.peerId, 1e12);
    const v2 = await until(() => (comp.lastCredit!.balance > v1.balance ? comp.lastCredit : null), 'capped credit');
    expect(v2.balance - v1.balance).toBeCloseTo(CREDIT_RULES.maxLayerTokPerSec / CREDIT_RULES.layerTokPerCredit, 3);
    // reporting work for its own device earns nothing; nor does a compute node report work
    t += 10_000;
    origin.reportWork(own.peerId, 1e6);
    comp.reportWork(origin.peerId, 1e6);
    await sleep(150);
    expect(own.lastCredit!.balance).toBe(0);
    // malformed report closes the connection like any bad message
    const bad = await join(room, 'origin', tok('h'));
    const closed = new Promise<void>((r) => bad.on('close', () => r()));
    (bad as unknown as { sendJson(m: unknown): void }).sendJson({ type: 'work', peer: comp.peerId, layerTok: -5 });
    await closed;
  });

  it('server-stamped tier reaches the room; a compute node weights a Priority origin 4x and serves it first', async () => {
    const room = newRoom();
    // device R lends 16 GiB for 20 minutes -> 320 credits = Priority; device S never lent
    const rComp = await join(room, 'compute', tok('r'), 16);
    const rOrigin = await join(room, 'origin', tok('r'));
    const sOrigin = await join(room, 'origin', tok('s'));
    const node = await ComputeNode.start({ backend: 'cpu', listen: false, signalingUrl: srv.url, room, transport: 'relay', parkMs: 0 });
    try {
      let v!: CreditInfo;
      for (let i = 0; i < 60; i++) v = await hb(rComp, 20_000);
      expect(v.balance).toBeGreaterThan(300);
      expect(v).toMatchObject({ tier: 2, tierName: 'Priority' });
      await until(() => rOrigin.lastCredit?.tier === 2, 'origin conn of R told its tier');
      // every peer of the room sees R's connections stamped tier 2 (server-stamped, not meta)
      await until(() => node.signaling!.peer(rOrigin.peerId)?.tier === 2, 'tier stamped');
      expect(node.signaling!.peer(sOrigin.peerId)?.tier).toBeUndefined();
      expect(node.peerWeight(rOrigin.peerId)).toBe(TIER_WEIGHT[2]);
      expect(node.peerWeight(sOrigin.peerId)).toBe(1);
      // meta cannot forge a tier
      sOrigin.updateMeta({ tier: 2 });
      await sleep(100);
      expect(node.signaling!.peer(sOrigin.peerId)?.tier).toBeUndefined();

      // the same weight function decides the node's queue: S's job waits since t=0, R's arrives 500 ms later
      let now = 0;
      const order: string[] = [];
      const flowPeer: Record<string, string> = { R: rOrigin.peerId, S: sOrigin.peerId };
      const sch = new FairScheduler((f) => node.peerWeight(flowPeer[f] ?? ''), () => {}, () => now);
      let release!: () => void;
      sch.push('busy', 0, () => new Promise<void>((r) => (release = r)));
      sch.push('S', 1, async () => void order.push('S'));
      now = 500;
      sch.push('R', 1, async () => void order.push('R'));
      release();
      await sch.idle();
      expect(order).toEqual(['R', 'S']);
    } finally {
      await node.close();
    }
  });
});
