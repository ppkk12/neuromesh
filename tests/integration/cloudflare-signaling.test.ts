/**
 * Cloudflare-specific behaviour of the signaling Worker, against a real `wrangler dev` (workerd) instance:
 * routing (/health, shard objects, shared object), shard check, TURN endpoint, hibernation wake-up.
 * Protocol conformance itself is covered by running tests/unit/net-signaling.test.ts + net-mesh.test.ts against the
 * same Worker. Run with `npm run test:cf-signaling` (sets NEUROMESH_SIGNAL_URL); skipped otherwise.
 */
import { afterAll, describe, expect, it } from 'vitest';
import { SignalingClient } from '../../src/net/signaling-client.js';
import { shardOf } from '../../src/server/signaling-core.js';
import { REMOTE_SIGNAL_URL, startSignaling } from '../unit/signal-target.js';

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const httpBase = REMOTE_SIGNAL_URL ? new URL(REMOTE_SIGNAL_URL.replace(/^ws/, 'http')).origin : '';
const clients: SignalingClient[] = [];
const track = (c: SignalingClient) => (clients.push(c), c);
afterAll(() => clients.forEach((c) => c.close()));

function rawJoin(url: string, room: string): Promise<{ ws: WebSocket; msgs: any[]; closed: Promise<number> }> {
  return new Promise((resolve) => {
    const ws = new WebSocket(url);
    const msgs: any[] = [];
    const closed = new Promise<number>((r) => ws.addEventListener('close', (e) => r(e.code)));
    ws.addEventListener('message', (e) => msgs.push(JSON.parse(String(e.data))));
    ws.addEventListener('open', () => {
      ws.send(JSON.stringify({ type: 'join', room, role: 'compute', meta: {} }));
      resolve({ ws, msgs, closed });
    });
  });
}

describe.skipIf(!REMOTE_SIGNAL_URL)('cloudflare signaling worker', () => {
  it('/health, unknown paths, plain HTTP on /signal', async () => {
    const h = await fetch(`${httpBase}/health`);
    expect(h.status).toBe(200);
    expect(await h.text()).toBe('ok');
    expect((await fetch(`${httpBase}/nope`)).status).toBe(404);
    expect((await fetch(`${httpBase}/signal`)).status).toBe(426);
  });

  it('/turn-credentials without configured secrets is a clean 404 (no credentials leak, CORS present)', async () => {
    const r = await fetch(`${httpBase}/turn-credentials`, { headers: { origin: 'https://example.pages.dev' } });
    expect(r.status).toBe(404);
    expect(await r.json()).toEqual({ error: 'turn_not_configured' });
    expect(r.headers.get('access-control-allow-origin')).toBe('*');
    expect((await fetch(`${httpBase}/turn-credentials`, { method: 'POST' })).status).toBe(405);
  });

  it('production routing: members of a room meet in their shard object; wrong shard is refused', async () => {
    const room = 'cfroom_' + Date.now().toString(36) + 'abcdefghij';
    // plain URL (no limits override): SignalingClient adds ?shard=<hash(room)>
    const a = track(await SignalingClient.connect(REMOTE_SIGNAL_URL!, { room, role: 'origin' }));
    const b = track(await SignalingClient.connect(REMOTE_SIGNAL_URL!, { room, role: 'compute' }));
    expect(b.peers().map((p) => p.peerId)).toEqual([a.peerId]);
    const got = new Promise<unknown[]>((res) => b.on('signal', (...x) => res(x)));
    a.signal(b.peerId, { hello: 1 });
    expect(await got).toEqual([a.peerId, { hello: 1 }]);
    // a client that lies about its shard cannot join a room of another shard
    const u = new URL(REMOTE_SIGNAL_URL!);
    u.searchParams.set('shard', shardOf(room) === '0'.repeat(16) ? '1'.repeat(16) : '0'.repeat(16));
    const bad = await rawJoin(u.href, room);
    expect(await bad.closed).toBe(1008);
    expect(bad.msgs[0]).toMatchObject({ type: 'error', code: 'bad_room' });
    // shard-less (third-party) clients share one object and still see each other
    const u2 = new URL(REMOTE_SIGNAL_URL!);
    const room2 = 'cfshared_' + Date.now().toString(36) + 'abcdefghij';
    const x = await rawJoin(u2.href, room2);
    const y = await rawJoin(u2.href, room2);
    await sleep(300);
    expect(y.msgs.find((m) => m.type === 'welcome').peers).toHaveLength(1);
    expect(x.msgs.some((m) => m.type === 'peer-joined')).toBe(true);
    x.ws.close();
    y.ws.close();
  });

  it('public pools: GET /pools aggregates the pool rooms from their shard objects (lend clamped, CORS)', async () => {
    const tag = Date.now().toString(36);
    const tokA = ('A' + tag).padEnd(43, 'a');
    const a1 = track(await SignalingClient.connect(REMOTE_SIGNAL_URL!, { room: 'public-qwen38-27b', role: 'origin', credit: tokA }));
    const a2 = track(await SignalingClient.connect(REMOTE_SIGNAL_URL!, { room: 'public-qwen38-27b', role: 'compute', credit: tokA, lend: 6 }));
    track(await SignalingClient.connect(REMOTE_SIGNAL_URL!, { room: 'public-qwen38-27b', role: 'compute', credit: ('B' + tag).padEnd(43, 'b'), lend: 1e9 }));
    expect(a1.peers().length + a2.peers().length).toBeGreaterThan(0);
    const r = await fetch(`${httpBase}/pools`, { headers: { origin: 'https://neuromesh.example' } });
    expect(r.status).toBe(200);
    expect(r.headers.get('access-control-allow-origin')).toBe('*');
    const body = (await r.json()) as { pools: { id: string; devices: number; compute: number; lentGiB: number }[] };
    expect(body.pools.map((p) => p.id)).toEqual(['public-nanbeige43-3b', 'public-qwen35-4b', 'public-qwen38-27b', 'public-qwen4-35b-a3b']);
    const q = body.pools.find((p) => p.id === 'public-qwen38-27b')!;
    expect(q).toMatchObject({ devices: 2, compute: 2, lentGiB: 6 + 16 });
    expect((await fetch(`${httpBase}/pools`, { method: 'OPTIONS' })).status).toBe(204);
    expect((await fetch(`${httpBase}/pools`, { method: 'POST' })).status).toBe(405);
  });

  it('credits: balance from the credits object, heartbeats, capped work report -> Contributor tier stamped on the peer', async () => {
    const room = 'cfcredit_' + Date.now().toString(36) + 'abcdefgh';
    const tag = Date.now().toString(36);
    const comp = track(await SignalingClient.connect(REMOTE_SIGNAL_URL!, { room, role: 'compute', credit: ('C' + tag).padEnd(43, 'c'), lend: 1e9 }));
    const origin = track(await SignalingClient.connect(REMOTE_SIGNAL_URL!, { room, role: 'origin', credit: ('D' + tag).padEnd(43, 'd') }));
    const until = async <T>(f: () => T | null | undefined | false, what: string): Promise<T> => {
      const t0 = Date.now();
      for (;;) {
        const v = f();
        if (v) return v;
        if (Date.now() - t0 > 10_000) throw new Error(`timeout: ${what}`);
        await sleep(25);
      }
    };
    const c0 = await until(() => comp.lastCredit, 'credit after join');
    expect(c0).toMatchObject({ balance: 0, tier: 0, lend: 16, rate: 16 });
    await sleep(300);
    comp.heartbeat(2);
    const c1 = await until(() => (comp.lastCredit !== c0 ? comp.lastCredit : null), 'credit after heartbeat');
    expect(c1.balance).toBeGreaterThan(0); // ~0.3 s x 16 GiB
    expect(c1.balance).toBeLessThan(1);
    expect(c1.lend).toBe(2);
    // a huge first report is capped at firstReportMs of max throughput: 20 s x 4000 / 2000 = 40 credits -> Contributor
    origin.reportWork(comp.peerId, 1e12);
    const c2 = await until(() => (comp.lastCredit!.tier === 1 ? comp.lastCredit : null), 'Contributor tier');
    expect(c2.balance).toBeGreaterThan(40);
    expect(c2.balance).toBeLessThan(41);
    await until(() => origin.peer(comp.peerId)?.tier === 1, 'tier stamped on the peer');
    // the compute node cannot pay itself
    comp.reportWork(origin.peerId, 1e12);
    await sleep(300);
    expect(origin.lastCredit?.balance ?? 0).toBe(0);
  });

  it('limits override is test-only: not honoured without the flag-bearing parameter name', async () => {
    // an unknown/garbage limits value falls back to the routed object with default limits
    const u = new URL(REMOTE_SIGNAL_URL!);
    u.searchParams.set('limits', '{"maxPeersPerRoom":"x"}');
    const c = track(await SignalingClient.connect(u.href, { room: 'cflim_' + 'z'.repeat(20), role: 'compute' }));
    expect(c.relayLimits?.maxMessageBytes).toBe(262144);
  });

  it('survives Durable Object hibernation: rooms, meta, pairing and relay keep working after a wake-up', async () => {
    const s = await startSignaling({});
    const stats = new URL(s.url.replace(/^ws/, 'http'));
    stats.pathname = '/__stats';
    const boot = async () => ((await (await fetch(stats)).json()) as { boot: string }).boot;
    const room = 'cfhib_' + Date.now().toString(36) + 'abcdefghij';
    const a = track(await SignalingClient.connect(s.url, { room, role: 'origin', meta: { name: 'A' } }));
    const b = track(await SignalingClient.connect(s.url, { room, role: 'compute', meta: { name: 'B', pad: 'p'.repeat(1800) } })); // spills to storage
    const tok = 'hib_' + 'k'.repeat(24);
    const pa = a.pair(tok, 60_000); // pending token is stored in the attachment
    const boot0 = await boot();
    // idle > 10 s with open sockets: the runtime may evict the object
    let woke = false;
    for (let i = 0; i < 4 && !woke; i++) {
      await sleep(15_000); // no traffic at all meanwhile (a poll would keep the object alive)
      woke = (await boot()) !== boot0;
    }
    // a stats fetch itself wakes a hibernated object, so `woke` tells whether eviction happened
    console.log(`hibernation observed: ${woke}`);
    const [pairedA, pairedB] = await Promise.all([pa, b.pair(tok)]);
    expect(pairedA).toBe(b.peerId);
    expect(pairedB).toBe(a.peerId);
    expect(a.peer(b.peerId)?.meta).toMatchObject({ name: 'B' });
    expect((a.peer(b.peerId)?.meta as { pad: string }).pad).toHaveLength(1800);
    const sig = new Promise<unknown[]>((res) => a.on('signal', (...x) => res(x)));
    b.signal(a.peerId, 'after-wake');
    expect(await sig).toEqual([b.peerId, 'after-wake']);
    const rel = new Promise<[string, Uint8Array]>((res) => a.on('relay', (f, bytes) => res([f, bytes.slice()])));
    b.sendRelay(a.peerId, new Uint8Array([1, 2, 3]));
    expect(await rel).toEqual([b.peerId, new Uint8Array([1, 2, 3])]);
    // a new joiner after the wake sees the rebuilt member list including server-stamped pairing and spilled meta
    const c = track(await SignalingClient.connect(s.url, { room, role: 'compute' }));
    expect(c.peers().map((p) => p.peerId).sort()).toEqual([a.peerId, b.peerId].sort());
    expect(c.peer(a.peerId)?.paired).toBe(b.peerId);
    expect((c.peer(b.peerId)?.meta as { pad: string }).pad).toHaveLength(1800);
    const left = new Promise<unknown[]>((res) => a.on('peer-left', (...x) => res(x)));
    b.close();
    expect((await left)[0]).toBe(b.peerId);
    await sleep(100);
    expect(a.pairedWith).toBeUndefined();
    expect(woke, 'object did not hibernate within 60 s (functional checks above still passed)').toBe(true);
  }, 120_000);
});
