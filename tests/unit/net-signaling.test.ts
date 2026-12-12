import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { startSignaling, type SignalTarget } from './signal-target.js';
import { SignalingClient, type PeerInfo } from '../../src/net/signaling-client.js';

const ROOM = 'A'.repeat(8) + 'b'.repeat(8) + '0123456789_-xyz';
const ROOM2 = 'Z'.repeat(22);
let srv: SignalTarget;
const clients: SignalingClient[] = [];
const track = (c: SignalingClient) => (clients.push(c), c);
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
function once(c: SignalingClient, ev: 'peer-joined' | 'peer-left' | 'peer-updated' | 'signal' | 'close'): Promise<unknown[]> {
  return new Promise((res) => {
    const off = c.on(ev, ((...a: unknown[]) => {
      off();
      res(a);
    }) as never);
  });
}
function rawWs(url: string): Promise<{ ws: WebSocket; msgs: any[]; closed: Promise<number> }> {
  return new Promise((resolve) => {
    const ws = new WebSocket(url);
    const msgs: any[] = [];
    const closed = new Promise<number>((r) => ws.addEventListener('close', (e) => r(e.code)));
    ws.addEventListener('message', (e) => msgs.push(JSON.parse(String(e.data))));
    ws.addEventListener('open', () => resolve({ ws, msgs, closed }));
  });
}

beforeAll(async () => {
  srv = await startSignaling({ maxPeersPerRoom: 3, maxMessageBytes: 4096, rateBurst: 30, ratePerSec: 1 });
});
afterAll(async () => {
  for (const c of clients) c.close();
  await srv.close();
});

describe('signaling', () => {
  it('join, peer list, joined/left events, meta update', async () => {
    const a = track(await SignalingClient.connect(srv.url, { room: ROOM, role: 'origin', meta: { name: 'A' } }));
    expect(a.peers()).toEqual([]);
    const joined = once(a, 'peer-joined');
    const b = track(await SignalingClient.connect(srv.url, { room: ROOM, role: 'compute', meta: { wsUrl: 'ws://x' } }));
    const [pj] = (await joined) as [PeerInfo];
    expect(pj).toEqual({ peerId: b.peerId, role: 'compute', meta: { wsUrl: 'ws://x' } });
    expect(b.peers().map((p) => p.peerId)).toEqual([a.peerId]);
    expect(b.peers()[0].role).toBe('origin');
    expect(a.peerId).not.toBe(b.peerId);
    const upd = once(a, 'peer-updated');
    b.updateMeta({ wsUrl: 'ws://y', load: 0.5 });
    expect(((await upd) as [PeerInfo])[0].meta).toEqual({ wsUrl: 'ws://y', load: 0.5 });
    expect(a.peers()[0].meta).toEqual({ wsUrl: 'ws://y', load: 0.5 });
    const left = once(a, 'peer-left');
    b.close();
    expect((await left)[0]).toBe(b.peerId);
    expect(a.peers()).toEqual([]);
    a.close();
    await sleep(50);
    expect(await srv.stats()).toEqual({ rooms: 0, peers: 0 });
  });

  it('relays signals only inside the room (room isolation)', async () => {
    const a = track(await SignalingClient.connect(srv.url, { room: ROOM, role: 'origin' }));
    const b = track(await SignalingClient.connect(srv.url, { room: ROOM, role: 'compute' }));
    const x = track(await SignalingClient.connect(srv.url, { room: ROOM2, role: 'compute' }));
    expect(x.peers()).toEqual([]);
    const got = once(b, 'signal');
    a.signal(b.peerId, { sdp: 'v=0...', n: [1, 2] });
    expect(await got).toEqual([a.peerId, { sdp: 'v=0...', n: [1, 2] }]);
    let leaked = false;
    x.on('signal', () => (leaked = true));
    const errs: string[] = [];
    a.on('error', (code) => errs.push(code));
    a.signal(x.peerId, 'secret');
    await sleep(100);
    expect(leaked).toBe(false);
    expect(errs).toEqual(['unknown_peer']);
    for (const c of [a, b, x]) c.close();
    await sleep(50);
  });

  it('enforces room size, room id format, role', async () => {
    const cs: SignalingClient[] = [];
    for (let i = 0; i < 3; i++) cs.push(track(await SignalingClient.connect(srv.url, { room: ROOM, role: 'compute' })));
    await expect(SignalingClient.connect(srv.url, { room: ROOM, role: 'compute' })).rejects.toThrow(/room_full/);
    await expect(SignalingClient.connect(srv.url, { room: 'short', role: 'compute' })).rejects.toThrow(/bad_room/);
    await expect(SignalingClient.connect(srv.url, { room: 'a b'.repeat(8), role: 'compute' })).rejects.toThrow(/bad_room/);
    await expect(SignalingClient.connect(srv.url, { room: ROOM2, role: 'admin' as never })).rejects.toThrow(/bad_role/);
    for (const c of cs) c.close();
    await sleep(50);
  });

  it('rejects malformed messages and closes', async () => {
    const cases: [string | Uint8Array, string][] = [
      ['not json', 'bad_message'],
      ['[]', 'bad_message'],
      [JSON.stringify({ type: 'nope' }), 'bad_message'],
      [JSON.stringify({ type: 'signal', to: 'x', data: 1 }), 'not_joined'],
      [JSON.stringify({ type: 'join', room: ROOM2, role: 'compute', meta: 5 }), 'bad_meta'],
      [new Uint8Array([1, 2, 3]), 'bad_message'],
    ];
    for (const [msg, code] of cases) {
      const r = await rawWs(srv.url);
      r.ws.send(msg);
      expect(await r.closed).toBe(1008);
      expect(r.msgs[0]).toMatchObject({ type: 'error', code });
    }
    const r = await rawWs(srv.url);
    r.ws.send(JSON.stringify({ type: 'join', room: ROOM2, role: 'compute', meta: {} }));
    r.ws.send(JSON.stringify({ type: 'join', room: ROOM2, role: 'compute', meta: {} }));
    expect(await r.closed).toBe(1008);
    expect(r.msgs.map((m) => m.type)).toEqual(['welcome', 'error']);
    expect(r.msgs[1].code).toBe('already_joined');
  });

  it('closes oversize messages (1009) and rate-limits floods', async () => {
    const r = await rawWs(srv.url);
    r.ws.send(JSON.stringify({ type: 'join', room: ROOM2, role: 'compute', meta: { pad: 'x'.repeat(5000) } }));
    expect(await r.closed).toBe(1009);
    const f = await rawWs(srv.url);
    f.ws.send(JSON.stringify({ type: 'join', room: ROOM2, role: 'compute', meta: {} }));
    for (let i = 0; i < 60; i++) f.ws.send(JSON.stringify({ type: 'meta', meta: { i } }));
    expect(await f.closed).toBe(1008);
    expect(f.msgs.some((m) => m.type === 'error' && m.code === 'rate_limited')).toBe(true);
    await sleep(50);
    expect((await srv.stats()).peers).toBe(0);
  });
});

describe('signaling relay (binary)', () => {
  const RROOM = 'relay_room_' + 'q'.repeat(12);
  const RROOM2 = 'relay_room2_' + 'w'.repeat(12);
  const rnd = (n: number) => {
    const b = new Uint8Array(n);
    for (let i = 0; i < n; i++) b[i] = (i * 131 + 7) ^ (i >> 8);
    return b;
  };
  function nextRelay(c: SignalingClient): Promise<[string, Uint8Array]> {
    return new Promise((res) => {
      const off = c.on('relay', (from, bytes) => {
        off();
        res([from, bytes.slice()]);
      });
    });
  }
  /** raw websocket that joins RROOM; collects text messages */
  async function rawJoined(url: string, room = RROOM): Promise<{ ws: WebSocket; msgs: any[]; closed: Promise<number>; peerId: string }> {
    const r = await rawWs(url);
    r.ws.binaryType = 'arraybuffer';
    r.ws.send(JSON.stringify({ type: 'join', room, role: 'compute', meta: {} }));
    while (!r.msgs.some((m) => m.type === 'welcome')) await sleep(5);
    return { ...r, peerId: r.msgs.find((m) => m.type === 'welcome').peerId };
  }

  it('forwards inside the room with a server-stamped sender, announces limits, isolates rooms', async () => {
    const s = await startSignaling({});
    try {
      expect(s.relay).toEqual({ maxMessageBytes: 262144, burstBytes: 64 << 20, bytesPerSec: 32 << 20, burstMessages: 4096, messagesPerSec: 2048 });
      const a = await SignalingClient.connect(s.url, { room: RROOM, role: 'origin' });
      const b = await SignalingClient.connect(s.url, { room: RROOM, role: 'compute' });
      const x = await SignalingClient.connect(s.url, { room: RROOM2, role: 'compute' });
      expect(a.relayLimits).toEqual(s.relay);
      for (const n of [0, 1, 1000, 262144]) {
        const p = nextRelay(b);
        const data = rnd(n);
        a.sendRelay(b.peerId, data);
        const [from, got] = await p;
        expect(from).toBe(a.peerId);
        expect(got).toEqual(data);
      }
      // reverse direction
      const pa = nextRelay(a);
      b.sendRelay(a.peerId, rnd(77));
      expect((await pa)[0]).toBe(b.peerId);
      // room isolation: a cannot reach x
      let leaked = false;
      x.on('relay', () => (leaked = true));
      const errs: [string, string][] = [];
      a.on('error', (c, m) => errs.push([c, m]));
      a.sendRelay(x.peerId, rnd(10));
      await sleep(100);
      expect(leaked).toBe(false);
      expect(errs).toEqual([['unknown_peer', x.peerId]]);
      expect(() => a.sendRelay(b.peerId, rnd(262145))).toThrow(/262144/);
      expect(await s.relayStats()).toMatchObject({ messages: 5, bytes: 0 + 1 + 1000 + 262144 + 77, dropped: 0 });
      for (const c of [a, b, x]) c.close();
    } finally {
      await s.close();
    }
  });

  it('closes 1009 on oversize relay payloads but text keeps its own 64 KiB limit', async () => {
    const s = await startSignaling({ relayMaxMessageBytes: 300_000 });
    try {
      const b = await SignalingClient.connect(s.url, { room: RROOM, role: 'compute' });
      const r = await rawJoined(s.url);
      const { encodeRelay } = await import('../../src/net/signaling-types.js');
      const p = nextRelay(b);
      r.ws.send(encodeRelay(b.peerId, rnd(300_000)));
      expect((await p)[1].length).toBe(300_000);
      r.ws.send(encodeRelay(b.peerId, rnd(300_001)));
      expect(await r.closed).toBe(1009);
      expect(r.msgs.some((m) => m.type === 'error' && m.code === 'too_big')).toBe(true);
      // a 100 KB TEXT message is still refused even though ws maxPayload admits it
      const t = await rawJoined(s.url);
      t.ws.send(JSON.stringify({ type: 'meta', meta: { pad: 'x'.repeat(100_000) } }));
      expect(await t.closed).toBe(1009);
      b.close();
    } finally {
      await s.close();
    }
  });

  it('byte rate limit closes 1008; relay messages do not consume the text-message bucket', async () => {
    const s = await startSignaling({ rateBurst: 30, ratePerSec: 1, relayBurstBytes: 1 << 20, relayBytesPerSec: 1 << 20, relayBurstMessages: 500, relayMessagesPerSec: 100 });
    try {
      const { encodeRelay } = await import('../../src/net/signaling-types.js');
      const b = await SignalingClient.connect(s.url, { room: RROOM, role: 'compute' });
      let got = 0;
      b.on('relay', () => got++);
      // 300 small relay messages: far above the text burst (30) but within the relay buckets
      const ok = await rawJoined(s.url);
      for (let i = 0; i < 300; i++) ok.ws.send(encodeRelay(b.peerId, rnd(16)));
      while (got < 300) await sleep(5);
      expect(ok.ws.readyState).toBe(1);
      ok.ws.close();
      // 8 x 200 KiB = 1.6 MiB > 1 MiB byte burst
      const flood = await rawJoined(s.url);
      for (let i = 0; i < 8; i++) flood.ws.send(encodeRelay(b.peerId, rnd(200 * 1024)));
      expect(await flood.closed).toBe(1008);
      expect(flood.msgs.some((m) => m.type === 'error' && m.code === 'rate_limited')).toBe(true);
      // message-count bucket (500) for relay
      const many = await rawJoined(s.url);
      for (let i = 0; i < 700; i++) many.ws.send(encodeRelay(b.peerId, rnd(1)));
      expect(await many.closed).toBe(1008);
      // b itself is unaffected
      expect(b.open).toBe(true);
      b.close();
    } finally {
      await s.close();
    }
  });

  it('rejects relay before join and malformed relay headers', async () => {
    const s = await startSignaling({});
    try {
      const r = await rawWs(s.url);
      r.ws.send(new Uint8Array([3, 65, 66, 67, 1, 2]));
      expect(await r.closed).toBe(1008);
      expect(r.msgs[0]).toMatchObject({ type: 'error', code: 'bad_message' });
      for (const bad of [new Uint8Array([0, 1, 2]), new Uint8Array([9, 65]), new Uint8Array([1])]) {
        const j = await rawJoined(s.url);
        j.ws.send(bad);
        expect(await j.closed).toBe(1008);
        expect(j.msgs.some((m) => m.type === 'error' && m.code === 'bad_message')).toBe(true);
      }
      const off = await startSignaling({ relayMaxMessageBytes: 0 });
      try {
        const c = await SignalingClient.connect(off.url, { room: RROOM, role: 'compute' });
        expect(c.relayLimits).toBeNull();
        expect(() => c.sendRelay('x', new Uint8Array(1))).toThrow(/no relay/);
        c.close();
      } finally {
        await off.close();
      }
    } finally {
      await s.close();
    }
  });

  it('pair: server-stamped pairing of a device’s two connections (mutual aid); others cannot claim it', async () => {
    const own = await startSignaling({ port: 0 });
    const room = 'P'.repeat(24);
    const tok = 'secretToken_' + 'k'.repeat(20);
    try {
      const origin = await SignalingClient.connect(own.url, { room, role: 'origin' });
      const compute = await SignalingClient.connect(own.url, { room, role: 'compute' });
      const other = await SignalingClient.connect(own.url, { room, role: 'origin', meta: { paired: 'spoof' } as never });
      // meta cannot carry a pairing
      expect(origin.peer(other.peerId)?.paired).toBeUndefined();
      // a different token does not pair
      const wrong = other.pair('x'.repeat(24), 200).catch((e) => String(e));
      const [a, b] = await Promise.all([origin.pair(tok), compute.pair(tok)]);
      expect(await wrong).toMatch(/timed out/);
      expect(a).toBe(compute.peerId);
      expect(b).toBe(origin.peerId);
      await sleep(50);
      expect(other.peer(origin.peerId)?.paired).toBe(compute.peerId);
      expect(other.peer(compute.peerId)?.paired).toBe(origin.peerId);
      // a third connection presenting the same token later gets nothing
      const late = other.pair(tok, 300).catch((e) => String(e));
      expect(await late).toMatch(/timed out/);
      expect(origin.peer(other.peerId)?.paired).toBeUndefined();
      expect(origin.pairedWith).toBe(compute.peerId);
      // the partner leaves -> unpaired; the device pairs again with its new compute connection
      compute.close();
      await sleep(100);
      expect(origin.pairedWith).toBeUndefined();
      const compute2 = await SignalingClient.connect(own.url, { room, role: 'compute' });
      const tok2 = 'secretToken_' + 'm'.repeat(20);
      expect(await Promise.all([origin.pair(tok2), compute2.pair(tok2)])).toEqual([compute2.peerId, origin.peerId]);
      // malformed token is a protocol error
      const bad = await rawWs(own.url);
      bad.ws.send(JSON.stringify({ type: 'join', room, role: 'compute' }));
      await sleep(50);
      bad.ws.send(JSON.stringify({ type: 'pair', token: 'short' }));
      expect(await bad.closed).not.toBe(1000);
      for (const c of [origin, compute2, other]) c.close();
    } finally {
      await own.close();
    }
  });
});
