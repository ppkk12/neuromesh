/**
 * MeshConnector + RelayHub against a real signaling server, real WebRTC (node-datachannel, loopback host
 * candidates) and real WebSockets. No mocks.
 */
import { afterAll, afterEach, beforeAll, describe, expect, it } from 'vitest';
import { startSignaling, type SignalTarget } from './signal-target.js';
import { SignalingClient } from '../../src/net/signaling-client.js';
import { MeshConnector, type MeshOptions, type MeshTransport } from '../../src/net/mesh.js';
import { RelayHub, type RelayLink } from '../../src/net/relay-link.js';
import { listenWsLinks } from '../../src/net/ws-link.js';
import type { Link } from '../../src/net/link.js';

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
let roomSeq = 0;
const newRoom = () => `meshtest_${Date.now().toString(36)}_${roomSeq++}_${'x'.repeat(8)}`;

async function until(cond: () => boolean, timeoutMs = 20_000, what = 'condition'): Promise<void> {
  const t0 = Date.now();
  while (!cond()) {
    if (Date.now() - t0 > timeoutMs) throw new Error(`timeout waiting for ${what}`);
    await sleep(5);
  }
}

interface TNode {
  sig: SignalingClient;
  mesh: MeshConnector;
  incoming: Link[];
  logs: string[];
}
const cleanup: (() => void | Promise<void>)[] = [];

async function node(url: string, room: string, transport: MeshTransport = 'auto', extra: Partial<MeshOptions> = {}): Promise<TNode> {
  const sig = await SignalingClient.connect(url, { room, role: 'compute' });
  const incoming: Link[] = [];
  const logs: string[] = [];
  const mesh = await MeshConnector.create({ signaling: sig, transport, iceServers: [], rtcTimeoutMs: 5000, onLink: (l) => incoming.push(l), log: (m) => logs.push(m), ...extra });
  cleanup.push(() => {
    mesh.close();
    sig.close();
  });
  return { sig, mesh, incoming, logs };
}
/** wait until every node knows every other node */
async function meshed(...ns: TNode[]): Promise<void> {
  await until(() => ns.every((n) => ns.every((m) => m === n || n.sig.peer(m.sig.peerId))), 5000, 'peer lists');
}

let seed = 99;
function rand(n: number): Uint8Array {
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) out[i] = (seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) >>> 24;
  return out;
}
function eq(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}
/** send frames l1 -> l2 and check they arrive intact and in order */
async function exchange(l1: Link, l2: Link, sizes: number[]): Promise<void> {
  const got: Uint8Array[] = [];
  l2.onFrame = (f) => got.push(f);
  const sent = sizes.map((n) => rand(n));
  for (const f of sent) l1.send(f);
  await until(() => got.length === sent.length, 60_000, `${sent.length} frames ${l1.transport}`);
  for (let i = 0; i < sent.length; i++) expect(eq(got[i], sent[i]), `frame ${i}`).toBe(true);
}

let srv: SignalTarget;
beforeAll(async () => {
  srv = await startSignaling({});
});
afterEach(async () => {
  for (const c of cleanup.splice(0)) await c();
  await sleep(20);
});
afterAll(async () => {
  await srv.close();
});

describe('mesh connector', () => {
  it('auto -> WebRTC links between 3 peers, both ways; peerId = signaling id; dial reuses open links', async () => {
    const room = newRoom();
    const a = await node(srv.url, room);
    const b = await node(srv.url, room);
    const c = await node(srv.url, room);
    await meshed(a, b, c);
    expect(a.mesh.rtcAvailable).toBe(true);
    const ab = await a.mesh.dial(b.sig.peerId);
    expect(ab.transport).toBe('rtc');
    expect(a.mesh.transportOf(ab)).toBe('rtc');
    expect(ab.peerId).toBe(b.sig.peerId);
    await until(() => b.incoming.length === 1, 5000, 'b accepts');
    const ba = b.incoming[0];
    expect(ba.peerId).toBe(a.sig.peerId);
    expect(ba.transport).toBe('rtc');
    await exchange(ab, ba, [0, 1, 70_000, 2 << 20, 5]);
    await exchange(ba, ab, [3, 300_000, 0]);
    // reuse: dialing again (either side) returns the existing link
    expect(await a.mesh.dial(b.sig.peerId)).toBe(ab);
    expect(await b.mesh.dial(a.sig.peerId)).toBe(ba);
    const ca = await c.mesh.dial(a.sig.peerId);
    const cb = await c.mesh.dial(b.sig.peerId);
    expect([ca.transport, cb.transport]).toEqual(['rtc', 'rtc']);
    await until(() => a.incoming.length === 1 && b.incoming.length === 2, 5000, 'c accepted');
    await exchange(cb, b.incoming[1], [1234]);
    expect(a.mesh.links().length).toBe(2);
    await expect(a.mesh.dial('no-such-peer')).rejects.toThrow(/unknown peer/);
    await expect(a.mesh.dial(a.sig.peerId)).rejects.toThrow(/self/);
  });

  it('concurrent dial() calls to one peer share one attempt', async () => {
    const room = newRoom();
    const a = await node(srv.url, room);
    const b = await node(srv.url, room);
    await meshed(a, b);
    const links = await Promise.all(Array.from({ length: 6 }, () => a.mesh.dial(b.sig.peerId)));
    expect(new Set(links).size).toBe(1);
    await sleep(200);
    expect(b.incoming.length).toBe(1);
  });

  it('glare: both sides dial each other at once -> two usable links, one per direction', async () => {
    const room = newRoom();
    const a = await node(srv.url, room);
    const b = await node(srv.url, room);
    await meshed(a, b);
    const [ab, ba] = await Promise.all([a.mesh.dial(b.sig.peerId), b.mesh.dial(a.sig.peerId)]);
    expect(ab.transport).toBe('rtc');
    expect(ba.transport).toBe('rtc');
    expect(ab.peerId).toBe(b.sig.peerId);
    expect(ba.peerId).toBe(a.sig.peerId);
    await until(() => a.incoming.length === 1 && b.incoming.length === 1, 5000, 'both accepted');
    // a's dialed link pairs with b's accepted one and vice versa
    await exchange(ab, b.incoming[0], [10, 100_000]);
    await exchange(ba, a.incoming[0], [20, 100_000]);
    await exchange(b.incoming[0], ab, [30]);
    expect(a.mesh.links(b.sig.peerId).length).toBe(2);
  });

  it('forced relay: frames up to 8 MiB through the signaling server', async () => {
    const room = newRoom();
    const a = await node(srv.url, room, 'relay');
    const b = await node(srv.url, room, 'relay');
    await meshed(a, b);
    const before = (await srv.relayStats()).bytes;
    const ab = await a.mesh.dial(b.sig.peerId);
    expect(ab.transport).toBe('relay');
    expect(ab.peerId).toBe(b.sig.peerId);
    await until(() => b.incoming.length === 1, 5000, 'b accepts relay');
    const ba = b.incoming[0];
    expect(ba.transport).toBe('relay');
    expect(ba.peerId).toBe(a.sig.peerId);
    const t0 = performance.now();
    await exchange(ab, ba, [0, 1, 65536 - 16, 65536, 300 * 1024, 8 << 20, 2]);
    const ms = performance.now() - t0;
    await exchange(ba, ab, [5, 1 << 20]);
    expect((await srv.relayStats()).bytes - before).toBeGreaterThan(9 << 20);
    console.log(`relay ~8.4 MiB a->b: ${ms.toFixed(0)} ms`);
    expect(await a.mesh.dial(b.sig.peerId)).toBe(ab);
  });

  it('forced ws: dials peer.meta.wsUrl and verifies the handshake id', async () => {
    const room = newRoom();
    const a = await node(srv.url, room, 'ws');
    const b = await node(srv.url, room, 'ws');
    const c = await node(srv.url, room, 'ws');
    const ls = await listenWsLinks({ selfId: b.sig.peerId, onLink: (l) => (b.mesh.adopt(l), b.incoming.push(l)) });
    const liar = await listenWsLinks({ selfId: 'someone-else', onLink: () => {} });
    cleanup.push(() => ls.close(), () => liar.close());
    b.sig.updateMeta({ wsUrl: ls.url });
    c.sig.updateMeta({ wsUrl: liar.url });
    await until(() => a.sig.peer(b.sig.peerId)?.meta.wsUrl === ls.url && a.sig.peer(c.sig.peerId)?.meta.wsUrl === liar.url, 5000, 'meta');
    const ab = await a.mesh.dial(b.sig.peerId);
    expect(ab.transport).toBe('ws');
    expect(ab.peerId).toBe(b.sig.peerId);
    await until(() => b.incoming.length === 1, 5000, 'ws accepted');
    expect(b.incoming[0].peerId).toBe(a.sig.peerId);
    await exchange(ab, b.incoming[0], [0, 1 << 20]);
    expect(await b.mesh.dial(a.sig.peerId)).toBe(b.incoming[0]); // adopted link reused
    await expect(a.mesh.dial(c.sig.peerId)).rejects.toThrow(/claims id someone-else/);
    const d = await node(srv.url, room, 'ws');
    await meshed(a, d);
    await expect(a.mesh.dial(d.sig.peerId)).rejects.toThrow(/no wsUrl/);
  });

  it('auto falls back to relay when the WebRTC offer is never answered within rtcTimeoutMs', async () => {
    const room = newRoom();
    const a = await node(srv.url, room, 'auto', { rtcTimeoutMs: 1500 });
    // b: a peer that speaks only the relay (no MeshConnector, so nobody answers WebRTC offers)
    const bSig = await SignalingClient.connect(srv.url, { room, role: 'compute' });
    cleanup.push(() => bSig.close());
    const offers: unknown[] = [];
    bSig.on('signal', (_f, d) => offers.push(d));
    const accepted: RelayLink[] = [];
    RelayHub.for(bSig).onLink = (l) => accepted.push(l);
    await until(() => !!a.sig.peer(bSig.peerId), 5000, 'peer');
    const t0 = performance.now();
    const ab = await a.mesh.dial(bSig.peerId);
    const ms = performance.now() - t0;
    expect(ab.transport).toBe('relay');
    expect(ab.peerId).toBe(bSig.peerId);
    expect(ms).toBeGreaterThanOrEqual(1450);
    expect(a.logs.some((m) => /timeout.*falling back to relay/.test(m))).toBe(true);
    // the attempt really went out over signaling: offer, then rtc-bye after the timeout, then relay-open
    const kinds = offers.map((d) => (d as { nm: string; sdp?: { type: string } }).nm + ((d as { sdp?: { type: string } }).sdp ? `:${(d as { sdp: { type: string } }).sdp.type}` : ''));
    expect(kinds[0]).toBe('rtc:offer');
    expect(kinds.indexOf('rtc-bye')).toBeLessThan(kinds.indexOf('relay-open'));
    await until(() => accepted.length === 1, 5000, 'relay accepted');
    expect(accepted[0].peerId).toBe(a.sig.peerId);
    await exchange(ab, accepted[0], [100, 200_000]);
    await exchange(accepted[0], ab, [7]);
  });

  it('auto falls back at once when the peer has no WebRTC (rtc-bye), and forced rtc fails', async () => {
    const room = newRoom();
    const a = await node(srv.url, room, 'auto', { rtcTimeoutMs: 8000 });
    const b = await node(srv.url, room, 'auto', { rtcPeerConnection: null });
    const r = await node(srv.url, room, 'rtc', { rtcTimeoutMs: 8000 });
    await meshed(a, b, r);
    expect(b.mesh.rtcAvailable).toBe(false);
    const t0 = performance.now();
    const ab = await a.mesh.dial(b.sig.peerId);
    expect(ab.transport).toBe('relay');
    expect(performance.now() - t0).toBeLessThan(3000);
    // forced rtc toward a peer without WebRTC fails (no fallback)
    await expect(r.mesh.dial(b.sig.peerId)).rejects.toThrow(/webrtc unavailable/i);
    // b itself (no WebRTC) dials with relay directly
    const ba = await b.mesh.dial(r.sig.peerId);
    expect(ba.transport).toBe('relay');
    expect(b.logs.some((m) => /WebRTC unavailable/.test(m))).toBe(true);
  });

  it('auto: after a WebRTC link with a peer closed, both sides dial that peer over relay (until it leaves)', async () => {
    const room = newRoom();
    const a = await node(srv.url, room);
    const b = await node(srv.url, room);
    await meshed(a, b);
    const ab = await a.mesh.dial(b.sig.peerId);
    expect(ab.transport).toBe('rtc');
    await until(() => b.incoming.length === 1, 5000, 'rtc accepted');
    expect(a.mesh.rtcDroppedWith(b.sig.peerId)).toBe(false);
    // the far end goes away (as after ICE failed): the dialer's link closes too
    const closed: string[] = [];
    ab.onClose = (r) => closed.push(r ?? '');
    b.incoming[0].close();
    await until(() => closed.length === 1, 10_000, 'rtc link closed');
    const t0 = performance.now();
    const ab2 = await a.mesh.dial(b.sig.peerId);
    expect(ab2.transport).toBe('relay');
    expect(performance.now() - t0).toBeLessThan(3000); // no second WebRTC attempt
    expect(a.logs.some((m) => /dropped earlier: relay/.test(m))).toBe(true);
    await until(() => b.incoming.length === 2, 5000, 'relay accepted');
    expect(b.incoming[1].transport).toBe('relay');
    await exchange(ab2, b.incoming[1], [10, 300_000]);
    // the side that closed its rtc link also dials over relay
    ab2.close();
    b.incoming[1].close();
    const ba = await b.mesh.dial(a.sig.peerId);
    expect(ba.transport).toBe('relay');
    // a third peer is unaffected
    const c = await node(srv.url, room);
    await meshed(a, b, c);
    expect((await a.mesh.dial(c.sig.peerId)).transport).toBe('rtc');
  });

  it('peer leaving closes its links (rtc and relay) and dialing it fails', async () => {
    const room = newRoom();
    const a = await node(srv.url, room);
    const b = await node(srv.url, room);
    const c = await node(srv.url, room, 'relay');
    await meshed(a, b, c);
    const ab = await a.mesh.dial(b.sig.peerId);
    const ac = await c.mesh.dial(a.sig.peerId);
    await until(() => a.incoming.length === 1, 5000, 'relay accepted');
    const acIn = a.incoming[0];
    expect([ab.transport, ac.transport, acIn.transport]).toEqual(['rtc', 'relay', 'relay']);
    const reasons: string[] = [];
    ab.onClose = (r) => reasons.push(`rtc:${r}`);
    acIn.onClose = (r) => reasons.push(`relay:${r}`);
    b.sig.close();
    c.sig.close();
    await until(() => reasons.length === 2, 10_000, 'links closed');
    expect(reasons.sort()).toEqual(['relay:peer left', 'rtc:peer left']);
    expect(ab.open || acIn.open).toBe(false);
    await expect(a.mesh.dial(b.sig.peerId)).rejects.toThrow(/unknown peer/);
    expect(a.mesh.links().length).toBe(0);
  });

  it('remote close of a relay link propagates; connector close() tears everything down', async () => {
    const room = newRoom();
    const a = await node(srv.url, room, 'relay');
    const b = await node(srv.url, room, 'auto');
    await meshed(a, b);
    const ab = await a.mesh.dial(b.sig.peerId);
    await until(() => b.incoming.length === 1, 5000, 'accept');
    const ba = b.incoming[0];
    const r1 = new Promise<string | undefined>((res) => (ba.onClose = res));
    ab.close();
    expect(await r1).toMatch(/closed by peer/);
    const ab2 = await a.mesh.dial(b.sig.peerId);
    expect(ab2).not.toBe(ab);
    const rtc = await b.mesh.dial(a.sig.peerId); // reuses the accepted relay link
    expect(rtc.transport).toBe('relay');
    const closes: string[] = [];
    ab2.onClose = (r) => closes.push(String(r));
    a.mesh.close();
    expect(ab2.open).toBe(false);
    expect(closes.length).toBe(1);
    await expect(a.mesh.dial(b.sig.peerId)).rejects.toThrow(/closed/);
  });

  it('ignores malformed / unexpected signals without breaking', async () => {
    const room = newRoom();
    const a = await node(srv.url, room);
    const b = await node(srv.url, room);
    await meshed(a, b);
    const junk: unknown[] = [
      null,
      5,
      'rtc',
      { nm: 'rtc' },
      { nm: 'rtc', cid: 'bad cid!' },
      { nm: 'rtc', cid: 'abc', sdp: 5 },
      { nm: 'rtc', cid: 'abc', sdp: { type: 'answer', sdp: 'v=0' } },
      { nm: 'rtc', cid: 'abc', cand: { candidate: 42 } },
      { nm: 'rtc', cid: 'abd', sdp: { type: 'offer', sdp: 'this is not sdp' } },
      { nm: 'rtc-bye', cid: 'zzz' },
      { nm: 'relay-open', cid: -1 },
      { nm: 'relay-open', cid: 2 ** 40 },
      { nm: 'relay-ok', cid: 7 },
      { nm: 'relay-close', cid: 7 },
      { nm: 'other' },
    ];
    for (const j of junk) a.sig.signal(b.sig.peerId, j);
    a.sig.sendRelay(b.sig.peerId, new Uint8Array([1, 2]));
    a.sig.sendRelay(b.sig.peerId, new Uint8Array(40));
    await sleep(300);
    expect(b.incoming.length).toBe(0);
    const ab = await a.mesh.dial(b.sig.peerId);
    expect(ab.transport).toBe('rtc');
    await until(() => b.incoming.length === 1, 5000, 'accept after junk');
    await exchange(ab, b.incoming[0], [42]);
  });
});

describe('relay hub pacing', () => {
  it('stays under the server byte rate limit (8 MiB frame through a 2 MiB burst / 4 MiB/s server)', async () => {
    const s = await startSignaling({ relayBurstBytes: 2 << 20, relayBytesPerSec: 4 << 20 });
    try {
      const room = newRoom();
      const a = await SignalingClient.connect(s.url, { room, role: 'origin' });
      const b = await SignalingClient.connect(s.url, { room, role: 'compute' });
      await until(() => !!a.peer(b.peerId), 5000, 'peer');
      const hb = RelayHub.for(b);
      const accepted: RelayLink[] = [];
      hb.onLink = (l) => accepted.push(l);
      expect(RelayHub.for(b)).toBe(hb);
      const ab = await RelayHub.for(a).open(b.peerId);
      await until(() => accepted.length === 1, 5000, 'accept');
      const f = rand(8 << 20);
      const got: Uint8Array[] = [];
      accepted[0].onFrame = (x) => got.push(x);
      const t0 = performance.now();
      ab.send(f);
      expect(ab.bufferedAmount).toBeGreaterThan(4 << 20);
      await ab.drain(0);
      await until(() => got.length === 1, 30_000, 'frame');
      const ms = performance.now() - t0;
      expect(eq(got[0], f)).toBe(true);
      expect(a.open && b.open).toBe(true); // not rate-limited
      // (8 MiB - 1 MiB local burst) / (0.9 * 4 MiB/s) ~ 1.9 s
      expect(ms).toBeGreaterThan(1500);
      expect(ab.stats).toMatchObject({ framesSent: 1, bytesSent: 8 << 20 });
      expect(accepted[0].stats).toMatchObject({ framesReceived: 1, bytesReceived: 8 << 20 });
      console.log(`paced relay 8 MiB: ${ms.toFixed(0)} ms`);
      a.close();
      await until(() => !accepted[0].open, 5000, 'close on peer-left');
      b.close();
    } finally {
      await s.close();
    }
  });
});
