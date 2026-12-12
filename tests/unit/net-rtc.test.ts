/**
 * RtcLink over real WebRTC (node-datachannel polyfill, loopback host candidates, iceServers []):
 * fragmentation sizes, ordering, backpressure, stats, close propagation, reassembly errors, negotiation timeout.
 */
import { describe, expect, it } from 'vitest';
import { getRtcPeerConnection, type RtcPeerConnectionCtor } from '../../src/net/rtc-factory.js';
import { RtcLink, RtcSession, type RtcLinkOptions } from '../../src/net/rtc-link.js';

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
let PcCache: RtcPeerConnectionCtor | null = null;
async function Pc(): Promise<RtcPeerConnectionCtor> {
  PcCache ??= await getRtcPeerConnection();
  if (!PcCache) throw new Error('node-datachannel polyfill unavailable');
  return PcCache;
}

/** Two RtcSessions wired through a JSON round trip (like a signaling server would carry them). */
async function pair(opts: RtcLinkOptions = {}): Promise<{ a: RtcLink; b: RtcLink }> {
  const P = await Pc();
  let sa!: RtcSession;
  let sb!: RtcSession;
  const wire = (to: () => RtcSession) => (s: unknown) => setTimeout(() => to().handle(JSON.parse(JSON.stringify(s))), 0);
  sa = new RtcSession({ ...opts, Pc: P, peerId: 'peer-B', initiator: true, send: wire(() => sb) });
  sb = new RtcSession({ ...opts, Pc: P, peerId: 'peer-A', initiator: false, send: wire(() => sa) });
  const [a, b] = await Promise.all([sa.link, sb.link]);
  return { a, b };
}

let seed = 12345;
function rand(n: number): Uint8Array {
  const out = new Uint8Array(n);
  const dv = new DataView(out.buffer);
  let i = 0;
  for (; i + 4 <= n; i += 4) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    dv.setUint32(i, seed, true);
  }
  for (; i < n; i++) out[i] = (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) & 0xff;
  return out;
}
function collect(l: RtcLink): Uint8Array[] {
  const got: Uint8Array[] = [];
  l.onFrame = (f) => got.push(f);
  return got;
}
async function until(cond: () => boolean, timeoutMs = 30_000, what = 'condition'): Promise<void> {
  const t0 = Date.now();
  while (!cond()) {
    if (Date.now() - t0 > timeoutMs) throw new Error(`timeout waiting for ${what}`);
    await sleep(5);
  }
}
function equalBytes(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

describe('rtc link (node-datachannel, loopback)', () => {
  it('negotiates, reports transport/peerIds and a 64 KiB chunk', async () => {
    const { a, b } = await pair();
    expect(a.transport).toBe('rtc');
    expect(a.peerId).toBe('peer-B');
    expect(b.peerId).toBe('peer-A');
    expect(a.open && b.open).toBe(true);
    // libdatachannel advertises 256 KiB; the link caps fragments at 64 KiB (browser interop)
    expect((a.pc as unknown as { sctp: { maxMessageSize: number } }).sctp.maxMessageSize).toBe(262144);
    expect(a.chunkBytes).toBe(65536);
    expect(b.chunkBytes).toBe(65536);
    a.close();
  });

  it('frames of 0 B .. 8 MiB arrive byte-equal and in order (both directions), interleaved with small frames; exact stats', async () => {
    const { a, b } = await pair();
    const chunk = a.chunkBytes;
    const sizes = [0, 1, chunk - 16, chunk - 15, chunk, 64 * 1024, 300 * 1024, 8 * 1024 * 1024, 3, 0];
    for (const [src, dst] of [
      [a, b],
      [b, a],
    ] as const) {
      const got = collect(dst);
      const sent: Uint8Array[] = [];
      for (const s of sizes) {
        for (const f of [rand(s), rand(7)]) {
          src.send(f);
          sent.push(f);
        }
      }
      await until(() => got.length === sent.length, 60_000, 'all frames');
      for (let i = 0; i < sent.length; i++) expect(equalBytes(got[i], sent[i]), `frame ${i} (${sent[i].length} B)`).toBe(true);
      const total = sent.reduce((x, f) => x + f.length, 0);
      expect(src.stats.framesSent).toBe(sent.length);
      expect(src.stats.bytesSent).toBe(total);
      expect(dst.stats.framesReceived).toBe(sent.length);
      expect(dst.stats.bytesReceived).toBe(total);
    }
    a.close();
  });

  it('50 x 1 MiB burst: queued behind backpressure, channel buffer bounded, all intact', async () => {
    const highWater = 1 << 20;
    const { a, b } = await pair({ highWaterBytes: highWater });
    const got = collect(b);
    const sent: Uint8Array[] = [];
    let maxChannelBuffered = 0;
    let maxLinkBuffered = 0;
    const t0 = performance.now();
    for (let i = 0; i < 50; i++) {
      const f = rand(1 << 20);
      new DataView(f.buffer).setUint32(0, i, true);
      a.send(f);
      sent.push(f);
      maxChannelBuffered = Math.max(maxChannelBuffered, a.channel.bufferedAmount);
      maxLinkBuffered = Math.max(maxLinkBuffered, a.bufferedAmount);
    }
    // synchronous sends outrun the network: most of the burst waits in the link's own queue
    expect(maxLinkBuffered).toBeGreaterThan(4 * highWater);
    const sampler = setInterval(() => (maxChannelBuffered = Math.max(maxChannelBuffered, a.channel.bufferedAmount)), 1);
    await a.drain(0);
    await until(() => got.length === 50, 120_000, '50 frames');
    clearInterval(sampler);
    const ms = performance.now() - t0;
    expect(maxChannelBuffered).toBeLessThanOrEqual(highWater + a.chunkBytes);
    for (let i = 0; i < 50; i++) expect(equalBytes(got[i], sent[i]), `frame ${i}`).toBe(true);
    expect(a.bufferedAmount).toBe(0);
    console.log(`rtc 50 MiB burst: ${ms.toFixed(0)} ms (${((50 / ms) * 1000).toFixed(1)} MiB/s), max channel buffered ${(maxChannelBuffered / 1024).toFixed(0)} KiB`);
    a.close();
  });

  it('queues frames until onFrame is set; a throwing consumer does not break later frames', async () => {
    const { a, b } = await pair();
    a.send(new Uint8Array([1]));
    a.send(new Uint8Array([2, 2]));
    await until(() => b.stats.framesReceived === 2, 10_000, 'queued frames');
    const got: number[] = [];
    b.onFrame = (f) => {
      got.push(f.length);
      if (f.length === 2) throw new Error('consumer bug');
    };
    expect(got).toEqual([1, 2]);
    a.send(new Uint8Array(3));
    await until(() => got.length === 3, 10_000, 'frame after throw');
    expect(got).toEqual([1, 2, 3]);
    a.close();
  });

  it('close propagates both ways, onClose once (also when assigned late), send after close throws', async () => {
    for (const closer of ['a', 'b'] as const) {
      const p = await pair();
      const [c, other] = closer === 'a' ? [p.a, p.b] : [p.b, p.a];
      const reasons: (string | undefined)[] = [];
      other.onClose = (r) => reasons.push(r);
      c.close();
      expect(c.open).toBe(false);
      expect(() => c.send(new Uint8Array(1))).toThrow(/closed/);
      await until(() => reasons.length === 1, 10_000, `close seen by peer (${closer} closed)`);
      expect(other.open).toBe(false);
      let late = 0;
      c.onClose = () => late++;
      expect(late).toBe(1);
      c.onClose = null;
      await sleep(50);
      expect(reasons.length).toBe(1);
    }
  });

  it('a malformed fragment closes the receiving link with a reassembly error', async () => {
    const { a, b } = await pair();
    const reason = new Promise<string | undefined>((r) => (b.onClose = r));
    a.channel.send(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]));
    expect(await reason).toMatch(/^reassembly error: /);
    await until(() => !a.open, 10_000, 'sender sees close');
  });

  it('rejects frames above maxFrameBytes locally', async () => {
    const { a } = await pair({ maxFrameBytes: 1000 });
    expect(() => a.send(new Uint8Array(1001))).toThrow(/oversize|max/);
    a.send(new Uint8Array(1000));
    a.close();
  });

  it('negotiation times out when the answerer never replies', async () => {
    const P = await Pc();
    const s = new RtcSession({ Pc: P, peerId: 'nobody', initiator: true, send: () => {}, timeoutMs: 300 });
    await expect(s.link).rejects.toThrow(/timeout/);
  });
});
