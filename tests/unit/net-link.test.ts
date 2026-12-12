import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { connectWsLink, listenWsLinks, type WsLink } from '../../src/net/ws-link.js';
import { withLatency } from '../../src/net/delayed-link.js';
import { RemoteError, RequestTracker, type Link, newStats } from '../../src/net/link.js';
import { decodeFrame, encodeFrame, MsgType, ProtocolError } from '../../src/protocol/frame.js';
import { buildAck, buildError, buildPing } from '../../src/protocol/messages.js';

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
let server: Awaited<ReturnType<typeof listenWsLinks>>;
const accepted: Link[] = [];
let waiter: ((l: Link) => void) | null = null;
const nextAccepted = () =>
  new Promise<Link>((res) => {
    if (accepted.length) res(accepted.shift()!);
    else waiter = res;
  });

beforeAll(async () => {
  server = await listenWsLinks({
    selfId: 'server-1',
    onLink: (l) => {
      if (waiter) {
        const w = waiter;
        waiter = null;
        w(l);
      } else accepted.push(l);
    },
  });
});
afterAll(async () => {
  await server.close();
});

async function pair(): Promise<{ c: WsLink; s: Link }> {
  const sp = nextAccepted();
  const c = await connectWsLink(server.url, 'client-1');
  return { c, s: await sp };
}

describe('ws link', () => {
  it('handshake exchanges peerIds', async () => {
    const { c, s } = await pair();
    expect(c.peerId).toBe('server-1');
    expect(s.peerId).toBe('client-1');
    expect(c.open && s.open).toBe(true);
    c.close();
  });

  it('delivers 1000 mixed-size frames (incl. 2 MB) in order, with exact stats', async () => {
    const { c, s } = await pair();
    const got: Uint8Array[] = [];
    let seed = 7;
    const rnd = () => (seed = (Math.imul(seed, 1103515245) + 12345) >>> 0);
    const sent: Uint8Array[] = [];
    let total = 0;
    for (let i = 0; i < 1000; i++) {
      const size = i % 250 === 0 ? 2 * 1024 * 1024 : i % 7 === 0 ? 0 : rnd() % 3000;
      const f = new Uint8Array(size + 4);
      new DataView(f.buffer).setUint32(0, i, true);
      for (let k = 4; k < f.length; k += 97) f[k] = rnd() & 0xff;
      sent.push(f);
      total += f.length;
    }
    // send first, attach handler late: early frames must be queued, not lost
    for (let i = 0; i < 1000; i++) {
      c.send(sent[i]);
      if (i % 50 === 0) await c.drain();
    }
    await sleep(50);
    const done = new Promise<void>((res) => {
      s.onFrame = (f) => {
        got.push(f);
        if (got.length === 1000) res();
      };
    });
    await done;
    for (let i = 0; i < 1000; i++) {
      expect(new DataView(got[i].buffer, got[i].byteOffset).getUint32(0, true)).toBe(i);
      expect(got[i].length).toBe(sent[i].length);
      expect(Buffer.from(got[i]).equals(Buffer.from(sent[i]))).toBe(true);
    }
    expect(c.stats).toMatchObject({ framesSent: 1000, bytesSent: total });
    expect(s.stats).toMatchObject({ framesReceived: 1000, bytesReceived: total });
    c.close();
  });

  it('is bidirectional and propagates close both ways', async () => {
    const { c, s } = await pair();
    const back: Uint8Array[] = [];
    c.onFrame = (f) => back.push(f);
    s.send(new Uint8Array([1, 2, 3]));
    await sleep(100);
    expect(back.map((b) => [...b])).toEqual([[1, 2, 3]]);
    const closed = new Promise<string | undefined>((res) => {
      s.onClose = res;
    });
    c.close();
    await closed;
    expect(c.open).toBe(false);
    expect(s.open).toBe(false);
    expect(() => c.send(new Uint8Array(1))).toThrow();
    const p2 = await pair();
    const cl2 = new Promise<void>((res) => {
      p2.c.onClose = () => res();
    });
    p2.s.close();
    await cl2;
    expect(p2.c.open).toBe(false);
  });

  it('closes on oversize frames (server maxFrameBytes) and fails to connect to a dead port', async () => {
    const small = await listenWsLinks({ selfId: 's2', maxFrameBytes: 1000, onLink: (l) => void (l.onFrame = () => {}) });
    const c = await connectWsLink(small.url, 'c2');
    const closed = new Promise<void>((res) => {
      c.onClose = () => res();
    });
    c.send(new Uint8Array(5000));
    await closed;
    expect(c.open).toBe(false);
    await small.close();
    await expect(connectWsLink('ws://127.0.0.1:1', 'x', { timeoutMs: 500 })).rejects.toThrow();
  });
});

describe('withLatency', () => {
  it('adds the configured one-way delay and preserves order', async () => {
    const { c, s } = await pair();
    const d = withLatency(c, 40);
    const recv: { i: number; t: number }[] = [];
    const done = new Promise<void>((res) => {
      s.onFrame = (f) => {
        recv.push({ i: f[0], t: performance.now() });
        if (recv.length === 20) res();
      };
    });
    const sends: number[] = [];
    for (let i = 0; i < 20; i++) {
      sends.push(performance.now());
      d.send(new Uint8Array([i]));
      if (i % 3 === 0) await sleep(2);
    }
    await done;
    expect(recv.map((r) => r.i)).toEqual([...Array(20).keys()]);
    for (let i = 0; i < 20; i++) {
      const delay = recv[i].t - sends[i];
      expect(delay).toBeGreaterThanOrEqual(38);
      expect(delay).toBeLessThan(100);
    }
    d.close();
  });
  it('bandwidth adds serialization time; close() flushes queued frames', async () => {
    const { c, s } = await pair();
    const frames: number[] = [];
    const got = new Promise<void>((res) => {
      s.onFrame = (f) => {
        frames.push(f.length);
        if (frames.length === 2) res();
      };
    });
    const d = withLatency(c, 0, 100_000); // 100 kB/s -> 10 kB takes 100 ms
    const t0 = performance.now();
    d.send(new Uint8Array(10_000));
    d.send(new Uint8Array(10_000));
    await got;
    const dt = performance.now() - t0;
    expect(dt).toBeGreaterThanOrEqual(190);
    expect(dt).toBeLessThan(450);

    const p = await pair();
    const dd = withLatency(p.c, 30);
    const lastP = new Promise<number>((res) => {
      p.s.onFrame = (f) => res(f.length);
    });
    dd.send(new Uint8Array(77));
    dd.close();
    expect(dd.open).toBe(false);
    expect(await lastP).toBe(77);
  });
});

/** In-memory Link for tracker tests (frames are real protocol frames; the tracker logic is transport independent). */
function memLink() {
  let open = true;
  const l = {
    peerId: 'm',
    stats: newStats(),
    sent: [] as Uint8Array[],
    onFrame: null as ((f: Uint8Array) => void) | null,
    onClose: null as ((r?: string) => void) | null,
    get open() {
      return open;
    },
    send(f: Uint8Array) {
      l.sent.push(f);
    },
    close() {
      l.kill('x');
    },
    deliver(f: Uint8Array) {
      l.onFrame?.(f);
    },
    kill(r?: string) {
      if (open) {
        open = false;
        l.onClose?.(r);
      }
    },
  };
  return l;
}

describe('RequestTracker', () => {
  it('resolves on matching reply, ignores other ids/types', async () => {
    const l = memLink();
    const unsolicited: MsgType[] = [];
    const t = new RequestTracker(l, { timeoutMs: 1000, onUnsolicited: (f) => unsolicited.push(f.type) });
    const p = t.request((id) => buildPing(new Uint8Array([1]), { requestId: id }), MsgType.PONG);
    const id = decodeFrame(l.sent[0]).requestId;
    expect(id).toBeGreaterThan(0);
    l.deliver(encodeFrame({ type: MsgType.PONG, requestId: id + 100 }));
    l.deliver(encodeFrame({ type: MsgType.PING, requestId: id }));
    l.deliver(encodeFrame({ type: MsgType.PONG, requestId: id, payload: new Uint8Array([1]) }));
    const f = await p;
    expect(f.type).toBe(MsgType.PONG);
    expect(unsolicited).toEqual([MsgType.PONG, MsgType.PING]);
    expect(t.pendingCount).toBe(0);
    const a = t.request((i) => buildPing(undefined, { requestId: i }), [MsgType.PONG, MsgType.ACK]);
    const b = t.request((i) => buildPing(undefined, { requestId: i }), MsgType.ACK);
    const ida = decodeFrame(l.sent[1]).requestId;
    const idb = decodeFrame(l.sent[2]).requestId;
    expect(ida).not.toBe(idb);
    l.deliver(buildAck({ ok: true }, { requestId: idb }));
    l.deliver(buildAck({ ok: true }, { requestId: ida }));
    expect((await a).requestId).toBe(ida);
    expect((await b).requestId).toBe(idb);
  });
  it('times out, rejects on ERROR frame, rejects on close', async () => {
    const l = memLink();
    const t = new RequestTracker(l, { timeoutMs: 50 });
    await expect(t.request((id) => buildPing(undefined, { requestId: id }), MsgType.PONG)).rejects.toMatchObject({ code: 'timeout' });
    expect(t.pendingCount).toBe(0);
    const p = t.request((id) => buildPing(undefined, { requestId: id }), MsgType.PONG, 1000);
    l.deliver(buildError({ code: 'boom', message: 'bad thing' }, { requestId: decodeFrame(l.sent.at(-1)!).requestId }));
    const err = await p.catch((e) => e);
    expect(err).toBeInstanceOf(RemoteError);
    expect(err.code).toBe('boom');
    const p2 = t.request((id) => buildPing(undefined, { requestId: id }), MsgType.PONG, 5000);
    const p3 = t.request((id) => buildPing(undefined, { requestId: id }), MsgType.PONG, 5000);
    l.kill('gone');
    for (const x of [p2, p3]) await expect(x).rejects.toBeInstanceOf(ProtocolError);
    await expect(t.request((id) => buildPing(undefined, { requestId: id }), MsgType.PONG)).rejects.toMatchObject({ code: 'closed' });
    expect(t.pendingCount).toBe(0);
  });
  it('reports undecodable frames and works over a real ws link', async () => {
    const { c, s } = await pair();
    const bad: string[] = [];
    const tc = new RequestTracker(c, { onProtocolError: (e) => bad.push(e.code) });
    new RequestTracker(s, {
      onUnsolicited: (f) => {
        if (f.type === MsgType.PING) s.send(encodeFrame({ type: MsgType.PONG, requestId: f.requestId, payload: f.payload }));
      },
    });
    s.send(new Uint8Array([1, 2, 3]));
    const r = await tc.request((id) => buildPing(new Uint8Array([5, 6]), { requestId: id }), MsgType.PONG, 2000);
    expect([...r.payload]).toEqual([5, 6]);
    expect(bad).toEqual(['truncated']);
    c.close();
  });
});
