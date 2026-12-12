/**
 * Direct WebSocket links (Node server side via the 'ws' package, client via globalThis.WebSocket or 'ws').
 *
 * Handshake: the first message in each direction is a TEXT JSON `{"peerId": "<id>"}`; afterwards only
 * binary messages (one protocol frame each) are accepted - anything else closes the link. The server
 * sends its hello immediately on connection; the client sends its own as soon as the socket opens.
 * Frames that arrive before the consumer assigns `onFrame` are queued and flushed on assignment (same
 * for close), so `await connectWsLink()` followed by `link.onFrame = ...` cannot lose data.
 *
 * Backpressure: ws.send() buffers in the socket; `bufferedAmount` exposes the queue and `drain()`
 * resolves once it is below a threshold, so producers can await it between big frames. Ordering is
 * guaranteed by TCP + WebSocket. `maxFrameBytes` (default 64 MiB) bounds one message (enforced by ws
 * `maxPayload` on the server; checked on receipt on the client).
 *
 * Node-only: 'ws' is imported dynamically so browser bundles that only use connectWsLink() with the
 * native WebSocket never load it.
 */
import { type Link, type LinkStats, newStats } from './link.js';

export const DEFAULT_MAX_FRAME = 64 * 1024 * 1024;

export interface WsLike {
  binaryType: string;
  readonly readyState: number;
  readonly bufferedAmount: number;
  send(data: Uint8Array | string): void;
  close(code?: number, reason?: string): void;
  addEventListener(type: string, cb: (ev: any) => void): void;
}

export interface WsLink extends Link {
  readonly bufferedAmount: number;
  /** resolves when bufferedAmount <= highWater (default 1 MiB) or the link closes */
  drain(highWater?: number): Promise<void>;
}

class WsLinkImpl implements WsLink {
  readonly transport = 'ws' as const;
  readonly stats: LinkStats = newStats();
  private _onFrame: ((f: Uint8Array) => void) | null = null;
  private _onClose: ((reason?: string) => void) | null = null;
  private queued: Uint8Array[] = [];
  private closed = false;
  private closeReason: string | undefined;
  private closeDelivered = false;

  constructor(readonly peerId: string, private readonly ws: WsLike, private readonly maxFrame: number) {}

  get open(): boolean {
    return !this.closed && this.ws.readyState === 1;
  }
  get bufferedAmount(): number {
    return this.ws.bufferedAmount;
  }
  get onFrame() {
    return this._onFrame;
  }
  set onFrame(cb: ((f: Uint8Array) => void) | null) {
    this._onFrame = cb;
    if (cb) {
      const q = this.queued;
      this.queued = [];
      for (const f of q) cb(f);
    }
  }
  get onClose() {
    return this._onClose;
  }
  set onClose(cb: ((reason?: string) => void) | null) {
    this._onClose = cb;
    this.deliverClose();
  }

  send(frame: Uint8Array): void {
    if (!this.open) throw new Error('WsLink: send on closed link');
    this.ws.send(frame);
    this.stats.bytesSent += frame.length;
    this.stats.framesSent++;
  }

  close(): void {
    if (this.closed) return;
    try {
      this.ws.close(1000, 'bye');
    } catch {
      /* ignore */
    }
    this.markClosed('closed locally');
  }

  async drain(highWater = 1 << 20): Promise<void> {
    while (this.open && this.ws.bufferedAmount > highWater) await new Promise((r) => setTimeout(r, 1));
  }

  /** called by the handshake code */
  receive(data: Uint8Array): void {
    if (this.closed) return;
    if (data.length > this.maxFrame) {
      this.protocolClose(1009, 'frame too large');
      return;
    }
    this.stats.bytesReceived += data.length;
    this.stats.framesReceived++;
    if (!this._onFrame) {
      this.queued.push(data);
      return;
    }
    // a throwing consumer must not poison the receive chain (later frames would be dropped)
    try {
      this._onFrame(data);
    } catch (e) {
      console.error(`ws link ${this.peerId}: frame handler threw: ${e instanceof Error ? e.message : String(e)}`);
    }
  }

  protocolClose(code: number, reason: string): void {
    try {
      this.ws.close(code, reason);
    } catch {
      /* ignore */
    }
    this.markClosed(reason);
  }

  markClosed(reason?: string): void {
    if (this.closed) return;
    this.closed = true;
    this.closeReason = reason;
    this.deliverClose();
  }

  private deliverClose(): void {
    if (this.closed && !this.closeDelivered && this._onClose) {
      this.closeDelivered = true;
      this._onClose(this.closeReason);
    }
  }
}

async function toBytes(data: unknown): Promise<Uint8Array | null> {
  if (data instanceof ArrayBuffer) return new Uint8Array(data);
  if (ArrayBuffer.isView(data)) return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  if (typeof Blob !== 'undefined' && data instanceof Blob) return new Uint8Array(await data.arrayBuffer());
  return null;
}

/**
 * Run the handshake on an open (or opening) socket and resolve with a Link.
 * Rejects if the socket closes / errors / times out before the peer's hello.
 */
function handshake(ws: WsLike, selfId: string, maxFrame: number, timeoutMs: number): Promise<WsLink> {
  return new Promise<WsLink>((resolve, reject) => {
    ws.binaryType = 'arraybuffer';
    let link: WsLinkImpl | null = null;
    let settled = false;
    const fail = (why: string) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      try {
        ws.close(1002, why.slice(0, 100));
      } catch {
        /* ignore */
      }
      reject(new Error(`ws handshake failed: ${why}`));
    };
    const timer = setTimeout(() => fail('timeout'), timeoutMs);
    // Frames arriving while an async Blob conversion is pending must stay ordered: chain them.
    let chain: Promise<void> = Promise.resolve();

    ws.addEventListener('message', (ev: { data: unknown }) => {
      chain = chain.catch(() => {}).then(async () => {
        if (!link) {
          if (typeof ev.data !== 'string') return fail('binary before hello');
          let peerId: unknown;
          try {
            peerId = (JSON.parse(ev.data) as { peerId?: unknown }).peerId;
          } catch {
            return fail('bad hello');
          }
          if (typeof peerId !== 'string' || peerId.length === 0 || peerId.length > 256) return fail('bad peerId');
          link = new WsLinkImpl(peerId, ws, maxFrame);
          settled = true;
          clearTimeout(timer);
          resolve(link);
          return;
        }
        const bytes = typeof ev.data === 'string' ? null : await toBytes(ev.data);
        if (!bytes) return link.protocolClose(1003, 'text message after handshake');
        link.receive(bytes);
      });
    });
    ws.addEventListener('close', (ev: { reason?: string }) => {
      if (link) link.markClosed(ev?.reason || 'peer closed');
      else fail('closed before hello');
    });
    ws.addEventListener('error', () => {
      if (!link) fail('socket error');
    });
    const sendHello = () => ws.send(JSON.stringify({ peerId: selfId }));
    if (ws.readyState === 1) sendHello();
    else ws.addEventListener('open', sendHello);
  });
}

export interface ListenOptions {
  port?: number;
  host?: string;
  selfId: string;
  onLink: (l: Link) => void;
  maxFrameBytes?: number;
  handshakeTimeoutMs?: number;
}

export async function listenWsLinks(opts: ListenOptions): Promise<{ url: string; port: number; close(): Promise<void> }> {
  const { WebSocketServer } = await import('ws');
  const host = opts.host ?? '127.0.0.1';
  const maxFrame = opts.maxFrameBytes ?? DEFAULT_MAX_FRAME;
  const wss = new WebSocketServer({ port: opts.port ?? 0, host, maxPayload: maxFrame, perMessageDeflate: false });
  await new Promise<void>((res, rej) => {
    wss.once('listening', () => res());
    wss.once('error', rej);
  });
  wss.on('connection', (sock) => {
    handshake(sock as unknown as WsLike, opts.selfId, maxFrame, opts.handshakeTimeoutMs ?? 10_000).then(
      (l) => opts.onLink(l),
      () => {
        /* failed handshake: socket already closed */
      },
    );
  });
  const addr = wss.address();
  const port = typeof addr === 'object' && addr ? addr.port : 0;
  const urlHost = host.includes(':') ? `[${host}]` : host;
  return {
    url: `ws://${urlHost}:${port}`,
    port,
    close: () =>
      new Promise<void>((res) => {
        for (const c of wss.clients) c.terminate();
        wss.close(() => res());
      }),
  };
}

export async function connectWsLink(url: string, selfId: string, opts: { maxFrameBytes?: number; timeoutMs?: number } = {}): Promise<WsLink> {
  let ws: WsLike;
  if (typeof globalThis.WebSocket !== 'undefined') ws = new globalThis.WebSocket(url) as unknown as WsLike;
  else {
    const { WebSocket } = await import('ws');
    ws = new WebSocket(url, { maxPayload: opts.maxFrameBytes ?? DEFAULT_MAX_FRAME }) as unknown as WsLike;
  }
  return handshake(ws, selfId, opts.maxFrameBytes ?? DEFAULT_MAX_FRAME, opts.timeoutMs ?? 10_000);
}
