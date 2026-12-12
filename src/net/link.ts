/**
 * Transport-neutral point-to-point link carrying whole protocol frames (one message == one frame).
 * Implementations: ws-link.ts (WebSocket), delayed-link.ts (latency emulation wrapper), later WebRTC.
 *
 * RequestTracker: request/reply correlation on top of a Link. `request()` assigns a requestId, sends the
 * frame and resolves with the first reply frame carrying the same requestId whose type is one of the
 * expected types. An ERROR frame with that requestId rejects with RemoteError; a link close rejects all
 * pending requests; a timeout rejects with ProtocolError('timeout'). Frames that are not replies to a
 * pending request (including requests from the peer that happen to reuse an id with another type) go to
 * `onUnsolicited`. The tracker installs itself as link.onFrame / link.onClose (it chains `onClose`).
 */
import { decodeFrame, type Frame, MsgType, ProtocolError } from '../protocol/frame.js';
import { parseError } from '../protocol/messages.js';

export interface LinkStats {
  bytesSent: number;
  bytesReceived: number;
  framesSent: number;
  framesReceived: number;
}

/** How a link reaches its peer (for UI / stats). */
export type TransportKind = 'ws' | 'rtc' | 'relay';

export interface Link {
  readonly peerId: string;
  /** transport behind this link (absent = unknown / test link) */
  readonly transport?: TransportKind;
  send(frame: Uint8Array): void;
  onFrame: ((f: Uint8Array) => void) | null;
  onClose: ((reason?: string) => void) | null;
  close(): void;
  readonly stats: LinkStats;
  readonly open: boolean;
}

export function newStats(): LinkStats {
  return { bytesSent: 0, bytesReceived: 0, framesSent: 0, framesReceived: 0 };
}

/** The peer answered a request with an ERROR frame. */
export class RemoteError extends Error {
  readonly code: string;
  constructor(code: string, message: string) {
    super(`remote error ${code}: ${message}`);
    this.name = 'RemoteError';
    this.code = code;
  }
}

export interface RequestTrackerOptions {
  /** default request timeout (ms), default 30000 */
  timeoutMs?: number;
  onUnsolicited?: (frame: Frame, raw: Uint8Array) => void;
  /** called for undecodable frames (default: ignored) */
  onProtocolError?: (err: ProtocolError) => void;
  maxFrameBytes?: number;
}

interface Pending {
  expect: ReadonlySet<number>;
  resolve: (f: Frame) => void;
  reject: (e: Error) => void;
  timer: ReturnType<typeof setTimeout>;
}

export class RequestTracker {
  private nextRequestId = 1;
  private readonly pending = new Map<number, Pending>();
  private closedReason: string | null = null;
  private readonly timeoutMs: number;

  constructor(readonly link: Link, private readonly opts: RequestTrackerOptions = {}) {
    this.timeoutMs = opts.timeoutMs ?? 30_000;
    link.onFrame = (raw) => this.handleRaw(raw);
    const prev = link.onClose;
    link.onClose = (reason) => {
      this.handleClose(reason);
      prev?.(reason);
    };
    if (!link.open) this.handleClose('link not open');
  }

  get pendingCount(): number {
    return this.pending.size;
  }

  /** Reserve a fresh non-zero requestId not currently in flight. */
  newRequestId(): number {
    for (;;) {
      const id = this.nextRequestId;
      this.nextRequestId = id >= 0xffffffff ? 1 : id + 1;
      if (!this.pending.has(id)) return id;
    }
  }

  request(
    build: (requestId: number) => Uint8Array,
    expect: MsgType | MsgType[],
    timeoutMs: number = this.timeoutMs,
  ): Promise<Frame> {
    if (this.closedReason !== null) return Promise.reject(new ProtocolError('closed', this.closedReason));
    const id = this.newRequestId();
    return new Promise<Frame>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new ProtocolError('timeout', `no reply to request ${id} within ${timeoutMs} ms`));
      }, timeoutMs);
      this.pending.set(id, { expect: new Set(Array.isArray(expect) ? expect : [expect]), resolve, reject, timer });
      try {
        this.link.send(build(id));
      } catch (e) {
        clearTimeout(timer);
        this.pending.delete(id);
        reject(e as Error);
      }
    });
  }

  /** Feed one decoded frame; returns true if it completed a pending request. */
  handleFrame(f: Frame): boolean {
    const p = this.pending.get(f.requestId);
    if (!p) return false;
    if (f.type === MsgType.ERROR) {
      this.settle(f.requestId, p);
      try {
        const e = parseError(f);
        p.reject(new RemoteError(e.code, e.message));
      } catch (err) {
        p.reject(err as Error);
      }
      return true;
    }
    if (!p.expect.has(f.type)) return false;
    this.settle(f.requestId, p);
    p.resolve(f);
    return true;
  }

  handleClose(reason?: string): void {
    this.closedReason = reason ?? 'link closed';
    this.failAll(new ProtocolError('closed', this.closedReason));
  }

  failAll(err: Error): void {
    for (const [id, p] of [...this.pending]) {
      this.settle(id, p);
      p.reject(err);
    }
  }

  private settle(id: number, p: Pending): void {
    clearTimeout(p.timer);
    this.pending.delete(id);
  }

  private handleRaw(raw: Uint8Array): void {
    let f: Frame;
    try {
      f = decodeFrame(raw, { maxFrameBytes: this.opts.maxFrameBytes });
    } catch (e) {
      this.opts.onProtocolError?.(e as ProtocolError);
      return;
    }
    if (!this.handleFrame(f)) this.opts.onUnsolicited?.(f, raw);
  }
}

/**
 * Opens (or reuses) a link to a node. Implemented by MeshConnector (signaling-assisted WebRTC with a
 * WebSocket-relay fallback, or direct WebSocket when the peer advertises `wsUrl`).
 */
export interface Dialer {
  dial(peerId: string): Promise<Link>;
}
