/**
 * Signaling client over globalThis.WebSocket (browser + Node 24). See signaling-types.ts for the wire format.
 * `connect()` resolves after the server's `welcome`; `peers()` is kept up to date from peer-* events
 * (it lists the OTHER peers, not self).
 *
 * Relay: `sendRelay(to, bytes)` sends a binary relay message `[u8 idLen][to][bytes]`; incoming relay messages
 * are emitted as 'relay' (from, bytes) with `from` stamped by the server. `relayLimits` holds the server's
 * limits from `welcome` (null = server has the relay disabled); callers must pace themselves to stay below
 * them (RelayHub in relay-link.ts does). The relay carries link fragments of protocol frames (activations),
 * never text. `bufferedAmount` exposes the socket's send queue for backpressure.
 *
 * Listener exceptions are caught and logged: a faulty listener cannot break message dispatch.
 */
import { shardOf } from '../server/signaling-core.js';
import {
  type PeerInfo,
  type PeerMeta,
  type PeerRole,
  type RelayLimits,
  type ServerMessage,
  decodeRelay,
  encodeRelay,
  isPlainObject,
} from './signaling-types.js';
export type { PeerInfo, PeerMeta, PeerRole, RelayLimits } from './signaling-types.js';

export interface SignalEvents {
  'peer-joined': (peer: PeerInfo) => void;
  'peer-left': (peerId: string) => void;
  'peer-updated': (peer: PeerInfo) => void;
  signal: (from: string, data: unknown) => void;
  /** binary relay payload from `from` (a view; copy it if it must outlive the call) */
  relay: (from: string, bytes: Uint8Array) => void;
  /** this device's contribution credit (server-computed; after join, heartbeats and credits) */
  credit: (c: CreditInfo) => void;
  error: (code: string, message: string) => void;
  close: (reason?: string) => void;
}

export interface CreditInfo {
  balance: number;
  tier: 0 | 1 | 2;
  tierName: string;
  /** balance of the next tier (null at the top) */
  next: number | null;
  /** GiB lent by this connection (server-clamped) */
  lend: number;
  /** credits per minute while lending */
  rate: number;
}

function parseCredit(m: Record<string, unknown>): CreditInfo | null {
  const num = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) ? v : null);
  const balance = num(m.balance), lend = num(m.lend), rate = num(m.rate);
  if (balance === null || lend === null || rate === null || (m.tier !== 0 && m.tier !== 1 && m.tier !== 2)) return null;
  return { balance, tier: m.tier, tierName: typeof m.tierName === 'string' ? m.tierName.slice(0, 32) : '', next: num(m.next), lend, rate };
}
type Listeners = { [K in keyof SignalEvents]: Set<SignalEvents[K]> };

function parseRelayLimits(v: unknown): RelayLimits | null {
  if (!isPlainObject(v)) return null;
  const keys = ['maxMessageBytes', 'burstBytes', 'bytesPerSec', 'burstMessages', 'messagesPerSec'] as const;
  for (const k of keys) if (typeof v[k] !== 'number' || !((v[k] as number) > 0)) return null;
  return {
    maxMessageBytes: v.maxMessageBytes as number,
    burstBytes: v.burstBytes as number,
    bytesPerSec: v.bytesPerSec as number,
    burstMessages: v.burstMessages as number,
    messagesPerSec: v.messagesPerSec as number,
  };
}

/**
 * Adds `?shard=<hash of room>` so a Cloudflare deployment can route every member of a room to the same Durable
 * Object without seeing the room id in the URL. The Node server ignores the parameter.
 */
function withShard(url: string, room: string): string {
  try {
    const u = new URL(url);
    if (!u.searchParams.has('shard')) u.searchParams.set('shard', shardOf(room));
    return u.href;
  } catch {
    return url;
  }
}

export class SignalingClient {
  private readonly listeners: Listeners = {
    'peer-joined': new Set(),
    'peer-left': new Set(),
    'peer-updated': new Set(),
    signal: new Set(),
    relay: new Set(),
    credit: new Set(),
    error: new Set(),
    close: new Set(),
  };
  private readonly peerMap = new Map<string, PeerInfo>();
  private closed = false;

  private constructor(
    private readonly ws: WebSocket,
    readonly peerId: string,
    initial: PeerInfo[],
    /** server relay limits (null = relay unavailable) */
    readonly relayLimits: RelayLimits | null,
  ) {
    for (const p of initial) this.peerMap.set(p.peerId, p);
    ws.addEventListener('message', (ev: MessageEvent) => this.onMessage(ev.data));
    ws.addEventListener('close', (ev: CloseEvent) => this.onClose(ev.reason || `closed (${ev.code})`));
  }

  static connect(
    url: string,
    opts: { room: string; role: PeerRole; meta?: PeerMeta; timeoutMs?: number; credit?: string; lend?: number },
  ): Promise<SignalingClient> {
    return new Promise((resolve, reject) => {
      const ws = new globalThis.WebSocket(withShard(url, opts.room));
      ws.binaryType = 'arraybuffer';
      let done = false;
      const fail = (why: string) => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        try {
          ws.close();
        } catch {
          /* ignore */
        }
        reject(new Error(`signaling connect failed: ${why}`));
      };
      const timer = setTimeout(() => fail('timeout'), opts.timeoutMs ?? 10_000);
      const join: Record<string, unknown> = { type: 'join', room: opts.room, role: opts.role, meta: opts.meta ?? {} };
      if (opts.credit) join.credit = opts.credit;
      if (opts.lend !== undefined) join.lend = opts.lend;
      ws.addEventListener('open', () => ws.send(JSON.stringify(join)));
      ws.addEventListener('error', () => fail('socket error'));
      ws.addEventListener('close', (ev: CloseEvent) => fail(`closed (${ev.code}) ${ev.reason ?? ''}`));
      ws.addEventListener('message', (ev: MessageEvent) => {
        if (done || typeof ev.data !== 'string') return;
        let m: ServerMessage;
        try {
          m = JSON.parse(ev.data);
        } catch {
          return fail('bad server message');
        }
        if (m.type === 'error') return fail(`${m.code}: ${m.message}`);
        if (m.type !== 'welcome') return fail('expected welcome');
        done = true;
        clearTimeout(timer);
        resolve(new SignalingClient(ws, m.peerId, m.peers, parseRelayLimits(m.relay)));
      });
    });
  }

  peers(): PeerInfo[] {
    return [...this.peerMap.values()];
  }

  peer(peerId: string): PeerInfo | undefined {
    return this.peerMap.get(peerId);
  }

  on<K extends keyof SignalEvents>(ev: K, cb: SignalEvents[K]): () => void {
    (this.listeners[ev] as Set<SignalEvents[K]>).add(cb);
    return () => {
      (this.listeners[ev] as Set<SignalEvents[K]>).delete(cb);
    };
  }

  signal(to: string, data: unknown): void {
    this.sendJson({ type: 'signal', to, data });
  }

  /** Send a relay message to `to` (a peer of this room). Throws if closed or the relay is unavailable. */
  sendRelay(to: string, bytes: Uint8Array): void {
    if (!this.open) throw new Error('signaling client closed');
    if (!this.relayLimits) throw new Error('signaling server has no relay');
    if (bytes.length > this.relayLimits.maxMessageBytes) throw new Error(`relay payload ${bytes.length} B > ${this.relayLimits.maxMessageBytes} B`);
    this.ws.send(encodeRelay(to, bytes) as Uint8Array<ArrayBuffer>);
  }

  /** bytes queued in the socket (backpressure for relay senders) */
  get bufferedAmount(): number {
    return this.ws.bufferedAmount;
  }

  /** latest credit message from the server (null until one arrived) */
  lastCredit: CreditInfo | null = null;

  /** compute: "still contributing" (+ a new lend amount in GiB); the server pays lent GiB x time */
  heartbeat(lend?: number): void {
    this.sendJson(lend === undefined ? { type: 'hb' } : { type: 'hb', lend });
  }

  /** origin: compute peer `peer` processed `layerTok` layer-tokens for us since the last report */
  reportWork(peer: string, layerTok: number): void {
    this.sendJson({ type: 'work', peer, layerTok: Math.max(0, Math.floor(layerTok)) });
  }

  updateMeta(meta: PeerMeta): void {
    this.sendJson({ type: 'meta', meta });
  }

  /** the other connection of this device, once the server confirmed a `pair` */
  pairedWith: string | undefined;

  /**
   * Pair this connection with another connection of the same device (mutual aid: origin + compute
   * node). Both send the same secret token; resolves with the other's peerId when the server confirms.
   */
  pair(token: string, timeoutMs = 10_000): Promise<string> {
    if (this.pairedWith) return Promise.resolve(this.pairedWith);
    this.sendJson({ type: 'pair', token });
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        off();
        reject(new Error('pairing timed out'));
      }, timeoutMs);
      const off = this.on('peer-updated', (p) => {
        if (p.peerId === this.peerId && this.pairedWith) {
          clearTimeout(timer);
          off();
          resolve(this.pairedWith);
        }
      });
    });
  }

  close(): void {
    if (this.closed) return;
    try {
      this.ws.close(1000, 'bye');
    } catch {
      /* ignore */
    }
    this.onClose('closed locally');
  }

  get open(): boolean {
    return !this.closed && this.ws.readyState === 1;
  }

  private sendJson(m: unknown): void {
    if (!this.open) throw new Error('signaling client closed');
    this.ws.send(JSON.stringify(m));
  }

  private emit<K extends keyof SignalEvents>(ev: K, ...args: Parameters<SignalEvents[K]>): void {
    for (const cb of [...this.listeners[ev]]) {
      try {
        (cb as (...a: unknown[]) => void)(...args);
      } catch (e) {
        console.error(`signaling ${String(ev)} listener threw: ${e instanceof Error ? e.message : String(e)}`);
      }
    }
  }

  private onClose(reason?: string): void {
    if (this.closed) return;
    this.closed = true;
    this.emit('close', reason);
  }

  private onMessage(data: unknown): void {
    if (typeof data !== 'string') {
      const bytes = data instanceof ArrayBuffer ? new Uint8Array(data) : ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : null;
      const r = bytes ? decodeRelay(bytes) : null;
      if (r) this.emit('relay', r.peerId, r.payload);
      return;
    }
    let m: ServerMessage;
    try {
      m = JSON.parse(data);
    } catch {
      return;
    }
    if (!isPlainObject(m)) return;
    switch (m.type) {
      case 'peer-joined':
      case 'peer-updated':
        if (!isPlainObject(m.peer) || typeof m.peer.peerId !== 'string') return;
        if (m.peer.peerId === this.peerId) {
          // our own entry (after a `pair`, or when the partner left): only the server-stamped pairing is kept
          this.pairedWith = typeof m.peer.paired === 'string' ? m.peer.paired : undefined;
          this.emit('peer-updated', m.peer);
          return;
        }
        this.peerMap.set(m.peer.peerId, m.peer);
        this.emit(m.type, m.peer);
        break;
      case 'peer-left':
        if (typeof m.peerId !== 'string') return;
        this.peerMap.delete(m.peerId);
        this.emit('peer-left', m.peerId);
        break;
      case 'signal':
        if (typeof m.from !== 'string') return;
        this.emit('signal', m.from, m.data);
        break;
      case 'credit': {
        const c = parseCredit(m as Record<string, unknown>);
        if (!c) return;
        this.lastCredit = c;
        this.emit('credit', c);
        break;
      }
      case 'error':
        this.emit('error', String(m.code), String(m.message));
        break;
    }
  }
}
