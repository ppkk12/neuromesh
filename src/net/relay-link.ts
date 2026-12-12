/**
 * WebSocket-relay links (transport 'relay'): the fallback when WebRTC cannot connect (symmetric NAT, UDP blocked).
 * Frames travel as binary relay messages over the EXISTING signaling WebSocket (see signaling-types.ts); the
 * signaling server forwards them only inside the room and stamps the sender id, so `link.peerId` is the
 * server-verified signaling peerId of the remote.
 *
 * RelayHub (one per SignalingClient, `RelayHub.for(client)`) multiplexes any number of RelayLinks (to many
 * peers, and several per peer) over that one socket:
 *   - control via `signal` JSON:  {nm:'relay-open', cid} -> {nm:'relay-ok', cid} | {nm:'relay-close', cid, reason}
 *     and {nm:'relay-close', cid, reason} from either side when a link closes.
 *   - data: relay payload = [u32 cid LE][fragment] where fragment comes from fragment.ts (<= chunkBytes, default
 *     64 KiB incl. its 16 B header, and never above the server's maxMessageBytes - 4).
 *   cid is a u32 picked by the dialer; its lowest bit is 0 if dialerId < answererId (string order) else 1, so
 *   ids chosen by the two sides of a pair never collide (glare-safe: both may dial at once -> two links).
 * Pacing: the server closes connections that exceed its byte / message token buckets (limits in
 * `client.relayLimits`). The hub sends from one FIFO queue through local buckets at 90 % of the server rate with
 * half its burst (the other half absorbs network jitter), and also holds back while the socket's own
 * bufferedAmount exceeds `socketHighWater` (default 4 MiB). Link.send() is synchronous and never blocks:
 * fragments wait in the hub queue; `link.bufferedAmount` / `link.drain()` expose that queue per link.
 * Reliability: TCP + in-order forwarding. If the server drops a message for a stalled receiver it reports
 * `relay_overflow` and the hub closes the links to that peer (a reliable link that lost data must not continue).
 * Links close on: local close(), relay-close from the peer, peer-left, signaling close, `unknown_peer` /
 * `relay_overflow` errors naming the peer, reassembly errors. Semantics otherwise as WsLink / RtcLink (stats,
 * frames queued until onFrame is set, onClose exactly once, throwing consumers isolated).
 * Privacy: the relay server sees the same int8/f16 activation bytes a compute node sees - never text.
 */
import { type Link, type LinkStats, newStats } from './link.js';
import { fragment, Reassembler } from '../protocol/fragment.js';
import { ProtocolError } from '../protocol/frame.js';
import { isPlainObject } from './signaling-types.js';
import type { SignalingClient } from './signaling-client.js';

export const RELAY_DEFAULT_CHUNK = 65536;
export const RELAY_CID_BYTES = 4;
const DEFAULT_MAX_FRAME = 64 * 1024 * 1024;

export interface RelayLinkOptions {
  /** max fragment size incl. 16 B fragment header (default 64 KiB; capped by server maxMessageBytes - 4) */
  chunkBytes?: number;
  /** largest frame accepted / sent (default 64 MiB) */
  maxFrameBytes?: number;
}

export interface RelayHubOptions {
  /** wait for relay-ok (default 10000 ms) */
  openTimeoutMs?: number;
  /** pause while the signaling socket buffers more than this (default 4 MiB) */
  socketHighWater?: number;
  log?: (m: string) => void;
}

const errMsg = (e: unknown) => (e instanceof Error ? e.message : String(e));
const utf8Len = (s: string) => new TextEncoder().encode(s).length;
const isCid = (v: unknown): v is number => typeof v === 'number' && Number.isInteger(v) && v >= 0 && v <= 0xffffffff;
const keyOf = (peerId: string, cid: number) => `${peerId}\u0000${cid}`;
/** lowest cid bit used by `dialer` when dialing `answerer` */
const cidParity = (dialer: string, answerer: string) => (dialer < answerer ? 0 : 1);

/** frames a link holds before anyone set onFrame (an unsolicited link); beyond this it is closed */
const MAX_PARKED_BYTES = 32 * 1024 * 1024;

/**
 * Token bucket for messages a node sends only because a peer asked (answers to offers / opens). The
 * signaling server closes a connection that exceeds its text rate, so a peer must not be able to make
 * this node spend that budget: past ~10/s such replies are skipped (the asking side simply times out).
 */
export class ReplyBudget {
  private tokens: number;
  private last = Date.now();
  constructor(
    private readonly perSec = 10,
    private readonly burst = 20,
  ) {
    this.tokens = burst;
  }
  take(): boolean {
    const now = Date.now();
    this.tokens = Math.min(this.burst, this.tokens + ((now - this.last) / 1000) * this.perSec);
    this.last = now;
    if (this.tokens < 1) return false;
    this.tokens -= 1;
    return true;
  }
}

export class RelayLink implements Link {
  readonly transport = 'relay' as const;
  readonly stats: LinkStats = newStats();
  private _onFrame: ((f: Uint8Array) => void) | null = null;
  private _onClose: ((reason?: string) => void) | null = null;
  private queued: Uint8Array[] = [];
  private parkedBytes = 0;
  private closed = false;
  private closeReason: string | undefined;
  private closeDelivered = false;
  private readonly reasm: Reassembler;
  private nextMsgId = 0;
  private drainWaiters: (() => void)[] = [];
  /** @internal bytes of this link waiting in the hub queue */
  queuedBytes = 0;
  /** @internal relay wire overhead per message (u8 + peerId utf8) */
  readonly wireOverhead: number;

  /** @internal use RelayHub.open() / RelayHub.onLink */
  constructor(
    private readonly hub: RelayHub,
    readonly peerId: string,
    readonly cid: number,
    readonly chunkBytes: number,
    private readonly maxFrame: number,
  ) {
    this.reasm = new Reassembler({ maxTotalBytes: maxFrame });
    this.wireOverhead = 1 + utf8Len(peerId);
  }

  get open(): boolean {
    return !this.closed && this.hub.clientOpen;
  }
  get isClosed(): boolean {
    return this.closed;
  }
  /** bytes accepted by send() that still wait in the hub queue */
  get bufferedAmount(): number {
    return this.queuedBytes;
  }
  get onFrame() {
    return this._onFrame;
  }
  set onFrame(cb: ((f: Uint8Array) => void) | null) {
    this._onFrame = cb;
    if (cb) {
      const q = this.queued;
      this.queued = [];
      for (const f of q) this.deliver(f);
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
    if (!this.open) throw new Error('RelayLink: send on closed link');
    if (frame.length > this.maxFrame) throw new ProtocolError('oversize', `frame ${frame.length} B > max ${this.maxFrame} B`);
    const parts = fragment(frame, this.chunkBytes, this.nextMsgId);
    this.nextMsgId = (this.nextMsgId + 1) >>> 0;
    this.stats.bytesSent += frame.length;
    this.stats.framesSent++;
    for (const p of parts) {
      const m = new Uint8Array(RELAY_CID_BYTES + p.length);
      new DataView(m.buffer).setUint32(0, this.cid, true);
      m.set(p, RELAY_CID_BYTES);
      this.hub.enqueue(this, m);
    }
  }

  /** resolves when bufferedAmount <= highWater (default 1 MiB) or the link closes */
  async drain(highWater = 1 << 20): Promise<void> {
    while (!this.closed && this.queuedBytes > highWater) {
      await new Promise<void>((r) => {
        this.drainWaiters.push(r);
        setTimeout(r, 20);
      });
    }
  }

  /** `reason` (default 'closed locally') is what this side's onClose reports */
  close(reason = 'closed locally'): void {
    if (this.closed) return;
    this.hub.sendControl(this.peerId, { nm: 'relay-close', cid: this.cid, reason: 'closed' });
    this.markClosed(reason);
  }

  /** @internal */
  receive(fragmentBytes: Uint8Array): void {
    if (this.closed) return;
    let frame: Uint8Array | null;
    try {
      frame = this.reasm.push(fragmentBytes);
    } catch (e) {
      this.hub.sendControl(this.peerId, { nm: 'relay-close', cid: this.cid, reason: 'reassembly error' });
      this.markClosed(`reassembly error: ${errMsg(e)}`);
      return;
    }
    if (!frame) return;
    this.stats.bytesReceived += frame.length;
    this.stats.framesReceived++;
    if (!this._onFrame) {
      // nobody consumes this link yet: bound what an unsolicited sender can park in memory
      this.parkedBytes += frame.length;
      if (this.parkedBytes > MAX_PARKED_BYTES) {
        this.hub.sendControl(this.peerId, { nm: 'relay-close', cid: this.cid, reason: 'unconsumed' });
        this.markClosed('too many frames before onFrame was set');
        return;
      }
      this.queued.push(frame);
    } else this.deliver(frame);
  }

  /** @internal */
  notifyDrain(): void {
    if (this.drainWaiters.length === 0) return;
    const w = this.drainWaiters;
    this.drainWaiters = [];
    for (const r of w) r();
  }

  /** @internal */
  markClosed(reason: string): void {
    if (this.closed) return;
    this.closed = true;
    this.closeReason = reason;
    this.queuedBytes = 0;
    this.reasm.reset();
    this.hub.forget(this);
    this.notifyDrain();
    this.deliverClose();
  }

  private deliver(frame: Uint8Array): void {
    try {
      this._onFrame!(frame);
    } catch (e) {
      console.error(`relay link ${this.peerId}: frame handler threw: ${errMsg(e)}`);
    }
  }

  private deliverClose(): void {
    if (this.closed && !this.closeDelivered && this._onClose) {
      this.closeDelivered = true;
      try {
        this._onClose(this.closeReason);
      } catch (e) {
        console.error(`relay link ${this.peerId}: close handler threw: ${errMsg(e)}`);
      }
    }
  }
}

interface PendingOpen {
  link: RelayLink;
  resolve: (l: RelayLink) => void;
  reject: (e: Error) => void;
  timer: ReturnType<typeof setTimeout>;
}
interface QItem {
  link: RelayLink;
  bytes: Uint8Array;
}

export class RelayHub {
  private static readonly hubs = new WeakMap<SignalingClient, RelayHub>();

  /** The hub of a signaling client (created on first use). */
  static for(client: SignalingClient, opts: RelayHubOptions = {}): RelayHub {
    let h = RelayHub.hubs.get(client);
    if (!h) RelayHub.hubs.set(client, (h = new RelayHub(client, opts)));
    return h;
  }

  /** Incoming relay links (relay-open from a peer). null = refuse them (relay-close 'not accepting'). */
  onLink: ((l: RelayLink) => void) | null = null;
  /** automatic replies to peer-initiated messages (relay-ok / relay-close) */
  private readonly replyBudget = new ReplyBudget();
  /** defaults for links this hub creates (both directions) */
  linkOptions: RelayLinkOptions = {};

  private readonly linksByKey = new Map<string, RelayLink>();
  private readonly pending = new Map<string, PendingOpen>();
  private q: (QItem | undefined)[] = [];
  private head = 0;
  private byteTokens = 0;
  private msgTokens = 0;
  private last = 0;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private closed = false;
  private readonly offs: (() => void)[] = [];

  private constructor(
    readonly client: SignalingClient,
    private readonly opts: RelayHubOptions,
  ) {
    const lim = client.relayLimits;
    if (lim) {
      this.byteTokens = this.burstBytes;
      this.msgTokens = this.burstMsgs;
    }
    this.last = Date.now();
    this.offs.push(
      client.on('signal', (from, data) => this.onSignal(from, data)),
      client.on('relay', (from, bytes) => this.onRelay(from, bytes)),
      client.on('peer-left', (peerId) => this.closePeer(peerId, 'peer left')),
      client.on('error', (code, message) => {
        if (code === 'unknown_peer' || code === 'relay_overflow') this.closePeer(message, code);
      }),
      client.on('close', () => this.shutdown('signaling closed')),
    );
    if (!client.open) this.shutdown('signaling closed');
  }

  /** relay usable: server supports it and the signaling socket is open */
  get available(): boolean {
    return !this.closed && this.client.relayLimits !== null && this.client.open;
  }
  /** @internal */
  get clientOpen(): boolean {
    return !this.closed && this.client.open;
  }

  links(peerId?: string): RelayLink[] {
    return [...this.linksByKey.values()].filter((l) => !l.isClosed && (peerId === undefined || l.peerId === peerId));
  }

  /** Open a relay link to `peerId` (a member of this room); resolves on relay-ok. */
  open(peerId: string, opts: RelayLinkOptions & { timeoutMs?: number } = {}): Promise<RelayLink> {
    if (!this.available) return Promise.reject(new Error('relay unavailable (no relay on the signaling server or signaling closed)'));
    if (peerId === this.client.peerId) return Promise.reject(new Error('relay to self'));
    if (!this.client.peer(peerId)) return Promise.reject(new Error(`relay: unknown peer ${peerId}`));
    let cid: number;
    const parity = cidParity(this.client.peerId, peerId);
    do cid = ((((Math.random() * 0x100000000) >>> 0) & ~1) | parity) >>> 0;
    while (this.linksByKey.has(keyOf(peerId, cid)) || this.pending.has(keyOf(peerId, cid)));
    const link = this.makeLink(peerId, cid, opts);
    const key = keyOf(peerId, cid);
    return new Promise<RelayLink>((resolve, reject) => {
      const timer = setTimeout(() => {
        if (!this.pending.delete(key)) return;
        this.sendControl(peerId, { nm: 'relay-close', cid, reason: 'open timeout' });
        link.markClosed('open timeout');
        reject(new Error(`relay to ${peerId}: no relay-ok within ${opts.timeoutMs ?? this.opts.openTimeoutMs ?? 10_000} ms`));
      }, opts.timeoutMs ?? this.opts.openTimeoutMs ?? 10_000);
      this.pending.set(key, { link, resolve, reject, timer });
      // registered before relay-open goes out so data following relay-ok can never miss it
      this.linksByKey.set(key, link);
      if (!this.sendControl(peerId, { nm: 'relay-open', cid })) this.failPending(key, 'signaling send failed');
    });
  }

  /** Close every relay link of this hub and refuse new ones (the signaling client stays open). */
  close(): void {
    this.shutdown('relay hub closed');
  }

  // ---- internals -------------------------------------------------------------------------------------------

  private get burstBytes(): number {
    const lim = this.client.relayLimits!;
    return Math.max(lim.burstBytes / 2, lim.maxMessageBytes + 512);
  }
  private get burstMsgs(): number {
    return Math.max(1, Math.floor(this.client.relayLimits!.burstMessages / 2));
  }

  private makeLink(peerId: string, cid: number, o: RelayLinkOptions): RelayLink {
    const lim = this.client.relayLimits!;
    const want = o.chunkBytes ?? this.linkOptions.chunkBytes ?? RELAY_DEFAULT_CHUNK;
    const chunk = Math.min(want, lim.maxMessageBytes - RELAY_CID_BYTES);
    return new RelayLink(this, peerId, cid, chunk, o.maxFrameBytes ?? this.linkOptions.maxFrameBytes ?? DEFAULT_MAX_FRAME);
  }

  /** @internal returns false if the control message could not be sent */
  sendControl(peerId: string, data: unknown): boolean {
    if (!this.client.open) return false;
    try {
      this.client.signal(peerId, data);
      return true;
    } catch (e) {
      this.log(`relay control to ${peerId} failed: ${errMsg(e)}`);
      return false;
    }
  }

  /** @internal */
  forget(link: RelayLink): void {
    const key = keyOf(link.peerId, link.cid);
    if (this.linksByKey.get(key) === link) this.linksByKey.delete(key);
    const p = this.pending.get(key);
    if (p && p.link === link) {
      this.pending.delete(key);
      clearTimeout(p.timer);
      p.reject(new Error(`relay to ${link.peerId}: link closed before relay-ok`));
    }
  }

  /** @internal */
  enqueue(link: RelayLink, bytes: Uint8Array): void {
    this.q.push({ link, bytes });
    link.queuedBytes += bytes.length;
    this.pump();
  }

  private pump(): void {
    if (this.closed) return;
    const lim = this.client.relayLimits;
    if (!lim) return;
    const now = Date.now();
    const dt = (now - this.last) / 1000;
    this.last = now;
    const rateB = lim.bytesPerSec * 0.9;
    const rateM = lim.messagesPerSec * 0.9;
    this.byteTokens = Math.min(this.burstBytes, this.byteTokens + dt * rateB);
    this.msgTokens = Math.min(this.burstMsgs, this.msgTokens + dt * rateM);
    const touched = new Set<RelayLink>();
    const hw = this.opts.socketHighWater ?? 4 * 1024 * 1024;
    while (this.head < this.q.length) {
      const it = this.q[this.head]!;
      if (it.link.isClosed) {
        this.q[this.head++] = undefined;
        continue;
      }
      if (this.client.bufferedAmount > hw) {
        this.schedule(5);
        break;
      }
      const cost = it.bytes.length + it.link.wireOverhead;
      if (this.byteTokens < cost || this.msgTokens < 1) {
        const wait = Math.max((cost - this.byteTokens) / rateB, (1 - this.msgTokens) / rateM, 0) * 1000;
        this.schedule(Math.ceil(wait) + 1);
        break;
      }
      this.q[this.head++] = undefined;
      it.link.queuedBytes -= it.bytes.length;
      touched.add(it.link);
      try {
        this.client.sendRelay(it.link.peerId, it.bytes);
      } catch (e) {
        it.link.markClosed(`relay send failed: ${errMsg(e)}`);
        continue;
      }
      this.byteTokens -= cost;
      this.msgTokens -= 1;
    }
    if (this.head >= this.q.length) {
      this.q = [];
      this.head = 0;
    } else if (this.head > 1024 && this.head * 2 > this.q.length) {
      this.q = this.q.slice(this.head);
      this.head = 0;
    }
    for (const l of touched) l.notifyDrain();
  }

  private schedule(ms: number): void {
    if (this.timer) return;
    this.timer = setTimeout(() => {
      this.timer = null;
      this.pump();
    }, ms);
  }

  private onRelay(from: string, bytes: Uint8Array): void {
    if (this.closed || bytes.length < RELAY_CID_BYTES) return;
    const cid = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(0, true);
    const link = this.linksByKey.get(keyOf(from, cid));
    if (link) link.receive(bytes.subarray(RELAY_CID_BYTES)); // unknown cid: late data of a closed link
  }

  private onSignal(from: string, data: unknown): void {
    if (this.closed || !isPlainObject(data) || typeof data.nm !== 'string' || !data.nm.startsWith('relay-')) return;
    const cid = data.cid;
    if (!isCid(cid)) return this.log(`ignored ${data.nm} with bad cid from ${from}`);
    const key = keyOf(from, cid);
    switch (data.nm) {
      case 'relay-open': {
        // a hub that accepts no links (an origin) does not answer at all: replies would spend its own
        // signaling rate budget on a peer's behalf
        if (!this.onLink) return;
        const expected = cidParity(from, this.client.peerId);
        if ((cid & 1) !== expected || this.linksByKey.has(key)) {
          if (this.replyBudget.take()) this.sendControl(from, { nm: 'relay-close', cid, reason: 'bad cid' });
          return;
        }
        if (!this.client.relayLimits) {
          if (this.replyBudget.take()) this.sendControl(from, { nm: 'relay-close', cid, reason: 'not accepting relay links' });
          return;
        }
        if (!this.replyBudget.take()) return; // too many inbound opens: ignore (the opener times out)
        const link = this.makeLink(from, cid, {});
        this.linksByKey.set(key, link);
        if (!this.sendControl(from, { nm: 'relay-ok', cid })) {
          link.markClosed('signaling send failed');
          return;
        }
        try {
          this.onLink(link);
        } catch (e) {
          this.log(`relay onLink threw: ${errMsg(e)}`);
        }
        return;
      }
      case 'relay-ok': {
        const p = this.pending.get(key);
        if (!p) return;
        this.pending.delete(key);
        clearTimeout(p.timer);
        p.resolve(p.link);
        return;
      }
      case 'relay-close': {
        const reason = typeof data.reason === 'string' ? data.reason.slice(0, 100) : 'closed';
        if (this.pending.has(key)) return this.failPending(key, `refused by peer: ${reason}`);
        this.linksByKey.get(key)?.markClosed(`closed by peer: ${reason}`);
        return;
      }
      default:
        return;
    }
  }

  private failPending(key: string, why: string): void {
    const p = this.pending.get(key);
    if (!p) return;
    this.pending.delete(key);
    clearTimeout(p.timer);
    p.link.markClosed(why);
    p.reject(new Error(`relay to ${p.link.peerId}: ${why}`));
  }

  private closePeer(peerId: string, reason: string): void {
    for (const [key, p] of [...this.pending]) if (p.link.peerId === peerId) this.failPending(key, reason);
    for (const l of [...this.linksByKey.values()]) {
      if (l.peerId !== peerId) continue;
      // a relay message was dropped: tell the receiver too, a reliable link that lost data must not go on
      if (reason === 'relay_overflow' && this.client.open) this.sendControl(l.peerId, { nm: 'relay-close', cid: l.cid, reason });
      l.markClosed(reason);
    }
  }

  private shutdown(reason: string): void {
    if (this.closed) return;
    for (const key of [...this.pending.keys()]) this.failPending(key, reason);
    for (const l of [...this.linksByKey.values()]) {
      if (this.client.open) this.sendControl(l.peerId, { nm: 'relay-close', cid: l.cid, reason });
      l.markClosed(reason);
    }
    this.closed = true;
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
    this.q = [];
    this.head = 0;
    for (const off of this.offs) off();
    RelayHub.hubs.delete(this.client);
  }

  private log(m: string): void {
    this.opts.log?.(m);
  }
}
