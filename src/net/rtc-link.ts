/**
 * WebRTC DataChannel link (transport 'rtc') + the offer/answer/ICE negotiation that opens it.
 *
 * Channel: ONE reliable, ordered RTCDataChannel (label 'nm', binaryType 'arraybuffer') per link. A protocol
 * frame never maps 1:1 to a DataChannel message: every frame goes through fragment() / Reassembler
 * (src/protocol/fragment.ts) with fragments of at most `chunkBytes` = min(pc.sctp.maxMessageSize || 65536, 65536)
 * bytes (header included). 64 KiB is the largest size every browser pair interoperates with; libdatachannel
 * (node-datachannel) throws on messages above its 256 KiB SCTP limit.
 *
 * Backpressure: Link.send() is synchronous. Fragments go to an internal queue that is pumped into the channel
 * only while channel.bufferedAmount <= highWater (default 1 MiB); the pump resumes on 'bufferedamountlow'
 * (threshold = highWater/2) with a 50 ms poll as a safety net. So a multi-MiB frame (prefill activations,
 * KV migration) never overflows the channel buffer, while memory held by the link is the caller's
 * responsibility: `bufferedAmount` (channel + queue) and `drain()` let producers wait between big frames.
 *
 * Semantics shared with WsLink: exact stats (frame bytes, not fragment overhead), frames received before
 * `onFrame` is assigned are queued and flushed on assignment, `onClose` is delivered exactly once (also when
 * assigned after the close), a throwing onFrame consumer does not break later frames, a malformed fragment
 * (reassembly error) closes the link with reason 'reassembly error: ...'.
 * Close detection: channel 'close', pc connectionState 'failed' / 'closed', and 'disconnected' that does not
 * recover within `disconnectGraceMs` (default 4000). close() closes the channel, then the pc (after the
 * channel's close event or 500 ms); fragments still queued locally are dropped.
 *
 * RtcSession runs the negotiation for one link over any signaling path (`send` callback + `handle()`):
 *   initiator -> {sdp:{type:'offer',sdp}}, answerer -> {sdp:{type:'answer',sdp}}, both -> {cand:{candidate,sdpMid,sdpMLineIndex}}
 * Local candidates are held until our description was sent, remote candidates until the remote description
 * is set, so the order of signaling messages does not matter. `link` resolves once the DataChannel is open
 * (rejects on timeout / failure; abort() tears the attempt down).
 */
import { type Link, type LinkStats, newStats } from './link.js';
import { fragment, Reassembler } from '../protocol/fragment.js';
import { ProtocolError } from '../protocol/frame.js';
import type { RtcPeerConnectionCtor } from './rtc-factory.js';

export const RTC_MAX_CHUNK = 65536;
export const RTC_DEFAULT_HIGH_WATER = 1 << 20;
export const RTC_DEFAULT_MAX_FRAME = 64 * 1024 * 1024;

export interface RtcLinkOptions {
  /** max fragment size incl. 16 B header (default min(sctp.maxMessageSize || 65536, 65536)) */
  chunkBytes?: number;
  /** pump stops while channel.bufferedAmount > highWater (default 1 MiB) */
  highWaterBytes?: number;
  /** pc 'disconnected' longer than this closes the link (default 4000 ms) */
  disconnectGraceMs?: number;
  /** largest frame accepted / sent (default 64 MiB) */
  maxFrameBytes?: number;
}

const errMsg = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** frames a link holds before anyone set onFrame (an unsolicited link); beyond this it is closed */
const MAX_PARKED_BYTES = 32 * 1024 * 1024;

export class RtcLink implements Link {
  readonly transport = 'rtc' as const;
  readonly stats: LinkStats = newStats();
  /** resolves when the DataChannel is open, rejects if the link closes first */
  readonly opened: Promise<void>;
  private resolveOpened!: () => void;
  private rejectOpened!: (e: Error) => void;
  private isOpened = false;

  private _onFrame: ((f: Uint8Array) => void) | null = null;
  private _onClose: ((reason?: string) => void) | null = null;
  private queued: Uint8Array[] = [];
  private parkedBytes = 0;
  private closed = false;
  private closeReason: string | undefined;
  private closeDelivered = false;

  private readonly reasm: Reassembler;
  private sendQ: (Uint8Array | undefined)[] = [];
  private sendHead = 0;
  private sendQBytes = 0;
  private nextMsgId = 0;
  private chunk = 0;
  private readonly highWater: number;
  private readonly maxFrame: number;
  private readonly grace: number;
  private graceTimer: ReturnType<typeof setTimeout> | null = null;
  private pollTimer: ReturnType<typeof setTimeout> | null = null;
  private drainWaiters: (() => void)[] = [];

  constructor(
    readonly peerId: string,
    readonly pc: RTCPeerConnection,
    readonly channel: RTCDataChannel,
    private readonly opts: RtcLinkOptions = {},
  ) {
    this.highWater = opts.highWaterBytes ?? RTC_DEFAULT_HIGH_WATER;
    this.maxFrame = opts.maxFrameBytes ?? RTC_DEFAULT_MAX_FRAME;
    this.grace = opts.disconnectGraceMs ?? 4000;
    this.reasm = new Reassembler({ maxTotalBytes: this.maxFrame });
    this.opened = new Promise<void>((res, rej) => {
      this.resolveOpened = res;
      this.rejectOpened = rej;
    });
    this.opened.catch(() => {});
    channel.binaryType = 'arraybuffer';
    channel.bufferedAmountLowThreshold = Math.floor(this.highWater / 2);
    channel.addEventListener('open', () => this.onChannelOpen());
    channel.addEventListener('message', (ev: MessageEvent) => this.onMessage(ev.data));
    channel.addEventListener('bufferedamountlow', () => {
      this.pump();
      this.notifyDrain();
    });
    channel.addEventListener('close', () => this.teardown('peer closed'));
    pc.addEventListener('connectionstatechange', () => this.onPcState());
    if (channel.readyState === 'open') this.onChannelOpen();
    else if (channel.readyState === 'closed') this.teardown('channel closed');
  }

  /** max fragment size in use (0 until the channel opened) */
  get chunkBytes(): number {
    return this.chunk;
  }
  get open(): boolean {
    return !this.closed && this.isOpened && this.channel.readyState === 'open';
  }
  /** bytes accepted by send() but not yet handed to the network (channel buffer + local queue) */
  get bufferedAmount(): number {
    let ch = 0;
    try {
      ch = this.closed ? 0 : this.channel.bufferedAmount;
    } catch {
      /* closed channel */
    }
    return ch + this.sendQBytes;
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
    if (!this.open) throw new Error('RtcLink: send on closed link');
    if (frame.length > this.maxFrame) throw new ProtocolError('oversize', `frame ${frame.length} B > max ${this.maxFrame} B`);
    const parts = fragment(frame, this.chunk, this.nextMsgId);
    this.nextMsgId = (this.nextMsgId + 1) >>> 0;
    this.stats.bytesSent += frame.length;
    this.stats.framesSent++;
    for (const p of parts) {
      this.sendQ.push(p);
      this.sendQBytes += p.length;
    }
    this.pump();
  }

  /** resolves when bufferedAmount <= highWater (default: the link's highWater) or the link closes */
  async drain(highWater: number = this.highWater): Promise<void> {
    while (!this.closed && this.bufferedAmount > highWater) {
      await new Promise<void>((r) => {
        this.drainWaiters.push(r);
        setTimeout(r, 20);
      });
    }
  }

  /** `reason` (default 'closed locally') is what this side's onClose reports */
  close(reason = 'closed locally'): void {
    this.teardown(reason);
  }

  private onChannelOpen(): void {
    if (this.isOpened || this.closed) return;
    this.isOpened = true;
    const sctpMax = (this.pc as { sctp?: { maxMessageSize?: number | null } | null }).sctp?.maxMessageSize;
    const auto = Math.min(sctpMax || RTC_MAX_CHUNK, RTC_MAX_CHUNK);
    this.chunk = Math.floor(this.opts.chunkBytes ?? auto);
    this.resolveOpened();
  }

  private onPcState(): void {
    const s = this.pc.connectionState;
    if (s === 'failed') this.teardown('ice failed');
    else if (s === 'closed') this.teardown('peer connection closed');
    else if (s === 'disconnected') {
      if (!this.graceTimer && !this.closed) {
        this.graceTimer = setTimeout(() => {
          this.graceTimer = null;
          if (this.pc.connectionState === 'disconnected') this.teardown('ice disconnected');
        }, this.grace);
      }
    } else if (this.graceTimer) {
      clearTimeout(this.graceTimer);
      this.graceTimer = null;
    }
  }

  private pump(): void {
    if (this.closed || !this.isOpened) return;
    while (this.sendHead < this.sendQ.length) {
      let buffered: number;
      try {
        buffered = this.channel.bufferedAmount;
      } catch {
        buffered = 0;
      }
      if (buffered > this.highWater) {
        this.armPoll();
        break;
      }
      const p = this.sendQ[this.sendHead]!;
      this.sendQ[this.sendHead++] = undefined;
      this.sendQBytes -= p.length;
      try {
        this.channel.send(p as Uint8Array<ArrayBuffer>);
      } catch (e) {
        this.teardown(`send failed: ${errMsg(e)}`);
        return;
      }
    }
    if (this.sendHead >= this.sendQ.length) {
      this.sendQ = [];
      this.sendHead = 0;
    } else if (this.sendHead > 1024 && this.sendHead * 2 > this.sendQ.length) {
      this.sendQ = this.sendQ.slice(this.sendHead);
      this.sendHead = 0;
    }
    this.notifyDrain();
  }

  private armPoll(): void {
    if (this.pollTimer || this.closed) return;
    this.pollTimer = setTimeout(() => {
      this.pollTimer = null;
      this.pump();
    }, 50);
  }

  private notifyDrain(): void {
    if (this.drainWaiters.length === 0) return;
    const w = this.drainWaiters;
    this.drainWaiters = [];
    for (const r of w) r();
  }

  private onMessage(data: unknown): void {
    if (this.closed) return;
    let bytes: Uint8Array;
    if (data instanceof ArrayBuffer) bytes = new Uint8Array(data);
    else if (ArrayBuffer.isView(data)) bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    else {
      this.teardown(typeof data === 'string' ? 'text message on data channel' : 'unexpected message type on data channel');
      return;
    }
    let frame: Uint8Array | null;
    try {
      frame = this.reasm.push(bytes);
    } catch (e) {
      this.teardown(`reassembly error: ${errMsg(e)}`);
      return;
    }
    if (!frame) return;
    this.stats.bytesReceived += frame.length;
    this.stats.framesReceived++;
    if (!this._onFrame) {
      // nobody consumes this link yet: bound what an unsolicited sender can park in memory
      this.parkedBytes += frame.length;
      if (this.parkedBytes > MAX_PARKED_BYTES) {
        this.close('too many frames before onFrame was set');
        return;
      }
      this.queued.push(frame);
    }
    else this.deliver(frame);
  }

  private deliver(frame: Uint8Array): void {
    // a throwing consumer must not poison the receive path (later frames would be dropped)
    try {
      this._onFrame!(frame);
    } catch (e) {
      console.error(`rtc link ${this.peerId}: frame handler threw: ${errMsg(e)}`);
    }
  }

  private teardown(reason: string): void {
    if (this.closed) return;
    this.closed = true;
    this.closeReason = reason;
    this.sendQ = [];
    this.sendHead = 0;
    this.sendQBytes = 0;
    this.reasm.reset();
    if (this.graceTimer) clearTimeout(this.graceTimer);
    if (this.pollTimer) clearTimeout(this.pollTimer);
    this.graceTimer = this.pollTimer = null;
    let pcClosed = false;
    const closePc = () => {
      if (pcClosed) return;
      pcClosed = true;
      clearTimeout(t);
      try {
        this.pc.close();
      } catch {
        /* ignore */
      }
    };
    // give the channel close (SCTP stream reset) a moment to reach the peer before the pc goes away
    const t = setTimeout(closePc, 500);
    if (this.channel.readyState === 'closed') closePc();
    else {
      this.channel.addEventListener('close', closePc);
      try {
        this.channel.close();
      } catch {
        closePc();
      }
    }
    if (!this.isOpened) this.rejectOpened(new Error(`rtc link closed before open: ${reason}`));
    this.notifyDrain();
    this.deliverClose();
  }

  private deliverClose(): void {
    if (this.closed && !this.closeDelivered && this._onClose) {
      this.closeDelivered = true;
      try {
        this._onClose(this.closeReason);
      } catch (e) {
        console.error(`rtc link ${this.peerId}: close handler threw: ${errMsg(e)}`);
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------------------
// Negotiation

export interface RtcCandidate {
  candidate: string;
  sdpMid?: string | null;
  sdpMLineIndex?: number | null;
}
export interface RtcSignal {
  sdp?: { type: 'offer' | 'answer'; sdp: string };
  cand?: RtcCandidate;
}

export interface RtcSessionOptions extends RtcLinkOptions {
  Pc: RtcPeerConnectionCtor;
  /** remote peer id (becomes link.peerId) */
  peerId: string;
  /** true: create the DataChannel + offer; false: wait for an offer via handle() */
  initiator: boolean;
  /** deliver a signaling payload to the remote session (must not throw; errors are caught) */
  send: (s: RtcSignal) => void;
  iceServers?: RTCIceServer[];
  /** extra RTCConfiguration (e.g. iceTransportPolicy); iceServers above wins */
  rtcConfig?: RTCConfiguration;
  /** until the DataChannel is open (default 10000 ms) */
  timeoutMs?: number;
  log?: (m: string) => void;
}

const MAX_PENDING_CANDIDATES = 256;

/** Validate an untrusted signaling payload; returns null if malformed. */
export function parseRtcSignal(v: unknown): RtcSignal | null {
  if (typeof v !== 'object' || v === null) return null;
  const o = v as Record<string, unknown>;
  const out: RtcSignal = {};
  if (o.sdp !== undefined) {
    const s = o.sdp as Record<string, unknown> | null;
    if (typeof s !== 'object' || s === null || (s.type !== 'offer' && s.type !== 'answer') || typeof s.sdp !== 'string' || s.sdp.length > 60_000) return null;
    out.sdp = { type: s.type, sdp: s.sdp };
  }
  if (o.cand !== undefined) {
    const c = o.cand as Record<string, unknown> | null;
    if (typeof c !== 'object' || c === null || typeof c.candidate !== 'string' || c.candidate.length > 4096) return null;
    if (c.sdpMid !== undefined && c.sdpMid !== null && (typeof c.sdpMid !== 'string' || c.sdpMid.length > 64)) return null;
    if (c.sdpMLineIndex !== undefined && c.sdpMLineIndex !== null && (!Number.isInteger(c.sdpMLineIndex) || (c.sdpMLineIndex as number) < 0 || (c.sdpMLineIndex as number) > 1024))
      return null;
    out.cand = { candidate: c.candidate, sdpMid: (c.sdpMid as string | null | undefined) ?? null, sdpMLineIndex: (c.sdpMLineIndex as number | null | undefined) ?? null };
  }
  if (!out.sdp && !out.cand) return null;
  return out;
}

export class RtcSession {
  /** resolves with the open link; rejects on timeout / failure / abort */
  readonly link: Promise<RtcLink>;
  private resolveLink!: (l: RtcLink) => void;
  private rejectLink!: (e: Error) => void;
  private readonly pc: RTCPeerConnection;
  private rlink: RtcLink | null = null;
  private remoteSet = false;
  private localSent = false;
  private readonly pendingRemote: RtcCandidate[] = [];
  private readonly pendingLocal: RtcCandidate[] = [];
  private done = false;
  private readonly timer: ReturnType<typeof setTimeout>;

  constructor(private readonly o: RtcSessionOptions) {
    this.link = new Promise<RtcLink>((res, rej) => {
      this.resolveLink = res;
      this.rejectLink = rej;
    });
    this.link.catch(() => {});
    this.timer = setTimeout(() => this.abort('timeout'), o.timeoutMs ?? 10_000);
    this.pc = new o.Pc({ ...(o.rtcConfig ?? {}), iceServers: o.iceServers ?? o.rtcConfig?.iceServers ?? [] });
    this.pc.addEventListener('icecandidate', (ev: RTCPeerConnectionIceEvent) => {
      const c = ev.candidate;
      if (this.done && !this.rlink) return;
      if (!c || !c.candidate) return; // end-of-candidates: nothing to send
      const cj: RtcCandidate = { candidate: c.candidate, sdpMid: c.sdpMid ?? null, sdpMLineIndex: c.sdpMLineIndex ?? null };
      if (this.localSent) this.sendSignal({ cand: cj });
      else if (this.pendingLocal.length < MAX_PENDING_CANDIDATES) this.pendingLocal.push(cj);
    });
    this.pc.addEventListener('connectionstatechange', () => {
      if (!this.done && this.pc.connectionState === 'failed') this.abort('ice failed');
    });
    if (o.initiator) {
      this.attach(this.pc.createDataChannel('nm', { ordered: true }));
      void this.makeOffer();
    } else {
      this.pc.addEventListener('datachannel', (ev: RTCDataChannelEvent) => {
        if (this.rlink || this.done) {
          try {
            ev.channel.close();
          } catch {
            /* ignore */
          }
          return;
        }
        this.attach(ev.channel);
      });
    }
  }

  /** Feed a signaling payload from the remote session. Malformed / unexpected payloads are ignored. */
  handle(raw: unknown): void {
    const s = parseRtcSignal(raw);
    if (!s) return this.log('ignored malformed rtc signal');
    if (this.done && !this.rlink) return;
    if (s.sdp) {
      const want = this.o.initiator ? 'answer' : 'offer';
      if (s.sdp.type !== want || this.remoteSet) this.log(`ignored unexpected ${s.sdp.type}`);
      else void this.applyRemote(s.sdp);
    }
    if (s.cand) {
      if (!this.remoteSet) {
        if (this.pendingRemote.length < MAX_PENDING_CANDIDATES) this.pendingRemote.push(s.cand);
      } else this.addCandidate(s.cand);
    }
  }

  /** Tear the attempt down (no-op once the link is open: close the link instead). */
  abort(reason: string): void {
    if (this.done) return;
    this.done = true;
    clearTimeout(this.timer);
    if (this.rlink) this.rlink.close();
    else {
      try {
        this.pc.close();
      } catch {
        /* ignore */
      }
    }
    this.rejectLink(new Error(`rtc to ${this.o.peerId}: ${reason}`));
  }

  private attach(ch: RTCDataChannel): void {
    const l = new RtcLink(this.o.peerId, this.pc, ch, this.o);
    this.rlink = l;
    l.opened.then(
      () => {
        if (this.done) return;
        this.done = true;
        clearTimeout(this.timer);
        this.resolveLink(l);
      },
      (e: Error) => this.abort(e.message),
    );
  }

  private async makeOffer(): Promise<void> {
    try {
      const offer = await this.pc.createOffer();
      await this.pc.setLocalDescription(offer);
      if (this.done) return;
      this.sendSignal({ sdp: { type: 'offer', sdp: this.pc.localDescription?.sdp ?? offer.sdp ?? '' } });
      this.flushLocal();
    } catch (e) {
      this.abort(`offer failed: ${errMsg(e)}`);
    }
  }

  private async applyRemote(sdp: { type: 'offer' | 'answer'; sdp: string }): Promise<void> {
    this.remoteSet = true; // claim now: a duplicate description arriving meanwhile is ignored
    try {
      await this.pc.setRemoteDescription(sdp);
      for (const c of this.pendingRemote.splice(0)) this.addCandidate(c);
      if (sdp.type === 'offer') {
        const answer = await this.pc.createAnswer();
        await this.pc.setLocalDescription(answer);
        if (this.done && !this.rlink) return;
        this.sendSignal({ sdp: { type: 'answer', sdp: this.pc.localDescription?.sdp ?? answer.sdp ?? '' } });
        this.flushLocal();
      }
    } catch (e) {
      this.abort(`${sdp.type} failed: ${errMsg(e)}`);
    }
  }

  private flushLocal(): void {
    this.localSent = true;
    for (const c of this.pendingLocal.splice(0)) this.sendSignal({ cand: c });
  }

  private addCandidate(c: RtcCandidate): void {
    const init: RTCIceCandidateInit = { candidate: c.candidate };
    if (c.sdpMid !== null && c.sdpMid !== undefined) init.sdpMid = c.sdpMid;
    if (c.sdpMLineIndex !== null && c.sdpMLineIndex !== undefined) init.sdpMLineIndex = c.sdpMLineIndex;
    if (init.sdpMid === undefined && init.sdpMLineIndex === undefined) init.sdpMid = '0';
    this.pc.addIceCandidate(init).catch((e: unknown) => this.log(`addIceCandidate: ${errMsg(e)}`));
  }

  private sendSignal(s: RtcSignal): void {
    try {
      this.o.send(s);
    } catch (e) {
      this.abort(`signaling send failed: ${errMsg(e)}`);
    }
  }

  private log(m: string): void {
    this.o.log?.(`rtc ${this.o.peerId}: ${m}`);
  }
}
