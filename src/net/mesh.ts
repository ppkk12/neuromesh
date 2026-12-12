/**
 * MeshConnector: signaling-assisted link establishment (implements Dialer).
 *
 * Identity: in mesh mode a node's id IS its signaling peerId (assigned by the server at join, and stamped as
 * `from` on every forwarded signal / relay message, so it cannot be spoofed by another room member). Every
 * link dial() returns or onLink delivers has `peerId` = the remote signaling peerId.
 *
 * dial(peerId): returns an open link to that peer if one exists (dialed OR accepted - callers sharing a link
 * must share its onFrame consumer, as compute-node.ts already does); concurrent dial() calls to one peer share
 * one attempt. Otherwise, by `transport`:
 *   'rtc'   WebRTC DataChannel only (RtcSession over signaling).
 *   'relay' signaling-server relay only (RelayHub).
 *   'ws'    connectWsLink(peer.meta.wsUrl, selfId); fails if the peer advertises no wsUrl or the ws handshake
 *           peerId differs from the signaling peerId. (The binding peerId -> wsUrl comes from server-stamped
 *           meta; the accepting side of a ws link only has the dialer's self-claimed id: run listenWsLinks with
 *           selfId = signaling peerId and pass accepted links to adopt().)
 *   'auto'  (default) WebRTC; if no open DataChannel within rtcTimeoutMs, the peer refuses (rtc-bye), or
 *           RTCPeerConnection is unavailable here -> relay. A peer that already had a WebRTC link with us that
 *           closed (ICE failed / disconnected, e.g. a device stalled for minutes while uploading weights to its
 *           GPU) is dialed over relay from then on: the path or the device proved unreliable, and a second WebRTC
 *           attempt would cost another rtcTimeoutMs and fail the same way. Until it leaves the room.
 * Answering: incoming WebRTC offers and relay-opens are accepted whatever this side's `transport` is (the
 * dialer chooses), and delivered to `onLink` once open. A side without WebRTC answers offers with rtc-bye so
 * the dialer falls back at once instead of waiting for its timeout.
 *
 * Signaling payloads (signal.data, opaque to the server; cid = random 16 hex chars chosen by the dialer):
 *   {nm:'rtc', cid, sdp:{type:'offer'|'answer', sdp}}       offer (dialer) / answer (answerer)
 *   {nm:'rtc', cid, cand:{candidate, sdpMid, sdpMLineIndex}} trickled ICE candidates, both directions
 *   {nm:'rtc-bye', cid, reason}                              abandon the attempt (timeout, no WebRTC, error)
 *   {nm:'relay-open'|'relay-ok'|'relay-close', cid:u32, ...} relay links (relay-link.ts)
 * Malformed or unexpected payloads are ignored; event handlers never throw.
 *
 * Glare: when both sides dial each other at once, each attempt completes independently (distinct cids), so
 * each side ends with its own dialed link plus the accepted one - two usable links, one per direction. Later
 * dial() calls reuse whichever is open. No tie-break is needed and no attempt is cancelled.
 *
 * Lifetime: peer-left closes all links to that peer and aborts attempts. If OUR signaling connection closes,
 * relay links close (they run over it) and pending attempts fail; established rtc / ws links stay up.
 * close() closes every link this connector dialed, accepted or adopted, and stops answering.
 */
import type { Dialer, Link, TransportKind } from './link.js';
import type { SignalingClient } from './signaling-client.js';
import { isPlainObject } from './signaling-types.js';
import { getRtcPeerConnection, type RtcPeerConnectionCtor } from './rtc-factory.js';
import { RtcSession, type RtcLink, type RtcSignal } from './rtc-link.js';
import { RelayHub, ReplyBudget } from './relay-link.js';
import { connectWsLink } from './ws-link.js';

export type MeshTransport = 'auto' | 'rtc' | 'relay' | 'ws';

export interface MeshOptions {
  signaling: SignalingClient;
  /** default 'auto' */
  transport?: MeshTransport;
  /** default [{urls:'stun:stun.l.google.com:19302'}] */
  iceServers?: RTCIceServer[];
  /** extra RTCConfiguration (e.g. {iceTransportPolicy:'relay'} with TURN servers) */
  rtcConfig?: RTCConfiguration;
  /** dialer: until the DataChannel is open (default 10000 ms); answerer waits this + 5 s */
  rtcTimeoutMs?: number;
  /** fragment size for rtc / relay links (default 64 KiB, capped by the transport) */
  chunkBytes?: number;
  /** rtc link send high-water mark (default 1 MiB) */
  highWaterBytes?: number;
  /** largest frame (default 64 MiB) */
  maxFrameBytes?: number;
  /** relay-ok wait (default 10000 ms) */
  relayOpenTimeoutMs?: number;
  /** ws handshake timeout (default 10000 ms) */
  wsTimeoutMs?: number;
  /** links opened by remote peers (rtc / relay) */
  onLink?: (l: Link) => void;
  log?: (m: string) => void;
  /** WebRTC implementation override: a constructor, or null = WebRTC unavailable (default getRtcPeerConnection()) */
  rtcPeerConnection?: RtcPeerConnectionCtor | null;
}

const DEFAULT_ICE: RTCIceServer[] = [{ urls: 'stun:stun.l.google.com:19302' }];
const CID_RE = /^[A-Za-z0-9_-]{1,64}$/;
const errMsg = (e: unknown) => (e instanceof Error ? e.message : String(e));

function randomCid(): string {
  const b = new Uint8Array(8);
  globalThis.crypto.getRandomValues(b);
  return Array.from(b, (x) => x.toString(16).padStart(2, '0')).join('');
}

interface SessionEntry {
  peerId: string;
  session: RtcSession;
}

export class MeshConnector implements Dialer {
  readonly transport: MeshTransport;
  private readonly signaling: SignalingClient;
  private readonly Pc: RtcPeerConnectionCtor | null;
  private readonly hub: RelayHub;
  private readonly known = new Map<string, Set<Link>>();
  private readonly dialing = new Map<string, Promise<Link>>();
  /** peers whose WebRTC link with us closed: 'auto' dials them over relay */
  private readonly rtcDropped = new Set<string>();
  private readonly sessions = new Map<string, SessionEntry>();
  private readonly offs: (() => void)[] = [];
  private closed = false;
  private _onLink: ((l: Link) => void) | null = null;
  private readonly replyBudget = new ReplyBudget();
  /** links opened by remote peers; may be replaced after create(). null: inbound attempts are ignored */
  get onLink(): ((l: Link) => void) | null {
    return this._onLink;
  }
  set onLink(f: ((l: Link) => void) | null) {
    this._onLink = f;
    if (this.hub) this.hub.onLink = f ? (l) => this.accept(l) : null;
  }

  static async create(opts: MeshOptions): Promise<MeshConnector> {
    const Pc = opts.rtcPeerConnection !== undefined ? opts.rtcPeerConnection : await getRtcPeerConnection();
    return new MeshConnector(opts, Pc);
  }

  private constructor(
    private readonly opts: MeshOptions,
    Pc: RtcPeerConnectionCtor | null,
  ) {
    this.signaling = opts.signaling;
    this.transport = opts.transport ?? 'auto';
    this.Pc = Pc;
    this.hub = RelayHub.for(this.signaling, { openTimeoutMs: opts.relayOpenTimeoutMs, log: opts.log });
    this.hub.linkOptions = { chunkBytes: opts.chunkBytes, maxFrameBytes: opts.maxFrameBytes };
    this.onLink = opts.onLink ?? null;
    this.offs.push(
      this.signaling.on('signal', (from, data) => {
        try {
          this.onSignal(from, data);
        } catch (e) {
          this.log(`signal handler error: ${errMsg(e)}`);
        }
      }),
      this.signaling.on('peer-left', (peerId) => this.dropPeer(peerId, 'peer left')),
      this.signaling.on('close', () => {
        for (const [cid, s] of [...this.sessions]) {
          this.sessions.delete(cid);
          s.session.abort('signaling closed');
        }
      }),
    );
  }

  /** this node's id in the mesh (= signaling peerId) */
  get selfId(): string {
    return this.signaling.peerId;
  }
  /** WebRTC usable on this side */
  get rtcAvailable(): boolean {
    return this.Pc !== null;
  }

  transportOf(link: Link): TransportKind | undefined {
    return link.transport;
  }

  /** true when a WebRTC link with this peer closed; 'auto' dials it over relay from then on */
  rtcDroppedWith(peerId: string): boolean {
    this.noteDropped(peerId);
    return this.rtcDropped.has(peerId);
  }

  private noteDropped(peerId: string): void {
    for (const l of this.known.get(peerId) ?? []) if (l.transport === 'rtc' && !l.open) this.rtcDropped.add(peerId);
  }

  /** Open links (to one peer, or all). */
  links(peerId?: string): Link[] {
    const out: Link[] = [];
    for (const [p, set] of this.known) {
      if (peerId !== undefined && p !== peerId) continue;
      for (const l of set) if (l.open) out.push(l);
    }
    return out;
  }

  dial(peerId: string): Promise<Link> {
    if (this.closed) return Promise.reject(new Error('mesh connector closed'));
    if (peerId === this.selfId) return Promise.reject(new Error('cannot dial self'));
    const have = this.links(peerId)[0];
    if (have) return Promise.resolve(have);
    const inflight = this.dialing.get(peerId);
    if (inflight) return inflight;
    this.noteDropped(peerId);
    const attempt = this.doDial(peerId).finally(() => this.dialing.delete(peerId));
    this.dialing.set(peerId, attempt);
    return attempt;
  }

  /** Register a link accepted elsewhere (e.g. listenWsLinks) so dial() reuses it and close() closes it. */
  adopt(link: Link): void {
    if (this.closed) {
      link.close();
      return;
    }
    this.remember(link);
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    for (const off of this.offs) off();
    if (this.hub.onLink) this.hub.onLink = null;
    for (const [cid, s] of [...this.sessions]) {
      this.sessions.delete(cid);
      this.sendSignal(s.peerId, { nm: 'rtc-bye', cid, reason: 'closed' });
      s.session.abort('connector closed');
    }
    for (const set of this.known.values()) for (const l of set) l.close();
    this.known.clear();
  }

  // ---- dialing ---------------------------------------------------------------------------------------------

  private async doDial(peerId: string): Promise<Link> {
    const peer = this.signaling.peer(peerId);
    if (!peer) throw new Error(`mesh: unknown peer ${peerId}`);
    let link: Link;
    switch (this.transport) {
      case 'ws': {
        const url = peer.meta.wsUrl;
        if (typeof url !== 'string' || !/^wss?:\/\//.test(url)) throw new Error(`mesh: peer ${peerId} advertises no wsUrl`);
        const l = await connectWsLink(url, this.selfId, { maxFrameBytes: this.opts.maxFrameBytes, timeoutMs: this.opts.wsTimeoutMs });
        if (l.peerId !== peerId) {
          l.close();
          throw new Error(`mesh: ws peer at ${url} claims id ${l.peerId}, expected ${peerId}`);
        }
        link = l;
        break;
      }
      case 'rtc':
        if (!this.Pc) throw new Error('mesh: WebRTC unavailable');
        link = await this.dialRtc(peerId);
        break;
      case 'relay':
        link = await this.dialRelay(peerId);
        break;
      default: {
        let rtc: Link | null = null;
        if (this.rtcDropped.has(peerId)) this.log(`WebRTC link to ${peerId} dropped earlier: relay`);
        else if (this.Pc) {
          try {
            rtc = await this.dialRtc(peerId);
          } catch (e) {
            if (this.closed) throw e;
            this.log(`rtc to ${peerId} failed (${errMsg(e)}): falling back to relay`);
          }
        } else this.log(`WebRTC unavailable: relay to ${peerId}`);
        link = rtc ?? (await this.dialRelay(peerId));
      }
    }
    if (this.closed) {
      link.close();
      throw new Error('mesh connector closed');
    }
    this.remember(link);
    return link;
  }

  private dialRelay(peerId: string): Promise<Link> {
    return this.hub.open(peerId, { chunkBytes: this.opts.chunkBytes, maxFrameBytes: this.opts.maxFrameBytes });
  }

  private async dialRtc(peerId: string): Promise<RtcLink> {
    const cid = randomCid();
    const session = this.newSession(peerId, cid, true, this.opts.rtcTimeoutMs ?? 10_000);
    try {
      return await session.link;
    } catch (e) {
      this.sendSignal(peerId, { nm: 'rtc-bye', cid, reason: errMsg(e).slice(0, 100) });
      throw e;
    } finally {
      this.sessions.delete(cid);
    }
  }

  private newSession(peerId: string, cid: string, initiator: boolean, timeoutMs: number): RtcSession {
    const session = new RtcSession({
      Pc: this.Pc!,
      peerId,
      initiator,
      timeoutMs,
      iceServers: this.opts.iceServers ?? DEFAULT_ICE,
      rtcConfig: this.opts.rtcConfig,
      chunkBytes: this.opts.chunkBytes,
      highWaterBytes: this.opts.highWaterBytes,
      maxFrameBytes: this.opts.maxFrameBytes,
      log: this.opts.log,
      send: (s: RtcSignal) => this.signaling.signal(peerId, { nm: 'rtc', cid, ...s }),
    });
    this.sessions.set(cid, { peerId, session });
    return session;
  }

  // ---- answering -------------------------------------------------------------------------------------------

  private onSignal(from: string, data: unknown): void {
    if (this.closed || !isPlainObject(data)) return;
    const nm = data.nm;
    if (nm !== 'rtc' && nm !== 'rtc-bye') return; // relay-* handled by RelayHub, anything else is not ours
    const cid = data.cid;
    if (typeof cid !== 'string' || !CID_RE.test(cid)) return this.log(`ignored ${nm} with bad cid from ${from}`);
    const entry = this.sessions.get(cid);
    if (entry && entry.peerId !== from) return this.log(`ignored ${nm} for cid ${cid} from wrong peer ${from}`);
    if (nm === 'rtc-bye') {
      if (entry) {
        this.sessions.delete(cid);
        entry.session.abort(`peer gave up: ${typeof data.reason === 'string' ? data.reason.slice(0, 100) : 'bye'}`);
      }
      return;
    }
    if (entry) return entry.session.handle(data);
    // a new attempt must start with an offer
    const sdp = data.sdp;
    if (!isPlainObject(sdp) || sdp.type !== 'offer') return;
    if (!this.signaling.peer(from)) return;
    // nobody here serves inbound links (an origin only dials): no peer connection, and no reply either
    if (!this.onLink) return;
    if (!this.Pc) {
      if (this.replyBudget.take()) this.sendSignal(from, { nm: 'rtc-bye', cid, reason: 'webrtc unavailable' });
      return;
    }
    if (!this.replyBudget.take()) return; // a flood of offers: ignore the excess (the offerer times out)
    const session = this.newSession(from, cid, false, (this.opts.rtcTimeoutMs ?? 10_000) + 5_000);
    session.link.then(
      (l) => {
        this.sessions.delete(cid);
        this.accept(l);
      },
      (e: unknown) => {
        if (this.sessions.get(cid)?.session === session) this.sessions.delete(cid);
        this.log(`incoming rtc from ${from} failed: ${errMsg(e)}`);
      },
    );
    session.handle(data);
  }

  private accept(link: Link): void {
    if (this.closed) {
      link.close();
      return;
    }
    if (!this.onLink) {
      // nobody here serves inbound links (e.g. an origin, which only dials): refuse instead of parking frames
      this.log(`refusing unsolicited link from ${link.peerId}`);
      link.close();
      return;
    }
    this.remember(link);
    try {
      this.onLink(link);
    } catch (e) {
      this.log(`onLink threw: ${errMsg(e)}`);
    }
  }

  // ---- bookkeeping -----------------------------------------------------------------------------------------

  private remember(link: Link): void {
    let set = this.known.get(link.peerId);
    if (!set) this.known.set(link.peerId, (set = new Set()));
    this.noteDropped(link.peerId); // before the prune forgets the closed rtc links
    for (const l of [...set]) if (!l.open) set.delete(l); // lazy prune: no hook on the consumer's onClose
    set.add(link);
  }

  private dropPeer(peerId: string, reason: string): void {
    this.rtcDropped.delete(peerId);
    for (const [cid, s] of [...this.sessions]) {
      if (s.peerId !== peerId) continue;
      this.sessions.delete(cid);
      s.session.abort(reason);
    }
    const set = this.known.get(peerId);
    if (!set) return;
    this.known.delete(peerId);
    for (const l of set) (l as { close(reason?: string): void }).close(reason);
  }

  private sendSignal(to: string, data: unknown): void {
    if (!this.signaling.open) return;
    try {
      this.signaling.signal(to, data);
    } catch (e) {
      this.log(`signal to ${to} failed: ${errMsg(e)}`);
    }
  }

  private log(m: string): void {
    this.opts.log?.(m);
  }
}
