/**
 * Compute node runtime: a pipeline stage running on someone else's device (a Node process with
 * WebGPU/CPU, or a browser tab).
 *
 * It only ever sees: its assignment (layer range, model manifest URL), activations of its
 * boundary layers (FORWARD), KV-cache control (TRUNCATE / KV_EXPORT / KV_IMPORT), pings and the
 * origin's STATS (latency, its own position in the plan). There is no message type that could carry
 * prompt text, token ids or logits.
 *
 * Transports (all behind the Link interface):
 *  - direct WebSocket: `listen` opens a ws:// server (Node only); peers connect with connectWsLink.
 *  - mesh: `signalingUrl` + `room` join a signaling room; the node's id becomes its signaling peerId
 *    (server-assigned) and links are WebRTC DataChannels, falling back to a WebSocket relay through
 *    the signaling server (MeshConnector). Browsers use only this.
 *
 * Stage reuse: a re-ASSIGN by the same origin (same manifest and maxSeq) — e.g. the layout after a
 * failover — keeps the layers this node already holds inside the new range on the GPU (KV emptied) and
 * loads only the missing layers (CompositeExecutor).
 */
import { residualWidth } from '../model/config.js';
import { NonRestorableError, stageStateBytes, type LayerExecutor } from '../core/executor.js';
import { CompositeExecutor } from '../core/composite.js';
import { PhysWeightCache } from '../core/phys-cache.js';
import { createLayerExecutor, type ComputeBackend } from '../engine/backend.js';
import { httpSource, readManifest, shardIdsFor, type ModelManifest, type PackageSource } from '../model/package.js';
import { loadShardsParallel } from '../model/shard-stream.js';
import type { ModelWeights } from '../model/weights.js';
import type { Link, TransportKind } from '../net/link.js';
import { SignalingClient } from '../net/signaling-client.js';
import { MsgType } from '../protocol/frame.js';
import type { ActCodec } from '../protocol/activation.js';
import * as wire from './wire.js';
import { FairScheduler } from './scheduler.js';
import { CREDIT_RULES, TIER_WEIGHT } from '../net/credits.js';
import type { ContributionLedger } from './ledger.js';

export type TransportPref = 'auto' | 'rtc' | 'relay' | 'ws';

export interface OpenedSource {
  source: PackageSource;
  /** true if `source` verifies SHA-256 itself (OPFS cache): the loader then skips re-hashing */
  verified: boolean;
  /** shards served from a local cache so far (for READY.cachedShards) */
  cachedShards?: () => number;
}

export type ComputeEvent =
  | { type: 'ready'; id: string; url: string }
  | { type: 'link'; peerId: string; transport?: TransportKind; open: boolean }
  | { type: 'loading'; range: { start: number; end: number }; shards: number; origin: string }
  | {
      type: 'assigned';
      range: { start: number; end: number };
      loadMs: number;
      bytesFetched: number;
      cachedShards: number;
      kvBytes: number;
      weightBytes: number;
      /** GPU weight bytes this ASSIGN actually uploaded (0 on CPU; a looped model's physical layers already on the GPU are not uploaded again) */
      uploadedBytes?: number;
      reused: boolean;
      origin: string;
      next: string;
    }
  | { type: 'forward'; pos0: number; nTok: number; ms: number; origin: string; layers: number }
  | { type: 'released'; reason: string; origin: string }
  | { type: 'stats'; info: Record<string, unknown> }
  | { type: 'error'; message: string };

export interface ComputeNodeOptions {
  /** node id for direct-WebSocket mode (mesh mode uses the signaling peerId) */
  id?: string;
  name?: string;
  backend: ComputeBackend;
  /**
   * WebSocket handshake limit for links this node dials or accepts (default 60 s). A peer that is uploading
   * several GB of weights to its GPU can leave its event loop busy for well over 10 s (Qwen3.8-27B: ~4 GB per stage),
   * and the successor dial of an ASSIGN must not fail on that.
   */
  handshakeTimeoutMs?: number;
  memBudgetBytes?: number;
  /** relative speed hint for the planner */
  relSpeed?: number;
  /** accelerator name shown in the origin's UI */
  gpu?: string;
  /** open a direct WebSocket server (Node only; default: true in Node, false in browsers) */
  listen?: boolean;
  host?: string;
  port?: number;
  signalingUrl?: string;
  room?: string;
  /** mesh transport preference (default 'auto' = WebRTC, relay fallback) */
  transport?: TransportPref;
  iceServers?: RTCIceServer[];
  /** how to read a package given the ASSIGN's manifest URL (default: plain HTTP, SHA-256 verified) */
  openSource?: (manifestUrl: string) => Promise<OpenedSource>;
  /**
   * mutual aid: this device's contribution ledger (shared with its own Origin). Origins that gave this
   * device compute are served first when several origins compete for this node (scheduler.ts).
   */
  ledger?: ContributionLedger;
  /** max origins served at once, each with its own stage (default 4) */
  maxPipelines?: number;
  /**
   * When a mesh origin's link closes, its stage (weights on the GPU) is parked this long (default 120000 ms,
   * 0 = free at once) instead of freed: if the same origin (same signaling peerId) reconnects and assigns an
   * overlapping range of the same model, those layers are reused instead of loaded and uploaded again. A
   * link that dies while a device is busy loading is exactly when a reload hurts most (minutes, and twice
   * the GPU memory while the old buffers are still being freed). Parked stages of other origins are freed
   * first whenever a new stage would not fit the memory budget.
   */
  parkMs?: number;
  /**
   * Contribution credit (mesh mode, src/net/credits.ts): the device's anonymous token and the GiB of GPU memory it
   * lends. The node joins with them and heartbeats every 20 s while it is up; the server pays lent GiB x time and
   * stamps the device's tier, which this node in turn uses to weight origins that compete for it.
   */
  credit?: { token: string; lendGiB: number };
  onEvent?: (e: ComputeEvent) => void;
  log?: (msg: string) => void;
}

interface Assignment {
  pipelineId: string;
  /** the origin's sequence id (frame header): routes FORWARDs of this pipeline from a shared predecessor */
  seqId: number;
  /** weights + state bytes of this stage (memory budget across all pipelines) */
  bytes: number;
  key: string;
  range: { start: number; end: number };
  stageIndex: number;
  codec: ActCodec;
  exec: LayerExecutor;
  originLink: Link;
  /** node id allowed to send FORWARD besides the origin (previous stage of a chain) */
  prevPeer: string | null;
  nextLink: Link;
  /** successor id/url, to re-dial a stage-to-stage link that broke (null = the origin) */
  nextPeer: string | null;
  nextUrl?: string;
  hidden: number;
  /** the model's manifest (sizes for a later re-ASSIGN that only shrinks the stage) */
  manifest: ModelManifest;
  /** looped models: physical-layer GPU weights shared by this stage's executors (see PhysWeightCache) */
  physCache: PhysWeightCache;
}

/** a stage whose mesh origin disconnected, kept for a while in case it reconnects (ComputeNodeOptions.parkMs) */
interface ParkedStage {
  exec: LayerExecutor;
  key: string;
  bytes: number;
  hidden: number;
  manifest: ModelManifest;
  physCache: PhysWeightCache;
  timer: ReturnType<typeof setTimeout>;
}

const VOUCH_MAGIC = 'NMVOUCH1:';
const VOUCH_TIMEOUT_MS = 3_000;
const VOUCH_TRIES = 3;
/** frames an unproven link may hold, and how many links may be proving at once */
const MAX_HELD_BYTES = 16 * 1024 * 1024;
const MAX_PROVING_LINKS = 32;

/** an error with a protocol error code (ERROR.code); others are sent as 'stage_error' */
export class CodedError extends Error {
  constructor(
    readonly code: string,
    message: string,
  ) {
    super(message);
  }
}

/** message types that expect a reply (only these are ever answered with ERROR) */
const REQUEST_TYPES: ReadonlySet<number> = new Set([MsgType.HELLO, MsgType.ASSIGN, MsgType.FORWARD, MsgType.TRUNCATE, MsgType.KV_EXPORT, MsgType.KV_IMPORT]);

/** upper bound on the context length a peer may request (KV memory guard) */
export const MAX_SEQ_LIMIT = 131072;

export function randomId(prefix: string): string {
  const b = new Uint8Array(8);
  globalThis.crypto.getRandomValues(b);
  return prefix + Array.from(b, (x) => x.toString(16).padStart(2, '0')).join('');
}

interface MeshLike {
  dial(peerId: string): Promise<Link>;
  close(): void;
}

const IS_NODE = typeof process !== 'undefined' && !!process.versions?.node && typeof (globalThis as { document?: unknown }).document === 'undefined';

export class ComputeNode {
  id: string;
  url = '';
  private readonly links = new Map<string, Link>();
  /** links whose peerId the signaling server vouches for (mesh); WS-accepted ids are only claimed */
  private readonly meshLinks = new WeakSet<Link>();
  /** outstanding vouch challenges (nonce -> link) */
  private readonly vouching = new Map<string, { link: Link; done: (ok: boolean) => void; timer: ReturnType<typeof setTimeout> }>();
  /** WS-accepted links whose claimed id is being proven over signaling (mesh mode), with the frames they hold */
  private readonly proving = new Map<Link, { frames: Uint8Array[]; bytes: number }>();
  /**
   * links this node dialed whose far end the signaling server binds to their peerId (a mesh dial, or a ws
   * URL that peer itself published in its server-stamped meta): only on these are vouch challenges answered,
   * so an impostor cannot relay a challenge through a link whose id it chose itself
   */
  private readonly bound = new WeakSet<Link>();
  private readonly echoes = new WeakMap<Link, number>();
  /** one stage per origin (keyed by the origin's link) */
  private readonly assignments = new Map<Link, Assignment>();
  /** one job at a time; FIFO per pipeline, contribution-weighted fair queuing between pipelines */
  readonly scheduler: FairScheduler;
  private server: { url: string; close(): Promise<void> } | null = null;
  signaling: SignalingClient | null = null;
  private mesh: MeshLike | null = null;
  private readonly log: (m: string) => void;
  private closed = false;
  /** activations processed (for stats) */
  tokensProcessed = 0;

  private constructor(readonly opts: ComputeNodeOptions) {
    this.id = opts.id ?? randomId('node-');
    this.log = opts.log ?? (() => {});
    this.scheduler = new FairScheduler(
      (flow) => {
        // contribution weight only for links whose id the signaling server vouches for: the larger of this device's
        // own ledger (what that origin's device computed for us) and the origin device's server-stamped credit tier
        const l = this.flowLinks.get(flow);
        return l && this.meshLinks.has(l) ? this.peerWeight(l.peerId) : 1;
      },
      (e) => this.log(`frame error: ${String(e)}`),
    );
  }

  /**
   * Scheduling weight of a mesh origin (its id vouched for by the signaling server): the larger of this device's own
   * ledger weight and the TIER_WEIGHT of the origin device's server-stamped credit tier (1 / 2 / 4).
   */
  peerWeight(peerId: string): number {
    const tier = this.signaling?.peer(peerId)?.tier;
    return Math.max(this.opts.ledger ? this.opts.ledger.weight(peerId) : 1, tier === 1 || tier === 2 ? TIER_WEIGHT[tier] : 1);
  }

  /** scheduler flow of a link (one per link object: ids of unproven links are only claims) */
  private readonly flowIds = new WeakMap<Link, string>();
  private readonly flowLinks = new Map<string, Link>();
  private flowSeq = 0;
  private flowOf(link: Link): string {
    let f = this.flowIds.get(link);
    if (!f) {
      f = `o:${link.peerId}#${++this.flowSeq}`;
      this.flowIds.set(link, f);
      this.flowLinks.set(f, link);
    }
    return f;
  }
  /** ASSIGNs of one origin run one after another, outside the shared queue while they download */
  private readonly assignChains = new WeakMap<Link, Promise<void>>();

  private emit(e: ComputeEvent): void {
    try {
      this.opts.onEvent?.(e);
    } catch {
      /* UI callback errors must not affect the stage */
    }
  }

  static async start(opts: ComputeNodeOptions): Promise<ComputeNode> {
    const n = new ComputeNode(opts);
    const meta = { name: opts.name ?? '', backend: opts.backend, memBudgetBytes: opts.memBudgetBytes ?? 0, relSpeed: opts.relSpeed ?? 1, gpu: (opts.gpu ?? '').slice(0, 128) };
    try {
      if (opts.signalingUrl && opts.room) {
        n.signaling = await SignalingClient.connect(opts.signalingUrl, {
          room: opts.room,
          role: 'compute',
          meta,
          ...(opts.credit ? { credit: opts.credit.token, lend: opts.credit.lendGiB } : {}),
        });
        if (opts.credit) {
          n.hbTimer = setInterval(() => {
            try {
              if (n.signaling?.open) n.signaling.heartbeat();
            } catch {
              /* closing */
            }
          }, CREDIT_RULES.heartbeatMs);
          (n.hbTimer as { unref?: () => void }).unref?.();
        }
        n.id = n.signaling.peerId;
        const { MeshConnector } = await import('../net/mesh.js');
        n.signaling.on('signal', (from, data) => n.onVouch(from, data));
        n.mesh = await MeshConnector.create({
          signaling: n.signaling,
          transport: opts.transport ?? 'auto',
          iceServers: opts.iceServers,
          onLink: (l: Link) => {
            n.meshLinks.add(l);
            n.attach(l);
          },
          log: (m: string) => n.log(m),
        });
      }
      if (opts.listen ?? IS_NODE) {
        const { listenWsLinks } = await import('../net/ws-link.js');
        n.server = await listenWsLinks({
          port: opts.port ?? 0,
          host: opts.host ?? '127.0.0.1',
          selfId: n.id,
          handshakeTimeoutMs: opts.handshakeTimeoutMs ?? 60_000,
          onLink: (l) => {
            n.attach(l);
            n.vouchWs(l);
          },
        });
        n.url = n.server.url;
        n.signaling?.updateMeta({ ...meta, wsUrl: n.url });
      }
    } catch (e) {
      await n.close();
      throw e;
    }
    n.log(`compute node ${n.id} ready${n.url ? ` on ${n.url}` : ''}${n.signaling ? ' (mesh)' : ''}`);
    n.emit({ type: 'ready', id: n.id, url: n.url });
    return n;
  }

  /**
   * A WS link accepted while in a mesh only carries the dialer's self-claimed id. Prove it: send a nonce
   * over the link (as a PING payload); its holder echoes the nonce over signaling, where the server stamps
   * the real sender. Only a link whose claimed id matches that sender becomes mesh-vouched.
   */
  private vouchWs(link: Link): void {
    const sig = this.signaling;
    if (!sig || !sig.peer(link.peerId)) return;
    if (this.proving.size >= MAX_PROVING_LINKS) {
      link.close();
      return;
    }
    this.proving.set(link, { frames: [], bytes: 0 });
    void this.prove(link).then((ok) => this.settleProof(link, ok));
  }

  /** challenge up to VOUCH_TRIES times (an echo can be lost: congested or briefly reconnecting signaling) */
  private async prove(link: Link): Promise<boolean> {
    for (let i = 0; i < VOUCH_TRIES && link.open; i++) {
      const nonce = randomId('v');
      const ok = await new Promise<boolean>((done) => {
        const timer = setTimeout(() => {
          this.vouching.delete(nonce);
          done(false);
        }, VOUCH_TIMEOUT_MS);
        this.vouching.set(nonce, { link, done, timer });
        try {
          link.send(wire.ping(0, new TextEncoder().encode(VOUCH_MAGIC + nonce)));
        } catch {
          clearTimeout(timer);
          this.vouching.delete(nonce);
          done(false);
        }
      });
      if (ok) return true;
    }
    return false;
  }

  /** Release the frames a link held while proving: in order if proven (or not needed), else drop + close. */
  private settleProof(link: Link, ok: boolean): void {
    const h = this.proving.get(link);
    this.proving.delete(link);
    if (!h) return;
    if (ok || !this.meshServed()) {
      for (const f of h.frames) this.enqueue(link, f);
      return;
    }
    this.log(`ws link claiming ${link.peerId} could not prove it: closed`);
    link.close();
  }

  /** this node is idle or serves an origin that reached it through the mesh (ids must be proven) */
  private meshServed(): boolean {
    if (this.assignments.size === 0) return true;
    for (const a of this.assignments.values()) if (this.meshLinks.has(a.originLink)) return true;
    return false;
  }

  private onVouch(from: string, data: unknown): void {
    if (!data || typeof data !== 'object' || (data as { nm?: unknown }).nm !== 'ws-vouch') return;
    const nonce = (data as { nonce?: unknown }).nonce;
    if (typeof nonce !== 'string') return;
    const v = this.vouching.get(nonce);
    if (!v) return;
    this.vouching.delete(nonce);
    clearTimeout(v.timer);
    const ok = v.link.peerId === from && v.link.open && this.proving.has(v.link);
    if (ok) {
      this.meshLinks.add(v.link);
      const cur = this.links.get(from);
      if (!(cur && cur.open && cur !== v.link && this.meshLinks.has(cur))) this.links.set(from, v.link);
    } else this.log(`ws link claiming ${v.link.peerId} was proven by ${from}: not trusted`);
    v.done(ok);
  }

  private attach(link: Link): void {
    if (this.closed) {
      link.close();
      return;
    }
    const cur = this.links.get(link.peerId);
    if (!(cur && cur.open && this.meshLinks.has(cur) && !this.meshLinks.has(link))) this.links.set(link.peerId, link);
    this.emit({ type: 'link', peerId: link.peerId, transport: link.transport, open: true });
    link.onFrame = (bytes) => this.onFrame(link, bytes);
    link.onClose = () => {
      this.proving.delete(link); // frames held for an unproven link are dropped with it
      if (this.links.get(link.peerId) === link) this.links.delete(link.peerId);
      this.emit({ type: 'link', peerId: link.peerId, transport: link.transport, open: false });
      // the origin went away: free its stage (weights + KV cache) instead of holding GPU memory
      // (queued in its flow, so an in-flight forward finishes before its buffers are destroyed)
      const flow = this.flowOf(link);
      this.scheduler.push(flow, 0, async () => {
        if (!this.park(link)) this.release(link, 'origin disconnected');
        this.scheduler.forget(flow);
        this.flowLinks.delete(flow);
      });
    };
  }

  /** Link to a successor. `meshOnly`: the stage belongs to a mesh origin, so only a server-vouched link will do. */
  private async linkTo(peerId: string, url?: string, meshOnly = false): Promise<Link> {
    const have = this.links.get(peerId);
    if (have && have.open && (!meshOnly || this.meshLinks.has(have))) return have;
    let l: Link;
    if (url && !meshOnly) {
      const { connectWsLink } = await import('../net/ws-link.js');
      l = await connectWsLink(url, this.id, { timeoutMs: this.opts.handshakeTimeoutMs ?? 60_000 });
      if (l.peerId !== peerId) {
        l.close();
        throw new Error(`${url} answered as ${l.peerId}, expected ${peerId}`);
      }
      if (this.signaling?.peer(peerId)?.meta.wsUrl === url) this.bound.add(l);
    } else if (this.mesh) {
      l = await this.mesh.dial(peerId);
      this.meshLinks.add(l);
      this.bound.add(l);
    } else throw new Error(`no route to peer ${peerId}`);
    if (this.links.get(peerId) !== l) this.attach(l);
    return l;
  }

  private onFrame(link: Link, bytes: Uint8Array): void {
    // liveness probes are answered immediately (not behind a long prefill in the stage queue)
    if (bytes.length >= 4 && bytes[3] === MsgType.PING) {
      try {
        const f = wire.parse(bytes);
        link.send(wire.pong(f.requestId, f.payload));
        // a vouch challenge on a link we dialed (so we hold its other end): echo the nonce over signaling
        if (this.signaling && this.bound.has(link) && f.payload.length > VOUCH_MAGIC.length && f.payload.length < 128) {
          const t = new TextDecoder().decode(f.payload);
          const n = this.echoes.get(link) ?? 0;
          if (t.startsWith(VOUCH_MAGIC) && n < VOUCH_TRIES) {
            this.echoes.set(link, n + 1);
            this.signaling.signal(link.peerId, { nm: 'ws-vouch', nonce: t.slice(VOUCH_MAGIC.length) });
          }
        }
      } catch {
        /* malformed ping or closed link */
      }
      return;
    }
    const h = this.proving.get(link);
    if (h && (h.frames.length > 0 || this.meshServed())) {
      // the link's id is still being proven: its frames wait (in order, bounded) outside the stage queue,
      // so an impostor that never proves its id cannot stall the frames of other links
      h.bytes += bytes.length;
      if (h.bytes > MAX_HELD_BYTES) {
        this.proving.delete(link);
        link.close();
        return;
      }
      h.frames.push(bytes);
      return;
    }
    this.enqueue(link, bytes);
  }

  /**
   * Keep the stage of a mesh origin whose link closed (see ComputeNodeOptions.parkMs). Only mesh-vouched links:
   * their peerId is stamped by the signaling server, so no one else can claim the parked stage later.
   */
  private park(originLink: Link): boolean {
    const a = this.assignments.get(originLink);
    const ms = this.opts.parkMs ?? 120_000;
    if (!a || this.closed || ms <= 0 || !this.meshLinks.has(originLink)) return false;
    this.assignments.delete(originLink);
    this.parkStage(originLink.peerId, { exec: a.exec, key: a.key, bytes: a.bytes, hidden: a.hidden, manifest: a.manifest, physCache: a.physCache });
    this.log(`origin ${originLink.peerId}: disconnected, stage [${a.range.start}, ${a.range.end}) kept for ${(ms / 1000).toFixed(0)} s`);
    this.emit({ type: 'released', reason: 'origin disconnected (stage kept for a reconnect)', origin: originLink.peerId });
    return true;
  }

  private parkStage(origin: string, st: Omit<ParkedStage, 'timer'>): void {
    this.dropParked(origin, 'replaced');
    const ms = this.opts.parkMs ?? 120_000;
    const timer = setTimeout(() => this.dropParked(origin, 'not reclaimed in time'), ms);
    (timer as { unref?: () => void }).unref?.();
    this.parked.set(origin, { ...st, timer });
  }

  /** Take back the stage parked for this link's origin (mesh-vouched links only). */
  private unpark(originLink: Link): ParkedStage | null {
    const st = this.parked.get(originLink.peerId);
    if (!st || !this.meshLinks.has(originLink)) return null;
    clearTimeout(st.timer);
    this.parked.delete(originLink.peerId);
    return st;
  }

  private dropParked(origin: string, why: string): void {
    const st = this.parked.get(origin);
    if (!st) return;
    clearTimeout(st.timer);
    this.parked.delete(origin);
    st.exec.dispose();
    this.log(`origin ${origin}: parked stage freed (${why})`);
  }

  /** bytes of parked stages (other than `except`'s) */
  private parkedBytes(except?: string): number {
    let n = 0;
    for (const [o, st] of this.parked) if (o !== except) n += st.bytes;
    return n;
  }

  /** Free parked stages of other origins until `need` more bytes fit the budget (or none is left). */
  private makeRoom(need: number, held: number, except: string): void {
    const budget = this.opts.memBudgetBytes ?? 0;
    if (budget <= 0) return;
    for (const o of [...this.parked.keys()]) {
      if (need + held + this.parkedBytes(except) <= budget) return;
      if (o !== except) this.dropParked(o, 'memory needed by another stage');
    }
  }

  /** Free the stage `originLink`'s origin holds here (weights + state). */
  private readonly parked = new Map<string, ParkedStage>();

  private release(originLink: Link, reason: string): void {
    const a = this.assignments.get(originLink);
    if (!a) return;
    a.exec.dispose();
    this.assignments.delete(originLink);
    this.log(`origin ${originLink.peerId}: assignment released (${reason})`);
    this.emit({ type: 'released', reason, origin: originLink.peerId });
  }

  /**
   * Frames are scheduled per flow: a pipeline's FORWARD / control frames keep their order (FIFO), and
   * pipelines of different origins share the executor by contribution-weighted fair queuing. An ASSIGN
   * downloads outside the queue (other origins keep computing) and takes the queue only to install.
   */
  private enqueue(link: Link, bytes: Uint8Array): void {
    if (bytes.length >= 16 && bytes[3] === MsgType.ASSIGN) {
      const prev = this.assignChains.get(link) ?? Promise.resolve();
      this.assignChains.set(
        link,
        prev.then(() => this.handle(link, bytes)).catch((e) => this.log(`frame error: ${String(e)}`)),
      );
      return;
    }
    let flow = this.flowOf(link);
    let cost = 1;
    if (bytes.length >= 16 && bytes[3] === MsgType.FORWARD) {
      const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      const a = this.forwardTarget(link, dv.getUint32(8, true));
      if (a) {
        flow = this.flowOf(a.originLink);
        const nTok = bytes.length >= 24 ? dv.getUint32(20, true) : 1;
        cost = Math.max(1, nTok) * (a.range.end - a.range.start);
      }
    }
    this.scheduler.push(flow, cost, () => this.handle(link, bytes));
  }

  /**
   * The stage a FORWARD on `link` with `seqId` belongs to: the origin's own stage (its sequence id), or the
   * pipeline whose predecessor `link` is. The sequence id must match either way: an origin cannot address
   * another origin's pipeline downstream by forging its id.
   */
  private forwardTarget(link: Link, seqId: number): Assignment | undefined {
    const own = this.assignments.get(link);
    if (own) return own.seqId === seqId ? own : undefined;
    for (const a of this.assignments.values()) if (a.prevPeer === link.peerId && a.seqId === seqId) return a;
    return undefined;
  }

  private async handle(link: Link, bytes: Uint8Array): Promise<void> {
    const f = wire.parse(bytes);
    try {
      switch (f.type) {
        case MsgType.HELLO:
          link.send(
            wire.hello(f.requestId, {
              nodeId: this.id,
              name: this.opts.name ?? this.id,
              backend: this.opts.backend,
              memBudgetBytes: this.opts.memBudgetBytes ?? 0,
              relSpeed: this.opts.relSpeed ?? 1,
              gpu: this.opts.gpu,
            }),
          );
          return;
        case MsgType.ASSIGN: {
          const member = this.signaling?.peer(link.peerId);
          // a link claiming a room member's id must have proven it (WS-direct origins outside the room are the direct mode)
          if (member && !this.meshLinks.has(link)) throw new Error(`ASSIGN over a link whose id ${link.peerId} is not proven`);
          if (this.meshLinks.has(link) && member?.role !== 'origin') throw new Error('ASSIGN accepted only from a peer that joined the room as origin');
          for (const [l, other] of this.assignments) {
            if (l === link) continue;
            // the seqId routes FORWARDs arriving from a shared predecessor: it must be unique on this node
            if (other.seqId === f.seqId && l.open) throw new CodedError('seq_conflict', `sequence id ${f.seqId} is in use by another origin`);
          }
          if (!this.assignments.has(link) && [...this.assignments.keys()].filter((l) => l.open).length >= (this.opts.maxPipelines ?? 4))
            throw new CodedError('busy', `this node already serves ${this.opts.maxPipelines ?? 4} origins`);
          await this.onAssign(link, f.requestId, f.seqId, wire.assignInfo(f));
          return;
        }
        case MsgType.FORWARD: {
          const a = this.forwardTarget(link, f.seqId);
          if (!a) throw new Error('not assigned');
          // an origin that reached us through the mesh gets a mesh-vouched predecessor (a direct WS client
          // could claim any peerId); a WS-direct origin (direct mode) builds a WS chain with claimed ids
          const fromPrev = link.peerId === a.prevPeer && (this.meshLinks.has(link) || !this.meshLinks.has(a.originLink));
          if (link !== a.originLink && !fromPrev) throw new Error(`FORWARD from ${link.peerId} is not from this stage's predecessor`);
          await this.onForward(a, f.requestId, f.seqId, f);
          return;
        }
        case MsgType.TRUNCATE: {
          const a = this.owner(link, f.seqId);
          const len = wire.truncateLength(f);
          try {
            if (len < a.exec.length) a.exec.truncate(len);
          } catch (e) {
            // outside the DeltaNet rollback window: the stage state is now empty; the origin replays from 0
            if (e instanceof NonRestorableError) {
              if (a.exec.length > 0) a.exec.truncate(0);
              throw new CodedError('not_restorable', e.message);
            }
            throw e;
          }
          link.send(wire.ack(f.requestId, f.seqId, { ok: true, info: { length: a.exec.length } }));
          return;
        }
        case MsgType.KV_EXPORT: {
          const a = this.owner(link, f.seqId);
          const snap = await a.exec.exportKV();
          link.send(wire.kvData(f.requestId, f.seqId, snap, wire.kvCodecOf(f)));
          return;
        }
        case MsgType.KV_IMPORT: {
          const a = this.owner(link, f.seqId);
          await a.exec.importKV(wire.kvSnapshot(f));
          link.send(wire.ack(f.requestId, f.seqId, { ok: true, info: { length: a.exec.length } }));
          return;
        }
        case MsgType.STATS: {
          // status for this device's UI; only accepted from an origin that assigned a stage
          if (this.assignments.has(link)) this.emit({ type: 'stats', info: wire.statsInfo(f) as Record<string, unknown> });
          return;
        }
        case MsgType.PONG:
        case MsgType.ERROR:
        case MsgType.ACK:
        case MsgType.READY:
        case MsgType.KV_DATA:
          // replies / errors addressed to someone else's request: never answered (an ERROR answered with
          // an ERROR would bounce between two stages forever)
          return;
        case MsgType.BYE: {
          // an origin that no longer plans a stage here releases it and keeps the link (it may come back)
          let reason = '';
          try {
            reason = wire.byeInfo(f).reason;
          } catch {
            /* malformed: treat as a plain goodbye */
          }
          if (reason === 'release' && this.assignments.has(link)) this.release(link, 'not in the origin\'s plan any more');
          else link.close();
          return;
        }
        default:
          throw new Error(`unexpected message type 0x${f.type.toString(16)}`);
      }
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      this.emit({ type: 'error', message: msg });
      if (!REQUEST_TYPES.has(f.type)) return;
      // FORWARD failures go to the origin (it is the one waiting); everything else back to the sender
      const owner = f.type === MsgType.FORWARD ? this.forwardTarget(link, f.seqId)?.originLink : undefined;
      const target = owner?.open ? owner : link;
      try {
        target.send(wire.error(f.requestId, f.seqId, e instanceof CodedError ? e.code : 'stage_error', `${this.id}: ${msg}`));
      } catch {
        /* the link is gone too */
      }
    }
  }

  /** Control messages are accepted only from the origin that assigned the stage, with its sequence id. */
  private owner(link: Link, seqId: number): Assignment {
    const a = this.assignments.get(link);
    if (!a) throw new Error(this.assignments.size ? `control message from ${link.peerId}, which did not assign a stage here` : 'not assigned');
    if (a.seqId !== seqId) throw new Error(`sequence id ${seqId} is not this origin's pipeline`);
    return a;
  }

  private async openSource(manifestUrl: string): Promise<OpenedSource> {
    if (this.opts.openSource) return this.opts.openSource(manifestUrl);
    return { source: httpSource(manifestUrl.slice(0, manifestUrl.lastIndexOf('/') + 1)), verified: false };
  }

  private async onAssign(originLink: Link, requestId: number, seqId: number, a: wire.AssignMsg): Promise<void> {
    const t0 = performance.now();
    const key = `${a.manifestUrl}|${a.maxSeq}`;
    const R = a.range;
    if (a.nextPeer === this.id || (a.prevPeer && a.prevPeer === this.id)) throw new Error('a stage cannot be its own neighbour');
    const flow = this.flowOf(originLink);
    // everything this origin sent before (a stale FORWARD, a release) runs first; then this stage's
    // previous state is stable until the install below (ASSIGNs of one origin are serialized)
    await this.scheduler.run(flow, 0, async () => {});
    const prev0 = this.assignments.get(originLink) ?? null;
    // the same origin reconnected (new link) after its old link died: its parked stage counts as the previous one
    const parked = prev0 ? null : this.unpark(originLink);
    let adopted = false; // parked layers now belong to the new stage (else they are parked again on failure)
    const reparkOrFree = () => {
      if (!parked || adopted) return;
      adopted = true;
      if (!this.closed && !originLink.open) this.parkStage(originLink.peerId, parked);
      else parked.exec.dispose();
    };
    const prevSrc = prev0 ?? parked;
    // Re-assignment by the same origin (re-plan after a failover / rebalance, or a reconnect): layers this node
    // already holds inside the new range keep their uploaded weights; only the missing layers are loaded.
    const prevLeaves = prevSrc ? CompositeExecutor.leaves(prevSrc.exec) : [];
    const sameStage = !!prevSrc && prevSrc.key === key;
    const keep = sameStage ? prevLeaves.filter((l) => l.range.start >= R.start && l.range.end <= R.end) : [];
    if (parked) this.log(`origin ${originLink.peerId} reconnected: ${keep.length ? `reusing ${keep.map((k) => `[${k.range.start},${k.range.end})`).join('')}` : 'its parked stage does not fit the new range'}`);
    let bytesFetched = 0;
    let cachedShards = 0;
    let weightBytes = 0;
    let kvBytes = 0;
    let hidden = prevSrc?.hidden ?? 0;
    let manifest: ModelManifest | undefined = sameStage ? prevSrc!.manifest : undefined;
    // executors of one stage share the GPU weights of a looped model's physical layers (a stage that grows keeps its cache)
    const physCache = sameStage ? prevSrc!.physCache : new PhysWeightCache();

    // phase 1, outside the shared queue (other origins keep computing): manifest, checks, shard download
    // and verification, successor link. A failed ASSIGN leaves nothing of this origin behind.
    const dropPrevious = () =>
      this.scheduler.run(flow, 0, async () => {
        if ((this.assignments.get(originLink) ?? null) === prev0) this.release(originLink, 'ASSIGN failed');
      });
    const budget = this.opts.memBudgetBytes ?? 0;
    let w: ModelWeights | null = null;
    let nextLink: Link;
    let m: ModelManifest;
    const gaps: { start: number; end: number }[] = [];
    if (keep.length === 0) gaps.push({ ...R });
    else {
      if (R.start < keep[0].range.start) gaps.push({ start: R.start, end: keep[0].range.start });
      if (keep[keep.length - 1].range.end < R.end) gaps.push({ start: keep[keep.length - 1].range.end, end: R.end });
    }
    try {
      const opened = gaps.length > 0 || !manifest ? await this.openSource(a.manifestUrl) : null;
      if (opened) manifest = await readManifest(opened.source);
      m = manifest!;
      {
        const cfg = m.config;
        // bound the KV allocation a peer can request
        if (!(a.maxSeq >= 1 && a.maxSeq <= Math.min(cfg.maxPositionEmbeddings, MAX_SEQ_LIMIT))) throw new Error(`maxSeq ${a.maxSeq} out of range`);
        if (R.start < 0 || R.end > cfg.numLayers || R.start >= R.end) throw new Error(`bad range [${R.start}, ${R.end})`);
        // the n-gram embedding layer needs the token ids: it only ever runs on the asking device
        if (cfg.ple && cfg.ple.layer >= R.start && cfg.ple.layer < R.end) throw new Error(`layer ${cfg.ple.layer} (n-gram embedding) needs the token ids and stays on the origin`);
        kvBytes = stageStateBytes(cfg, R, a.maxSeq);
        weightBytes = shardIdsFor(m, { layers: R }).reduce((sum, id) => sum + (m.shards.find((x) => x.id === id)?.bytes ?? 0), 0);
        hidden = residualWidth(cfg);
      }
      // memory budget over every pipeline this node serves (this origin's previous stage is replaced); parked
      // stages of other origins give way
      let others = 0;
      for (const [l, x] of this.assignments) if (l !== originLink) others += x.bytes;
      this.makeRoom(kvBytes + weightBytes, others, originLink.peerId);
      others += this.parkedBytes(originLink.peerId);
      if (budget > 0 && kvBytes + weightBytes + others > budget)
        throw new Error(`stage needs ${kvBytes + weightBytes} B${others ? ` (+ ${others} B held for other origins)` : ''}, budget is ${budget} B`);
      if (gaps.length > 0 && opened) {
        const ids = gaps.flatMap((g) => shardIdsFor(m, { layers: g }));
        this.emit({ type: 'loading', range: R, shards: ids.length, origin: originLink.peerId });
        const before = opened.cachedShards?.() ?? 0;
        // parallel fetches (the stage keeps every host copy until the GPU upload in phase 2, as before)
        w = { config: m.config, tensors: new Map() };
        await loadShardsParallel(opened.source, m, ids, w.tensors, { verify: !opened.verified, concurrency: 4 });
        cachedShards = (opened.cachedShards?.() ?? 0) - before;
        bytesFetched = ids.reduce((sum, id) => sum + (m.shards.find((x) => x.id === id)?.bytes ?? 0), 0);
      }
      // the successor (another stage, or the origin over the same link)
      if (a.nextPeer === null || a.nextPeer === originLink.peerId) nextLink = originLink;
      else {
        try {
          nextLink = await this.linkTo(a.nextPeer, a.nextUrl ?? undefined, this.meshLinks.has(originLink));
        } catch (e) {
          // the successor's fault, not ours: the origin must not hold it against this node
          throw new CodedError('next_unreachable', `${a.nextPeer}: ${e instanceof Error ? e.message : String(e)}`);
        }
      }
    } catch (e) {
      reparkOrFree();
      await dropPrevious();
      throw e;
    }

    // phase 2, in this origin's flow: GPU upload and swap (no frame of this origin runs meanwhile)
    try {
      await this.scheduler.run(flow, 1, async () => {
        if (!originLink.open) throw new Error('origin disconnected');
        if ((this.assignments.get(originLink) ?? null) !== prev0) throw new Error('assignment changed while loading');
        // another origin may have been installed while this one downloaded: re-check the shared limits
        let held = 0;
        for (const [l, x] of this.assignments) {
          if (l === originLink || !l.open) continue;
          if (x.seqId === seqId) throw new CodedError('seq_conflict', `sequence id ${seqId} is in use by another origin`);
          held += x.bytes;
        }
        if (!prev0 && [...this.assignments.keys()].filter((l) => l.open && l !== originLink).length >= (this.opts.maxPipelines ?? 4))
          throw new CodedError('busy', `this node already serves ${this.opts.maxPipelines ?? 4} origins`);
        this.makeRoom(kvBytes + weightBytes, held, originLink.peerId);
        held += this.parkedBytes(originLink.peerId);
        if (budget > 0 && kvBytes + weightBytes + held > budget) throw new Error(`stage needs ${kvBytes + weightBytes} B (+ ${held} B held for other origins), budget is ${budget} B`);
        this.assignments.delete(originLink);
        adopted = true;
        for (const l of prevLeaves) if (!keep.includes(l)) l.dispose();
        const created: LayerExecutor[] = [];
        try {
          if (w) for (const g of gaps) created.push(await createLayerExecutor(this.opts.backend, w, g, a.maxSeq, { physCache }));
          const parts = [...created.filter((e) => e.range.start < (keep[0]?.range.start ?? Infinity)), ...keep, ...created.filter((e) => keep.length > 0 && e.range.start >= keep[keep.length - 1].range.end)];
          for (const k of keep) if (k.length > 0) k.truncate(0);
          const exec = parts.length === 1 ? parts[0] : new CompositeExecutor(parts);
          if (exec.range.start !== R.start || exec.range.end !== R.end) throw new Error('internal: stage executors do not cover the assigned range');
          this.assignments.set(originLink, {
            pipelineId: a.pipelineId,
            seqId,
            bytes: kvBytes + weightBytes,
            key,
            range: R,
            stageIndex: a.stageIndex,
            codec: a.codec,
            exec,
            originLink,
            prevPeer: a.prevPeer && a.prevPeer !== originLink.peerId ? a.prevPeer : null,
            nextLink,
            nextPeer: nextLink === originLink ? null : a.nextPeer,
            nextUrl: a.nextUrl ?? undefined,
            hidden,
            manifest: m,
            physCache,
          });
        } catch (e) {
          // nothing half-assigned survives a failed ASSIGN
          for (const x of [...created, ...keep]) x.dispose();
          throw e;
        }
      });
    } catch (e) {
      reparkOrFree();
      throw e;
    }
    const reused = keep.length > 0;
    const uploadedBytes = CompositeExecutor.leaves(this.assignments.get(originLink)!.exec).reduce((n, l) => n + (keep.includes(l) ? 0 : ((l as { weightBytes?: number }).weightBytes ?? 0)), 0);
    const loadMs = performance.now() - t0;
    const nextId = this.assignments.get(originLink)!.nextLink.peerId;
    this.log(`assigned layers [${R.start}, ${R.end}) in ${loadMs.toFixed(0)} ms${reused ? ` (kept ${keep.map((k) => `[${k.range.start},${k.range.end})`).join('')} on the GPU)` : ''}, next=${nextId}`);
    this.emit({ type: 'assigned', range: R, loadMs, bytesFetched, cachedShards, kvBytes, weightBytes, uploadedBytes, reused, origin: originLink.peerId, next: nextId });
    originLink.send(wire.ready(requestId, { range: R, backend: this.opts.backend, loadMs, bytesFetched, cachedShards }));
  }

  private async onForward(a: Assignment, requestId: number, seqId: number, f: wire.Frame): Promise<void> {
    const p = wire.activation(f);
    if (p.hidden !== a.hidden) throw new Error(`hidden ${p.hidden} != model ${a.hidden}`);
    // stages are numbered along the pipeline (origin sends hop 0, each stage its stageIndex): a frame
    // from anywhere else - e.g. a cycle built by a malicious plan - is refused instead of looping forever
    const expectHop = a.prevPeer === null ? 0 : a.stageIndex - 1;
    if (p.hop !== expectHop) throw new Error(`FORWARD hop ${p.hop}, expected ${expectHop}`);
    if (seqId !== a.seqId) throw new Error('FORWARD for another sequence');
    const t0 = performance.now();
    const y = await a.exec.forward(p.x, p.nTok, p.pos0);
    this.tokensProcessed += p.nTok;
    if (!a.nextLink.open && a.nextPeer !== null) {
      // the stage-to-stage link broke (ICE failure, NAT rebinding): re-dial once before giving up
      try {
        a.nextLink = await this.linkTo(a.nextPeer, a.nextUrl, this.meshLinks.has(a.originLink));
      } catch (e) {
        throw new CodedError('next_unreachable', `${a.nextPeer}: ${e instanceof Error ? e.message : String(e)}`);
      }
    }
    a.nextLink.send(wire.forward(requestId, a.seqId, { pos0: p.pos0, nTok: p.nTok, hidden: p.hidden, codec: a.codec, hop: a.stageIndex, x: y }));
    const layers = a.range.end - a.range.start;
    this.opts.ledger?.addGiven(a.originLink.peerId, p.nTok * layers);
    this.emit({ type: 'forward', pos0: p.pos0, nTok: p.nTok, ms: performance.now() - t0, origin: a.originLink.peerId, layers });
  }

  /** layer range of the (first) stage this node holds */
  get assignedRange(): { start: number; end: number } | null {
    const a = this.assignments.values().next().value;
    return a ? { ...a.range } : null;
  }

  /** every stage this node holds, by origin */
  get stages(): { origin: string; range: { start: number; end: number } }[] {
    return [...this.assignments.values()].map((a) => ({ origin: a.originLink.peerId, range: { ...a.range } }));
  }

  private hbTimer: ReturnType<typeof setInterval> | null = null;

  /**
   * Change the GPU memory this device lends (GiB): the memory budget of later ASSIGNs and the amount the server
   * pays credits for. Stages already loaded stay; a smaller budget applies from the next ASSIGN.
   */
  setLend(gib: number): void {
    this.opts.memBudgetBytes = Math.round(gib * 2 ** 30);
    if (this.opts.credit) this.opts.credit.lendGiB = gib;
    try {
      if (this.signaling?.open) this.signaling.heartbeat(gib);
    } catch {
      /* closing */
    }
  }

  async close(): Promise<void> {
    if (this.hbTimer) clearInterval(this.hbTimer);
    this.hbTimer = null;
    this.closed = true;
    await this.scheduler.idle().catch(() => {});
    for (const a of this.assignments.values()) a.exec.dispose();
    this.assignments.clear();
    for (const o of [...this.parked.keys()]) this.dropParked(o, 'node closed');
    for (const l of this.links.values()) l.close();
    this.mesh?.close();
    this.signaling?.close();
    await this.server?.close();
  }
}
