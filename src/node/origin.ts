/**
 * Origin (Node 0): the asking device. Owns the tokenizer, the embedding, the first `headLocal`
 * and last `tailLocal` layers, the final norm, the LM head and sampling. Plans the shard layout
 * over the compute nodes it reaches, assigns ranges, and drives the pipeline.
 *
 * Peers are reached either by direct WebSocket URL (`peers: [{url}]`) or through a Dialer (mesh:
 * WebRTC with relay fallback, `peers: [{id}]`).
 *
 * Self-healing: `generate()` runs the pipeline with a recover hook. When a step fails, the
 * origin finds the dead stages (closed links, signaling `peer-left`, or a missed PING within
 * `pingTimeoutMs`), drops them, re-plans the layers over the survivors (or itself, if none are left),
 * re-assigns every stage (a survivor that keeps its range keeps its uploaded weights) and the
 * pipeline replays the committed history — prompt plus every token sampled so far — through the new
 * layout. Because every kernel is batch-invariant (a prefill of N tokens equals N incremental steps,
 * bit for bit) and per-row activation codecs are too, the continued generation is the same as if
 * nothing had happened: identical tokens, and bit-identical logits with the f32 codec.
 * A step failure with no dead node (a genuine error) is not retried.
 */
import { physicalLayer, residualWidth } from '../model/config.js';
import type { KvSnapshot, LayerExecutor, LayerRange } from '../core/executor.js';
import { stageStateBytes } from '../core/executor.js';
import { createHeadExecutor, createLayerExecutor, type ComputeBackend } from '../engine/backend.js';
import { PhysWeightCache } from '../core/phys-cache.js';
import { LocalSegment, Pipeline, type GenerateOptions, type GenerateResult, type Segment } from '../engine/pipeline.js';
import type { HeadExecutor } from '../core/executor.js';
import { openNgramTable, readManifest, shardIdsFor, type ModelManifest, type PackageSource } from '../model/package.js';
import { loadShardsParallel, ShardStream } from '../model/shard-stream.js';
import type { ModelWeights } from '../model/weights.js';
import type { Dialer, Link, TransportKind } from '../net/link.js';
import { planShards, type PlanStage } from '../net/planner.js';
import { hopCodec } from '../net/hop-codec.js';
import type { SignalingClient } from '../net/signaling-client.js';
import { MsgType } from '../protocol/frame.js';
import type { ActCodec } from '../protocol/activation.js';
import { randomId } from './compute-node.js';
import * as wire from './wire.js';
import type { ContributionLedger } from './ledger.js';

export interface RemotePeer {
  /** node id (mesh: signaling peerId; direct WebSocket: filled from HELLO) */
  id?: string;
  /** direct WebSocket address (direct transport) */
  url?: string;
}

export interface PeerSummary {
  id: string;
  name: string;
  backend: string;
  gpu?: string;
  transport?: TransportKind;
  memBudgetBytes: number;
  relSpeed: number;
  rttMs: number | null;
}

export type OriginEvent =
  | { type: 'plan'; plan: PlanStage[]; reason: 'initial' | 'heal' | 'rebalance' }
  | { type: 'peer-lost'; ids: string[]; reason: string }
  | { type: 'heal-start'; reason: string }
  | { type: 'healed'; ms: number; plan: PlanStage[] }
  | { type: 'heal-failed'; reason: string }
  | { type: 'peer-added'; peer: PeerSummary }
  | { type: 'peer-refused'; id: string; reason: string }
  | { type: 'rtt'; id: string; ms: number }
  /**
   * Loading the origin's own shards: `loaded`/`total` shards fetched + verified (bytes alike), `uploaded`/`uploadTotal`
   * layers on the GPU (layers only). Shards are fetched in parallel and uploaded layer by layer as they arrive.
   */
  | { type: 'load'; what: 'embed-head' | 'layers'; loaded: number; total: number; loadedBytes: number; totalBytes: number; uploaded: number; uploadTotal: number };

export interface OriginOptions {
  /** where the origin reads its own shards (fs, http, OPFS-cached http) */
  source: PackageSource;
  /** `source` verifies SHA-256 itself (OPFS cache): skip re-hashing in loadShards */
  sourceVerified?: boolean;
  /** parallel shard fetches of the origin's own load (default 4) */
  loadConcurrency?: number;
  /** absolute http(s) URL of manifest.json that compute nodes fetch their shards from */
  manifestUrl: string;
  backend: ComputeBackend;
  peers: RemotePeer[];
  /** reaches peers by id (mesh); required for peers without `url` */
  dialer?: Dialer;
  /** signaling client of the mesh: `peer-left` marks a stage dead immediately */
  signaling?: SignalingClient;
  /** this origin's node id (mesh: its signaling peerId) */
  id?: string;
  /** layers kept on the origin at the start (default 1) */
  headLocal?: number;
  /**
   * layers kept on the origin at the end (default defaultTailLocal(L) = round(L/7), 4 for 28 layers).
   * A remote stage that computes up to layer k holds x_k; with public weights the logit lens reads
   * the model's next token from it (tools/privacy-probe.ts, Qwen3-0.6B: x_28 100%, x_27 63%, x_24 28%).
   */
  tailLocal?: number;
  /** codec of activations sent by the origin and between remote stages (default: defaultCodec(config)) */
  codec?: ActCodec;
  /**
   * codec of the hop that returns into the origin (default f16). When the last remote stage ends at
   * the final layer this is the hidden state right before the LM head, where int8 noise is not
   * absorbed by any further layer and flips near-tied tokens; f16 keeps logits at cos ~1-1e-7.
   */
  returnCodec?: ActCodec; // default: f32 when codec is f32, else f16
  maxSeq?: number;
  /** force the layer plan instead of the planner (tests / benchmarks): stages in order */
  plan?: PlanStage[];
  /** heal by re-planning over the survivors when a stage dies (default true) */
  selfHeal?: boolean;
  /** a peer that does not answer PING within this time is dead (default 2500 ms) */
  pingTimeoutMs?: number;
  /** FORWARD round-trip timeout (default 120 s: a slow phone prefilling a long prompt) */
  stepTimeoutMs?: number;
  /** control request timeout incl. ASSIGN (shard download + upload; default 600 s) */
  timeoutMs?: number;
  /** if false, peers that cannot be reached at creation are skipped (default: true for URL peers) */
  requireAllPeers?: boolean;
  onEvent?: (e: OriginEvent) => void;
  /** benchmarks: wrap every link to a compute node (e.g. net/delayed-link withLatency to emulate a WAN) */
  wrapLink?: (link: Link) => Link;
  /** mutual aid: this device's ledger; every remote stage's work for this origin is recorded as received */
  ledger?: ContributionLedger;
  log?: (m: string) => void;
}

interface Pending {
  resolve: (f: wire.Frame) => void;
  reject: (e: Error) => void;
  expect: number;
  /** links a reply (or an ERROR) for this request may arrive on; frames from other links are ignored */
  from: Set<Link>;
  timer: ReturnType<typeof setTimeout>;
}

/**
 * Routes reply frames from the remote links to the request that is waiting for them.
 * A request only accepts frames from the links it was sent through (a peer cannot settle another
 * stage's request), every request is registered before its frame is sent and cancelled if the send
 * throws, and nothing a peer sends can throw out of the link callback.
 */
class Router {
  private next: number;
  private readonly pending = new Map<number, Pending>();
  /** answers a vouch challenge (see ComputeNode.vouchWs): echo the nonce over signaling */
  onVouch: ((link: Link, nonce: string) => void) | null = null;
  /** links whose far end the signaling server binds to their peerId (only these answer challenges) */
  readonly bound = new WeakSet<Link>();
  private readonly echoes = new WeakMap<Link, number>();
  constructor(private readonly timeoutMs: number) {
    const b = new Uint32Array(1);
    globalThis.crypto.getRandomValues(b);
    this.next = b[0] || 1;
  }

  id(): number {
    const id = this.next;
    this.next = (this.next + 1) >>> 0 || 1;
    return id;
  }

  /** Register a reply wait on `links`, then run `send`; a throwing send rejects the returned promise. */
  call(links: Link[], expect: number, send: (requestId: number) => void, timeoutMs = this.timeoutMs): Promise<wire.Frame> {
    const requestId = this.id();
    const p = new Promise<wire.Frame>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(requestId);
        reject(new Error(`request ${requestId} timed out after ${timeoutMs} ms`));
      }, timeoutMs);
      this.pending.set(requestId, { resolve, reject, expect, from: new Set(links), timer });
    });
    const dead = links.find((l) => !l.open);
    if (dead) this.settle(requestId, (q) => q.reject(new Error(`link to ${dead.peerId} closed`)));
    else {
      try {
        send(requestId);
      } catch (e) {
        this.settle(requestId, (q) => q.reject(e instanceof Error ? e : new Error(String(e))));
      }
    }
    return p;
  }

  private settle(requestId: number, fn: (p: Pending) => void): void {
    const p = this.pending.get(requestId);
    if (!p) return;
    this.pending.delete(requestId);
    clearTimeout(p.timer);
    fn(p);
  }

  attach(link: Link, onClose?: (reason?: string) => void): void {
    link.onFrame = (bytes) => {
      let f: wire.Frame;
      try {
        f = wire.parse(bytes);
      } catch {
        return; // malformed frame: ignore
      }
      if (f.type === MsgType.PING) {
        // liveness probe from a node; a payload with the vouch prefix proves this link's identity
        try {
          link.send(wire.pong(f.requestId, f.payload));
          if (this.onVouch && this.bound.has(link) && f.payload.length > VOUCH_MAGIC.length && f.payload.length < 128) {
            const t = new TextDecoder().decode(f.payload);
            const n = this.echoes.get(link) ?? 0;
            if (t.startsWith(VOUCH_MAGIC) && n < 3) {
              this.echoes.set(link, n + 1);
              this.onVouch(link, t.slice(VOUCH_MAGIC.length));
            }
          }
        } catch {
          /* link closing */
        }
        return;
      }
      const p = this.pending.get(f.requestId);
      if (!p || !p.from.has(link)) return;
      this.settle(f.requestId, (q) => {
        if (f.type === MsgType.ERROR) {
          let msg = 'remote error';
          try {
            const e = wire.errorInfo(f);
            msg = `${e.code}: ${e.message}`;
          } catch {
            msg = 'remote error (malformed ERROR payload)';
          }
          q.reject(new RemoteError(msg));
        } else if (f.type !== q.expect) q.reject(new Error(`expected type 0x${q.expect.toString(16)}, got 0x${f.type.toString(16)}`));
        else q.resolve(f);
      });
    };
    link.onClose = (reason) => {
      for (const [id, p] of [...this.pending]) {
        if (p.from.has(link)) this.settle(id, (q) => q.reject(new Error(`link to ${link.peerId} closed${reason ? `: ${reason}` : ''}`)));
      }
      onClose?.(reason);
    };
  }
}

/** A chain of consecutive remote stages: origin -> first -> ... -> last -> origin. */
/** prefix of a vouch challenge PING payload (ComputeNode.vouchWs) */
const VOUCH_MAGIC = 'NMVOUCH1:';

/** The peer answered with an ERROR frame (it is alive but refused / failed the request). */
export class RemoteError extends Error {}

function newSeqId(): number {
  const b = new Uint32Array(1);
  globalThis.crypto.getRandomValues(b);
  return b[0] >>> 0 || 1;
}

/** cheap control requests (TRUNCATE) on an idle stage: fail fast so a vanished node is healed quickly */
const CONTROL_TIMEOUT_MS = 15_000;

export class RemoteSegment implements Segment {
  readonly where: string;
  constructor(
    readonly range: LayerRange,
    readonly stages: { nodeId: string; link: Link; layers?: number }[],
    private readonly router: Router,
    private readonly codec: ActCodec,
    private readonly hidden: number,
    private readonly seqId: number,
    private readonly timeoutMs: number,
    /** same liveness rule as the origin's dead-node detection */
    private readonly alive?: (nodeId: string) => Promise<boolean>,
    /** work accounting (contribution ledger): layer-tokens each stage computed for us */
    private readonly account?: (nodeId: string, layerTokens: number) => void,
  ) {
    this.where = stages.map((s) => s.nodeId).join('>');
  }

  async forward(x: Float32Array, nTok: number, pos0: number): Promise<Float32Array> {
    const links = this.stages.map((s) => s.link);
    const f = await this.router.call(
      links,
      MsgType.FORWARD,
      (rid) => this.stages[0].link.send(wire.forward(rid, this.seqId, { pos0, nTok, hidden: this.hidden, codec: this.codec, hop: 0, x })),
      this.timeoutMs,
    );
    const p = wire.activation(f);
    if (p.nTok !== nTok || p.pos0 !== pos0) throw new Error('remote segment returned a mismatched activation');
    if (this.account) for (const s of this.stages) this.account(s.nodeId, nTok * (s.layers ?? 0));
    return p.x;
  }

  async truncate(len: number): Promise<void> {
    await Promise.all(
      this.stages.map(async (s) => {
        const send = (rid: number) => s.link.send(wire.truncate(rid, this.seqId, len));
        try {
          await this.router.call([s.link], MsgType.ACK, send, Math.min(this.timeoutMs, CONTROL_TIMEOUT_MS));
        } catch (e) {
          if (e instanceof RemoteError || !s.link.open) throw e;
          // no ACK in time: a vanished node fails here fast; a busy one (finishing an earlier FORWARD in its
          // queue) still answers PING, so give it the full step timeout for a second TRUNCATE
          if (this.alive) {
            if (!(await this.alive(s.nodeId))) throw e;
          } else await this.router.call([s.link], MsgType.PONG, (rid) => s.link.send(wire.ping(rid, new Uint8Array(8))), 5_000);
          await this.router.call([s.link], MsgType.ACK, send, this.timeoutMs);
        }
      }),
    );
  }

  async dispose(): Promise<void> {}
}

/** A local executor shared across layouts: the Origin owns and disposes it, not the pipeline. */
class SharedLocalSegment extends LocalSegment {
  override async dispose(): Promise<void> {}
}

export interface OriginStats {
  bytesSent: number;
  bytesReceived: number;
  framesSent: number;
  framesReceived: number;
}

/** Default number of final layers the origin keeps (privacy against the logit lens). */
export function defaultTailLocal(numLayers: number): number {
  return Math.max(1, Math.round(numLayers / 7));
}

export class Origin {
  readonly id: string;
  readonly links = new Map<string, Link>();
  readonly router: Router;
  pipeline!: Pipeline;
  plan: PlanStage[] = [];
  manifest!: ModelManifest;
  private readonly hellos = new Map<string, wire.HelloMsg>();
  private readonly rtt = new Map<string, number>();
  private readonly localExecs = new Map<string, LayerExecutor>();
  /** looped models: the local executors share the GPU weights of each physical layer */
  private readonly physCache = new PhysWeightCache();
  /** ws URL of every peer added by url (successors are told where to dial) */
  private readonly urls = new Map<string, string>();
  /** live peers that refused an ASSIGN (budget, bad source...): left out of later plans until re-added */
  private readonly refused = new Set<string>();
  /** the last layout failed half-way: remote stages may hold assignments the pipeline does not use */
  private needsLayout = false;
  private weights!: ModelWeights;
  private head!: HeadExecutor;
  private readonly log: (m: string) => void;
  /** random per origin: compute nodes serving several origins route FORWARDs from a shared predecessor by it */
  private seqId = newSeqId();
  /** links retired by a heal (closed, but their byte counters still count) */
  private readonly retired: OriginStats = { bytesSent: 0, bytesReceived: 0, framesSent: 0, framesReceived: 0 };
  private offSignaling: (() => void) | null = null;
  private closed = false;

  private readonly account = (nodeId: string, layerTokens: number): void => this.opts.ledger?.addReceived(nodeId, layerTokens);

  private constructor(readonly opts: OriginOptions) {
    this.id = opts.id ?? randomId('origin-');
    this.router = new Router(opts.timeoutMs ?? 600_000);
    const sig = opts.signaling;
    if (sig) this.router.onVouch = (link, nonce) => sig.signal(link.peerId, { nm: 'ws-vouch', nonce });
    this.log = opts.log ?? (() => {});
  }

  static async create(opts: OriginOptions): Promise<Origin> {
    const o = new Origin(opts);
    try {
      await o.init();
    } catch (e) {
      o.offSignaling?.();
      for (const l of o.links.values()) l.close();
      for (const ex of o.localExecs.values()) ex.dispose();
      o.localExecs.clear();
      o.head?.dispose();
      throw e;
    }
    return o;
  }

  private emit(e: OriginEvent): void {
    try {
      this.opts.onEvent?.(e);
    } catch {
      /* UI errors never break inference */
    }
  }

  private request(link: Link, frame: (rid: number) => Uint8Array, expect: number, timeoutMs?: number): Promise<wire.Frame> {
    return this.router.call([link], expect, (rid) => link.send(frame(rid)), timeoutMs);
  }

  private get codec(): ActCodec {
    return hopCodec(this.manifest.config, { toOrigin: false, codec: this.opts.codec });
  }
  private get returnCodec(): ActCodec {
    return hopCodec(this.manifest.config, { toOrigin: true, codec: this.opts.codec, returnCodec: this.opts.returnCodec });
  }
  private get maxSeq(): number {
    return this.opts.maxSeq ?? 1024;
  }

  private async init(): Promise<void> {
    const o = this.opts;
    this.manifest = await readManifest(o.source);
    if (o.signaling) {
      // a peer that leaves the signaling room (tab closed, process killed) is gone: close its link so
      // the request waiting on it fails now instead of at the step timeout
      this.offSignaling = o.signaling.on('peer-left', (peerId) => {
        const l = this.links.get(peerId);
        if (l && l.open) {
          this.log(`signaling: ${peerId} left`);
          l.close();
        }
      });
    }
    // 1. connect + HELLO
    const strict = o.requireAllPeers ?? o.peers.every((p) => !!p.url);
    for (const p of o.peers) {
      try {
        await this.addPeer(p);
      } catch (e) {
        if (strict) throw e;
        this.log(`peer ${p.id ?? p.url} unreachable: ${e instanceof Error ? e.message : String(e)}`);
      }
    }
    // 2. origin-held weights: embedding + final norm / LM head
    this.weights = { config: this.manifest.config, tensors: new Map() };
    await loadShardsParallel(o.source, this.manifest, shardIdsFor(this.manifest, { embed: true, head: true }), this.weights.tensors, {
      verify: !o.sourceVerified,
      concurrency: o.loadConcurrency,
      onProgress: (p) => this.emit({ type: 'load', what: 'embed-head', ...p, uploaded: 0, uploadTotal: 0 }),
    });
    this.head = await createHeadExecutor(o.backend, this.weights);
    // 3. plan, assign, build
    try {
      await this.layout('initial', o.plan);
    } catch (e) {
      // a peer refused its layers: re-plan without it (the origin takes what nobody else can)
      if (o.plan || !(await this.heal(e))) throw e;
    }
  }

  /** Connect to a peer and exchange HELLO; it becomes available to the next layout. */
  async addPeer(p: RemotePeer, helloTimeoutMs = 30_000): Promise<PeerSummary> {
    let link: Link;
    if (p.url) {
      const { connectWsLink } = await import('../net/ws-link.js');
      link = await connectWsLink(p.url, this.id);
    } else if (p.id && this.opts.dialer) link = await this.opts.dialer.dial(p.id);
    else throw new Error('peer needs a url or (id + dialer)');
    if (this.opts.wrapLink) link = this.opts.wrapLink(link);
    // Links whose far end the signaling server binds to an id may answer the node's identity challenge
    // (it arrives before the HELLO reply): a mesh dial, or a ws URL a room member published itself.
    const publisher = p.url ? this.opts.signaling?.peers().find((x) => x.meta.wsUrl === p.url)?.peerId : undefined;
    if (!p.url || publisher) this.router.bound.add(link);
    this.router.attach(link, () => this.log(`link to ${link.peerId} closed`));
    let h: wire.HelloMsg;
    try {
      const f = await this.request(
        link,
        (rid) => wire.hello(rid, { nodeId: this.id, name: 'origin', backend: this.opts.backend, memBudgetBytes: 0, relSpeed: 1 }),
        MsgType.HELLO,
        helloTimeoutMs,
      );
      h = wire.helloInfo(f);
    } catch (e) {
      link.close();
      throw e;
    }
    // in mesh mode the link identity (server-assigned peerId) is authoritative
    const id = p.url ? h.nodeId : link.peerId;
    if (publisher && publisher !== id) {
      link.close();
      throw new Error(`${p.url} answered as ${id}, but room member ${publisher} published it`);
    }
    p.id = id;
    if (p.url) this.urls.set(id, p.url);
    this.refused.delete(id);
    const old = this.links.get(id);
    if (old && old !== link) old.close();
    this.links.set(id, link);
    this.hellos.set(id, { ...h, nodeId: id });
    const s = this.peerSummary(id)!;
    this.emit({ type: 'peer-added', peer: s });
    return s;
  }

  peerSummary(id: string): PeerSummary | null {
    const h = this.hellos.get(id);
    if (!h) return null;
    return {
      id,
      name: h.name,
      backend: h.backend,
      gpu: h.gpu,
      transport: this.links.get(id)?.transport,
      memBudgetBytes: h.memBudgetBytes,
      relSpeed: h.relSpeed,
      rttMs: this.rtt.get(id) ?? null,
    };
  }

  /** Connected peers (open links that answered HELLO). */
  peers(): PeerSummary[] {
    return [...this.hellos.keys()].filter((id) => this.links.get(id)?.open).map((id) => this.peerSummary(id)!);
  }

  private nextUrlOf(id: string): string | undefined {
    return this.urls.get(id) ?? this.opts.peers.find((p) => p.id === id)?.url;
  }

  /**
   * (Re-)plan the layers over the open peers, assign every remote stage, load what the origin itself
   * runs, and install the segments. With `forced` the given plan is used verbatim.
   */
  private async layout(reason: 'initial' | 'heal' | 'rebalance', forced?: PlanStage[]): Promise<void> {
    const o = this.opts;
    const cfg = this.manifest.config;
    const L = cfg.numLayers;
    // (never this device's own compute node in mutual-aid mode: it serves other origins)
    const own = o.signaling?.pairedWith;
    const live = [...this.hellos.values()].filter((h) => this.links.get(h.nodeId)?.open && !this.refused.has(h.nodeId) && h.nodeId !== own);
    // a stage holds its layers' weights plus their state (f16 KV / fixed DeltaNet state): plan with both,
    // as the node checks both
    // the n-gram embedding layer (token ids) always stays on this device
    const headLocal = Math.min(Math.max(o.headLocal ?? 1, cfg.ple ? cfg.ple.layer + 1 : 0), L);
    const layerShardBytes = (p: number) => this.manifest.shards.find((s) => s.kind === 'layer' && s.layer === p)!.bytes;
    const tryPlan = (nodes: typeof live) =>
      planShards({
        // looped models: weights of a physical layer count once per stage (as the node's budget check counts them)
        ...(cfg.loop
          ? {
              rangeBytes: (a: number, b: number) =>
                [...new Set(Array.from({ length: b - a }, (_, k) => physicalLayer(cfg, a + k)))].reduce((s, p) => s + layerShardBytes(p), 0) +
                stageStateBytes(cfg, { start: a, end: b }, this.maxSeq),
            }
          : {}),
        numLayers: L,
        layerBytes: Array.from({ length: L }, (_, i) => this.manifest.shards.find((s) => s.kind === 'layer' && s.layer === physicalLayer(cfg, i))!.bytes + stageStateBytes(cfg, { start: i, end: i + 1 }, this.maxSeq)),
        headLocal,
        tailLocal: Math.min(o.tailLocal ?? defaultTailLocal(L), Math.max(0, L - headLocal)),
        nodes: nodes.map((h) => ({
          id: h.nodeId,
          memBudgetBytes: h.memBudgetBytes > 0 ? h.memBudgetBytes : Number.MAX_SAFE_INTEGER,
          relSpeed: h.relSpeed > 0 ? h.relSpeed : 1,
        })),
      }).stages;
    let plan = forced;
    if (!plan) {
      // survivors that cannot hold the middle layers together: leave out the smallest budgets until the
      // plan fits (with no remote left the origin runs everything; it has no budget limit)
      const nodes = [...live];
      for (;;) {
        try {
          plan = tryPlan(nodes);
          break;
        } catch (e) {
          if (nodes.length === 0) throw e;
          nodes.sort((x, y) => (y.memBudgetBytes || Infinity) - (x.memBudgetBytes || Infinity));
          const dropped = nodes.pop()!;
          this.log(`plan infeasible (${e instanceof Error ? e.message : String(e)}); leaving out ${dropped.nodeId}`);
        }
      }
    }
    this.log(`plan (${reason}): ${plan.map((s) => `${s.nodeId}[${s.start},${s.end})`).join(' -> ')}`);

    // assign remote stages (each knows its successor; the last one returns to the origin)
    const pipelineId = randomId('pl-');
    const assigns: Promise<wire.Frame>[] = [];
    plan.forEach((s, i) => {
      if (s.nodeId === 'origin') return;
      const link = this.links.get(s.nodeId);
      if (!link) throw new Error(`plan references unknown node ${s.nodeId}`);
      const next = plan[i + 1];
      const nextPeer = !next || next.nodeId === 'origin' ? this.id : next.nodeId;
      const prev = plan[i - 1];
      const prevPeer = !prev || prev.nodeId === 'origin' ? this.id : prev.nodeId;
      assigns.push(
        this.request(
          link,
          (rid) =>
            wire.assign(rid, {
              pipelineId,
              modelId: this.manifest.modelId,
              manifestUrl: o.manifestUrl,
              range: { start: s.start, end: s.end },
              maxSeq: this.maxSeq,
              codec: nextPeer === this.id ? this.returnCodec : this.codec,
              nextPeer,
              nextUrl: nextPeer === this.id ? undefined : this.nextUrlOf(nextPeer),
              prevPeer,
              stageIndex: i + 1,
            }, this.seqId),
          MsgType.READY,
        ).catch((e) => {
          // another origin on that node uses our sequence id (2^-32 by chance): pick a new one, the heal re-lays out
          if (e instanceof RemoteError && /^seq_conflict:/.test(e.message)) this.seqId = newSeqId();
          // refused for its own reasons (budget, model source, busy...): not when its successor was unreachable
          else if (e instanceof RemoteError && link.open && !/^next_unreachable:/.test(e.message)) {
            this.refused.add(s.nodeId);
            this.log(`${s.nodeId} refused layers [${s.start}, ${s.end}): ${e.message} (left out of the next plans)`);
            this.emit({ type: 'peer-refused', id: s.nodeId, reason: e.message });
          }
          throw e;
        }),
      );
    });
    // from here until the new segments are installed, the stages and the pipeline may disagree
    this.needsLayout = true;
    // replies are awaited after the local work: mark them handled now (Promise.all still sees errors)
    for (const a of assigns) a.catch(() => {});

    // the origin's own layer ranges (load missing shards; reuse executors whose range is unchanged)
    const localRanges = plan.filter((s) => s.nodeId === 'origin');
    // WebGPU: host copies of layer weights are dropped once uploaded (see onPhysicalUploaded below), so only ranges without a
    // reusable executor need their shards on the host; the CPU reference computes from the host copies and keeps them all
    const gpu = o.backend !== 'cpu';
    const need = new Set<string>();
    for (const r of localRanges) {
      if (gpu && this.localExecs.has(`${r.start}-${r.end}`)) continue;
      for (const id of shardIdsFor(this.manifest, { layers: { start: r.start, end: r.end } })) need.add(id);
    }
    const dropNow = (physical: number) => {
      const sh = this.manifest.shards.find((x) => x.kind === 'layer' && x.layer === physical);
      if (sh) for (const t of sh.tensors) this.weights.tensors.delete(t.name);
    };
    // a physical layer still read by a later executor of this layout (looped models) is dropped after the loop
    const laterUse = new Set<number>();
    const deferred: number[] = [];
    const dropHost = (physical: number) => (laterUse.has(physical) ? deferred.push(physical) : dropNow(physical));
    const have = new Set(this.manifest.shards.filter((s) => s.tensors.every((t) => this.weights.tensors.has(t.name))).map((s) => s.id));
    // Shards are fetched in parallel in the order the executors below upload them and land in this.weights as they
    // arrive; each executor awaits a layer's shard right before uploading it, and the upload hook releases the host
    // copy, so at most a few shards (ShardStream's budget) wait on the host instead of the whole range.
    // Physical layers already on the GPU through the shared cache (looped models) are never uploaded again: not fetched.
    const cachedPhys = new Set(cfg.loop ? this.physCache.layers : []);
    const shardOfPhys = new Map<number, string>();
    for (const sh of this.manifest.shards) if (sh.kind === 'layer' && sh.layer !== undefined) shardOfPhys.set(sh.layer, sh.id);
    const order: string[] = [];
    for (const r of localRanges) {
      if (gpu && this.localExecs.has(`${r.start}-${r.end}`)) continue;
      for (let l = r.start; l < r.end; l++) {
        const p = physicalLayer(cfg, l);
        const id = shardOfPhys.get(p);
        if (id && !have.has(id) && !cachedPhys.has(p) && !order.includes(id)) order.push(id);
      }
    }
    for (const id of need) if (!have.has(id) && !order.includes(id) && !cachedPhys.has(this.manifest.shards.find((s) => s.id === id)?.layer ?? -1)) order.push(id);
    let uploaded = 0;
    const progress = (p: { loaded: number; total: number; loadedBytes: number; totalBytes: number }) =>
      this.emit({ type: 'load', what: 'layers', ...p, uploaded, uploadTotal: order.length });
    let last = { loaded: 0, total: order.length, loadedBytes: 0, totalBytes: 0 };
    const stream = order.length
      ? new ShardStream(o.source, this.manifest, order, this.weights.tensors, {
          verify: !o.sourceVerified,
          concurrency: o.loadConcurrency,
          holdAll: !gpu, // the CPU reference computes from the host copies and never releases them
          onProgress: (p) => progress((last = p)),
        })
      : null;
    // the n-gram table (PLE layer) is opened before the executor that needs it (only its page digests are read now)
    const ple = cfg.ple;
    if (ple && !this.weights.ngram && localRanges.some((r) => r.start <= ple.layer && ple.layer < r.end && !(gpu && this.localExecs.has(`${r.start}-${r.end}`))))
      this.weights.ngram = await openNgramTable(o.source, this.manifest);
    const awaitPhysical = stream
      ? async (p: number): Promise<void> => {
          const id = shardOfPhys.get(p);
          if (id && stream.has(id)) await stream.ready(id);
        }
      : undefined;
    const uploadedHook = (p: number) => {
      const id = shardOfPhys.get(p);
      if (id && stream?.has(id)) {
        stream.release(id);
        uploaded++;
        progress(last);
      }
      dropHost(p);
    };
    const keep = new Map<string, LayerExecutor>();
    try {
      for (const [ri, r] of localRanges.entries()) {
        const key = `${r.start}-${r.end}`;
        laterUse.clear();
        for (const q of localRanges.slice(ri + 1)) if (!this.localExecs.has(`${q.start}-${q.end}`)) for (let l = q.start; l < q.end; l++) laterUse.add(physicalLayer(cfg, l));
        let ex = this.localExecs.get(key);
        if (!ex)
          ex = await createLayerExecutor(o.backend, this.weights, { start: r.start, end: r.end }, this.maxSeq, {
            physCache: this.physCache,
            onPhysicalUploaded: gpu ? uploadedHook : undefined,
            awaitPhysical,
          });
        keep.set(key, ex);
      }
      await stream?.all();
      for (const p of deferred) dropNow(p);
      const readies = await Promise.all(assigns);
      for (const r of readies) this.log(`ready: ${JSON.stringify(wire.readyInfo(r))}`);
    } catch (e) {
      stream?.abort(e);
      // executors created for this attempt and not used by the current layout are freed
      for (const [k, ex] of keep) if (!this.localExecs.has(k)) ex.dispose();
      throw e;
    }

    // segments: local ranges as LocalSegment, runs of consecutive remote stages as one RemoteSegment
    const segments: Segment[] = [];
    for (let i = 0; i < plan.length; ) {
      const s = plan[i];
      if (s.nodeId === 'origin') {
        segments.push(new SharedLocalSegment(keep.get(`${s.start}-${s.end}`)!));
        i++;
        continue;
      }
      const chain: { nodeId: string; link: Link; layers: number }[] = [];
      const start = s.start;
      let end = s.end;
      while (i < plan.length && plan[i].nodeId !== 'origin') {
        chain.push({ nodeId: plan[i].nodeId, link: this.links.get(plan[i].nodeId)!, layers: plan[i].end - plan[i].start });
        end = plan[i].end;
        i++;
      }
      segments.push(
        new RemoteSegment({ start, end }, chain, this.router, this.codec, residualWidth(cfg), this.seqId, o.stepTimeoutMs ?? 120_000, (id) => this.isAlive(id), this.account),
      );
    }
    if (this.pipeline) this.pipeline.replaceSegments(segments);
    else this.pipeline = new Pipeline(this.weights, segments, this.head);
    // reused executors restart from an empty cache (the pipeline replays from position 0)
    for (const [k, ex] of this.localExecs) {
      if (!keep.has(k)) ex.dispose();
      else if (ex.length > 0) ex.truncate(0);
    }
    this.localExecs.clear();
    for (const [k, ex] of keep) this.localExecs.set(k, ex);
    // nodes that held a stage of the previous plan but not of this one free it (and stay connected)
    const inNew = new Set(plan.map((s) => s.nodeId));
    for (const s of this.plan) {
      const l = this.links.get(s.nodeId);
      if (s.nodeId !== 'origin' && !inNew.has(s.nodeId) && l?.open) this.releaseStage(l);
    }
    this.plan = plan;
    this.needsLayout = false;
    // layer weights the origin no longer runs are dropped (its executors keep their own copies)
    for (const sh of this.manifest.shards) {
      if (sh.kind === 'layer' && !need.has(sh.id)) for (const t of sh.tensors) this.weights.tensors.delete(t.name);
    }
    this.emit({ type: 'plan', plan: plan.map((s) => ({ ...s })), reason });
    this.sendStats();
  }

  /** Tell every stage its position (for the node's own UI). */
  private sendStats(extra: Record<string, number> = {}): void {
    const remotes = this.plan.filter((s) => s.nodeId !== 'origin');
    this.plan.forEach((s, i) => {
      if (s.nodeId === 'origin') return;
      const link = this.links.get(s.nodeId);
      if (!link?.open) return;
      try {
        link.send(
          wire.stats(0, {
            stageIndex: i,
            stages: this.plan.length,
            remoteStages: remotes.length,
            layerStart: s.start,
            layerEnd: s.end,
            numLayers: this.manifest.config.numLayers,
            ...(this.rtt.has(s.nodeId) ? { rttMs: Math.round(this.rtt.get(s.nodeId)! * 10) / 10 } : {}),
            ...extra,
          }),
        );
      } catch {
        /* closed */
      }
    });
  }

  private retire(id: string): void {
    const l = this.links.get(id);
    if (l) {
      this.retired.bytesSent += l.stats.bytesSent;
      this.retired.bytesReceived += l.stats.bytesReceived;
      this.retired.framesSent += l.stats.framesSent;
      this.retired.framesReceived += l.stats.framesReceived;
      l.close();
    }
    this.links.delete(id);
    this.hellos.delete(id);
    this.rtt.delete(id);
  }

  /** Connected nodes (in the plan or idle) that are gone: closed link or no PONG within pingTimeoutMs. */
  /** open link and a PONG (CPU stages: 4x the wait, they answer between layers; two tries) */
  private async isAlive(id: string): Promise<boolean> {
    const l = this.links.get(id);
    if (!l || !l.open) return false;
    const t = (this.opts.pingTimeoutMs ?? 2500) * (this.hellos.get(id)?.backend === 'cpu' ? 4 : 1);
    for (let i = 0; i < 2; i++) {
      try {
        await this.ping(id, t);
        return true;
      } catch {
        if (!l.open) return false;
      }
    }
    return false;
  }

  private async findDead(): Promise<string[]> {
    const ids = [...new Set([...this.plan.filter((s) => s.nodeId !== 'origin').map((s) => s.nodeId), ...this.hellos.keys()])];
    const dead: string[] = [];
    await Promise.all(
      ids.map(async (id) => {
        if (!(await this.isAlive(id))) dead.push(id);
      }),
    );
    return dead;
  }

  /**
   * Recover hook: drop dead stages, re-plan over the survivors and install fresh segments.
   * Returns false when no stage is dead (the failure was not a lost node) or healing is disabled.
   */
  async heal(err: unknown): Promise<boolean> {
    if (this.closed || this.opts.selfHeal === false) return false;
    const reason = err instanceof Error ? err.message : String(err);
    const t0 = performance.now();
    for (let attempt = 0; attempt < 4; attempt++) {
      const dead = await this.findDead();
      // only a lost stage of the current plan (or a broken stage-to-stage hop, or a half-done layout) is
      // healable; idle peers found dead are retired on the way but are no reason to re-plan
      const inPlan = new Set(this.plan.filter((s) => s.nodeId !== 'origin').map((s) => s.nodeId));
      // a stage-to-stage hop broke, or a step timed out while every stage is alive (a frame lost between
      // two stages): a re-ASSIGN re-dials the hops
      const hopBroken = /next_unreachable:/.test(reason) || (inPlan.size > 0 && err instanceof Error && !(err instanceof RemoteError) && /timed out/.test(reason));
      // a live stage that failed the step itself (device lost, wedged...): leave it out of the next plan
      const culprit = attempt === 0 && err instanceof RemoteError ? /^stage_error: ([^:\s]+):/.exec(reason)?.[1] : undefined;
      const blame = culprit && inPlan.has(culprit) && !dead.includes(culprit) ? culprit : undefined;
      if (attempt === 0 && !dead.some((id) => inPlan.has(id)) && !this.needsLayout && !hopBroken && !blame) {
        for (const id of dead) this.retire(id);
        return false;
      }
      if (blame) {
        this.refused.add(blame);
        this.log(`${blame} failed a step: ${reason} (left out of the next plans)`);
        this.emit({ type: 'peer-refused', id: blame, reason });
      }
      // ids of the stale plan that were already retired are not reported again
      const fresh = dead.filter((id) => this.hellos.has(id) || this.links.has(id));
      if (fresh.length) {
        this.emit({ type: 'peer-lost', ids: fresh, reason });
        this.log(`stage lost: ${fresh.join(', ')} (${reason})`);
      }
      for (const id of dead) this.retire(id);
      if (attempt === 0) this.emit({ type: 'heal-start', reason });
      // a lost node still in the signaling room only lost its link (a WebRTC path that died while the device
      // was busy, e.g. uploading weights to its GPU): dial it again (the mesh dials over relay after a dropped
      // WebRTC link) so it keeps its share of the layers instead of the survivors taking them all. (All dead
      // nodes, not only those of this.plan: a failed initial layout has no plan yet.)
      await this.redial(dead.filter((id) => !this.refused.has(id)));
      try {
        await this.layout('heal');
        const ms = performance.now() - t0;
        this.emit({ type: 'healed', ms, plan: this.plan.map((s) => ({ ...s })) });
        this.log(`healed in ${ms.toFixed(0)} ms`);
        return true;
      } catch (e) {
        // another node failed during re-assignment: detect again and retry
        this.log(`heal attempt ${attempt + 1} failed: ${e instanceof Error ? e.message : String(e)}`);
      }
    }
    this.emit({ type: 'heal-failed', reason });
    return false;
  }

  /**
   * Dial these peers again if they are still compute members of the signaling room (in parallel, 60 s each: a
   * device whose link died while it uploaded weights to its GPU can need tens of seconds to answer the HELLO).
   */
  private async redial(ids: string[]): Promise<void> {
    const sig = this.opts.signaling;
    if (!sig || !this.opts.dialer || ids.length === 0) return;
    const room = new Set(sig.peers().filter((p) => p.role === 'compute' && p.peerId !== sig.pairedWith).map((p) => p.peerId));
    for (const id of ids) if (!room.has(id)) this.log(`not redialing ${id}: no longer a compute member of the room`);
    await Promise.all(
      ids
        .filter((id) => room.has(id))
        .map((id) =>
          Promise.race([this.addPeer({ id }, 60_000), new Promise((_, rej) => setTimeout(() => rej(new Error('timeout')), 60_000))]).then(
            () => this.log(`reconnected ${id} (${this.links.get(id)?.transport ?? '?'})`),
            (e) => this.log(`could not reconnect ${id}: ${e instanceof Error ? e.message : String(e)}`),
          ),
        ),
    );
  }

  /** Connect to compute members of the signaling room that are not connected (e.g. retired after a transient drop). */
  private async rediscover(): Promise<void> {
    const sig = this.opts.signaling;
    if (!sig || !this.opts.dialer) return;
    // (not this device's own compute node in mutual-aid mode: it serves other origins)
    const missing = sig.peers().filter((p) => p.role === 'compute' && p.peerId !== sig.pairedWith && !(this.links.get(p.peerId)?.open && this.hellos.has(p.peerId)));
    await Promise.all(
      missing.map((p) =>
        Promise.race([this.addPeer({ id: p.peerId }), new Promise((_, rej) => setTimeout(() => rej(new Error('timeout')), 15_000))]).catch((e) =>
          this.log(`could not reconnect ${p.peerId}: ${e instanceof Error ? e.message : String(e)}`),
        ),
      ),
    );
  }

  /** Re-plan over every connected peer (e.g. after new nodes joined); the KV caches start empty. */
  async rebalance(): Promise<void> {
    for (const [id, l] of [...this.links]) if (!l.open) this.retire(id);
    // peers that refused earlier get another chance (their situation may have changed); a refusal again
    // is handled by heal, which re-plans without them
    this.refused.clear();
    await this.rediscover();
    try {
      await this.layout('rebalance');
    } catch (e) {
      if (!(await this.heal(e))) throw e;
    }
  }

  /** Empty every stage's KV cache for a new conversation turn; heals first if a stage died while idle. */
  async reset(): Promise<void> {
    if (this.needsLayout) {
      if (!(await this.heal(new Error('the previous layout did not complete')))) throw new Error('re-layout failed');
      return; // fresh segments start at position 0
    }
    try {
      await this.pipeline.reset();
    } catch (e) {
      if (!(await this.heal(e))) throw e;
    }
  }

  /** Generate with self-healing (and per-step callbacks), see Pipeline.generate. */
  async generate(prompt: number[], opts: GenerateOptions): Promise<GenerateResult> {
    if (this.needsLayout) await this.reset();
    return this.pipeline.generate(prompt, {
      ...opts,
      recover: opts.recover ?? ((e) => this.heal(e)),
    });
  }

  /** Bytes / frames exchanged with every remote node so far (including nodes that were lost). */
  stats(): OriginStats {
    const s: OriginStats = { ...this.retired };
    for (const l of this.links.values()) {
      s.bytesSent += l.stats.bytesSent;
      s.bytesReceived += l.stats.bytesReceived;
      s.framesSent += l.stats.framesSent;
      s.framesReceived += l.stats.framesReceived;
    }
    return s;
  }

  /** Round-trip time to a node (PING/PONG; answered by the node outside its stage queue). */
  async ping(nodeId: string, timeoutMs = 10_000): Promise<number> {
    const link = this.links.get(nodeId);
    if (!link) throw new Error(`unknown node ${nodeId}`);
    const t0 = performance.now();
    await this.request(link, (rid) => wire.ping(rid, new Uint8Array(8)), MsgType.PONG, timeoutMs);
    const ms = performance.now() - t0;
    this.rtt.set(nodeId, ms);
    this.emit({ type: 'rtt', id: nodeId, ms });
    return ms;
  }

  /** Ping every connected peer and push fresh STATS to the stages (UI heartbeat). */
  async probe(timeoutMs = 5000): Promise<void> {
    await Promise.all([...this.links.keys()].map((id) => this.ping(id, timeoutMs).catch(() => undefined)));
    this.sendStats();
  }

  async exportKV(nodeId: string, codec: 'f32' | 'f16' = 'f32'): Promise<KvSnapshot> {
    const f = await this.request(this.links.get(nodeId)!, (rid) => wire.kvExport(rid, this.seqId, codec), MsgType.KV_DATA);
    return wire.kvSnapshot(f);
  }

  async importKV(nodeId: string, snap: KvSnapshot, codec: 'f32' | 'f16' = 'f32'): Promise<void> {
    await this.request(this.links.get(nodeId)!, (rid) => wire.kvImport(rid, this.seqId, snap, codec), MsgType.ACK);
  }

  /**
   * Move a remote stage to another (already connected) node: assign it the same range, copy the
   * KV cache over, and re-route the pipeline (planned migration; failover uses heal()).
   */
  async migrateStage(fromNodeId: string, toNodeId: string, kvCodec: 'f32' | 'f16' = 'f32'): Promise<void> {
    const idx = this.plan.findIndex((s) => s.nodeId === fromNodeId);
    if (idx < 0) throw new Error(`${fromNodeId} holds no stage`);
    // validate everything before touching the target node
    if (toNodeId === fromNodeId || toNodeId === 'origin') throw new Error('migrateStage: invalid target');
    if (this.plan.some((p) => p.nodeId === toNodeId)) throw new Error(`${toNodeId} already holds a stage (a node runs one stage)`);
    if (idx > 0 && this.plan[idx - 1].nodeId !== 'origin') throw new Error('migrateStage moves only stages whose predecessor is the origin');
    const s = this.plan[idx];
    const next = this.plan[idx + 1];
    const nextPeer = !next || next.nodeId === 'origin' ? this.id : next.nodeId;
    const toLink = this.links.get(toNodeId);
    if (!toLink) throw new Error(`unknown node ${toNodeId}`);
    await this.request(
      toLink,
      (rid) =>
        wire.assign(rid, {
          pipelineId: randomId('pl-'),
          modelId: this.manifest.modelId,
          manifestUrl: this.opts.manifestUrl,
          range: { start: s.start, end: s.end },
          maxSeq: this.maxSeq,
          codec: nextPeer === this.id ? this.returnCodec : this.codec,
          nextPeer,
          nextUrl: nextPeer === this.id ? undefined : this.nextUrlOf(nextPeer),
          prevPeer: this.id,
          stageIndex: idx + 1,
        }, this.seqId),
      MsgType.READY,
    );
    const snap = await this.exportKV(fromNodeId, kvCodec);
    await this.importKV(toNodeId, snap, kvCodec);
    this.plan[idx] = { ...s, nodeId: toNodeId };
    // rebuild the remote segment that contained the stage
    const segs = this.pipeline.segments;
    for (let i = 0; i < segs.length; i++) {
      const seg = segs[i];
      if (seg instanceof RemoteSegment && seg.stages.some((x) => x.nodeId === fromNodeId)) {
        const chain = seg.stages.map((x) => (x.nodeId === fromNodeId ? { ...x, nodeId: toNodeId, link: toLink } : x));
        segs[i] = new RemoteSegment(seg.range, chain, this.router, this.codec, residualWidth(this.manifest.config), this.seqId, this.opts.stepTimeoutMs ?? 120_000, (id) => this.isAlive(id), this.account);
      }
    }
    const fromLink = this.links.get(fromNodeId);
    if (fromLink?.open) this.releaseStage(fromLink);
    this.emit({ type: 'plan', plan: this.plan.map((x) => ({ ...x })), reason: 'rebalance' });
  }

  /** Ask a node to free the stage it holds for this origin (BYE 'release': the link stays open). */
  private releaseStage(link: Link): void {
    try {
      link.send(wire.bye(0, 'release'));
    } catch {
      /* a closing link frees the stage anyway */
    }
  }

  async close(): Promise<void> {
    this.closed = true;
    this.offSignaling?.();
    await this.pipeline?.dispose();
    for (const ex of this.localExecs.values()) ex.dispose();
    this.localExecs.clear();
    if (!this.pipeline) this.head?.dispose(); // else disposed by the pipeline
    for (const l of this.links.values()) {
      try {
        l.send(wire.bye(0, 'origin closing'));
      } catch {
        /* already closed */
      }
      l.close();
    }
  }
}

/**
 * Default hop codec for a model. q8o (int8 blocks + outliers) for the classic residual stream. Hyper-connection
 * models (Qwen4: 4 residual copies, 256-expert top-8 MoE) are lossless f32 between stages (the return hop into the origin is f16, see net/hop-codec.ts): measured on Qwen4-35B-A3B (L4,
 * tools/diag-codec.ts), rounding the stream to f16 at a single stage boundary already drops the worst teacher-forced
 * logits row to cos 0.971 (q8o: mean 0.995, greedy text diverges within 0..21 tokens), because near-tied expert
 * choices flip under any perturbation; f32 hops are bit-identical to the single node.
 */
export function defaultCodec(cfg: { hyper?: unknown }): ActCodec {
  return cfg.hyper ? 'f32' : 'q8o';
}
