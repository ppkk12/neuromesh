/**
 * The inference pipeline as seen from the asking device (Node 0, "origin").
 *
 *   tokens --embed(CPU, local)--> [segment 0] -> [segment 1] -> ... -> [segment n] --head(local)--> logits --sample(local)
 *
 * A segment is either a local LayerExecutor or a chain of remote stages (RemoteSegment). Token ids,
 * logits and text only ever exist in this process; segments receive and return activations.
 * The single-node engine is the same class with one local segment covering every layer, so
 * "single vs distributed" comparisons differ only in where the layers run.
 */
import { residualWidth } from '../model/config.js';
import { embedTokens } from '../core/embed.js';
import type { CapturedLayers, HeadExecutor, LayerExecutor, LayerRange } from '../core/executor.js';
import type { ModelWeights } from '../model/weights.js';
import { Sampler, type SamplerOptions } from './sampler.js';
import { ROLLBACK_WINDOW } from '../core/executor.js';
import type { DraftProposer } from './draft.js';
import { AdaptiveDraftLength, verifySampled } from './speculative.js';

export interface Segment {
  readonly range: LayerRange;
  /** 'local' or the remote node ids of the chain */
  readonly where: string;
  forward(x: Float32Array, nTok: number, pos0: number): Promise<Float32Array>;
  /** local segments: forward() + head in one device submission when the executor supports it (else null) */
  forwardWithHead?(x: Float32Array, nTok: number, pos0: number, head: HeadExecutor, rows: number): Promise<Float32Array> | null;
  /** local segments: capture the output stream of these logical layers (LayerExecutor.setCapture); absent on remote segments */
  setCapture?(layers: readonly number[]): void;
  takeCapture?(): Promise<CapturedLayers | null>;
  /** local segments holding the n-gram layer (config.ple): token ids of positions pos0.. (never sent anywhere) */
  setTokenIds?(ids: ArrayLike<number>, pos0: number): void;
  truncate(len: number): Promise<void>;
  dispose(): Promise<void>;
  /** positions this segment can hold, if known (speculative batches stay inside it) */
  readonly maxSeq?: number;
}

export class LocalSegment implements Segment {
  readonly where = 'local';
  constructor(readonly exec: LayerExecutor) {}
  get range(): LayerRange {
    return this.exec.range;
  }
  get maxSeq(): number {
    return this.exec.maxSeq;
  }
  forward(x: Float32Array, nTok: number, pos0: number): Promise<Float32Array> {
    return this.exec.forward(x, nTok, pos0);
  }
  forwardWithHead(x: Float32Array, nTok: number, pos0: number, head: HeadExecutor, rows: number): Promise<Float32Array> | null {
    return this.exec.forwardWithHead?.(x, nTok, pos0, head, rows) ?? null;
  }
  get setTokenIds(): ((ids: ArrayLike<number>, pos0: number) => void) | undefined {
    return this.exec.setTokenIds;
  }
  get setCapture(): ((layers: readonly number[]) => void) | undefined {
    return this.exec.setCapture?.bind(this.exec);
  }
  get takeCapture(): (() => Promise<CapturedLayers | null>) | undefined {
    return this.exec.takeCapture?.bind(this.exec);
  }
  async truncate(len: number): Promise<void> {
    if (len < this.exec.length) this.exec.truncate(len);
  }
  async dispose(): Promise<void> {
    this.exec.dispose();
  }
}

export interface GenerateOptions extends SamplerOptions {
  maxNewTokens: number;
  stopTokens?: number[];
  /** keep the logits row of every step (tests) */
  keepLogits?: boolean;
  onToken?: (id: number, step: number) => void;
  /** after every pipeline step (prefill = step 0): per-segment timing, for live stats / visualization */
  onStep?: (info: { step: number; nTok: number; timing: StepTiming; segments: readonly Segment[]; replay: boolean }) => void;
  /**
   * Self-healing: called when a step fails. Resolve true after replacing the segments
   * (`replaceSegments`, which empties every KV cache) to replay the committed history — prompt plus
   * every token sampled so far — through the new layout and continue; false (or a throw) aborts.
   */
  recover?: (err: unknown) => Promise<boolean>;
  /** max recoveries per generate() call (default 3) */
  maxRecoveries?: number;
  /** stop early (user pressed stop, API client disconnected): generate() returns what it has, aborted = true */
  signal?: AbortSignal;
  /**
   * Speculative decoding: a drafter proposes up to `draftK` tokens, verified by the target in ONE
   * batched pipeline step ([last committed, d1..dk] -> k+1 logit rows). The output distribution is
   * exactly the target's (greedy: the same tokens as without drafting).
   */
  draft?: DraftProposer;
  /** max drafts per verify step (default 4, at most ROLLBACK_WINDOW - 1) */
  draftK?: number;
  /**
   * choose the number of drafts per step from measured acceptance and step costs (AdaptiveDraftLength):
   * 0 drafts (a plain step) when verification would cost more than it saves. Default false (always draftK).
   */
  draftAdaptive?: boolean;
}

/** Speculative decoding counters of one generate() call (definitions in src/engine/speculative.ts). */
export interface SpecStats {
  /** batched verify steps */
  verifySteps: number;
  /** drafts proposed / accepted over all verify steps */
  proposed: number;
  accepted: number;
  /** accepted / proposed (0 when nothing was proposed) */
  acceptRate: number;
  /** tokens emitted per verify step = accepted + 1, averaged */
  meanAccepted: number;
  /** verify batches thrown away because a node failed while they were in flight */
  discardedBatches: number;
  /** draftAdaptive: steps run without drafts because verifying them was not expected to pay off */
  plainSteps?: number;
  /** set when the drafter could not be used for this generation (e.g. its hidden-state layers run on remote stages) */
  disabled?: string;
}

export interface Recovery {
  /** generation step that failed (0 = prefill) */
  step: number;
  reason: string;
  /** time from the failure to the replayed step's logits */
  ms: number;
  /** tokens replayed through the new layout */
  replayed: number;
}

export interface StepTiming {
  /** ms spent in each segment for this step */
  segments: number[];
  head: number;
  total: number;
}

export interface GenerateResult {
  tokens: number[];
  /** logits row used to choose tokens[i] (if keepLogits) */
  logits: Float32Array[];
  prefillMs: number;
  decodeMs: number;
  /** decode tokens per second (tokens after the first, which comes from prefill) */
  decodeTokPerSec: number;
  steps: StepTiming[];
  /** failovers that happened during this generation */
  recoveries: Recovery[];
  /** stopped by `signal` before maxNewTokens / a stop token */
  aborted?: boolean;
  /** present when a drafter was used */
  spec?: SpecStats;
}

function checkCoverage(segments: Segment[], L: number): void {
  let next = 0;
  for (const s of segments) {
    if (s.range.start !== next) throw new Error(`pipeline: segment ${s.where} starts at ${s.range.start}, expected ${next}`);
    next = s.range.end;
  }
  if (next !== L) throw new Error(`pipeline: segments end at ${next}, model has ${L} layers`);
}

export class Pipeline {
  private pos = 0;
  private segs: Segment[];
  /** benchmarks: run the last segment and the head as two submissions (the unfused path) */
  noFuse = false;
  constructor(
    /** origin-held weights: must contain 'embed' */
    readonly weights: ModelWeights,
    segments: Segment[],
    readonly head: HeadExecutor,
  ) {
    checkCoverage(segments, weights.config.numLayers);
    this.segs = segments;
  }

  get segments(): Segment[] {
    return this.segs;
  }

  /**
   * Swap in a new layout (failover / rebalancing). The new segments must hold no state the old
   * position depends on: the position is reset to 0 and the caller replays the history. Segments
   * that are not reused by the new layout are NOT disposed here (the caller owns them).
   */
  replaceSegments(segments: Segment[]): void {
    checkCoverage(segments, this.weights.config.numLayers);
    this.segs = segments;
    this.pos = 0;
  }

  /** Tokens currently in every stage's KV cache. */
  get length(): number {
    return this.pos;
  }

  /**
   * Run nTok new tokens at the current position through every segment; returns logits for the
   * last `logitRows` tokens (default 1) as [logitRows, vocab].
   */
  async step(tokens: number[], logitRows = 1, timing?: StepTiming): Promise<Float32Array> {
    const H = residualWidth(this.weights.config);
    const t0 = performance.now();
    let x = embedTokens(this.weights, tokens);
    const segs = this.segs;
    for (const s of segs) s.setTokenIds?.(tokens, this.pos);
    const rows = Math.min(logitRows, tokens.length);
    for (let i = 0; i < segs.length; i++) {
      const s0 = performance.now();
      // the last segment runs with the head in one submission when it is local on the same device (no hidden-state
      // readback, no second round trip)
      const fused = i === segs.length - 1 && !this.noFuse ? segs[i].forwardWithHead?.(x, tokens.length, this.pos, this.head, rows) : null;
      if (fused) {
        const logits = await fused;
        this.pos += tokens.length;
        if (timing) {
          timing.segments.push(performance.now() - s0);
          timing.head = 0;
          timing.total = performance.now() - t0;
        }
        return logits;
      }
      x = await segs[i].forward(x, tokens.length, this.pos);
      timing?.segments.push(performance.now() - s0);
    }
    this.pos += tokens.length;
    const h0 = performance.now();
    const logits = await this.head.logits(x.subarray((tokens.length - rows) * H), rows);
    if (timing) {
      timing.head = performance.now() - h0;
      timing.total = performance.now() - t0;
    }
    return logits;
  }

  /** Roll every stage back to `len` tokens (speculative decoding / new conversation). */
  async truncate(len: number): Promise<void> {
    if (len > this.pos) throw new Error(`truncate(${len}) beyond ${this.pos}`);
    await Promise.all(this.segs.map((s) => s.truncate(len)));
    this.pos = len;
  }

  async reset(): Promise<void> {
    await this.truncate(0);
  }

  /**
   * Generate up to maxNewTokens after `prompt` (the pipeline must be at position 0 or hold a prefix
   * the caller accounts for — normally the caller resets first).
   *
   * `history` (prompt + every emitted token except the newest one) is the single source of truth: it
   * is exactly what every stage's KV cache / recurrent state holds after a successful step. Drafts are
   * never part of it until the target accepted them. Rejected drafts are rolled back lazily: the
   * pipeline position moves back and the next FORWARD carries pos0 < stage length, which makes every
   * stage truncate (KV entries and DeltaNet state snapshots) before computing — no extra round trip.
   * A failure while a verify batch is in flight discards the batch: recover() installs fresh segments,
   * the committed history alone is replayed, and drafting resumes from there.
   */
  async generate(prompt: number[], opts: GenerateOptions): Promise<GenerateResult> {
    if (prompt.length === 0) throw new Error('empty prompt');
    const V = this.weights.config.vocabSize;
    const sampler = new Sampler(opts);
    const stop = new Set(opts.stopTokens ?? []);
    const res: GenerateResult = { tokens: [], logits: [], prefillMs: 0, decodeMs: 0, decodeTokPerSec: 0, steps: [], recoveries: [] };
    // the verify batch must fit the DeltaNet rollback window; models without recurrent layers can roll back any distance
    const kCap = this.weights.config.deltaNet ? ROLLBACK_WINDOW - 1 : Math.max(ROLLBACK_WINDOW - 1, opts.draft?.maxDrafts ?? 0);
    const K = Math.max(0, Math.min(opts.draftK ?? 4, kCap));
    // hidden-state drafters (DFlash2): their target layers must run on this device (segments exposing setCapture)
    let draft = opts.draft;
    let capSegs: Segment[] | null = null;
    let capFor: Segment[] | null = null;
    const capLayers = draft?.captureLayers;
    const spec: SpecStats | undefined = opts.draft ? { verifySteps: 0, proposed: 0, accepted: 0, acceptRate: 0, meanAccepted: 0, discardedBatches: 0 } : undefined;
    // adaptive draft lengths depend on timing; with sampling that would change how many random numbers
    // each step draws, so a seeded sampled run would not repeat: adaptive only for greedy decoding
    if (draft && capLayers) {
      const missing = capLayers.filter((l) => !this.segs.some((sg) => sg.range.start <= l && l < sg.range.end && sg.where === 'local' && sg.setCapture));
      if (missing.length || !draft.observe) {
        spec!.disabled = `drafter ${draft.name} needs the output of layers ${capLayers.join(',')} on this device; ${missing.length ? `layers ${missing.join(',')} run on remote stages` : 'it has no observe()'}`;
        draft = undefined;
      }
    }
    const adaptive = draft && opts.draftAdaptive && sampler.greedy ? new AdaptiveDraftLength(K) : null;
    // context the stages can hold: a verify batch must not run past it (plain decoding would not)
    let ctxLimit = Infinity;
    for (const sg of this.segs) if (sg.maxSeq !== undefined) ctxLimit = Math.min(ctxLimit, sg.maxSeq);
    // committed tokens: what every stage holds after a successful step
    const history: number[] = [];
    const base = this.pos;
    const maxRec = opts.maxRecoveries ?? 3;
    let recoveries = 0;
    /**
     * Feed `feed` after the committed history and return `rows` logit rows. On a failure that
     * recover() heals, the committed history (+ the committed part of feed) is replayed and
     * `discarded` tells the caller the speculative tail of the batch was dropped.
     */
    const run = async (feed: number[], commit: number, rows: number, step: number): Promise<{ logits: Float32Array; discarded: boolean; recovered: boolean }> => {
      let tf = -1;
      let reason = '';
      let discarded = false;
      let input = feed;
      for (;;) {
        const timing: StepTiming = { segments: [], head: 0, total: 0 };
        try {
          const expect = tf >= 0 ? 0 : base + history.length;
          if (this.pos !== expect) throw new Error(`pipeline: position ${this.pos} != committed ${expect}`);
          const out = await this.step(input, rows, timing);
          res.steps.push(timing);
          opts.onStep?.({ step, nTok: input.length, timing, segments: this.segs, replay: tf >= 0 });
          if (tf >= 0) res.recoveries.push({ step, reason, ms: performance.now() - tf, replayed: input.length });
          return { logits: out, discarded, recovered: tf >= 0 };
        } catch (err) {
          if (!opts.recover || recoveries >= maxRec) throw err;
          // a generation that started at a non-zero position cannot be replayed: fail before healing
          if (base !== 0) throw err;
          recoveries++;
          if (tf < 0) tf = performance.now();
          reason = err instanceof Error ? err.message : String(err);
          if (!(await opts.recover(err))) throw err;
          if (this.pos !== 0) throw new Error('pipeline: recover() must install fresh segments (replaceSegments)');
          // replay only what is committed (history + the committed head of the batch); the speculative
          // tail of the batch is dropped and the caller drafts again
          discarded ||= commit < feed.length;
          input = [...history, ...feed.slice(0, commit)];
          rows = 1;
        }
      }
    };
    /** (re)arm the capture on the current segments, and hand the features of the last forward to the drafter */
    const collect = async (): Promise<void> => {
      if (!draft || !capLayers) return;
      if (capFor !== this.segs) {
        capFor = this.segs;
        capSegs = this.segs.filter((sg) => capLayers.some((l) => sg.range.start <= l && l < sg.range.end));
        for (const sg of this.segs) sg.setCapture?.(capLayers);
        return; // armed after this step ran: nothing recorded yet (replays after a recovery re-run from position 0)
      }
      const H = this.weights.config.hiddenSize;
      const got = new Map<number, Float32Array>();
      let pos0 = -1;
      let nTok = 0;
      for (const sg of capSegs!) {
        const c = await sg.takeCapture?.();
        if (!c) return;
        pos0 = c.pos0;
        nTok = c.nTok;
        for (const [l, a] of c.layers) got.set(l, a);
      }
      const feats = new Float32Array(nTok * capLayers.length * H);
      for (let li = 0; li < capLayers.length; li++) {
        const a = got.get(capLayers[li]);
        if (!a) return;
        for (let t = 0; t < nTok; t++) feats.set(a.subarray(t * H, (t + 1) * H), (t * capLayers.length + li) * H);
      }
      draft!.observe!(pos0, nTok, feats);
    };
    const emit = (id: number, row: Float32Array | null): boolean => {
      if (opts.keepLogits && row) res.logits.push(Float32Array.from(row));
      res.tokens.push(id);
      opts.onToken?.(id, res.tokens.length - 1);
      return stop.has(id) || res.tokens.length >= opts.maxNewTokens;
    };

    if (draft && capLayers) await collect(); // arm before the prefill
    const t0 = performance.now();
    let { logits } = await run(prompt, prompt.length, 1, 0);
    await collect();
    for (const t of prompt) history.push(t);
    res.prefillMs = performance.now() - t0;
    const t1 = performance.now();
    let step = 0;
    let cur = -1;
    if (opts.maxNewTokens > 0 && !opts.signal?.aborted) {
      cur = sampler.sample(logits.subarray(0, V));
      if (emit(cur, logits.subarray(0, V))) cur = -1;
    } else if (opts.signal?.aborted) res.aborted = true;
    while (cur >= 0) {
      if (opts.signal?.aborted) {
        res.aborted = true;
        break;
      }
      step++;
      // drafts: at most what can still be emitted after `cur`'s successor, and inside the context
      const room = Math.min(opts.maxNewTokens - res.tokens.length - 1, ctxLimit - (base + history.length + 1));
      let drafts: number[] = [];
      let shadow = -1;
      if (draft && K > 0 && room > 0) {
        const want = adaptive ? adaptive.choose(room) : Math.min(K, room);
        drafts = (await draft.propose({ tokens: [...history, cur] }, Math.max(1, want))).slice(0, Math.max(1, want));
        for (const d of drafts) if (!Number.isInteger(d) || d < 0 || d >= V) throw new Error(`drafter ${draft.name} proposed token ${d}`);
        if (want === 0) {
          // not verified: only checked against the target's token afterwards (acceptance estimate)
          shadow = drafts[0] ?? -1;
          drafts = [];
          spec!.plainSteps = (spec!.plainSteps ?? 0) + 1;
        }
      }
      const feed = [cur, ...drafts];
      const ts = performance.now();
      const r = await run(feed, 1, feed.length, step);
      await collect();
      if (!r.discarded && !r.recovered) adaptive?.observeTime(drafts.length, performance.now() - ts);
      history.push(cur);
      if (r.discarded) {
        // the verify batch was lost with a node: only `cur` is committed; draft again from there
        if (spec) spec.discardedBatches++;
        drafts = [];
      }
      const rows = r.logits;
      if (drafts.length === 0) {
        cur = sampler.sample(rows.subarray(0, V));
        if (shadow >= 0) adaptive?.observeAccept(1, shadow === cur ? 1 : 0);
        if (emit(cur, rows.subarray(0, V))) break;
        continue;
      }
      const v = verifySampled(rows, drafts, V, sampler);
      adaptive?.observeAccept(drafts.length, v.accepted);
      spec!.verifySteps++;
      spec!.proposed += drafts.length;
      spec!.accepted += v.accepted;
      let done = false;
      for (let j = 0; j < v.accepted && !done; j++) {
        history.push(drafts[j]);
        done = emit(drafts[j], rows.subarray(j * V, (j + 1) * V));
      }
      // rejected drafts: move the position back; the next FORWARD (pos0 < length) truncates every stage
      this.pos = base + history.length;
      if (done) break;
      cur = v.next;
      if (emit(cur, rows.subarray(v.accepted * V, (v.accepted + 1) * V))) break;
    }
    res.decodeMs = performance.now() - t1;
    const decoded = res.tokens.length - 1;
    res.decodeTokPerSec = decoded > 0 ? (decoded * 1000) / res.decodeMs : 0;
    if (spec) {
      spec.acceptRate = spec.proposed ? spec.accepted / spec.proposed : 0;
      spec.meanAccepted = spec.verifySteps ? (spec.accepted + spec.verifySteps) / spec.verifySteps : 0;
      res.spec = spec;
    }
    return res;
  }

  async dispose(): Promise<void> {
    for (const s of this.segs) await s.dispose();
    this.head.dispose();
  }
}
