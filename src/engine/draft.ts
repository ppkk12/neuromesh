/**
 * Drafters for speculative decoding: cheap proposers of the next few tokens, verified by the target in one
 * batched forward (src/engine/speculative.ts). A wrong draft costs only the wasted verification slot; the
 * output is always exactly what the target alone would produce.
 *
 * Built-in MTP heads (DeepSeek-V3 / Qwen3-Next style multi-token-prediction modules) plug in through
 * DraftContext.lastHidden: the target's last-layer output (the input of the final norm) at the position that
 * produced the last committed token. An MTP head takes (lastHidden, embed(lastCommitted)) and predicts the
 * token after it, then feeds its own hidden state forward for further draft steps. No NeuroMesh model
 * package carries MTP head tensors yet (Qwen3-0.6B has none), so there is deliberately no MtpDrafter class
 * here: a real one needs those weights and a verified forward; the DraftProposer interface already
 * carries everything it would need.
 */
import { residualWidth } from '../model/config.js';
import { NonRestorableError, type BackendKind, type HeadExecutor, type LayerExecutor, type LayerRange } from '../core/executor.js';
import { embedTokens } from '../core/embed.js';
import { argmax } from '../core/math.js';
import type { ModelWeights } from '../model/weights.js';
import { createHeadExecutor, createLayerExecutor, type ComputeBackend } from './backend.js';

export interface DraftContext {
  /** every committed token (prompt + accepted output); the last one is not yet in the target's KV cache */
  readonly tokens: readonly number[];
  /** target's last-layer output (input of the final norm) at the position that produced the last committed token — for built-in MTP heads */
  readonly lastHidden?: Float32Array;
}

export interface DraftProposer {
  readonly name: string;
  /** Up to k tokens continuing ctx.tokens; fewer or none is fine. */
  propose(ctx: DraftContext, k: number): Promise<number[]>;
  /**
   * Drafters that consume target hidden states (DFlash2, src/engine/dflash.ts): the logical target layers whose output
   * residual stream they need. Pipeline.generate captures them from the local layer executors and calls observe().
   */
  readonly captureLayers?: readonly number[];
  /** Captured features of target positions pos0 .. pos0+n-1: [n, captureLayers.length * hidden] (layer order = captureLayers). */
  observe?(pos0: number, n: number, feats: Float32Array): void;
  /** Largest k the drafter can propose in one call (e.g. its block size - 1). */
  readonly maxDrafts?: number;
  /** Forget per-sequence state (new conversation). */
  reset?(): void;
  dispose?(): void;
}

// ---------------------------------------------------------------------------------------------------------

export interface NgramOptions {
  /** longest suffix tried (default 4) */
  maxN?: number;
  /** shortest suffix tried (default 1) */
  minN?: number;
}

/**
 * Prompt-lookup drafting: find the most recent earlier occurrence of the longest suffix of the committed
 * tokens (length maxN down to minN) and propose the tokens that followed it. Free (no model), strong on
 * copy-heavy text (code edits, quotes, summaries of the prompt).
 */
export class NgramDrafter implements DraftProposer {
  readonly name = 'ngram';
  readonly maxN: number;
  readonly minN: number;
  constructor(opts: NgramOptions = {}) {
    this.maxN = opts.maxN ?? 4;
    this.minN = opts.minN ?? 1;
    if (!(this.minN >= 1 && this.maxN >= this.minN)) throw new Error('NgramDrafter: need 1 <= minN <= maxN');
  }

  async propose(ctx: DraftContext, k: number): Promise<number[]> {
    const t = ctx.tokens;
    const len = t.length;
    if (k <= 0) return [];
    for (let n = Math.min(this.maxN, len - 1); n >= this.minN; n--) {
      // match start i: t[i..i+n) == t[len-n..len), i + n < len so that at least one token follows
      for (let i = len - n - 1; i >= 0; i--) {
        let j = 0;
        while (j < n && t[i + j] === t[len - n + j]) j++;
        if (j === n) return t.slice(i + n, Math.min(len, i + n + k)) as number[];
      }
    }
    return [];
  }
}

// ---------------------------------------------------------------------------------------------------------

export interface OracleOptions {
  /** deliberate mistakes: absolute position in `reference` -> the wrong token proposed there (instead of reference[pos]) */
  mistakes?: ReadonlyMap<number, number> | Readonly<Record<number, number>>;
}

/**
 * Test drafter: proposes the continuation of `reference` (the full token sequence a plain decode would
 * produce, prompt included) at the position ctx.tokens ends. Mistakes replace the token at given absolute
 * positions, so acceptance patterns (all accepted, reject at i, reject at 0) can be forced exactly.
 * Proposes nothing when ctx.tokens is not a prefix of the reference (the sequence went elsewhere).
 */
export class OracleDrafter implements DraftProposer {
  readonly name = 'oracle';
  private readonly mistakes: Map<number, number>;
  constructor(readonly reference: readonly number[], opts: OracleOptions = {}) {
    const m = opts.mistakes;
    this.mistakes = m instanceof Map ? new Map(m) : new Map(Object.entries(m ?? {}).map(([p, t]) => [Number(p), t as number]));
  }

  async propose(ctx: DraftContext, k: number): Promise<number[]> {
    const n = ctx.tokens.length;
    for (let i = 0; i < n; i++) if (ctx.tokens[i] !== this.reference[i]) return [];
    const out: number[] = [];
    for (let p = n; p < Math.min(this.reference.length, n + k); p++) out.push(this.mistakes.get(p) ?? this.reference[p]);
    return out;
  }
}

// ---------------------------------------------------------------------------------------------------------

/**
 * Greedy drafter running a (sub)model with its own executors and KV cache: a subset of the target's layers
 * (LayerSkipDrafter, self-speculative) or an independent smaller model (ModelDrafter). Both share this
 * mechanics:
 *   - the cache is kept in sync with ctx.tokens across calls: positions that no longer match the committed
 *     tokens (rejected drafts) are truncated away; a NonRestorableError (recurrent layers) falls back to
 *     replaying from position 0;
 *   - the last committed token is fed together with any not-yet-cached committed tokens in one forward, the
 *     head gives the first draft, then k-1 single-token greedy steps follow;
 *   - afterwards the cache is rolled back to the committed tokens (if a recurrent layer cannot restore, the next call replays from 0).
 */
class GreedySubmodelDrafter implements DraftProposer {
  /** tokens whose K/V are in the cache, in order (committed prefix + possibly leftover drafts) */
  private fed: number[] = [];
  /** how many times the cache had to be rebuilt from position 0 because a truncate was not restorable (diagnostics) */
  replays = 0;

  protected constructor(
    readonly name: string,
    protected readonly w: ModelWeights,
    protected readonly execs: LayerExecutor[],
    protected readonly head: HeadExecutor,
    readonly maxSeq: number,
  ) {}

  /** Positions currently held by the drafter's own cache. */
  get cacheLength(): number {
    return this.fed.length;
  }

  reset(): void {
    this.truncateAll(0);
  }

  dispose(): void {
    for (const e of this.execs) e.dispose();
    this.head.dispose();
  }

  /**
   * Truncate every executor's cache to len. If some recurrent state cannot be restored (NonRestorableError)
   * every executor is reset to 0 instead (always restorable) so they stay mutually consistent; returns false then.
   */
  private truncateAll(len: number): boolean {
    try {
      for (const e of this.execs) e.truncate(len);
      this.fed.length = len;
      return true;
    } catch (e) {
      if (!(e instanceof NonRestorableError)) throw e;
      for (const x of this.execs) x.truncate(0);
      this.fed.length = 0;
      this.replays++;
      return false;
    }
  }

  private async run(tokens: readonly number[], pos0: number): Promise<Float32Array> {
    let x = embedTokens(this.w, tokens);
    for (const e of this.execs) e.setTokenIds?.(tokens, pos0);
    for (const e of this.execs) x = await e.forward(x, tokens.length, pos0);
    return x;
  }

  private async lastLogits(tokens: readonly number[], pos0: number): Promise<Float32Array> {
    const H = residualWidth(this.w.config);
    const x = await this.run(tokens, pos0);
    return this.head.logits(x.subarray((tokens.length - 1) * H, tokens.length * H), 1);
  }

  async propose(ctx: DraftContext, k: number): Promise<number[]> {
    const t = ctx.tokens;
    const n = t.length;
    k = Math.min(k, this.maxSeq - n);
    if (n === 0 || k <= 0) return [];
    // 1. sync the cache with the committed tokens (all but the last must be cached; the last is fed now)
    let cp = 0;
    const lim = Math.min(this.fed.length, n - 1);
    while (cp < lim && this.fed[cp] === t[cp]) cp++;
    if (cp < this.fed.length && !this.truncateAll(cp)) cp = 0; // not restorable: replay the committed history from 0
    // 2. feed committed tokens cp..n-1 and take the logits of the last one
    const feed = t.slice(cp);
    let logits = await this.lastLogits(feed, cp);
    for (const x of feed) this.fed.push(x);
    // 3. k greedy tokens
    const out: number[] = [];
    for (let i = 0; i < k; i++) {
      const d = argmax(logits);
      out.push(d);
      if (i === k - 1) break;
      logits = await this.lastLogits([d], this.fed.length);
      this.fed.push(d);
    }
    // 4. roll the cache back to the committed tokens (not restorable for recurrent layers -> done lazily next call)
    if (this.fed.length > n) this.truncateAll(n);
    return out;
  }

  protected static async build(
    backend: ComputeBackend,
    w: ModelWeights,
    ranges: readonly LayerRange[],
    maxSeq: number,
  ): Promise<{ execs: LayerExecutor[]; head: HeadExecutor }> {
    if (ranges.length === 0) throw new Error('drafter: need at least one layer range');
    let prevEnd = 0;
    for (const r of ranges) {
      if (!(r.start >= prevEnd && r.end > r.start && r.end <= w.config.numLayers)) throw new Error(`drafter: bad layer ranges (${JSON.stringify(ranges)}); need ascending, non-overlapping ranges inside [0, ${w.config.numLayers})`);
      prevEnd = r.end;
    }
    const execs: LayerExecutor[] = [];
    try {
      for (const r of ranges) execs.push(await createLayerExecutor(backend, w, r, maxSeq));
      return { execs, head: await createHeadExecutor(backend, w) };
    } catch (e) {
      for (const x of execs) x.dispose();
      throw e;
    }
  }

  protected static check(backend: BackendKind): ComputeBackend {
    if (backend !== 'cpu' && backend !== 'webgpu') throw new Error(`drafter: unsupported backend ${backend}`);
    return backend;
  }
}

export interface LayerSkipOptions {
  /** weights holding embed + head and every layer of `ranges` (the target's own weights: nothing extra is loaded) */
  weights: ModelWeights;
  backend: 'cpu' | 'webgpu';
  /** layers the drafter runs, ascending and non-overlapping, e.g. the origin's local [0,headLocal) and [L-tailLocal,L); the layers between are skipped */
  ranges: readonly LayerRange[];
  maxSeq: number;
}

/**
 * Self-speculative drafter: the target's own embedding and head with only a subset of its layers
 * (skipped layers = identity on the residual stream). Own executors and KV cache, so it never disturbs the
 * target's cache. Quality depends on the model (the residual stream of a deep model changes little per
 * layer, but a head applied to a skipped stream is only an approximation): the acceptance rate must be
 * measured, not assumed.
 */
export class LayerSkipDrafter extends GreedySubmodelDrafter {
  static async create(o: LayerSkipOptions): Promise<LayerSkipDrafter> {
    const backend = GreedySubmodelDrafter.check(o.backend);
    const { execs, head } = await GreedySubmodelDrafter.build(backend, o.weights, o.ranges, o.maxSeq);
    return new LayerSkipDrafter('layer-skip', o.weights, execs, head, o.maxSeq);
  }
}

export interface ModelDrafterOptions {
  /** weights of the draft model (embed + all layers + head) */
  weights: ModelWeights;
  backend: 'cpu' | 'webgpu';
  maxSeq: number;
  /** vocabulary size of the target; the draft model must share the tokenizer (same ids) */
  targetVocabSize: number;
}

/** Drafter running an independent smaller model (same tokenizer / vocabulary as the target). */
export class ModelDrafter extends GreedySubmodelDrafter {
  static async create(o: ModelDrafterOptions): Promise<ModelDrafter> {
    if (o.weights.config.vocabSize !== o.targetVocabSize) throw new Error(`ModelDrafter: draft vocabulary ${o.weights.config.vocabSize} != target vocabulary ${o.targetVocabSize} (tokenizers must match)`);
    const backend = GreedySubmodelDrafter.check(o.backend);
    const { execs, head } = await GreedySubmodelDrafter.build(backend, o.weights, [{ start: 0, end: o.weights.config.numLayers }], o.maxSeq);
    return new ModelDrafter('model', o.weights, execs, head, o.maxSeq);
  }
}
