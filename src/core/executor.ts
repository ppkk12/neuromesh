/**
 * Backend-neutral execution interfaces. A pipeline stage is a contiguous layer range [start, end)
 * plus its own KV cache. CPU (reference), WebGPU and (later) native backends implement these.
 *
 * Activations are row-major Float32Array [nTok, residualWidth] (= hiddenSize unless the model has hyper-connections).
 *
 * KV cache (every backend, identical semantics): after QK-norm + RoPE each K and V value is rounded to
 * IEEE f16 with round-to-nearest-even (`f32ToF16` in src/model/quant.ts) when it is written to the cache,
 * and attention reads those f16 values (exactly widened to f32) for every key, including the current
 * token's. Storage is 2 bytes per element: CPU Uint16Array bits, WebGPU packed u32 half pairs
 * (no `shader-f16` feature needed). See `kvCacheBytes`.
 */

import { deltaNetConvDim, layerKind, residualWidth, type ModelConfig } from '../model/config.js';

/**
 * Speculative decoding rolls a stage back by at most this many positions past the start of its most
 * recent forward() call. Full-attention layers can truncate anywhere (they just forget KV entries);
 * Gated DeltaNet layers keep a fixed-size recurrent state, so they snapshot it after every token of a
 * forward() of at most ROLLBACK_WINDOW tokens (see LayerExecutor.truncate).
 * 5 = one verify batch of the default (and UI maximum) K = 4 drafts. Every snapshot is a full DeltaNet state
 * (Qwen3.5-4B: 24 layers x 2 MiB), so the window is GPU memory: 16 cost 816 MiB on that model and kept it from
 * fitting an 8 GB laptop's integrated GPU; 5 costs 288 MiB.
 */
export const ROLLBACK_WINDOW = 5;

/** Thrown by truncate() when a recurrent (DeltaNet) state cannot be restored to that position. */
export class NonRestorableError extends Error {
  readonly code = 'not_restorable';
}

export interface LayerRange {
  start: number;
  /** exclusive */
  end: number;
}

/**
 * Bytes of the f16 KV cache (K and V, 2 bytes per element) of `layers` layers holding `maxSeq` positions:
 * layers * 2 * maxSeq * numKvHeads * headDim * 2.
 */
export function kvCacheBytes(cfg: { numKvHeads: number; headDim: number }, layers: number, maxSeq: number): number {
  return layers * 2 * maxSeq * cfg.numKvHeads * cfg.headDim * 2;
}

/**
 * Fixed recurrent-state bytes of one Gated DeltaNet layer, f32: S [nV, dK, dV] + conv history
 * [convKernel-1, convDim], times (1 + ROLLBACK_WINDOW) for the rollback snapshots.
 */
export function deltaNetStateBytes(cfg: ModelConfig): number {
  const d = cfg.deltaNet;
  if (!d) return 0;
  const one = (d.numVHeads * d.headKDim * d.headVDim + (d.convKernel - 1) * deltaNetConvDim(d)) * 4;
  return one * (1 + ROLLBACK_WINDOW);
}

/**
 * Memory a stage needs besides its weights: f16 KV cache of its full-attention layers (grows with
 * maxSeq) plus the fixed state of its DeltaNet layers (independent of the context length).
 */
export function stageStateBytes(cfg: ModelConfig, range: LayerRange, maxSeq: number): number {
  let b = 0;
  for (let i = range.start; i < range.end; i++) b += layerKind(cfg, i) === 'gated_delta_net' ? deltaNetStateBytes(cfg) : kvCacheBytes(cfg, 1, maxSeq);
  // the n-gram layer keeps the normalized conv input of every position (f32 [maxSeq, residual width]) and the token ids
  if (cfg.ple && cfg.ple.layer >= range.start && cfg.ple.layer < range.end) b += maxSeq * (residualWidth(cfg) * 4 + 4);
  return b;
}

/**
 * KV cache of a layer range, used to move/replicate a stage (failover).
 * k / v are Float32Array but every value is exactly f16-representable (the caches are f16), so the
 * 'f16' KV wire codec (src/protocol/kv.ts) is lossless for snapshots produced by exportKV().
 * importKV() rounds each value with f32ToF16 (exact for values that came from exportKV()).
 */
export interface KvSnapshot {
  range: LayerRange;
  /** tokens stored */
  length: number;
  numKvHeads: number;
  headDim: number;
  /** per layer (end-start entries): [length, numKvHeads, headDim], f16-representable values */
  k: Float32Array[];
  v: Float32Array[];
  /**
   * per layer: recurrent state of a gated_delta_net layer (S [nV, dK, dV] then conv history
   * [convKernel-1, convDim], f32) — null for full-attention layers, whose k/v entries are used instead
   * (DeltaNet layers have empty k/v arrays). Absent = every layer is full attention.
   */
  states?: (Float32Array | null)[];
}

/** Result of LayerExecutor.takeCapture: per captured logical layer the output rows [nTok, hidden] of the last forward(). */
export interface CapturedLayers {
  pos0: number;
  nTok: number;
  layers: Map<number, Float32Array>;
}

export interface LayerExecutor {
  readonly range: LayerRange;
  readonly maxSeq: number;
  /** Number of positions currently held in the KV cache. */
  readonly length: number;
  /**
   * Run layers [start, end) on nTok new tokens at positions pos0 .. pos0+nTok-1.
   * pos0 < length truncates the KV cache to pos0 first (rollback / re-run);
   * pos0 > length is an error. Returns the output activations [nTok, hidden].
   */
  forward(x: Float32Array, nTok: number, pos0: number): Promise<Float32Array>;
  /**
   * Optional fused path: forward() of this (last local) range followed by `head` on the last `rows` rows in one device
   * submission, returning only the logits [rows, vocab] (the hidden states never leave the device). Returns null when the
   * executor / head pair can't do it (different devices or backends); the caller then runs forward() and head.logits().
   * Results are bit-identical to the two separate calls.
   */
  forwardWithHead?(x: Float32Array, nTok: number, pos0: number, head: HeadExecutor, rows: number): Promise<Float32Array> | null;
  /**
   * Optional: record the OUTPUT residual stream of these logical layers (those inside this executor's range; others are ignored)
   * at every forward() — the hidden states a hidden-state drafter (DFlash2, src/engine/dflash.ts) reads. Pass [] to switch it off.
   * A layer that ends a loop (looped models: the loop norm follows it) cannot be captured (throws). Ids are remembered, so a
   * capture set survives forward() calls; takeCapture() returns what the LAST forward() recorded (once).
   */
  setCapture?(layers: readonly number[]): void;
  takeCapture?(): Promise<CapturedLayers | null>;
  /**
   * Present on executors whose range holds the per-layer n-gram embedding layer (config.ple): the token ids of
   * positions pos0 .. pos0+ids.length-1, which forward() of those positions needs. Only ever called on the asking
   * device (token ids never leave it); a remote stage refuses ranges with that layer.
   */
  setTokenIds?(ids: ArrayLike<number>, pos0: number): void;
  /**
   * Drop KV entries at positions >= len. With DeltaNet layers this restores the recurrent state after
   * `len` tokens, which is possible for len = 0 (fresh state), len = length, and any len inside the most
   * recent forward() call when that call had at most ROLLBACK_WINDOW tokens (per-token snapshots);
   * anything else throws NonRestorableError (the caller then replays the committed history from 0).
   */
  truncate(len: number): void;
  /** Copy positions 0 .. length-1 out of the cache (f16 values widened to f32, exact). */
  exportKV(): Promise<KvSnapshot>;
  /** Replace the cache with a snapshot; values are rounded to f16 (RNE), a no-op for exportKV() output. */
  importKV(s: KvSnapshot): Promise<void>;
  dispose(): void;
}

export interface HeadExecutor {
  /** final RMSNorm + LM head for nTok rows -> logits [nTok, vocab]. */
  logits(x: Float32Array, nTok: number): Promise<Float32Array>;
  dispose(): void;
}

export type BackendKind = 'cpu' | 'webgpu' | 'native';
