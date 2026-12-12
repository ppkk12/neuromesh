/**
 * Parallel, memory-bounded shard loading.
 *
 * Shards are fetched in the order they are listed (the order the consumer will need them), at most `concurrency`
 * at a time, and verified, unpacked into `target` as each one completes. The consumer awaits `ready(id)` before
 * reading a shard's tensors and calls `release(id)` once it no longer needs the host copy (e.g. after the layer has
 * been uploaded to the GPU). Shards that are being fetched or are loaded but not yet released count against
 * `maxHeldBytes`; a new fetch starts only while that stays within the budget (one shard is always allowed, so a
 * shard larger than the budget still loads). Because fetches are issued in consumption order, the shard the consumer
 * waits for is always among the ones held, so the window can never deadlock.
 *
 * With `holdAll` nothing waits for release (a consumer that keeps every host copy, like the CPU reference).
 */
import type { ModelManifest, PackageSource, ManifestShard } from './package.js';
import { sha256Hex } from './package.js';
import { checkTensor, type WeightTensor } from './weights.js';

export interface ShardLoadProgress {
  /** shards loaded (fetched + verified) / total */
  loaded: number;
  total: number;
  loadedBytes: number;
  totalBytes: number;
  /** shards being fetched right now */
  active: number;
}

export interface ShardStreamOptions {
  /** SHA-256 check here (false when the source already verifies, e.g. the OPFS cache source). Default true. */
  verify?: boolean;
  /** parallel fetches (default 4) */
  concurrency?: number;
  /** budget for shards in flight + loaded but not released (default: 3 of the largest listed shards) */
  maxHeldBytes?: number;
  /** never wait for release() (the consumer keeps every shard) */
  holdAll?: boolean;
  onProgress?: (p: ShardLoadProgress) => void;
  /** called with each verified shard (bytes, before unpacking) */
  onShard?: (s: ManifestShard, data: Uint8Array) => void;
}

interface Slot {
  s: ManifestShard;
  promise: Promise<void>;
  resolve: () => void;
  reject: (e: unknown) => void;
  state: 'queued' | 'fetching' | 'loaded' | 'released' | 'failed';
}

export class ShardStream {
  private readonly slots = new Map<string, Slot>();
  private readonly order: Slot[] = [];
  private next = 0;
  private active = 0;
  private held = 0;
  private loaded = 0;
  private loadedBytes = 0;
  private readonly totalBytes: number;
  private readonly concurrency: number;
  private readonly maxHeld: number;
  private failure: unknown = null;
  private readonly done: Promise<void>;

  constructor(
    private readonly source: PackageSource,
    private readonly manifest: ModelManifest,
    ids: readonly string[],
    private readonly target: Map<string, WeightTensor>,
    private readonly opts: ShardStreamOptions = {},
  ) {
    for (const id of ids) {
      if (this.slots.has(id)) continue;
      const s = manifest.shards.find((x) => x.id === id);
      if (!s) throw new Error(`package: unknown shard "${id}"`);
      let resolve!: () => void;
      let reject!: (e: unknown) => void;
      const promise = new Promise<void>((res, rej) => {
        resolve = res;
        reject = rej;
      });
      promise.catch(() => {}); // observed through ready() / all()
      const slot: Slot = { s, promise, resolve, reject, state: 'queued' };
      this.slots.set(id, slot);
      this.order.push(slot);
    }
    this.totalBytes = this.order.reduce((a, x) => a + x.s.bytes, 0);
    this.concurrency = Math.max(1, opts.concurrency ?? 4);
    const largest = this.order.reduce((a, x) => Math.max(a, x.s.bytes), 0);
    this.maxHeld = opts.maxHeldBytes ?? 3 * largest;
    this.done = Promise.all(this.order.map((x) => x.promise)).then(() => undefined);
    this.done.catch(() => {});
    this.report();
    this.pump();
  }

  /** Resolves once the shard's tensors are in the target map (rejects if it, or an earlier failure, failed). */
  ready(id: string): Promise<void> {
    const slot = this.slots.get(id);
    if (!slot) return Promise.reject(new Error(`shard-stream: "${id}" is not part of this load`));
    return slot.promise;
  }

  /** Whether `id` is loaded through this stream. */
  has(id: string): boolean {
    return this.slots.has(id);
  }

  /** The consumer is done with the host copy of this shard: its bytes leave the budget. */
  release(id: string): void {
    const slot = this.slots.get(id);
    if (!slot || slot.state !== 'loaded') return;
    slot.state = 'released';
    if (!this.opts.holdAll) this.held -= slot.s.bytes;
    this.pump();
  }

  /** Every shard loaded (rejects with the first failure). */
  all(): Promise<void> {
    return this.done;
  }

  /** Stop issuing fetches; pending ready() calls reject with `e`. */
  abort(e: unknown = new Error('shard-stream: aborted')): void {
    if (this.failure) return;
    this.failure = e;
    for (const slot of this.order) if (slot.state === 'queued' || slot.state === 'fetching') slot.reject(e);
  }

  private report(): void {
    this.opts.onProgress?.({ loaded: this.loaded, total: this.order.length, loadedBytes: this.loadedBytes, totalBytes: this.totalBytes, active: this.active });
  }

  private pump(): void {
    while (!this.failure && this.next < this.order.length && this.active < this.concurrency) {
      const slot = this.order[this.next];
      // the budget: always allow one held shard, otherwise stay within maxHeld
      if (!this.opts.holdAll && this.held > 0 && this.held + slot.s.bytes > this.maxHeld) break;
      this.next++;
      this.active++;
      if (!this.opts.holdAll) this.held += slot.s.bytes;
      slot.state = 'fetching';
      void this.fetch(slot);
    }
    this.report();
  }

  private async fetch(slot: Slot): Promise<void> {
    const s = slot.s;
    try {
      const data = await this.source.readFile(s.file);
      if (this.failure) throw this.failure;
      if (data.byteLength !== s.bytes) throw new Error(`package: shard ${s.id} (${s.file}) has ${data.byteLength} bytes, manifest says ${s.bytes}`);
      if (this.opts.verify ?? true) {
        const h = await sha256Hex(data);
        if (h !== s.sha256) throw new Error(`package: shard ${s.id} (${s.file}) SHA-256 mismatch: got ${h}, expected ${s.sha256}`);
      }
      for (const t of s.tensors) {
        const wt: WeightTensor = { name: t.name, dtype: t.dtype, shape: [...t.shape], data: data.subarray(t.offset, t.offset + t.bytes) };
        checkTensor(this.manifest.config, wt);
        this.target.set(t.name, wt);
      }
      this.opts.onShard?.(s, data);
      slot.state = 'loaded';
      this.loaded++;
      this.loadedBytes += s.bytes;
      this.active--;
      slot.resolve();
    } catch (e) {
      slot.state = 'failed';
      this.active--;
      if (!this.opts.holdAll) this.held -= s.bytes;
      // later shards are not worth loading after a failure: everything still pending fails with it
      this.abort(e);
      slot.reject(e);
    }
    this.pump();
  }
}

/** Load every listed shard with parallel fetches into a fresh tensor map (keeps all host copies). */
export async function loadShardsParallel(
  source: PackageSource,
  manifest: ModelManifest,
  ids: readonly string[],
  target: Map<string, WeightTensor>,
  opts: Omit<ShardStreamOptions, 'holdAll'> = {},
): Promise<void> {
  await new ShardStream(source, manifest, ids, target, { ...opts, holdAll: true }).all();
}
