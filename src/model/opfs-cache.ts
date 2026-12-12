/**
 * Browser shard cache on OPFS (Origin Private File System), content-addressed by shard SHA-256.
 * Nothing runs at import time. `openShardCache()` returns null when OPFS is unavailable (insecure
 * context, old browser), in which case `cachedPackageSource` just verifies and passes through.
 *
 * Files are named `<sha256>.nmw`; writes go through `createWritable()`, which commits atomically on
 * `close()` (a crash mid-write leaves no partial file under the final name).
 */
import { sha256Hex, type ModelManifest, type PackageSource } from './package.js';

export interface ShardCache {
  /** Verified bytes of the shard, or null when absent. A size or SHA-256 mismatch evicts the file and returns null. */
  get(sha: string, bytes: number, onEvict?: () => void): Promise<Uint8Array | null>;
  /** Store a shard. Returns false (and caches nothing) on quota exhaustion or any write failure. */
  put(sha: string, data: Uint8Array): Promise<boolean>;
  delete(sha: string): Promise<void>;
  list(): Promise<{ sha: string; bytes: number }[]>;
  clear(): Promise<void>;
  /** navigator.storage.estimate() (bytes used / quota for the whole origin), or null if unsupported. */
  usage(): Promise<{ usage: number; quota: number } | null>;
  /** navigator.storage.persist(): ask the browser not to evict the cache under storage pressure. */
  requestPersist(): Promise<boolean>;
}

const SHA_RE = /^[0-9a-f]{64}$/;
const EXT = '.nmw';

function checkSha(sha: string): string {
  if (!SHA_RE.test(sha)) throw new Error(`opfs-cache: bad sha256 "${sha}"`);
  return sha;
}

/** Fresh 0-offset buffer (tensor views need 64-byte alignment). */
function fresh(b: Uint8Array): Uint8Array {
  return b.byteOffset === 0 && b.byteLength === b.buffer.byteLength ? b : new Uint8Array(b);
}

export async function openShardCache(dirName = 'neuromesh-shards'): Promise<ShardCache | null> {
  let dir: FileSystemDirectoryHandle;
  try {
    const storage = typeof navigator !== 'undefined' ? navigator.storage : undefined;
    if (!storage || typeof storage.getDirectory !== 'function') return null;
    const root = await storage.getDirectory();
    dir = await root.getDirectoryHandle(dirName, { create: true });
  } catch {
    return null;
  }

  const del = async (sha: string): Promise<void> => {
    try {
      await dir.removeEntry(sha + EXT);
    } catch (e) {
      if ((e as DOMException)?.name !== 'NotFoundError') throw e;
    }
  };

  const cache: ShardCache = {
    async get(sha, bytes, onEvict) {
      checkSha(sha);
      let file: File;
      try {
        file = await (await dir.getFileHandle(sha + EXT)).getFile();
      } catch (e) {
        if ((e as DOMException)?.name === 'NotFoundError') return null;
        throw e;
      }
      if (file.size !== bytes) {
        await del(sha);
        onEvict?.();
        return null;
      }
      const data = new Uint8Array(await file.arrayBuffer()); // fresh ArrayBuffer, offset 0
      if ((await sha256Hex(data)) !== sha) {
        await del(sha); // corruption
        onEvict?.();
        return null;
      }
      return data;
    },
    async put(sha, data) {
      checkSha(sha);
      try {
        const fh = await dir.getFileHandle(sha + EXT, { create: true });
        const w = await fh.createWritable();
        try {
          await w.write(data as Uint8Array<ArrayBuffer>);
          await w.close(); // atomic commit
        } catch (e) {
          await w.abort().catch(() => {});
          throw e;
        }
        return true;
      } catch {
        // QuotaExceededError or any other failure: skip caching (the shard is still usable from memory)
        await del(sha).catch(() => {});
        return false;
      }
    },
    delete: (sha) => del(checkSha(sha)),
    async list() {
      const out: { sha: string; bytes: number }[] = [];
      for await (const [name, h] of dir as unknown as AsyncIterable<[string, FileSystemHandle]>) {
        if (h.kind !== 'file' || !name.endsWith(EXT)) continue;
        const sha = name.slice(0, -EXT.length);
        if (!SHA_RE.test(sha)) continue;
        out.push({ sha, bytes: (await (h as FileSystemFileHandle).getFile()).size });
      }
      return out;
    },
    async clear() {
      for (const { sha } of await cache.list()) await del(sha);
    },
    async usage() {
      try {
        const e = await navigator.storage.estimate();
        return { usage: e.usage ?? 0, quota: e.quota ?? 0 };
      } catch {
        return null;
      }
    },
    async requestPersist() {
      try {
        return (await navigator.storage.persist?.()) ?? false;
      } catch {
        return false;
      }
    },
  };
  return cache;
}

export interface CacheEvent {
  kind: 'hit' | 'miss' | 'store' | 'store-failed' | 'evict';
  shardId: string;
  bytes: number;
  ms: number;
}

export interface CacheStats {
  hits: number;
  misses: number;
  bytesFromCache: number;
  bytesFromNetwork: number;
}

/**
 * Wrap a PackageSource with the OPFS shard cache. Shard files named in the manifest are served from
 * the cache (verified) or fetched from `inner`, verified against the manifest SHA-256 (throws on
 * mismatch; bad data is never cached) and stored. Other files (manifest.json, tokenizer.json) pass
 * through to `inner` untouched. `cache` may be null (then it only verifies).
 *
 * Because every shard returned here is already SHA-256 verified, callers should pass
 * `loadShards(..., { verify: false })` to avoid hashing twice.
 * Returned buffers are fresh, 0-offset ArrayBuffers (64-byte tensor alignment holds).
 */
export function cachedPackageSource(
  inner: PackageSource,
  manifest: ModelManifest,
  cache: ShardCache | null,
  opts: { onEvent?: (e: CacheEvent) => void } = {},
): PackageSource & { stats: CacheStats } {
  const stats: CacheStats = { hits: 0, misses: 0, bytesFromCache: 0, bytesFromNetwork: 0 };
  const emit = (kind: CacheEvent['kind'], shardId: string, bytes: number, t0: number) =>
    opts.onEvent?.({ kind, shardId, bytes, ms: performance.now() - t0 });
  return {
    stats,
    // the n-gram table is read in verified pages straight from the inner source (never cached whole)
    ...(inner.readRange ? { readRange: (path: string, offset: number, length: number) => inner.readRange!(path, offset, length) } : {}),
    async readFile(path: string): Promise<Uint8Array> {
      const shard = manifest.shards.find((s) => s.file === path);
      if (!shard) return inner.readFile(path);
      if (cache) {
        const t0 = performance.now();
        let hit: Uint8Array | null = null;
        try {
          hit = await cache.get(shard.sha256, shard.bytes, () => emit('evict', shard.id, shard.bytes, t0));
        } catch {
          hit = null;
        }
        if (hit) {
          stats.hits++;
          stats.bytesFromCache += hit.byteLength;
          emit('hit', shard.id, hit.byteLength, t0);
          return hit;
        }
      }
      const t0 = performance.now();
      const data = fresh(await inner.readFile(path));
      if (data.byteLength !== shard.bytes) throw new Error(`package: shard ${shard.id} (${path}) has ${data.byteLength} bytes, manifest says ${shard.bytes}`);
      const h = await sha256Hex(data);
      if (h !== shard.sha256) throw new Error(`package: shard ${shard.id} (${path}) SHA-256 mismatch: got ${h}, expected ${shard.sha256}`);
      stats.misses++;
      stats.bytesFromNetwork += data.byteLength;
      emit('miss', shard.id, data.byteLength, t0);
      if (cache) {
        const t1 = performance.now();
        const ok = await cache.put(shard.sha256, data).catch(() => false);
        emit(ok ? 'store' : 'store-failed', shard.id, data.byteLength, t1);
      }
      return data;
    },
  };
}
