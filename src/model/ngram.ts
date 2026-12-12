/**
 * Per-layer n-gram embedding table (Qwen4 "PLE", see PleConfig in config.ts).
 *
 * The table is huge (Qwen4-35B-A3B: 160 M rows x 128 columns, ~11 GB at 4 bits) but every token reads only
 * (ngramSize-1)·headsPerNgram rows of it. It therefore never goes to the GPU and is never loaded whole: the asking
 * device reads the rows it needs on demand, from a local file (positional reads) or over HTTP Range requests.
 * Integrity: the table file is cut into pages of `pageBytes`; the package carries the SHA-256 of every page in a
 * side file (itself pinned by the manifest), and every page read is verified before a row of it is used.
 *
 * Row ids hash the token ids, so they reveal the text: they are computed and used only on the asking device.
 */
import { pleRowDim, type PleConfig, type WeightDType } from './config.js';
import { decodeRowInto, rowBytes } from './quant.js';
import { sha256Hex } from './package.js';

/** Random access to the rows of an n-gram table. */
export interface NgramTable {
  readonly rows: number;
  readonly dim: number;
  /** decode rows `ids` into [ids.length, dim] f32 */
  read(ids: ArrayLike<number>): Promise<Float32Array>;
  /** I/O counters (paged tables): rows decoded, pages fetched + verified, bytes fetched, cache hits */
  stats?(): { rows: number; pageReads: number; bytesRead: number; cacheHits: number; readMs: number };
}

/** Description of the table file in the package manifest. */
export interface NgramManifest {
  /** package-relative path of the table file: rows x dim in `dtype` (quant.ts row layout), no header */
  file: string;
  dtype: WeightDType;
  rows: number;
  dim: number;
  bytes: number;
  /** verification page size (bytes, multiple of 64) */
  pageBytes: number;
  /** package-relative path of the page digests: 32-byte SHA-256 of every page, in order */
  pagesFile: string;
  /** SHA-256 (hex) of the digest file */
  pagesSha256: string;
}

const MASK63 = (1n << 63n) - 1n;

/**
 * Row ids of the n-gram embedding for every position in [pos0, pos0 + n), given the token ids of positions 0 .. pos0+n-1
 * (`history`). Output: [n, heads] (heads = (ngramSize-1)·headsPerNgram, n-gram 2 first).
 */
export function ngramRowIds(p: PleConfig, history: ArrayLike<number>, pos0: number, n: number): Int32Array {
  const heads = (p.ngramSize - 1) * p.headsPerNgram;
  const mult = p.multipliers.map((m) => BigInt(m));
  const sizes = p.headVocabSizes.map((v) => BigInt(v));
  const eos = p.eosTokenId;
  const out = new Int32Array(n * heads);
  const prev = new Array<bigint>(p.ngramSize);
  for (let t = 0; t < n; t++) {
    const pos = pos0 + t;
    // prev(j): token pos-j, unless pos-j < 0 or an eos occurs in positions [pos-j, pos-1] (a new segment started)
    let blocked = false;
    for (let j = 0; j < p.ngramSize; j++) {
      if (j > 0) blocked = blocked || pos - j < 0 || history[pos - j] === eos;
      const tok = j === 0 ? history[pos] : blocked ? eos : history[pos - j];
      prev[j] = BigInt(tok) * mult[j];
    }
    for (let g = 2; g <= p.ngramSize; g++) {
      let mixed = prev[0];
      for (let j = 1; j < g; j++) mixed ^= prev[j];
      mixed &= MASK63; // the products stay below 2^63 by construction (multiplier < 2^63 / vocab)
      for (let k = 0; k < p.headsPerNgram; k++) {
        const h = (g - 2) * p.headsPerNgram + k;
        out[t * heads + h] = Number(mixed % sizes[h]) + p.headOffsets[h];
      }
    }
  }
  return out;
}

/** Look up the n-gram embeddings [n, embedDim] for positions [pos0, pos0+n). */
export async function ngramEmbeddings(p: PleConfig, table: NgramTable, history: ArrayLike<number>, pos0: number, n: number): Promise<Float32Array> {
  if (table.dim !== pleRowDim(p)) throw new Error(`n-gram table has ${table.dim} columns, config needs ${pleRowDim(p)}`);
  return table.read(ngramRowIds(p, history, pos0, n));
}

/** In-memory table (tests, tiny models). */
export function memoryNgramTable(data: Uint8Array, dtype: WeightDType, rows: number, dim: number): NgramTable {
  const rb = rowBytes(dtype, dim);
  if (data.byteLength !== rows * rb) throw new Error(`n-gram table: ${data.byteLength} bytes != ${rows} x ${rb}`);
  return {
    rows,
    dim,
    async read(ids) {
      const out = new Float32Array(ids.length * dim);
      for (let i = 0; i < ids.length; i++) {
        const r = ids[i];
        if (!Number.isInteger(r) || r < 0 || r >= rows) throw new Error(`n-gram row ${r} out of range`);
        decodeRowInto(data, dtype, dim, r * rb, out, i * dim);
      }
      return out;
    },
  };
}

/** Byte-range reader of one package file. */
export type RangeReader = (offset: number, length: number) => Promise<Uint8Array>;

export interface PagedTableOptions {
  /** verified pages kept in memory (default 2048 = 32 MiB at 16 KiB pages) */
  cachePages?: number;
}

/**
 * Table read page by page through `read`, each page checked against its SHA-256 before use. A small LRU keeps
 * recently used pages (frequent n-grams, the prompt during prefill).
 */
export function pagedNgramTable(desc: NgramManifest, digests: Uint8Array, read: RangeReader, opts: PagedTableOptions = {}): NgramTable {
  const rb = rowBytes(desc.dtype, desc.dim);
  if (desc.bytes !== desc.rows * rb) throw new Error(`n-gram table: ${desc.bytes} bytes != ${desc.rows} rows x ${rb}`);
  const P = desc.pageBytes;
  const nPages = Math.ceil(desc.bytes / P);
  if (digests.byteLength !== nPages * 32) throw new Error(`n-gram table: ${digests.byteLength / 32} page digests, expected ${nPages}`);
  const cap = Math.max(16, opts.cachePages ?? 2048);
  const cache = new Map<number, Promise<Uint8Array>>();
  const st = { rows: 0, pageReads: 0, bytesRead: 0, cacheHits: 0, readMs: 0 };
  const hex = (i: number) => {
    let s = '';
    for (let k = i * 32; k < i * 32 + 32; k++) s += digests[k].toString(16).padStart(2, '0');
    return s;
  };
  const page = (i: number): Promise<Uint8Array> => {
    const hit = cache.get(i);
    if (hit) {
      st.cacheHits++;
      cache.delete(i);
      cache.set(i, hit);
      return hit;
    }
    const off = i * P;
    const len = Math.min(P, desc.bytes - off);
    const pr = (async () => {
      const t0 = performance.now();
      const b = await read(off, len);
      st.readMs += performance.now() - t0;
      st.pageReads++;
      st.bytesRead += b.byteLength;
      if (b.byteLength !== len) throw new Error(`n-gram table: page ${i} has ${b.byteLength} bytes, expected ${len}`);
      const h = await sha256Hex(b);
      if (h !== hex(i)) throw new Error(`n-gram table: page ${i} SHA-256 mismatch`);
      return b;
    })();
    pr.catch(() => cache.delete(i));
    cache.set(i, pr);
    while (cache.size > cap) cache.delete(cache.keys().next().value!);
    return pr;
  };
  return {
    rows: desc.rows,
    dim: desc.dim,
    stats: () => ({ ...st, readMs: +st.readMs.toFixed(1) }),
    async read(ids) {
      st.rows += ids.length;
      const out = new Float32Array(ids.length * desc.dim);
      await Promise.all(
        Array.from(ids, async (r, i) => {
          if (!Number.isInteger(r) || r < 0 || r >= desc.rows) throw new Error(`n-gram row ${r} out of range`);
          const a = r * rb;
          const p0 = Math.floor(a / P);
          const p1 = Math.floor((a + rb - 1) / P);
          if (p0 === p1) {
            const pg = await page(p0);
            decodeRowInto(pg, desc.dtype, desc.dim, a - p0 * P, out, i * desc.dim);
          } else {
            // a row straddling two pages
            const [x, y] = await Promise.all([page(p0), page(p1)]);
            const tmp = new Uint8Array(rb);
            const head = (p0 + 1) * P - a;
            tmp.set(x.subarray(a - p0 * P), 0);
            tmp.set(y.subarray(0, rb - head), head);
            decodeRowInto(tmp, desc.dtype, desc.dim, 0, out, i * desc.dim);
          }
        }),
      );
      return out;
    },
  };
}
