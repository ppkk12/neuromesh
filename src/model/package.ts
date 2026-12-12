/**
 * NeuroMesh model package: `manifest.json` + one shard file per pipeline unit, so a node fetches
 * only the layers it was assigned.
 *
 *   <dir>/manifest.json
 *   <dir>/embed.nmw        embed                      (kind "embed")
 *   <dir>/layer-000.nmw    layers.0.*                 (kind "layer", one file per PHYSICAL layer; a looped model re-runs them)
 *   ...
 *   <dir>/head.nmw         final_norm [+ lm_head if untied]   (kind "head")
 *   <dir>/tokenizer.json   (optional, copied from the source checkpoint)
 *
 * Shard file format: the raw tensor bytes (canonical layouts from quant.ts, matrices [out, in]
 * row-major, norm vectors f32) concatenated in manifest order; every tensor starts at a 64-byte
 * aligned offset (zero padding in between, none after the last tensor). Everything needed to
 * interpret the bytes (name, dtype, shape, offset, bytes) is in the manifest, so shard files carry
 * no header and can be uploaded to a GPU buffer or cached (OPFS) verbatim. Each shard has a SHA-256
 * of the whole file; `loadShards` verifies it with WebCrypto (`globalThis.crypto.subtle`), or a pure-JS SHA-256 when that is unavailable.
 *
 * Tied embeddings: the LM head *is* `embed`, so a node that runs the head of a tied model also needs
 * the embed shard (`shardIdsFor` adds it).
 *
 * The reading side (`readManifest`, `loadShards`, `httpSource`) is browser-compatible. The writer
 * (`PackageWriter`, `writePackage`) and `fsSource` are Node-only and load node:fs / node:crypto via
 * dynamic import. The writer streams: tensors may arrive in any order and as chunk iterators, each
 * goes straight into its shard file and an incremental SHA-256 (node:crypto, same digest as
 * WebCrypto), so a package can be written without ever holding the full model in memory.
 */
import { expectedShape, headTensorNames, isF32Tensor, layerTensorNames, numPhysicalLayers, physicalLayersOf, pleRowDim, TensorNames, validateConfig, type ModelConfig, type WeightDType } from './config.js';
import { tensorBytes } from './quant.js';
import { sha256HexJs } from './sha256.js';
import { checkTensor, type ModelWeights, type WeightTensor } from './weights.js';
import type { LayerRange } from '../core/executor.js';
import { memoryNgramTable, pagedNgramTable, type NgramManifest, type NgramTable } from './ngram.js';

export const PACKAGE_FORMAT = 'neuromesh-model';
export const PACKAGE_VERSION = 1;
export const MANIFEST_FILE = 'manifest.json';
/** Alignment of every tensor inside a shard file. */
export const SHARD_ALIGN = 64;

export type ShardKind = 'embed' | 'layer' | 'head';

export interface ManifestTensor {
  name: string;
  dtype: WeightDType;
  shape: number[];
  /** byte offset inside the shard file (multiple of SHARD_ALIGN) */
  offset: number;
  bytes: number;
}

export interface ManifestShard {
  /** "embed" | "layer.<i>" | "head" */
  id: string;
  file: string;
  kind: ShardKind;
  layer?: number;
  /** shard file size */
  bytes: number;
  /** lowercase hex SHA-256 of the shard file */
  sha256: string;
  tensors: ManifestTensor[];
}

export interface ModelManifest {
  format: typeof PACKAGE_FORMAT;
  version: typeof PACKAGE_VERSION;
  modelId: string;
  config: ModelConfig;
  /** package-relative path of the HF tokenizer.json, if bundled */
  tokenizer?: string;
  /** package-relative path of tokenizer_config.json (chat template etc.), if bundled */
  tokenizerConfig?: string;
  /** sum of shard bytes (the n-gram table is not counted: it is read on demand, never loaded) */
  totalBytes: number;
  shards: ManifestShard[];
  /** n-gram embedding table of config.ple (required when config.ple is set) */
  ngram?: NgramManifest;
}

/** Where package files come from (local dir, HTTP, later OPFS). Paths are package-relative. */
export interface PackageSource {
  readFile(path: string): Promise<Uint8Array>;
  /** bytes [offset, offset+length) of a file (random access; needed for the n-gram table) */
  readRange?(path: string, offset: number, length: number): Promise<Uint8Array>;
}

// ------------------------------------------------------------------ naming helpers

export function layerShardId(i: number): string {
  return `layer.${i}`;
}

export function shardFileName(kind: ShardKind, layer?: number): string {
  if (kind === 'layer') return `layer-${String(layer).padStart(3, '0')}.nmw`;
  return `${kind}.nmw`;
}

/** Shard a canonical tensor belongs to. */
export function shardOfTensor(name: string): { id: string; kind: ShardKind; layer?: number } {
  if (name === TensorNames.embed) return { id: 'embed', kind: 'embed' };
  if (name === TensorNames.finalNorm || name === TensorNames.lmHead || name.startsWith('hc_mix.')) return { id: 'head', kind: 'head' };
  const m = /^layers\.(\d+)\./.exec(name);
  if (!m) throw new Error(`package: tensor ${name} has no shard`);
  const layer = Number(m[1]);
  return { id: layerShardId(layer), kind: 'layer', layer };
}

/** Canonical tensor names a shard must contain. */
export function shardTensorNames(cfg: ModelConfig, s: { kind: ShardKind; layer?: number }): string[] {
  if (s.kind === 'embed') return [TensorNames.embed];
  if (s.kind === 'head') return headTensorNames(cfg);
  return layerTensorNames(cfg, s.layer!);
}

const SAFE_PATH = /^[A-Za-z0-9_][A-Za-z0-9._-]*(\/[A-Za-z0-9_][A-Za-z0-9._-]*)*$/;

/** Reject absolute paths, `..`, backslashes etc. (a manifest is untrusted input). */
export function checkPackagePath(p: string): string {
  if (typeof p !== 'string' || !SAFE_PATH.test(p) || p.split('/').includes('..')) throw new Error(`package: unsafe path "${p}"`);
  return p;
}

/** Which SHA-256 implementation `sha256Hex` uses right now: WebCrypto when `crypto.subtle` exists, else pure JS. */
export function sha256Backend(): 'webcrypto' | 'js' {
  return globalThis.crypto?.subtle ? 'webcrypto' : 'js';
}

/**
 * Lowercase-hex SHA-256. Uses WebCrypto when available; in insecure-context browsers (no
 * `crypto.subtle`, e.g. http://<LAN-IP>) it falls back to the pure-JS implementation (slower, same digest).
 */
export async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const subtle = globalThis.crypto?.subtle;
  if (!subtle) return sha256HexJs(bytes);
  const d = new Uint8Array(await subtle.digest('SHA-256', bytes as Uint8Array<ArrayBuffer>));
  let s = '';
  for (const b of d) s += b.toString(16).padStart(2, '0');
  return s;
}

// ------------------------------------------------------------------ sources

/** Node-only: package directory on the local file system. */
export function fsSource(dir: string): PackageSource {
  const handles = new Map<string, Promise<import('node:fs/promises').FileHandle>>();
  return {
    async readFile(path: string): Promise<Uint8Array> {
      const [{ readFile }, { join }] = await Promise.all([import('node:fs/promises'), import('node:path')]);
      const b = await readFile(join(dir, checkPackagePath(path)));
      // fresh, 0-offset buffer so tensor subarrays at 64-byte offsets are aligned for typed views
      return b.byteOffset === 0 && b.byteLength === b.buffer.byteLength ? new Uint8Array(b.buffer, 0, b.byteLength) : new Uint8Array(b);
    },
    async readRange(path: string, offset: number, length: number): Promise<Uint8Array> {
      // random reads (n-gram table rows, a few per token): one handle per file, kept open
      let h = handles.get(path);
      if (!h) {
        h = Promise.all([import('node:fs/promises'), import('node:path')]).then(([{ open }, { join }]) => open(join(dir, checkPackagePath(path)), 'r'));
        h.catch(() => handles.delete(path));
        handles.set(path, h);
      }
      const fh = await h;
      const out = new Uint8Array(length);
      let got = 0;
      while (got < length) {
        const { bytesRead } = await fh.read(out, got, length - got, offset + got);
        if (bytesRead === 0) throw new Error(`package: ${path} ends before byte ${offset + length}`);
        got += bytesRead;
      }
      return out;
    },
  };
}

/** Package served over HTTP(S) (static server, CDN). `baseUrl` is the package directory URL. */
/**
 * fetch with retries on network-level failures only (connection reset / refused, socket closed by the server):
 * fetch rejects with a TypeError for those; HTTP error statuses are returned and never retried. GETs are idempotent.
 */
async function fetchRetry(url: URL, init: RequestInit | undefined, tries = 4): Promise<Response> {
  for (let i = 1; ; i++) {
    try {
      // no Referer: Hugging Face rejects a *.workers.dev Referer (404, no CORS headers); the page meta also sets it
      return await fetch(url, { referrerPolicy: 'no-referrer', ...init });
    } catch (e) {
      if (init?.signal?.aborted || !(e instanceof TypeError)) throw e;
      const cause = (e as { cause?: { code?: string; message?: string } }).cause;
      const why = cause ? `${e.message} (${cause.code ?? cause.message ?? String(cause)})` : e.message;
      if (i >= tries) throw new Error(`package: GET ${url} failed ${tries} times: ${why}`);
      await new Promise((r) => setTimeout(r, 250 * 2 ** i));
    }
  }
}

export function httpSource(baseUrl: string | URL, init?: RequestInit): PackageSource {
  const base = new URL(String(baseUrl));
  if (!base.pathname.endsWith('/')) base.pathname += '/';
  return {
    async readFile(path: string): Promise<Uint8Array> {
      const url = new URL(checkPackagePath(path), base);
      const res = await fetchRetry(url, init);
      if (!res.ok) throw new Error(`package: GET ${url} -> ${res.status} ${res.statusText}`);
      return new Uint8Array(await res.arrayBuffer());
    },
    async readRange(path: string, offset: number, length: number): Promise<Uint8Array> {
      const url = new URL(checkPackagePath(path), base);
      const headers = new Headers(init?.headers);
      headers.set('Range', `bytes=${offset}-${offset + length - 1}`);
      const res = await fetchRetry(url, { ...init, headers });
      // 206 = the server honoured the range; a 200 would be the whole (multi-GB) file
      if (res.status !== 206) throw new Error(`package: GET ${url} (Range) -> ${res.status} ${res.statusText}, expected 206 Partial Content`);
      const b = new Uint8Array(await res.arrayBuffer());
      if (b.byteLength !== length) throw new Error(`package: GET ${url} (Range) returned ${b.byteLength} bytes, expected ${length}`);
      return b;
    },
  };
}

// ------------------------------------------------------------------ reading

function fail(m: string): never {
  throw new Error(`package manifest: ${m}`);
}

/** Validate a parsed manifest object (structure, alignment, sizes, completeness). */
export function validateManifest(m: ModelManifest): ModelManifest {
  if (!m || typeof m !== 'object') fail('not an object');
  if (m.format !== PACKAGE_FORMAT) fail(`format "${String(m.format)}" != "${PACKAGE_FORMAT}"`);
  if (m.version !== PACKAGE_VERSION) fail(`unsupported version ${String(m.version)}`);
  if (typeof m.modelId !== 'string' || !m.modelId) fail('missing modelId');
  validateConfig(m.config);
  if (m.tokenizer !== undefined) checkPackagePath(m.tokenizer);
  if (m.tokenizerConfig !== undefined) checkPackagePath(m.tokenizerConfig);
  if (!Array.isArray(m.shards)) fail('missing shards');
  const ids = new Set<string>();
  let total = 0;
  for (const s of m.shards) {
    if (ids.has(s.id)) fail(`duplicate shard ${s.id}`);
    ids.add(s.id);
    checkPackagePath(s.file);
    if (!Number.isSafeInteger(s.bytes) || s.bytes < 0) fail(`shard ${s.id}: bad byte size`);
    if (!/^[0-9a-f]{64}$/.test(s.sha256)) fail(`shard ${s.id}: bad sha256`);
    const want = s.kind === 'layer' ? layerShardId(s.layer ?? -1) : s.kind;
    if (s.id !== want) fail(`shard ${s.id}: id does not match kind ${s.kind}`);
    // shards are per PHYSICAL layer (a looped model stores `loop.physicalLayers` blocks, run numLoops times)
    if (s.kind === 'layer' && (!Number.isInteger(s.layer) || s.layer! < 0 || s.layer! >= numPhysicalLayers(m.config))) fail(`shard ${s.id}: bad layer`);
    const names = new Set(s.tensors.map((t) => t.name));
    const need = shardTensorNames(m.config, s);
    if (names.size !== s.tensors.length || need.length !== names.size || need.some((n) => !names.has(n)))
      fail(`shard ${s.id}: tensors [${[...names]}] != expected [${need}]`);
    for (const t of s.tensors) {
      const exp = expectedShape(m.config, t.name);
      if (exp.length !== t.shape.length || exp.some((v, i) => v !== t.shape[i])) fail(`${t.name}: shape [${t.shape}] != [${exp}]`);
      if ((exp.length === 1 || isF32Tensor(t.name)) && t.dtype !== 'f32') fail(`${t.name}: dtype ${t.dtype} must be f32`);
      if (!Number.isSafeInteger(t.offset) || t.offset < 0 || !Number.isSafeInteger(t.bytes) || t.bytes < 0) fail(`${t.name}: bad offset/bytes`);
      if (t.offset % SHARD_ALIGN !== 0) fail(`${t.name}: offset ${t.offset} not ${SHARD_ALIGN}-aligned`);
      if (t.bytes !== tensorBytes(t.dtype, t.shape)) fail(`${t.name}: bytes ${t.bytes} != ${tensorBytes(t.dtype, t.shape)}`);
      if (t.offset + t.bytes > s.bytes) fail(`${t.name}: extends beyond shard ${s.id}`);
    }
    total += s.bytes;
  }
  for (let i = 0; i < numPhysicalLayers(m.config); i++) if (!ids.has(layerShardId(i))) fail(`missing shard ${layerShardId(i)}`);
  if (m.config.ple) {
    const g = m.ngram;
    if (!g || typeof g !== 'object') fail('config.ple needs an ngram table');
    checkPackagePath(g.file);
    checkPackagePath(g.pagesFile);
    if (!['f32', 'f16', 'bf16', 'q8_0', 'q4_0'].includes(g.dtype)) fail(`ngram: dtype ${String(g.dtype)}`);
    if (g.rows !== m.config.ple.tableRows) fail(`ngram: ${g.rows} rows, config says ${m.config.ple.tableRows}`);
    if (g.dim !== pleRowDim(m.config.ple)) fail(`ngram: ${g.dim} columns, config needs ${pleRowDim(m.config.ple)}`);
    if (!Number.isSafeInteger(g.bytes) || g.bytes !== tensorBytes(g.dtype, [g.rows, g.dim])) fail('ngram: bad byte size');
    if (!Number.isInteger(g.pageBytes) || g.pageBytes < 1024 || g.pageBytes > 1 << 24 || g.pageBytes % 64 !== 0) fail('ngram: bad pageBytes');
    if (!/^[0-9a-f]{64}$/.test(g.pagesSha256)) fail('ngram: bad pagesSha256');
  } else if (m.ngram !== undefined) fail('ngram table without config.ple');
  if (!ids.has('embed') || !ids.has('head')) fail('missing embed/head shard');
  if (m.totalBytes !== total) fail(`totalBytes ${m.totalBytes} != sum of shards ${total}`);
  return m;
}

export async function readManifest(source: PackageSource): Promise<ModelManifest> {
  const raw = await source.readFile(MANIFEST_FILE);
  let m: ModelManifest;
  try {
    m = JSON.parse(new TextDecoder().decode(raw)) as ModelManifest;
  } catch (e) {
    throw new Error(`package manifest: invalid JSON (${(e as Error).message})`);
  }
  return validateManifest(m);
}

export interface SelectShards {
  embed?: boolean;
  /** final norm + LM head (adds "embed" too when the embedding is tied) */
  head?: boolean;
  layers?: LayerRange;
}

/**
 * Shard ids a node needs, in package order (embed, layers ascending, head). `layers` is a LOGICAL range; for a looped model
 * the ids are the distinct physical layers it touches (a stage holding layers l and l + physicalLayers loads that shard once).
 */
export function shardIdsFor(manifest: ModelManifest, sel: SelectShards): string[] {
  const ids: string[] = [];
  if (sel.embed || (sel.head && manifest.config.tieWordEmbeddings)) ids.push('embed');
  if (sel.layers) {
    const { start, end } = sel.layers;
    if (start < 0 || end > manifest.config.numLayers || start > end) throw new Error(`shardIdsFor: bad layer range [${start}, ${end})`);
    for (const i of physicalLayersOf(manifest.config, start, end).sort((a, b) => a - b)) ids.push(layerShardId(i));
  }
  if (sel.head) ids.push('head');
  return ids;
}

export interface LoadShardsOptions {
  /** verify SHA-256 of every shard (default true) */
  verify?: boolean;
  /** verified n-gram table pages kept in memory (default 2048) */
  ngramCachePages?: number;
  /** called after each shard is fetched (and verified) */
  onShard?: (shard: ManifestShard, bytes: Uint8Array) => void;
}

/**
 * Fetch the given shards and return a (partial) ModelWeights holding only their tensors.
 * Tensor data are zero-copy views into the shard buffers (64-byte aligned).
 */
export async function loadShards(source: PackageSource, manifest: ModelManifest, shardIds: string[], opts: LoadShardsOptions = {}): Promise<ModelWeights> {
  const verify = opts.verify ?? true;
  const tensors = new Map<string, WeightTensor>();
  for (const id of new Set(shardIds)) {
    const s = manifest.shards.find((x) => x.id === id);
    if (!s) throw new Error(`package: unknown shard "${id}"`);
    const data = await source.readFile(s.file);
    if (data.byteLength !== s.bytes) throw new Error(`package: shard ${id} (${s.file}) has ${data.byteLength} bytes, manifest says ${s.bytes}`);
    if (verify) {
      const h = await sha256Hex(data);
      if (h !== s.sha256) throw new Error(`package: shard ${id} (${s.file}) SHA-256 mismatch: got ${h}, expected ${s.sha256}`);
    }
    for (const t of s.tensors) {
      const wt: WeightTensor = { name: t.name, dtype: t.dtype, shape: [...t.shape], data: data.subarray(t.offset, t.offset + t.bytes) };
      checkTensor(manifest.config, wt);
      tensors.set(t.name, wt);
    }
    opts.onShard?.(s, data);
  }
  const w: ModelWeights = { config: manifest.config, tensors };
  const ple = manifest.config.ple;
  if (ple && tensors.has(TensorNames.pleKey(ple.layer))) w.ngram = await openNgramTable(source, manifest, opts);
  return w;
}

/**
 * Open the package's n-gram table for on-demand reads (the PLE layer's device only). The page digests are
 * fetched and checked against the manifest; table pages are verified as they are read.
 */
export async function openNgramTable(source: PackageSource, manifest: ModelManifest, opts: { ngramCachePages?: number } = {}): Promise<NgramTable> {
  const g = manifest.ngram;
  if (!g) throw new Error('package: no n-gram table');
  const digests = await source.readFile(g.pagesFile);
  const h = await sha256Hex(digests);
  if (h !== g.pagesSha256) throw new Error(`package: ${g.pagesFile} SHA-256 mismatch`);
  const readRange = source.readRange?.bind(source);
  if (!readRange) {
    // a source without random access: only acceptable for small tables (tests); verify the whole file through the pages
    if (g.bytes > 256 << 20) throw new Error('package: this source cannot read byte ranges, which the n-gram table needs');
    const all = await source.readFile(g.file);
    if (all.byteLength !== g.bytes) throw new Error(`package: ${g.file} has ${all.byteLength} bytes, manifest says ${g.bytes}`);
    const nPages = Math.ceil(g.bytes / g.pageBytes);
    if (digests.byteLength !== nPages * 32) throw new Error(`package: ${g.pagesFile} has ${digests.byteLength / 32} digests, expected ${nPages}`);
    for (let i = 0; i < nPages; i++) {
      const d = await sha256Hex(all.subarray(i * g.pageBytes, Math.min(g.bytes, (i + 1) * g.pageBytes)));
      let want = '';
      for (let k = i * 32; k < i * 32 + 32; k++) want += digests[k].toString(16).padStart(2, '0');
      if (d !== want) throw new Error(`package: ${g.file} page ${i} SHA-256 mismatch`);
    }
    return memoryNgramTable(all, g.dtype, g.rows, g.dim);
  }
  return pagedNgramTable(g, digests, (o, l) => readRange(g.file, o, l), { cachePages: opts.ngramCachePages });
}

// ------------------------------------------------------------------ writing (Node-only)

export interface PackageTensorInput {
  name: string;
  dtype: WeightDType;
  shape: number[];
  /** whole tensor bytes, or a stream of consecutive chunks totalling tensorBytes(dtype, shape) */
  data: Uint8Array | AsyncIterable<Uint8Array> | Iterable<Uint8Array>;
}

export interface WritePackageOptions {
  modelId: string;
  /** local path of a tokenizer.json to copy into the package */
  tokenizerFile?: string;
  /** local path of a tokenizer_config.json to copy into the package */
  tokenizerConfigFile?: string;
}

interface ShardState {
  id: string;
  kind: ShardKind;
  layer?: number;
  file: string;
  fh: import('node:fs/promises').FileHandle;
  hash: import('node:crypto').Hash;
  pos: number;
  tensors: ManifestTensor[];
}

type NodeMods = {
  fs: typeof import('node:fs/promises');
  path: typeof import('node:path');
  crypto: typeof import('node:crypto');
};

/** Streaming package writer: add tensors in any order, then `finish()` writes manifest.json. */
export class PackageWriter {
  private readonly shards = new Map<string, ShardState>();
  private readonly seen = new Set<string>();
  private finished = false;
  private ngram?: NgramManifest;

  private constructor(
    readonly dir: string,
    readonly config: ModelConfig,
    private readonly opts: WritePackageOptions,
    private readonly m: NodeMods,
  ) {}

  static async create(dir: string, config: ModelConfig, opts: WritePackageOptions): Promise<PackageWriter> {
    validateConfig(config);
    const [fs, path, crypto] = await Promise.all([import('node:fs/promises'), import('node:path'), import('node:crypto')]);
    await fs.mkdir(dir, { recursive: true });
    return new PackageWriter(dir, config, opts, { fs, path, crypto });
  }

  private async shard(name: string): Promise<ShardState> {
    const where = shardOfTensor(name);
    let s = this.shards.get(where.id);
    if (!s) {
      const file = shardFileName(where.kind, where.layer);
      const fh = await this.m.fs.open(this.m.path.join(this.dir, file), 'w');
      s = { ...where, file, fh, hash: this.m.crypto.createHash('sha256'), pos: 0, tensors: [] };
      this.shards.set(where.id, s);
    }
    return s;
  }

  private async write(s: ShardState, b: Uint8Array): Promise<void> {
    let done = 0;
    while (done < b.byteLength) {
      const { bytesWritten } = await s.fh.write(b, done, b.byteLength - done, s.pos + done);
      done += bytesWritten;
    }
    s.hash.update(b);
    s.pos += b.byteLength;
  }

  /** Append one tensor to its shard. Validates name, shape (vs config), dtype and byte count. */
  async add(t: PackageTensorInput): Promise<void> {
    if (this.finished) throw new Error('PackageWriter: already finished');
    if (this.seen.has(t.name)) throw new Error(`PackageWriter: duplicate tensor ${t.name}`);
    const exp = expectedShape(this.config, t.name);
    if (exp.length !== t.shape.length || exp.some((v, i) => v !== t.shape[i]))
      throw new Error(`PackageWriter: ${t.name} shape [${t.shape}] != expected [${exp}]`);
    if ((exp.length === 1 || isF32Tensor(t.name)) && t.dtype !== 'f32') throw new Error(`PackageWriter: ${t.name} must be f32`);
    if (t.name === TensorNames.lmHead && this.config.tieWordEmbeddings) throw new Error('PackageWriter: lm_head given for a tied model');
    this.seen.add(t.name);
    const nb = tensorBytes(t.dtype, t.shape);
    const s = await this.shard(t.name);
    const offset = Math.ceil(s.pos / SHARD_ALIGN) * SHARD_ALIGN;
    if (offset > s.pos) await this.write(s, new Uint8Array(offset - s.pos));
    let n = 0;
    const chunks = t.data instanceof Uint8Array ? [t.data] : t.data;
    for await (const c of chunks) {
      n += c.byteLength;
      if (n > nb) throw new Error(`PackageWriter: ${t.name} data exceeds ${nb} bytes`);
      await this.write(s, c);
    }
    if (n !== nb) throw new Error(`PackageWriter: ${t.name} has ${n} bytes, expected ${nb}`);
    s.tensors.push({ name: t.name, dtype: t.dtype, shape: [...t.shape], offset, bytes: nb });
  }

  /**
   * Write the n-gram table of config.ple (`ngram.bin`, rows x dim in `dtype`, streamed in row order) and the SHA-256
   * of every `pageBytes` page (`ngram.pages`).
   */
  async addNgramTable(dtype: WeightDType, chunks: AsyncIterable<Uint8Array> | Iterable<Uint8Array>, pageBytes = 16384): Promise<void> {
    const ple = this.config.ple;
    if (!ple) throw new Error('PackageWriter: n-gram table for a model without config.ple');
    if (this.ngram) throw new Error('PackageWriter: duplicate n-gram table');
    if (pageBytes % 64 !== 0 || pageBytes < 1024) throw new Error('PackageWriter: bad pageBytes');
    const { fs, path, crypto } = this.m;
    const dim = pleRowDim(ple);
    const bytes = tensorBytes(dtype, [ple.tableRows, dim]);
    const fh = await fs.open(path.join(this.dir, 'ngram.bin'), 'w');
    const digests: Buffer[] = [];
    let page = crypto.createHash('sha256');
    let inPage = 0;
    let pos = 0;
    try {
      for await (const c of chunks) {
        if (pos + c.byteLength > bytes) throw new Error(`PackageWriter: n-gram table exceeds ${bytes} bytes`);
        let done = 0;
        while (done < c.byteLength) {
          const { bytesWritten } = await fh.write(c, done, c.byteLength - done, pos + done);
          done += bytesWritten;
        }
        pos += c.byteLength;
        let o = 0;
        while (o < c.byteLength) {
          const take = Math.min(pageBytes - inPage, c.byteLength - o);
          page.update(c.subarray(o, o + take));
          inPage += take;
          o += take;
          if (inPage === pageBytes) {
            digests.push(page.digest());
            page = crypto.createHash('sha256');
            inPage = 0;
          }
        }
      }
    } finally {
      await fh.close();
    }
    if (pos !== bytes) throw new Error(`PackageWriter: n-gram table has ${pos} bytes, expected ${bytes}`);
    if (inPage > 0) digests.push(page.digest());
    const pages = Buffer.concat(digests);
    await fs.writeFile(path.join(this.dir, 'ngram.pages'), pages);
    this.ngram = {
      file: 'ngram.bin',
      dtype,
      rows: ple.tableRows,
      dim,
      bytes,
      pageBytes,
      pagesFile: 'ngram.pages',
      pagesSha256: crypto.createHash('sha256').update(pages).digest('hex'),
    };
  }

  /** Close shard files, check completeness, copy tokenizer files and write manifest.json. */
  async finish(): Promise<ModelManifest> {
    if (this.finished) throw new Error('PackageWriter: already finished');
    this.finished = true;
    const { fs, path } = this.m;
    const c = this.config;
    const order = ['embed', ...Array.from({ length: numPhysicalLayers(c) }, (_, i) => layerShardId(i)), 'head'];
    const shards: ManifestShard[] = [];
    try {
      for (const id of order) {
        const s = this.shards.get(id);
        if (!s) throw new Error(`PackageWriter: no tensors for shard ${id}`);
        const need = shardTensorNames(c, s);
        const missing = need.filter((n) => !s.tensors.some((t) => t.name === n));
        if (missing.length) throw new Error(`PackageWriter: shard ${id} is missing ${missing.join(', ')}`);
        const sh: ManifestShard = { id, file: s.file, kind: s.kind, bytes: s.pos, sha256: s.hash.digest('hex'), tensors: s.tensors };
        if (s.kind === 'layer') sh.layer = s.layer;
        shards.push(sh);
      }
    } finally {
      await this.close();
    }
    const manifest: ModelManifest = {
      format: PACKAGE_FORMAT,
      version: PACKAGE_VERSION,
      modelId: this.opts.modelId,
      config: c,
      totalBytes: shards.reduce((a, s) => a + s.bytes, 0),
      shards,
      ...(this.ngram ? { ngram: this.ngram } : {}),
    };
    if (this.opts.tokenizerFile) {
      await fs.copyFile(this.opts.tokenizerFile, path.join(this.dir, 'tokenizer.json'));
      manifest.tokenizer = 'tokenizer.json';
    }
    if (this.opts.tokenizerConfigFile) {
      await fs.copyFile(this.opts.tokenizerConfigFile, path.join(this.dir, 'tokenizer_config.json'));
      manifest.tokenizerConfig = 'tokenizer_config.json';
    }
    validateManifest(manifest);
    await fs.writeFile(path.join(this.dir, MANIFEST_FILE), JSON.stringify(manifest, null, 1));
    return manifest;
  }

  /** Close all open shard files (on error paths). Idempotent. */
  async close(): Promise<void> {
    for (const s of this.shards.values()) await s.fh.close().catch(() => {});
  }
}

/**
 * Write a package from in-memory weights, or from `{config, tensors}` where `tensors` is a (async)
 * iterable producing one tensor at a time (memory-conscious path used by the converters).
 */
export async function writePackage(
  dir: string,
  src: ModelWeights | { config: ModelConfig; tensors: Iterable<PackageTensorInput> | AsyncIterable<PackageTensorInput> },
  opts: WritePackageOptions,
): Promise<ModelManifest> {
  const w = await PackageWriter.create(dir, src.config, opts);
  try {
    const it = src.tensors instanceof Map ? src.tensors.values() : src.tensors;
    for await (const t of it) await w.add(t);
    return await w.finish();
  } finally {
    await w.close();
  }
}
