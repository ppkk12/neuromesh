/**
 * NeuroMesh v2: one pool, one model. Shared by the Cloudflare Worker / Durable Object, the native worker CLI and the
 * web UI (pure constants, no I/O).
 */

/** the single pool, as shown by the stats API */
export const POOL_ID = 'deepseek-v41-flash-1214-uncensored';
/** Durable Object name. It holds every credit balance, so it stays the same when the model is updated. */
export const POOL_OBJECT = 'deepseek-v41-flash-uncensored';
/** model id exposed through the OpenAI-compatible API (`/v1/models`) */
export const MODEL_ID = 'deepseek-v4.1-flash-1214-uncensored';
export const MODEL_LABEL = 'DeepSeek-V4.1-Flash-1214 Uncensored';
/**
 * ids a worker may announce in `register` (llama-server reports the GGUF file name). Earlier snapshots (1017) are not
 * accepted: the pool says 1214, so 1214 has to answer.
 */
export const MODEL_ALIASES: readonly string[] = [MODEL_ID, POOL_ID, 'deepseek-v4.1-flash-1214', 'deepseek-v41-flash-1214'];

export interface ModelFile {
  /** path in the Hugging Face repo */
  path: string;
  bytes: number;
  /** local file name (default: basename of path) — llama.cpp opens a split by its shard names */
  saveAs?: string;
}

export interface RecommendedModel {
  /** short id (launcher config, dashboard) */
  id: string;
  repo: string;
  /** pinned commit of the repo: files there have been replaced and removed before */
  revision: string;
  /** first shard of the split, as saved locally (what to pass to llama-server -m) */
  file: string;
  /** backbone bytes: what has to sit in VRAM + RAM (the Engram table is mmapped and read on demand) */
  backboneGB: number;
  /** total download */
  sizeGB: number;
  files: readonly ModelFile[];
  note: string;
}

const REPO = 'AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF';
const REVISION = '4f0023f5b4b80535cbcd73b75e12c07b648fca89';
const XXS = 'DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K';
const XS = 'DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XS-Engram-Q2_K';

/**
 * default guidance shown by the CLI, the launcher and the Contribute page (recommended first). Shard 3 is the Engram
 * lookup table (a single tensor, per_layer_token_embd); the other shards are the backbone.
 */
export const RECOMMENDED_MODELS: readonly RecommendedModel[] = [
  {
    id: 'atomic-1214-iq2xxs',
    repo: REPO,
    revision: REVISION,
    file: `${XXS}-00001-of-00007.gguf`,
    backboneGB: 138.4,
    sizeGB: 222.9,
    files: [
      { path: `${XXS}-00001-of-00007.gguf`, bytes: 5_779_232 },
      { path: `${XXS}-00002-of-00007.gguf`, bytes: 455_086_304 },
      { path: `${XXS}-00003-of-00007.gguf`, bytes: 84_482_513_692 },
      { path: `${XXS}-00004-of-00007.gguf`, bytes: 37_857_465_952 },
      { path: `${XXS}-00005-of-00007.gguf`, bytes: 37_282_531_776 },
      { path: `${XXS}-00006-of-00007.gguf`, bytes: 36_755_743_168 },
      { path: `${XXS}-00007-of-00007.gguf`, bytes: 26_039_645_760 },
    ],
    note: 'Recommended: backbone 138.4 GB (VRAM + RAM) + Engram lookup table 84.5 GB on disk (shard 3, mmap, read on demand).',
  },
  {
    id: 'atomic-1214-iq2xs',
    repo: REPO,
    revision: REVISION,
    file: `${XS}-00001-of-00007.gguf`,
    backboneGB: 181.6,
    sizeGB: 246.1,
    files: [
      { path: `${XS}-00001-of-00007.gguf`, bytes: 5_779_232 },
      { path: `${XS}-00002-of-00007.gguf`, bytes: 455_086_304 },
      { path: `${XS}-00003-of-00007.gguf`, bytes: 64_513_919_592 },
      { path: `${XS}-00004-of-00007.gguf`, bytes: 48_206_071_360 },
      { path: `${XS}-00005-of-00007.gguf`, bytes: 48_308_041_888 },
      { path: `${XS}-00006-of-00007.gguf`, bytes: 47_699_866_560 },
      { path: `${XS}-00007-of-00007.gguf`, bytes: 36_896_523_616 },
    ],
    note: 'Larger quant for PCs with plenty of memory: backbone 181.6 GB + Engram 64.5 GB (shard 3, mmap).',
  },
];

export const modelById = (id: string): RecommendedModel | undefined => RECOMMENDED_MODELS.find((m) => m.id === id);

export const LIMITS = {
  /** a chat request (messages JSON) larger than this is refused */
  maxRequestBytes: 512 * 1024,
  maxMessages: 400,
  /** max_tokens ceilings per lane */
  maxTokensPriority: 8192,
  maxTokensFree: 2048,
  defaultMaxTokens: 1024,
  /** queued jobs (both lanes) */
  maxQueue: 200,
  maxQueueFree: 100,
  /** a job that waited this long in the queue is dropped (ms) */
  queueTtlMs: 10 * 60_000,
  /** a running job without any output for this long is treated as a lost worker (ms) */
  stallMs: 180_000,
  /** max streamed output per job (bytes) */
  maxOutputBytes: 2 * 1024 * 1024,
  /** a job is retried on another worker at most this many times */
  maxAttempts: 3,
  /** concurrent jobs of one account in the free lane / in total */
  maxActiveFree: 1,
  maxActive: 4,
  /** declared worker memory is clamped to this (GiB) */
  maxWorkerMemGiB: 1024,
  maxSlots: 16,
  /** link code lifetime */
  linkTtlMs: 5 * 60_000,
  /** device pairing code lifetime (launcher -> browser approval) */
  pairTtlMs: 5 * 60_000,
  /** a registered worker must answer the connection probe (a 2-token generation) within this time (ms) */
  probeTimeoutMs: 90_000,
  /** flow control towards clients that acknowledge (hello `flow: true`): unacknowledged delta bytes in flight, and
   *  how long output may be held back without the client acknowledging anything before its job is cut off (the
   *  held-back text itself is bounded by maxOutputBytes) */
  flowWindowBytes: 256 * 1024,
  flowStallMs: 30_000,
} as const;

/** a job id with this prefix is the DO's connection probe, not a user request */
export const PROBE_PREFIX = 'probe-';

/** heartbeat cadence of workers and the silence after which a worker is considered gone */
export const HEARTBEAT = { intervalMs: 15_000, timeoutMs: 45_000 } as const;
