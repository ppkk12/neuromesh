/**
 * NeuroMesh v2: one pool, one model. Shared by the Cloudflare Worker / Durable Object, the native worker CLI and the
 * web UI (pure constants, no I/O).
 */

/** the single pool (Durable Object name) */
export const POOL_ID = 'deepseek-v41-flash-uncensored';
/** model id exposed through the OpenAI-compatible API (`/v1/models`) */
export const MODEL_ID = 'deepseek-v4.1-flash-uncensored';
export const MODEL_LABEL = 'DeepSeek V4.1 Flash Uncensored';
/** ids a worker may announce in `register` (llama-server reports the GGUF file name; the CLI normalises it) */
export const MODEL_ALIASES: readonly string[] = [MODEL_ID, POOL_ID, 'deepseek-v4.1-flash-1017', 'deepseek-v41-flash'];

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
  /** first shard of the split, as saved locally (what to pass to llama-server -m) */
  file: string;
  /** backbone bytes: what has to sit in VRAM + RAM (the Engram table is mmapped and read on demand) */
  backboneGB: number;
  /** total download */
  sizeGB: number;
  files: readonly ModelFile[];
  note: string;
}

const AB = 'DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS';
const HH = 'DeepSeek-V4.1-Flash-1017-UD-IQ1_S';

/** default guidance shown by the CLI, the launcher and the Contribute page (best quality first) */
export const RECOMMENDED_MODELS: readonly RecommendedModel[] = [
  {
    id: 'abiray-iq2xxs',
    repo: 'Abiray/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-IQ2_XXS-GGUF',
    file: `${AB}-00001-of-00006.gguf`,
    backboneGB: 138.6,
    sizeGB: 249.2,
    files: [
      { path: `${AB}-00001-of-00006.gguf`, bytes: 5_780_704 },
      { path: `${AB}-00002-of-00006.gguf`, bytes: 39_661_282_624 },
      { path: `${AB}-00003-of-00006.gguf`, bytes: 39_851_072_320 },
      { path: `${AB}-00004-of-00006.gguf`, bytes: 39_111_455_584 },
      { path: `${AB}-00005-of-00006.gguf`, bytes: 19_951_637_632 },
      // llama.cpp opens the Engram lookup table as shard 6 of the split
      { path: 'DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf', bytes: 110_595_290_816, saveAs: `${AB}-00006-of-00006.gguf` },
    ],
    note: 'Best quality: backbone 138.6 GB (VRAM + RAM) + Engram lookup table 110.6 GB on disk (mmap, read on demand).',
  },
  {
    id: 'huihui-ud-iq1s',
    repo: 'huihui-ai/Huihui-DeepSeek-V4.1-Flash-1017-abliterated-GGUF',
    file: `${HH}-00001-of-00005.gguf`,
    backboneGB: 122.4,
    sizeGB: 233.0,
    files: [
      { path: `UD-IQ1_S/${HH}-00001-of-00005.gguf`, bytes: 5_780_896 },
      { path: `UD-IQ1_S/${HH}-00002-of-00005.gguf`, bytes: 49_120_285_248 },
      { path: `UD-IQ1_S/${HH}-00003-of-00005.gguf`, bytes: 48_899_707_008 },
      { path: `UD-IQ1_S/${HH}-00004-of-00005.gguf`, bytes: 24_358_544_704 },
      { path: `UD-IQ1_S/${HH}-00005-of-00005.gguf`, bytes: 110_595_290_592 },
    ],
    note: 'Lighter abliterated UD-IQ1_S: backbone 122.4 GB + Engram 110.6 GB (shard 5, mmap). Good for 2-3 PCs over llama.cpp RPC.',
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
