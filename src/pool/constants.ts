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

export interface RecommendedModel {
  repo: string;
  /** what to pass to llama-server -m (first shard of a split) */
  file: string;
  sizeGB: number;
  note: string;
}

/** default guidance shown by the CLI and the Contribute page */
export const RECOMMENDED_MODELS: readonly RecommendedModel[] = [
  {
    repo: 'Abiray/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-IQ2_XXS-GGUF',
    file: 'DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf',
    sizeGB: 138.6,
    note: 'Backbone 138.6 GB (5 shards) + Engram lookup table 110.6 GB as shard 6 (mmap, read on demand). Link the Engram file as …-00006-of-00006.gguf.',
  },
  {
    repo: 'huihui-ai/Huihui-DeepSeek-V4.1-Flash-1017-abliterated-GGUF',
    file: 'UD-IQ1_S/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00001-of-00005.gguf',
    sizeGB: 82.4,
    note: 'abliterated UD-IQ1_S: backbone 82.4 GB (4 shards) + Engram 110.6 GB as shard 5 (mmap). Smaller backbone for 2-3 PCs over llama.cpp RPC.',
  },
];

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
} as const;

/** heartbeat cadence of workers and the silence after which a worker is considered gone */
export const HEARTBEAT = { intervalMs: 15_000, timeoutMs: 45_000 } as const;
