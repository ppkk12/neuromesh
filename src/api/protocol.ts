/**
 * Pure helpers of the OpenAI-compatible API: error type, request validation, SSE framing and the
 * response object builders. No I/O here (unit-tested without an engine).
 */

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
    readonly type: string = 'invalid_request_error',
    readonly param: string | null = null,
    readonly code: string | null = null,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

export interface ErrorBody {
  error: { message: string; type: string; param: string | null; code: string | null };
}

export function errorBody(e: ApiError): ErrorBody {
  return { error: { message: e.message, type: e.type, param: e.param, code: e.code } };
}

export interface ChatRequest {
  messages: ChatMessage[];
  stream: boolean;
  includeUsage: boolean;
  /** undefined = as many as fit in the context */
  maxTokens?: number;
  temperature?: number;
  topP?: number;
  topK?: number;
  seed?: number;
  stop: string[];
}

const bad = (message: string, param: string | null, code: string | null = null) => new ApiError(400, message, 'invalid_request_error', param, code);

function optNumber(o: Record<string, unknown>, key: string, lo: number, hi: number, loExclusive = false): number | undefined {
  const v = o[key];
  if (v === undefined || v === null) return undefined;
  if (typeof v !== 'number' || !Number.isFinite(v)) throw bad(`'${key}' must be a number`, key, 'invalid_type');
  if (v > hi || v < lo || (loExclusive && v === lo)) throw bad(`'${key}' must be in ${loExclusive ? '(' : '['}${lo}, ${hi}]`, key, 'invalid_value');
  return v;
}

function optInt(o: Record<string, unknown>, key: string, lo: number): number | undefined {
  const v = o[key];
  if (v === undefined || v === null) return undefined;
  if (typeof v !== 'number' || !Number.isInteger(v)) throw bad(`'${key}' must be an integer`, key, 'invalid_type');
  if (v < lo) throw bad(`'${key}' must be >= ${lo}`, key, 'invalid_value');
  return v;
}

/** message content: a string, null (assistant), or an array of {type:'text', text} parts */
function contentText(c: unknown, param: string): string {
  if (typeof c === 'string') return c;
  if (c === null || c === undefined) return '';
  if (Array.isArray(c)) {
    let s = '';
    for (let i = 0; i < c.length; i++) {
      const p = c[i] as { type?: unknown; text?: unknown } | null;
      if (!p || typeof p !== 'object' || p.type !== 'text' || typeof p.text !== 'string') {
        throw bad('only text content parts are supported', `${param}[${i}]`, 'unsupported_content');
      }
      s += p.text;
    }
    return s;
  }
  throw bad("'content' must be a string or an array of text parts", param, 'invalid_type');
}

export const MAX_STOP_STRINGS = 4;
export const MAX_MESSAGES = 1024;

/** Validate a decoded JSON body of POST /v1/chat/completions. Unknown fields are ignored. */
export function parseChatRequest(body: unknown): ChatRequest {
  if (body === null || typeof body !== 'object' || Array.isArray(body)) throw bad('request body must be a JSON object', null, 'invalid_body');
  const o = body as Record<string, unknown>;

  const rawMsgs = o.messages;
  if (!Array.isArray(rawMsgs) || rawMsgs.length === 0) throw bad("'messages' must be a non-empty array", 'messages', 'invalid_type');
  if (rawMsgs.length > MAX_MESSAGES) throw bad(`too many messages (max ${MAX_MESSAGES})`, 'messages', 'invalid_value');
  const messages: ChatMessage[] = [];
  for (let i = 0; i < rawMsgs.length; i++) {
    const m = rawMsgs[i] as { role?: unknown; content?: unknown } | null;
    const p = `messages[${i}]`;
    if (!m || typeof m !== 'object' || Array.isArray(m)) throw bad('each message must be an object', p, 'invalid_type');
    let role = m.role;
    if (role === 'developer') role = 'system'; // newer OpenAI clients
    if (role !== 'system' && role !== 'user' && role !== 'assistant') {
      throw bad(`unsupported role ${JSON.stringify(typeof role === 'string' ? role.slice(0, 32) : role)} (system, user, assistant)`, `${p}.role`, 'invalid_value');
    }
    messages.push({ role, content: contentText(m.content, `${p}.content`) });
  }
  if (!messages.some((m) => m.role === 'user')) throw bad('at least one user message is required', 'messages', 'invalid_value');

  if (o.stream !== undefined && o.stream !== null && typeof o.stream !== 'boolean') throw bad("'stream' must be a boolean", 'stream', 'invalid_type');
  const stream = o.stream === true;
  let includeUsage = false;
  const so = o.stream_options;
  if (so !== undefined && so !== null) {
    if (typeof so !== 'object' || Array.isArray(so)) throw bad("'stream_options' must be an object", 'stream_options', 'invalid_type');
    const iu = (so as Record<string, unknown>).include_usage;
    if (iu !== undefined && iu !== null && typeof iu !== 'boolean') throw bad("'stream_options.include_usage' must be a boolean", 'stream_options.include_usage', 'invalid_type');
    includeUsage = iu === true;
  }

  const n = optInt(o, 'n', 1);
  if (n !== undefined && n !== 1) throw bad('only n=1 is supported', 'n', 'unsupported_value');

  const mt = optInt(o, 'max_tokens', 1);
  const mct = optInt(o, 'max_completion_tokens', 1);
  const maxTokens = mct ?? mt;

  let stop: string[] = [];
  const s = o.stop;
  if (typeof s === 'string') stop = [s];
  else if (Array.isArray(s)) stop = s as string[];
  else if (s !== undefined && s !== null) throw bad("'stop' must be a string or an array of strings", 'stop', 'invalid_type');
  if (stop.length > MAX_STOP_STRINGS) throw bad(`at most ${MAX_STOP_STRINGS} stop strings`, 'stop', 'invalid_value');
  for (const x of stop) if (typeof x !== 'string' || x.length === 0 || x.length > 256) throw bad("'stop' entries must be non-empty strings (<= 256 chars)", 'stop', 'invalid_value');

  return {
    messages,
    stream,
    includeUsage,
    maxTokens,
    temperature: optNumber(o, 'temperature', 0, 2),
    topP: optNumber(o, 'top_p', 0, 1, true),
    topK: optInt(o, 'top_k', 0),
    seed: optInt(o, 'seed', 0),
    stop,
  };
}

// ---------------------------------------------------------------- SSE framing and response objects

export type FinishReason = 'stop' | 'length';
export interface Usage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
}

export const SSE_DONE = 'data: [DONE]\n\n';

/** one SSE event carrying a JSON payload (JSON.stringify never emits a raw newline, so one `data:` line is enough) */
export function sseData(obj: unknown): string {
  return `data: ${JSON.stringify(obj)}\n\n`;
}

export function usageOf(promptTokens: number, completionTokens: number): Usage {
  return { prompt_tokens: promptTokens, completion_tokens: completionTokens, total_tokens: promptTokens + completionTokens };
}

export interface ChunkMeta {
  id: string;
  created: number;
  model: string;
}

export function chatChunk(m: ChunkMeta, delta: { role?: 'assistant'; content?: string }, finish: FinishReason | null, usage?: Usage | null) {
  const c: Record<string, unknown> = {
    id: m.id,
    object: 'chat.completion.chunk',
    created: m.created,
    model: m.model,
    choices: usage ? [] : [{ index: 0, delta, finish_reason: finish }],
  };
  if (usage !== undefined) c.usage = usage;
  return c;
}

export function chatCompletion(m: ChunkMeta, content: string, finish: FinishReason, usage: Usage) {
  return {
    id: m.id,
    object: 'chat.completion',
    created: m.created,
    model: m.model,
    choices: [{ index: 0, message: { role: 'assistant', content }, finish_reason: finish }],
    usage,
  };
}

/** bearer token of an Authorization header, or undefined */
export function bearerOf(h: string | undefined): string | undefined {
  if (!h) return undefined;
  const m = /^Bearer[ \t]+(\S+)[ \t]*$/i.exec(h);
  return m ? m[1] : undefined;
}

/** Host header allowed for a loopback-only server (blocks DNS rebinding from browsers) */
export function isLoopbackHost(host: string | undefined): boolean {
  if (!host) return false;
  return /^(127\.0\.0\.1|localhost|\[::1\])(:\d{1,5})?$/i.test(host);
}
