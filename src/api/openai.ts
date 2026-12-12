/**
 * OpenAI-compatible HTTP/SSE API for the Node CLI origin (GET /v1/models, POST /v1/chat/completions).
 *
 * SECURITY BOUNDARY: the API host (127.0.0.1) receives prompts in plain text; only activations leave
 * this device. The server therefore binds to 127.0.0.1 only (there is deliberately no host option),
 * sends no CORS headers (browsers cannot read responses), rejects requests that carry an Origin
 * header or a non-loopback Host header (DNS rebinding), and requires a JSON content type (no
 * "simple" cross-site POSTs). An optional Bearer key guards against other local processes/users.
 *
 * One generation at a time (the pipeline is sequential): requests queue FIFO up to `maxQueue`,
 * beyond that they get 429. A client disconnect aborts its generation (or drops it from the queue).
 */
import http from 'node:http';
import crypto from 'node:crypto';
import type { AddressInfo } from 'node:net';
import {
  ApiError,
  SSE_DONE,
  bearerOf,
  chatChunk,
  chatCompletion,
  errorBody,
  isLoopbackHost,
  parseChatRequest,
  sseData,
  usageOf,
  type ChatMessage,
  type ChunkMeta,
  type FinishReason,
} from './protocol.js';

export type { ChatMessage } from './protocol.js';

export interface ChatBackend {
  readonly modelId: string;
  readonly contextLength: number;
  chat(req: {
    messages: ChatMessage[];
    maxTokens: number;
    temperature?: number;
    topP?: number;
    topK?: number;
    seed?: number;
    stop?: string[];
    signal: AbortSignal;
    onDelta(text: string): void;
  }): Promise<{ promptTokens: number; completionTokens: number; finishReason: 'stop' | 'length' }>;
}

export interface OpenAiServerOptions {
  backend: ChatBackend;
  /** 0 (default) = any free port */
  port?: number;
  /** if set, every /v1 request needs `Authorization: Bearer <apiKey>` */
  apiKey?: string;
  /** requests allowed to wait behind the running one (default 8); more get 429 */
  maxQueue?: number;
  log?: (m: string) => void;
}

export const BODY_LIMIT_BYTES = 1024 * 1024;

const SECURITY_LINE = 'the API host (127.0.0.1) receives prompts in plain text; only activations leave this device';

/** FIFO lock: one holder at a time, at most `maxWaiting` waiters. */
class GenerationQueue {
  private busy = false;
  private readonly waiters: Array<{ go: () => void }> = [];
  constructor(private readonly maxWaiting: number) {}

  get waiting(): number {
    return this.waiters.length;
  }

  /** resolves with a release function; rejects 429 if the queue is full, or when `signal` aborts while waiting */
  acquire(signal: AbortSignal): Promise<() => void> {
    const release = () => {
      const next = this.waiters.shift();
      if (next) next.go();
      else this.busy = false;
    };
    if (signal.aborted) return Promise.reject(new Error('aborted'));
    if (!this.busy) {
      this.busy = true;
      return Promise.resolve(release);
    }
    if (this.waiters.length >= this.maxWaiting) {
      return Promise.reject(new ApiError(429, 'The server is busy: the request queue is full. Retry later.', 'rate_limit_error', null, 'queue_full'));
    }
    return new Promise((resolve, reject) => {
      const w = {
        go: () => {
          signal.removeEventListener('abort', onAbort);
          resolve(release);
        },
      };
      const onAbort = () => {
        const i = this.waiters.indexOf(w);
        if (i >= 0) this.waiters.splice(i, 1);
        reject(new Error('aborted'));
      };
      signal.addEventListener('abort', onAbort, { once: true });
      this.waiters.push(w);
    });
  }
}

function safeEqual(a: string, b: string): boolean {
  const ha = crypto.createHash('sha256').update(a).digest();
  const hb = crypto.createHash('sha256').update(b).digest();
  return crypto.timingSafeEqual(ha, hb);
}

function sendJson(res: http.ServerResponse, status: number, body: unknown, extra?: Record<string, string>): void {
  if (res.headersSent) {
    res.end();
    return;
  }
  const s = JSON.stringify(body);
  res.writeHead(status, { 'content-type': 'application/json; charset=utf-8', 'content-length': Buffer.byteLength(s), 'cache-control': 'no-store', ...extra });
  res.end(s);
}

function sendError(res: http.ServerResponse, e: ApiError, extra?: Record<string, string>): void {
  sendJson(res, e.status, errorBody(e), extra);
}

/** read the body up to BODY_LIMIT_BYTES; rejects 413 when larger */
function readBody(req: http.IncomingMessage): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    const tooBig = () => new ApiError(413, `request body exceeds ${BODY_LIMIT_BYTES} bytes`, 'invalid_request_error', null, 'body_too_large');
    const cl = req.headers['content-length'];
    if (cl !== undefined && Number(cl) > BODY_LIMIT_BYTES) {
      reject(tooBig());
      return;
    }
    const chunks: Buffer[] = [];
    let n = 0;
    let finished = false;
    req.on('data', (c: Buffer) => {
      if (finished) return;
      n += c.length;
      if (n > BODY_LIMIT_BYTES) {
        finished = true;
        chunks.length = 0;
        reject(tooBig());
        return;
      }
      chunks.push(c);
    });
    req.on('end', () => {
      if (!finished) {
        finished = true;
        resolve(Buffer.concat(chunks));
      }
    });
    req.on('error', (e) => {
      if (!finished) {
        finished = true;
        reject(e);
      }
    });
    req.on('aborted', () => {
      if (!finished) {
        finished = true;
        reject(new Error('aborted'));
      }
    });
  });
}

export async function startOpenAiServer(opts: OpenAiServerOptions): Promise<{ url: string; close(): Promise<void> }> {
  const { backend, apiKey } = opts;
  const log = opts.log ?? (() => {});
  const queue = new GenerationQueue(Math.max(0, Math.floor(opts.maxQueue ?? 8)));
  const live = new Set<AbortController>();
  let closing = false;

  async function chatCompletions(req: http.IncomingMessage, res: http.ServerResponse): Promise<void> {
    const ctype = (req.headers['content-type'] ?? '').toLowerCase();
    if (!/^application\/json(\s*;|$)/.test(ctype)) {
      throw new ApiError(415, "Content-Type must be 'application/json'", 'invalid_request_error', null, 'unsupported_media_type');
    }
    const raw = await readBody(req);
    let json: unknown;
    try {
      json = JSON.parse(raw.toString('utf8'));
    } catch {
      throw new ApiError(400, 'request body is not valid JSON', 'invalid_request_error', null, 'invalid_json');
    }
    const cr = parseChatRequest(json);

    // abort source: the client going away (response closed before we finished) or server shutdown
    const ac = new AbortController();
    live.add(ac);
    let finished = false;
    res.on('close', () => {
      if (!finished) ac.abort();
    });
    let release: (() => void) | undefined;
    try {
      release = await queue.acquire(ac.signal);
    } catch (e) {
      live.delete(ac);
      if (e instanceof ApiError) throw e;
      return; // client left while queued
    }
    const meta: ChunkMeta = { id: 'chatcmpl-' + crypto.randomBytes(12).toString('hex'), created: Math.floor(Date.now() / 1000), model: backend.modelId };
    const t0 = performance.now();
    let sseStarted = false;
    const startSse = () => {
      if (sseStarted) return;
      sseStarted = true;
      res.writeHead(200, {
        'content-type': 'text/event-stream; charset=utf-8',
        'cache-control': 'no-store',
        connection: 'keep-alive',
        'x-accel-buffering': 'no',
      });
      res.write(sseData(chatChunk(meta, { role: 'assistant', content: '' }, null)));
    };
    let text = '';
    try {
      if (ac.signal.aborted) return;
      const out = await backend.chat({
        messages: cr.messages,
        maxTokens: cr.maxTokens ?? backend.contextLength,
        temperature: cr.temperature,
        topP: cr.topP,
        topK: cr.topK,
        seed: cr.seed,
        stop: cr.stop.length ? cr.stop : undefined,
        signal: ac.signal,
        onDelta: (d) => {
          if (d.length === 0 || ac.signal.aborted) return;
          if (cr.stream) {
            startSse();
            res.write(sseData(chatChunk(meta, { content: d }, null)));
          } else text += d;
        },
      });
      if (ac.signal.aborted) {
        log(`api: ${meta.id} aborted by client after ${out.completionTokens} tokens`);
        return;
      }
      const usage = usageOf(out.promptTokens, out.completionTokens);
      const finish: FinishReason = out.finishReason;
      if (cr.stream) {
        startSse();
        res.write(sseData(chatChunk(meta, {}, finish)));
        if (cr.includeUsage) res.write(sseData(chatChunk(meta, {}, null, usage)));
        res.write(SSE_DONE);
        res.end();
      } else {
        sendJson(res, 200, chatCompletion(meta, text, finish, usage));
      }
      finished = true;
      log(`api: ${meta.id} ${out.promptTokens}+${out.completionTokens} tokens ${finish} ${(performance.now() - t0).toFixed(0)}ms`);
    } catch (e) {
      if (ac.signal.aborted) return;
      const ae = e instanceof ApiError ? e : new ApiError(500, 'The server had an error while processing your request', 'server_error', null, 'internal_error');
      if (!(e instanceof ApiError)) log(`api: ${meta.id} generation failed: ${e instanceof Error ? (e.stack ?? e.message) : String(e)}`);
      if (sseStarted && !res.writableEnded) {
        res.write(sseData(errorBody(ae)));
        res.write(SSE_DONE);
        res.end();
        finished = true;
      } else throw ae;
    } finally {
      finished = true;
      release();
      live.delete(ac);
    }
  }

  const server = http.createServer((req, res) => {
    void (async () => {
      try {
        if (!isLoopbackHost(req.headers.host)) throw new ApiError(403, 'forbidden host', 'invalid_request_error', null, 'bad_host');
        if (req.headers.origin !== undefined) throw new ApiError(403, 'browser (cross-origin) requests are not accepted', 'invalid_request_error', null, 'origin_not_allowed');
        const url = new URL(req.url ?? '/', 'http://127.0.0.1');
        const p = url.pathname;
        const known = p === '/v1/models' || p === '/v1/chat/completions' || /^\/v1\/models\/[^/]+$/.test(p);
        if (!known) throw new ApiError(404, `Unknown request URL: ${req.method} ${p.slice(0, 200)}`, 'invalid_request_error', null, 'unknown_url');
        if (apiKey !== undefined) {
          const b = bearerOf(req.headers.authorization);
          if (b === undefined || !safeEqual(b, apiKey)) {
            throw new ApiError(401, 'Incorrect or missing API key (Authorization: Bearer <key>)', 'invalid_request_error', null, 'invalid_api_key');
          }
        }
        const model = { id: backend.modelId, object: 'model', created: 0, owned_by: 'neuromesh' };
        if (p === '/v1/models') {
          if (req.method !== 'GET') throw new ApiError(405, `Method ${req.method} not allowed`, 'invalid_request_error', null, 'method_not_allowed');
          sendJson(res, 200, { object: 'list', data: [model] });
        } else if (p === '/v1/chat/completions') {
          if (req.method !== 'POST') throw new ApiError(405, `Method ${req.method} not allowed`, 'invalid_request_error', null, 'method_not_allowed');
          await chatCompletions(req, res);
        } else {
          if (req.method !== 'GET') throw new ApiError(405, `Method ${req.method} not allowed`, 'invalid_request_error', null, 'method_not_allowed');
          let id = '';
          try {
            id = decodeURIComponent(p.slice('/v1/models/'.length));
          } catch {
            /* falls through to 404 */
          }
          if (id !== backend.modelId) throw new ApiError(404, `The model '${id.slice(0, 100)}' does not exist`, 'invalid_request_error', 'model', 'model_not_found');
          sendJson(res, 200, model);
        }
      } catch (e) {
        if (res.writableEnded || res.destroyed) return;
        if (e instanceof ApiError) {
          const extra: Record<string, string> = {};
          if (e.status === 401) extra['www-authenticate'] = 'Bearer';
          if (e.status === 405) extra.allow = req.url?.startsWith('/v1/chat') ? 'POST' : 'GET';
          if (e.status === 413) {
            extra.connection = 'close';
            res.once('finish', () => setTimeout(() => req.destroy(), 3000).unref()); // let the client finish its upload so it can read the 413
          }
          if (e.status === 429) extra['retry-after'] = '5';
          sendError(res, e, extra);
        } else {
          if (e instanceof Error && e.message === 'aborted') return;
          log(`api: request failed: ${e instanceof Error ? e.message : String(e)}`);
          sendError(res, new ApiError(500, 'The server had an error while processing your request', 'server_error', null, 'internal_error'));
        }
      }
    })();
  });
  server.requestTimeout = 60_000; // slow-loris on the body; SSE responses are not affected
  server.headersTimeout = 15_000;

  await new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    server.listen(opts.port ?? 0, '127.0.0.1', () => {
      server.off('error', reject);
      resolve();
    });
  });
  const addr = server.address() as AddressInfo;
  const url = `http://127.0.0.1:${addr.port}/v1`;
  log(`api: OpenAI-compatible API on ${url} (model ${backend.modelId}); security boundary: ${SECURITY_LINE}`);

  return {
    url,
    close: async () => {
      if (closing) return;
      closing = true;
      for (const ac of live) ac.abort();
      await new Promise<void>((resolve) => {
        server.close(() => resolve());
        server.closeIdleConnections();
        // let aborted generations unwind, then drop whatever is left
        setTimeout(() => server.closeAllConnections(), 2000).unref();
      });
    },
  };
}
