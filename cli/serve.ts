/**
 * Client API bridge: a local HTTP server (default 127.0.0.1:11435) that turns OpenAI- and Anthropic-style requests
 * into pool jobs over one WSS connection, so SillyTavern, Cline, Continue, Claude Code (ANTHROPIC_BASE_URL) and other
 * tools can use the public DeepSeek pool as is.
 *
 *   GET  /v1/models
 *   POST /v1/chat/completions        OpenAI (stream / non-stream, tools)
 *   POST /v1/messages                Anthropic Messages (stream / non-stream, tool_use, extended thinking: with
 *                                    `thinking: {type: "enabled"}` the reasoning comes back as `thinking` blocks)
 *   POST /v1/messages/count_tokens   Anthropic (estimate)
 *
 * Backpressure: while a streamed response is backed up (the local app reads slowly) the bridge stops acknowledging
 * the pool stream, so the DO holds the output back; past BRIDGE_BUFFER_MAX the request is cut off cleanly.
 * Zero-log: request and response bodies are never printed.
 */
import http from 'node:http';
import { MODEL_ID, MODEL_LABEL } from '../src/pool/constants.js';
import { PoolClient, PoolError } from '../src/pool/client.js';
import { type ChatMessage, type GenParams, type ToolCall, type ToolCallDelta, isObj, promptTokensEstimate, randomId } from '../src/pool/protocol.js';

export interface ServeOptions {
  server: string;
  token: string;
  host: string;
  port: number;
  /** when set, requests must carry it (Authorization: Bearer / x-api-key) */
  apiKey?: string;
  log(s: string): void;
  /** extra routes served first (the launcher's local dashboard); return true when handled */
  extra?(req: http.IncomingMessage, res: http.ServerResponse, url: URL): boolean | Promise<boolean>;
  /** do not connect to the pool before the first request */
  lazy?: boolean;
}

export interface ServeHandle {
  server: http.Server;
  /** switch to another credit token (device pairing): reconnects with it */
  setToken(token: string): void;
  /** pool connection state, for the dashboard */
  pool(): { connected: boolean; balance: number | null; priority: boolean };
  close(): void;
}

/** a streamed response with more than this queued for the local app stops acknowledging the pool stream */
export const BRIDGE_BUFFER_HIGH = 256 * 1024;
/** ... and is cut off past this */
export const BRIDGE_BUFFER_MAX = 8 * 1024 * 1024;

/** flow-control hooks of a streamed HTTP response: `canAck` for the pool client, `overflow` true once cut off */
export function streamGuard(res: { writableLength: number; destroy(): void }, cancel: () => void): { canAck(): boolean; check(): boolean } {
  let cut = false;
  return {
    canAck: () => res.writableLength < BRIDGE_BUFFER_HIGH,
    /** call after each write: false (and the job cancelled, the response destroyed) once the buffer overflowed */
    check() {
      if (cut) return false;
      if (res.writableLength <= BRIDGE_BUFFER_MAX) return true;
      cut = true;
      cancel();
      res.destroy();
      return false;
    },
  };
}

const HTTP_STATUS: Record<string, number> = {
  bad_request: 400, too_long: 400, too_large: 413, bad_token: 401, rate_limited: 429, too_many_jobs: 429,
  queue_full: 503, queue_timeout: 504, worker_lost: 502, disconnected: 502, connect_failed: 502, connect_timeout: 504,
};

export function startServe(o: ServeOptions): Promise<ServeHandle> {
  let connected = false;
  const mkPool = (token: string) =>
    new PoolClient({ url: o.server, token, client: 'api', onState: (s) => (connected = s === 'open') });
  let pool = mkPool(o.token);
  const server = http.createServer((req, res) => {
    handle(req, res).catch(() => {
      if (!res.headersSent) sendJson(res, 500, { error: { message: 'internal error', type: 'server_error' } });
      else res.end();
    });
  });

  async function handle(req: http.IncomingMessage, res: http.ServerResponse): Promise<void> {
    const url = new URL(req.url ?? '/', 'http://local');
    const p = url.pathname.replace(/\/+$/, '') || '/';
    if (o.extra && (await o.extra(req, res, url))) return;
    // browsers (SillyTavern runs in one) need CORS for a local API
    res.setHeader('access-control-allow-origin', '*');
    res.setHeader('access-control-allow-headers', 'authorization, content-type, x-api-key, anthropic-version, anthropic-beta');
    res.setHeader('access-control-allow-methods', 'GET, POST, OPTIONS');
    if (req.method === 'OPTIONS') return void res.writeHead(204).end();
    if (o.apiKey) {
      const k = /^Bearer\s+(.+)$/i.exec(req.headers.authorization ?? '')?.[1] ?? req.headers['x-api-key'];
      if (k !== o.apiKey) return sendJson(res, 401, { error: { message: 'invalid api key', type: 'authentication_error' } });
    }
    if (req.method === 'GET' && (p === '/v1/models' || p === '/models')) {
      return sendJson(res, 200, { object: 'list', data: [{ id: MODEL_ID, object: 'model', created: 0, owned_by: 'neuromesh', name: MODEL_LABEL }] });
    }
    if (req.method === 'GET' && (p === '/' || p === '/health')) return sendJson(res, 200, { ok: true, model: MODEL_ID });
    if (req.method !== 'POST') return sendJson(res, 404, { error: { message: 'not found', type: 'not_found' } });
    let body: unknown;
    try {
      body = JSON.parse(await readBody(req, 8 * 1024 * 1024));
    } catch {
      return sendJson(res, 400, { error: { message: 'invalid JSON body', type: 'invalid_request_error' } });
    }
    if (!isObj(body)) return sendJson(res, 400, { error: { message: 'body must be an object', type: 'invalid_request_error' } });
    if (p === '/v1/chat/completions' || p === '/chat/completions') return openaiChat(body, req, res);
    if (p === '/v1/messages') return anthropicMessages(body, req, res);
    if (p === '/v1/messages/count_tokens') {
      const a = fromAnthropic(body);
      return sendJson(res, 200, { input_tokens: promptTokensEstimate(a.messages, a.params.tools) });
    }
    return sendJson(res, 404, { error: { message: 'not found', type: 'not_found' } });
  }

  // ---- OpenAI ---------------------------------------------------------------------------------------------------
  async function openaiChat(b: Record<string, unknown>, req: http.IncomingMessage, res: http.ServerResponse): Promise<void> {
    const messages = b.messages as ChatMessage[];
    const params: GenParams = {
      ...(typeof b.temperature === 'number' ? { temperature: b.temperature } : {}),
      ...(typeof b.top_p === 'number' ? { top_p: b.top_p } : {}),
      ...(typeof (b.max_completion_tokens ?? b.max_tokens) === 'number' ? { max_tokens: (b.max_completion_tokens ?? b.max_tokens) as number } : {}),
      ...(typeof b.stop === 'string' ? { stop: [b.stop] } : Array.isArray(b.stop) ? { stop: b.stop as string[] } : {}),
      ...(typeof b.seed === 'number' ? { seed: b.seed } : {}),
      ...(Array.isArray(b.tools) ? { tools: b.tools, ...(b.tool_choice !== undefined ? { tool_choice: b.tool_choice } : {}) } : {}),
    };
    const reasoning = reasoningOf(b);
    if (reasoning !== undefined) params.reasoning = reasoning;
    const cont = b.continue_final_message === true || (b.add_generation_prompt === false && messages?.[messages.length - 1]?.role === 'assistant');
    const id = `chatcmpl-${randomId(12)}`;
    const created = Math.floor(Date.now() / 1000);
    const stream = b.stream === true;
    const includeUsage = isObj(b.stream_options) && b.stream_options.include_usage === true;
    let content = '';
    let reasoningText = '';
    const tools = new ToolAcc();
    let started = false;
    const chunk = (delta: Record<string, unknown>, finish: string | null = null) => ({ id, object: 'chat.completion.chunk', created, model: MODEL_ID, choices: [{ index: 0, delta, finish_reason: finish }] });
    const begin = () => {
      if (started || !stream) return;
      started = true;
      res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-cache', connection: 'keep-alive' });
      sse(res, chunk({ role: 'assistant', content: '' }));
    };
    const guard = streamGuard(res, () => job.cancel());
    const job = pool.chat(messages, params, {
      onStart: begin,
      canAck: guard.canAck,
      onDelta(c, r, tc) {
        content += c;
        reasoningText += r;
        if (tc) tools.add(tc);
        if (!stream) return;
        begin();
        const d: Record<string, unknown> = {};
        if (c) d.content = c;
        if (r) d.reasoning_content = r;
        if (tc) d.tool_calls = tc;
        sse(res, chunk(d));
        guard.check();
      },
    }, { continue: cont });
    req.on('close', () => { if (!res.writableEnded) job.cancel(); });
    res.on('close', () => { if (!res.writableEnded) job.cancel(); });
    try {
      const r = await job.done;
      const finish = r.finish === 'cancelled' || r.finish === 'error' ? 'stop' : r.finish;
      const usage = { prompt_tokens: r.usage.prompt_tokens, completion_tokens: r.usage.completion_tokens, total_tokens: r.usage.prompt_tokens + r.usage.completion_tokens };
      if (stream) {
        begin();
        sse(res, chunk({}, finish));
        if (includeUsage) sse(res, { id, object: 'chat.completion.chunk', created, model: MODEL_ID, choices: [], usage });
        res.end('data: [DONE]\n\n');
        return;
      }
      const message: Record<string, unknown> = { role: 'assistant', content };
      if (reasoningText) message.reasoning_content = reasoningText;
      const calls = tools.list();
      if (calls.length) message.tool_calls = calls;
      sendJson(res, 200, { id, object: 'chat.completion', created, model: MODEL_ID, choices: [{ index: 0, message, finish_reason: finish }], usage });
    } catch (e) {
      const pe = e instanceof PoolError ? e : new PoolError('internal', 'internal error');
      if (started) {
        sse(res, { error: { message: pe.message, type: pe.code } });
        res.end('data: [DONE]\n\n');
      } else sendJson(res, HTTP_STATUS[pe.code] ?? 500, { error: { message: pe.message, type: pe.code, code: pe.code } });
    }
  }

  // ---- Anthropic --------------------------------------------------------------------------------------------------
  async function anthropicMessages(b: Record<string, unknown>, req: http.IncomingMessage, res: http.ServerResponse): Promise<void> {
    const a = fromAnthropic(b);
    const id = `msg_${randomId(12)}`;
    const stream = b.stream === true;
    const blocks: ({ type: 'text'; text: string } | { type: 'thinking'; thinking: string; signature: string } | { type: 'tool_use'; id: string; name: string; input: unknown; json: string })[] = [];
    let open = -1; // index of the open streamed block
    const toolIdx = new Map<number, number>(); // OpenAI tool index -> block index
    let started = false;
    const ev = (event: string, data: unknown) => res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
    const begin = () => {
      if (started || !stream) return;
      started = true;
      res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-cache', connection: 'keep-alive' });
      ev('message_start', { type: 'message_start', message: { id, type: 'message', role: 'assistant', model: MODEL_ID, content: [], stop_reason: null, stop_sequence: null, usage: { input_tokens: promptTokensEstimate(a.messages), output_tokens: 0 } } });
    };
    const closeOpen = () => {
      if (open >= 0 && stream) {
        const blk = blocks[open];
        // a thinking block ends with its signature (opaque here: clients only echo it back, and it is ignored)
        if (blk?.type === 'thinking') ev('content_block_delta', { type: 'content_block_delta', index: open, delta: { type: 'signature_delta', signature: blk.signature } });
        ev('content_block_stop', { type: 'content_block_stop', index: open });
      }
      open = -1;
    };
    const guard = streamGuard(res, () => job.cancel());
    const job = pool.chat(a.messages, a.params, {
      onStart: begin,
      canAck: guard.canAck,
      onDelta(c, r, tc) {
        // reasoning becomes Anthropic `thinking` blocks when the request enabled extended thinking
        if (r && a.thinking) {
          let blk = blocks[blocks.length - 1];
          if (!blk || blk.type !== 'thinking' || open !== blocks.length - 1) {
            closeOpen();
            blk = { type: 'thinking', thinking: '', signature: thinkingSignature() };
            blocks.push(blk);
            open = blocks.length - 1;
            if (stream) { begin(); ev('content_block_start', { type: 'content_block_start', index: open, content_block: { type: 'thinking', thinking: '' } }); }
          }
          blk.thinking += r;
          if (stream) ev('content_block_delta', { type: 'content_block_delta', index: open, delta: { type: 'thinking_delta', thinking: r } });
        }
        if (c) {
          let blk = blocks[blocks.length - 1];
          if (!blk || blk.type !== 'text' || open !== blocks.length - 1) {
            closeOpen();
            blk = { type: 'text', text: '' };
            blocks.push(blk);
            open = blocks.length - 1;
            if (stream) { begin(); ev('content_block_start', { type: 'content_block_start', index: open, content_block: { type: 'text', text: '' } }); }
          }
          blk.text += c;
          if (stream) ev('content_block_delta', { type: 'content_block_delta', index: open, delta: { type: 'text_delta', text: c } });
        }
        for (const d of tc ?? []) {
          let bi = toolIdx.get(d.index);
          if (bi === undefined) {
            closeOpen();
            const blk = { type: 'tool_use' as const, id: d.id ?? `toolu_${randomId(9)}`, name: d.function?.name ?? '', input: {}, json: '' };
            blocks.push(blk);
            bi = blocks.length - 1;
            toolIdx.set(d.index, bi);
            open = bi;
            if (stream) { begin(); ev('content_block_start', { type: 'content_block_start', index: bi, content_block: { type: 'tool_use', id: blk.id, name: blk.name, input: {} } }); }
          }
          const blk = blocks[bi] as { type: 'tool_use'; name: string; json: string };
          if (d.function?.name && !blk.name) blk.name = d.function.name;
          const part = d.function?.arguments ?? '';
          if (part) {
            blk.json += part;
            if (stream && open === bi) ev('content_block_delta', { type: 'content_block_delta', index: bi, delta: { type: 'input_json_delta', partial_json: part } });
          }
        }
        if (stream) guard.check();
      },
    });
    req.on('close', () => { if (!res.writableEnded) job.cancel(); });
    res.on('close', () => { if (!res.writableEnded) job.cancel(); });
    try {
      const r = await job.done;
      const stop = r.finish === 'length' ? 'max_tokens' : r.finish === 'tool_calls' || blocks.some((x) => x.type === 'tool_use') ? 'tool_use' : 'end_turn';
      if (stream) {
        begin();
        closeOpen();
        ev('message_delta', { type: 'message_delta', delta: { stop_reason: stop, stop_sequence: null }, usage: { output_tokens: r.usage.completion_tokens } });
        ev('message_stop', { type: 'message_stop' });
        res.end();
        return;
      }
      const content = blocks.map((x) =>
        x.type === 'text' ? { type: 'text', text: x.text }
        : x.type === 'thinking' ? { type: 'thinking', thinking: x.thinking, signature: x.signature }
        : { type: 'tool_use', id: x.id, name: x.name, input: parseJson(x.json) });
      sendJson(res, 200, { id, type: 'message', role: 'assistant', model: MODEL_ID, content, stop_reason: stop, stop_sequence: null, usage: { input_tokens: r.usage.prompt_tokens, output_tokens: r.usage.completion_tokens } });
    } catch (e) {
      const pe = e instanceof PoolError ? e : new PoolError('internal', 'internal error');
      const err = { type: 'error', error: { type: pe.code === 'rate_limited' || pe.code === 'too_many_jobs' ? 'rate_limit_error' : pe.code === 'bad_request' || pe.code === 'too_long' ? 'invalid_request_error' : 'overloaded_error', message: pe.message } };
      if (started) { ev('error', err); res.end(); } else sendJson(res, HTTP_STATUS[pe.code] ?? 500, err);
    }
  }

  return new Promise((resolve, reject) => {
    server.once('error', reject);
    const connect = () =>
      pool.connect().then(
        () => o.log(`connected to the pool · credit ${pool.credit?.balance.toFixed(2)} (${pool.credit?.priority ? 'priority lane' : 'free lane'})`),
        (e: unknown) => o.log(`pool not reachable yet (${e instanceof PoolError ? e.code : 'error'}); requests will retry`),
      );
    server.listen(o.port, o.host, () => {
      server.removeListener('error', reject);
      o.log(`OpenAI-compatible API on http://${o.host}:${o.port}/v1 (model "${MODEL_ID}") · Anthropic /v1/messages too`);
      if (!o.lazy) void connect();
      resolve({
        server,
        setToken(token: string) {
          pool.close();
          connected = false;
          pool = mkPool(token);
          void connect();
        },
        pool: () => ({ connected: connected && pool.credit !== null, balance: pool.credit?.balance ?? null, priority: pool.credit?.priority ?? false }),
        close() {
          pool.close();
          server.close();
        },
      });
    });
  });
}

/** OpenAI: `reasoning_effort` none -> off, low/medium/high -> on; `reasoning` / `thinking` booleans as an extension */
function reasoningOf(b: Record<string, unknown>): boolean | undefined {
  if (typeof b.reasoning === 'boolean') return b.reasoning;
  if (typeof b.thinking === 'boolean') return b.thinking;
  if (typeof b.reasoning_effort === 'string') return b.reasoning_effort !== 'none' && b.reasoning_effort !== 'minimal';
  const k = b.chat_template_kwargs;
  if (isObj(k)) {
    if (typeof k.thinking === 'boolean') return k.thinking;
    if (typeof k.enable_thinking === 'boolean') return k.enable_thinking;
  }
  return undefined;
}

/** opaque signature of a thinking block we produce (Anthropic clients echo it back unchanged; we never verify it) */
const thinkingSignature = (): string => `neuromesh-${randomId(24)}`;

/** Anthropic Messages request -> pool chat (system, text, tool_use / tool_result blocks, tools, tool_choice,
 *  extended thinking). Thinking blocks in the history are dropped, like the Anthropic API does for earlier turns. */
export function fromAnthropic(b: Record<string, unknown>): { messages: ChatMessage[]; params: GenParams; thinking: boolean } {
  const messages: ChatMessage[] = [];
  const textOf = (c: unknown): string =>
    typeof c === 'string' ? c : Array.isArray(c) ? c.map((x) => (isObj(x) && x.type === 'text' && typeof x.text === 'string' ? x.text : '')).join('') : '';
  const sys = textOf(b.system);
  if (sys) messages.push({ role: 'system', content: sys });
  for (const m of Array.isArray(b.messages) ? b.messages : []) {
    if (!isObj(m)) continue;
    if (m.role === 'user') {
      const blocks = Array.isArray(m.content) ? m.content : [{ type: 'text', text: textOf(m.content) }];
      for (const x of blocks) {
        if (isObj(x) && x.type === 'tool_result' && typeof x.tool_use_id === 'string') {
          const t = textOf(x.content);
          messages.push({ role: 'tool', tool_call_id: x.tool_use_id, content: x.is_error ? `[error] ${t}` : t });
        }
      }
      const t = textOf(blocks);
      if (t) messages.push({ role: 'user', content: t });
    } else if (m.role === 'assistant') {
      const blocks = Array.isArray(m.content) ? m.content : [{ type: 'text', text: textOf(m.content) }];
      const calls: ToolCall[] = [];
      for (const x of blocks) {
        if (isObj(x) && x.type === 'tool_use' && typeof x.id === 'string' && typeof x.name === 'string') {
          calls.push({ id: x.id, type: 'function', function: { name: x.name, arguments: JSON.stringify(x.input ?? {}) } });
        }
      }
      messages.push({ role: 'assistant', content: textOf(blocks), ...(calls.length ? { tool_calls: calls } : {}) });
    }
  }
  const params: GenParams = {};
  if (typeof b.max_tokens === 'number') params.max_tokens = b.max_tokens;
  if (typeof b.temperature === 'number') params.temperature = b.temperature;
  if (typeof b.top_p === 'number') params.top_p = b.top_p;
  if (Array.isArray(b.stop_sequences)) params.stop = b.stop_sequences.filter((x): x is string => typeof x === 'string');
  const thinking = isObj(b.thinking) && (b.thinking.type === 'enabled' || b.thinking.type === 'adaptive');
  if (isObj(b.thinking)) params.reasoning = thinking;
  if (Array.isArray(b.tools) && b.tools.length) {
    params.tools = b.tools.filter(isObj).filter((t) => typeof t.name === 'string' && isObj(t.input_schema)).map((t) => ({
      type: 'function',
      function: { name: t.name, description: typeof t.description === 'string' ? t.description : '', parameters: t.input_schema },
    }));
    const tc = b.tool_choice;
    if (isObj(tc)) {
      if (tc.type === 'any') params.tool_choice = 'required';
      else if (tc.type === 'none') params.tool_choice = 'none';
      else if (tc.type === 'tool' && typeof tc.name === 'string') params.tool_choice = { type: 'function', function: { name: tc.name } };
      else params.tool_choice = 'auto';
    }
    if (!params.tools.length) delete params.tools;
  }
  return { messages, params, thinking };
}

/** collects streamed OpenAI tool-call fragments into whole calls */
export class ToolAcc {
  private readonly calls = new Map<number, ToolCall>();
  add(ds: ToolCallDelta[]): void {
    for (const d of ds) {
      let c = this.calls.get(d.index);
      if (!c) this.calls.set(d.index, (c = { id: d.id ?? `call_${randomId(9)}`, type: 'function', function: { name: '', arguments: '' } }));
      if (d.id) c.id = d.id;
      if (d.function?.name) c.function.name += d.function.name;
      if (d.function?.arguments) c.function.arguments += d.function.arguments;
    }
  }
  list(): ToolCall[] {
    return [...this.calls.entries()].sort((a, b) => a[0] - b[0]).map((e) => e[1]);
  }
}

function parseJson(s: string): unknown {
  try {
    return s ? JSON.parse(s) : {};
  } catch {
    return {};
  }
}

function sse(res: http.ServerResponse, data: unknown): void {
  res.write(`data: ${JSON.stringify(data)}\n\n`);
}

function sendJson(res: http.ServerResponse, status: number, body: unknown): void {
  if (res.headersSent) return void res.end();
  res.writeHead(status, { 'content-type': 'application/json' });
  res.end(JSON.stringify(body));
}

function readBody(req: http.IncomingMessage, max: number): Promise<string> {
  return new Promise((resolve, reject) => {
    const parts: Buffer[] = [];
    let n = 0;
    req.on('data', (d: Buffer) => {
      n += d.length;
      if (n > max) {
        reject(new Error('too large'));
        req.destroy();
        return;
      }
      parts.push(d);
    });
    req.on('end', () => resolve(Buffer.concat(parts).toString('utf8')));
    req.on('error', reject);
  });
}

