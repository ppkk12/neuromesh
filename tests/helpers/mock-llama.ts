/**
 * llama-server compatible test server (the endpoints the worker CLI uses): /health, /v1/models, /props and streamed
 * /v1/chat/completions with `reasoning_content`, `tool_calls`, `usage` and `timings`, like llama.cpp's server.
 * Reply: "応答: <last user text>" (or the continuation " …続き" when the conversation ends with an assistant message).
 * It also answers CORS preflights (the web UI's BYOK fallback calls it straight from the browser) and records the
 * Authorization header of each chat request.
 */
import http from 'node:http';
import type { AddressInfo } from 'node:net';

export interface MockLlamaOptions {
  model?: string;
  ctx?: number;
  slots?: number;
  /** delay between streamed chunks */
  tokenDelayMs?: number;
  /** break the TCP connection after this many content chunks on the first N requests */
  crashAfter?: { chunks: number; times: number };
  healthy?: boolean;
  /** DeepSeek without a reasoning parser: the reasoning arrives inline as "<think>…</think>" in the content */
  inlineThink?: boolean;
}

export interface MockLlama {
  url: string;
  port: number;
  requests: Record<string, unknown>[];
  /** Authorization header of each /v1/chat/completions request */
  auths: (string | undefined)[];
  opts: MockLlamaOptions;
  close(): Promise<void>;
}

export const replyFor = (messages: { role: string; content: string }[]): string[] => {
  const last = messages[messages.length - 1]!;
  if (last.role === 'assistant') return [' …', '続き', 'です。'];
  const user = [...messages].reverse().find((m) => m.role === 'user')?.content ?? '';
  return ['応答', ': ', ...Array.from(user.slice(0, 40))];
};

export async function startMockLlama(o: MockLlamaOptions = {}): Promise<MockLlama> {
  const opts: MockLlamaOptions = { model: 'DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00001-of-00007.gguf', ctx: 8192, slots: 2, tokenDelayMs: 5, healthy: true, ...o };
  const requests: Record<string, unknown>[] = [];
  const auths: (string | undefined)[] = [];
  let crashes = 0;
  const server = http.createServer(async (req, res) => {
    const url = new URL(req.url ?? '/', 'http://x');
    res.setHeader('access-control-allow-origin', '*');
    if (req.method === 'OPTIONS') {
      return void res.writeHead(204, { 'access-control-allow-methods': 'POST, GET, OPTIONS', 'access-control-allow-headers': 'authorization, content-type', 'access-control-max-age': '600' }).end();
    }
    if (url.pathname === '/health') return void res.writeHead(opts.healthy ? 200 : 503).end(JSON.stringify({ status: opts.healthy ? 'ok' : 'loading' }));
    if (url.pathname === '/v1/models') return void res.writeHead(200, { 'content-type': 'application/json' }).end(JSON.stringify({ object: 'list', data: [{ id: opts.model, object: 'model' }] }));
    if (url.pathname === '/props') return void res.writeHead(200, { 'content-type': 'application/json' }).end(JSON.stringify({ default_generation_settings: { n_ctx: opts.ctx }, total_slots: opts.slots, model_path: `/models/${opts.model}`, build_info: 'b13171-mock' }));
    if (url.pathname !== '/v1/chat/completions' || req.method !== 'POST') return void res.writeHead(404).end();
    let raw = '';
    for await (const c of req) raw += c;
    const body = JSON.parse(raw) as { messages: { role: string; content: string }[]; max_tokens?: number; tools?: unknown[]; chat_template_kwargs?: { thinking?: boolean } };
    requests.push(body);
    auths.push(req.headers.authorization);
    const prompt = body.messages.map((m) => m.content).join('');
    if (prompt.length > (opts.ctx ?? 8192) * 4) return void res.writeHead(400).end(JSON.stringify({ error: { message: 'the request exceeds the available context size' } }));
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    const send = (d: unknown) => res.write(`data: ${JSON.stringify(d)}\n\n`);
    const wait = () => new Promise((r) => setTimeout(r, opts.tokenDelayMs));
    let n = 0;
    // counted when it actually happens (the pool's 2-token connection probe never reaches the crash point)
    const crash = opts.crashAfter && crashes < opts.crashAfter.times ? opts.crashAfter.chunks : -1;
    if (body.chat_template_kwargs?.thinking) {
      for (const r of ['考え', '中…']) {
        send({ choices: [{ delta: { reasoning_content: r }, finish_reason: null }] });
        await wait();
      }
    }
    const wantsTool = Array.isArray(body.tools) && /tool|ツール/.test(body.messages[body.messages.length - 1]!.content) && body.messages[body.messages.length - 1]!.role === 'user';
    if (wantsTool) {
      const fn = (body.tools![0] as { function: { name: string } }).function.name;
      send({ choices: [{ delta: { tool_calls: [{ index: 0, id: 'call_1', type: 'function', function: { name: fn, arguments: '' } }] }, finish_reason: null }] });
      for (const part of ['{"city"', ':"Tokyo"}']) {
        await wait();
        send({ choices: [{ delta: { tool_calls: [{ index: 0, function: { arguments: part } }] }, finish_reason: null }] });
      }
      send({ choices: [{ delta: {}, finish_reason: 'tool_calls' }], usage: { prompt_tokens: 20, completion_tokens: 6 }, timings: { predicted_per_second: 42 } });
      return void res.end('data: [DONE]\n\n');
    }
    const reply = [...(opts.inlineThink ? ['<think>', '推論', 'の途中', '</think>', '\n\n'] : []), ...replyFor(body.messages)];
    const parts = reply.slice(0, Math.max(1, body.max_tokens ?? 1000));
    for (const p of parts) {
      if (res.destroyed) return;
      if (n === crash) {
        crashes++;
        return void res.socket?.destroy();
      }
      send({ choices: [{ delta: { content: p }, finish_reason: null }] });
      n++;
      await wait();
    }
    send({ choices: [{ delta: {}, finish_reason: parts.length < reply.length ? 'length' : 'stop' }], usage: { prompt_tokens: Math.ceil(prompt.length / 2), completion_tokens: parts.length }, timings: { predicted_per_second: 123.4, prompt_per_second: 456 } });
    res.end('data: [DONE]\n\n');
  });
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', r));
  const port = (server.address() as AddressInfo).port;
  return {
    url: `http://127.0.0.1:${port}`,
    port,
    requests,
    auths,
    opts,
    close: () => new Promise((r) => { server.closeAllConnections(); server.close(() => r()); }),
  };
}
