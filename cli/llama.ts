/**
 * llama.cpp `llama-server` adapter: health/props, streamed OpenAI chat completions (SSE), and spawning a local
 * llama-server (optionally spanning other PCs through llama.cpp RPC: `--rpc host:port,...`).
 * Nothing here prints request or response text.
 */
import { spawn, type ChildProcess } from 'node:child_process';
import type { ChatMessage, GenParams, ToolCallDelta, Usage } from '../src/pool/protocol.js';

export interface LlamaInfo {
  model: string;
  ctx: number;
  slots: number;
  build?: string;
}

export async function llamaHealthy(base: string, signal?: AbortSignal): Promise<boolean> {
  try {
    const r = await fetch(`${base}/health`, { signal: signal ?? AbortSignal.timeout(5000) });
    return r.ok;
  } catch {
    return false;
  }
}

/** model id, context per slot and slot count reported by llama-server */
export async function llamaInfo(base: string): Promise<LlamaInfo> {
  let model = '';
  try {
    const r = await fetch(`${base}/v1/models`, { signal: AbortSignal.timeout(10_000) });
    const j = (await r.json()) as { data?: { id?: string }[] };
    model = j.data?.[0]?.id ?? '';
  } catch {
    /* older builds */
  }
  let ctx = 4096;
  let slots = 1;
  let build: string | undefined;
  try {
    const r = await fetch(`${base}/props`, { signal: AbortSignal.timeout(10_000) });
    const p = (await r.json()) as {
      default_generation_settings?: { n_ctx?: number };
      n_ctx?: number;
      total_slots?: number;
      model_path?: string;
      build_info?: string;
    };
    ctx = p.default_generation_settings?.n_ctx ?? p.n_ctx ?? ctx;
    slots = p.total_slots ?? slots;
    build = p.build_info;
    if (!model && p.model_path) model = p.model_path;
  } catch {
    /* keep defaults */
  }
  // a path or file name -> its base name
  model = model.split(/[\\/]/).pop() ?? model;
  return { model, ctx, slots, ...(build ? { build } : {}) };
}

export interface StreamOut {
  onDelta(content: string, reasoning: string, toolCalls?: ToolCallDelta[]): void;
}

export interface StreamResult {
  finish: 'stop' | 'length' | 'tool_calls';
  usage: Partial<Usage>;
  /** llama-server timings (generation speed) */
  genTps?: number;
  promptTps?: number;
}

export class LlamaError extends Error {
  constructor(readonly code: string, message: string) {
    super(message);
  }
}

/** one streamed chat completion against llama-server */
export async function llamaChat(base: string, messages: ChatMessage[], params: GenParams, cont: boolean, out: StreamOut, signal: AbortSignal): Promise<StreamResult> {
  const body: Record<string, unknown> = {
    messages,
    stream: true,
    stream_options: { include_usage: true },
    max_tokens: params.max_tokens,
    cache_prompt: true,
  };
  if (params.temperature !== undefined) body.temperature = params.temperature;
  if (params.top_p !== undefined) body.top_p = params.top_p;
  if (params.stop) body.stop = params.stop;
  if (params.seed !== undefined) body.seed = params.seed;
  if (params.tools) {
    body.tools = params.tools;
    if (params.tool_choice !== undefined) body.tool_choice = params.tool_choice;
  }
  if (params.reasoning !== undefined) {
    // DeepSeek V4.x templates read `thinking`; Qwen-style templates read `enable_thinking`
    body.chat_template_kwargs = { thinking: params.reasoning, enable_thinking: params.reasoning };
  }
  // `cont`: the conversation ends with the assistant message to continue; llama-server prefills it
  // (its default `--prefill-assistant` behaviour), so nothing extra is sent.
  void cont;
  let r: Response;
  try {
    r = await fetch(`${base}/v1/chat/completions`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body), signal });
  } catch (e) {
    if (signal.aborted) throw new LlamaError('cancelled', 'cancelled');
    throw new LlamaError('llama_unreachable', 'llama-server is not reachable');
  }
  if (!r.ok || !r.body) {
    const text = await r.text().catch(() => '');
    // the status text of llama-server tells context overflows apart (no prompt content in it)
    if (r.status === 400 && /context|exceed|too long|n_ctx/i.test(text)) throw new LlamaError('too_long', 'prompt exceeds the context');
    throw new LlamaError('llama_error', `llama-server answered ${r.status}`);
  }
  const res: StreamResult = { finish: 'stop', usage: {} };
  const dec = new TextDecoder();
  let buf = '';
  const reader = r.body.getReader();
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let nl: number;
      while ((nl = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, nl).replace(/\r$/, '');
        buf = buf.slice(nl + 1);
        if (!line.startsWith('data:')) continue;
        const data = line.slice(5).trim();
        if (!data || data === '[DONE]') continue;
        let ev: {
          choices?: { delta?: { content?: string | null; reasoning_content?: string | null; tool_calls?: ToolCallDelta[] }; finish_reason?: string | null }[];
          usage?: { prompt_tokens?: number; completion_tokens?: number };
          timings?: { predicted_per_second?: number; prompt_per_second?: number };
          error?: unknown;
        };
        try {
          ev = JSON.parse(data);
        } catch {
          continue;
        }
        if (ev.error) throw new LlamaError('llama_error', 'llama-server reported an error');
        const ch = ev.choices?.[0];
        if (ch?.delta) {
          const c = ch.delta.content ?? '';
          const rs = ch.delta.reasoning_content ?? '';
          const tc = Array.isArray(ch.delta.tool_calls) && ch.delta.tool_calls.length ? ch.delta.tool_calls : undefined;
          if (c || rs || tc) out.onDelta(c, rs, tc);
        }
        if (ch?.finish_reason) res.finish = ch.finish_reason === 'length' ? 'length' : ch.finish_reason === 'tool_calls' ? 'tool_calls' : 'stop';
        if (ev.usage) res.usage = { prompt_tokens: ev.usage.prompt_tokens, completion_tokens: ev.usage.completion_tokens };
        if (ev.timings) {
          res.genTps = ev.timings.predicted_per_second;
          res.promptTps = ev.timings.prompt_per_second;
        }
      }
    }
  } catch (e) {
    if (signal.aborted) throw new LlamaError('cancelled', 'cancelled');
    if (e instanceof LlamaError) throw e;
    throw new LlamaError('llama_stream', 'stream from llama-server broke');
  }
  return res;
}

export interface SpawnOptions {
  bin: string;
  model: string;
  port: number;
  ctx: number;
  slots: number;
  /** GPU layers; unset = let llama.cpp decide (with fit) */
  ngl?: number;
  /** --fit on: llama.cpp sizes unset offload arguments to the device memory */
  fit?: boolean;
  rpcPeers: string[];
  nCpuMoe?: number;
  extra: string[];
  /** show llama-server's own log (model loading). It never prints prompts at its default verbosity. */
  showLog: boolean;
}

export function llamaArgs(o: SpawnOptions): string[] {
  const a = [
    '-m', o.model, '--jinja', '-c', String(o.ctx * o.slots), '--parallel', String(o.slots),
    '--host', '127.0.0.1', '--port', String(o.port), '--no-webui',
  ];
  if (o.ngl !== undefined) a.push('-ngl', String(o.ngl));
  if (o.fit) a.push('--fit', 'on');
  if (o.rpcPeers.length) a.push('--rpc', o.rpcPeers.join(','));
  if (o.nCpuMoe !== undefined) a.push('--n-cpu-moe', String(o.nCpuMoe));
  return [...a, ...o.extra];
}

/** start llama-server; resolves when /health is ok. The process is killed with ours. */
export async function spawnLlama(o: SpawnOptions, onLine?: (l: string) => void): Promise<{ proc: ChildProcess; url: string; tail: string[] }> {
  const tail: string[] = [];
  const proc = spawn(o.bin, llamaArgs(o), { stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
  const keep = (d: Buffer) => {
    for (const l of d.toString().split(/\r?\n/)) {
      if (!l) continue;
      tail.push(l);
      if (tail.length > 40) tail.shift();
      if (o.showLog) onLine?.(l);
    }
  };
  proc.stdout?.on('data', keep);
  proc.stderr?.on('data', keep);
  const kill = () => {
    try {
      proc.kill();
    } catch {
      /* gone */
    }
  };
  process.once('exit', kill);
  const url = `http://127.0.0.1:${o.port}`;
  const t0 = Date.now();
  for (;;) {
    if (proc.exitCode !== null || proc.signalCode !== null) throw new Error(`llama-server exited (${proc.exitCode ?? proc.signalCode}). Last lines:\n${tail.slice(-15).join('\n')}`);
    if (await llamaHealthy(url)) return { proc, url, tail };
    // a 138 GB model can take many minutes to map and offload
    if (Date.now() - t0 > 60 * 60_000) {
      kill();
      throw new Error('llama-server did not become ready within 60 minutes');
    }
    await new Promise((r) => setTimeout(r, 1000));
  }
}
