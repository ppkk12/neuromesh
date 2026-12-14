/**
 * Wire protocol of the pool (JSON text frames over WSS). Client = browser or the CLI API bridge, Worker = the native
 * worker CLI in front of llama-server. The Durable Object sits in the middle: neither side ever sees the other's
 * address. Validators are pure and shared by every party.
 *
 *   client -> DO:  hello · chat · cancel · ack · ping
 *   DO -> client:  ready · queued · start · delta · requeued · done · error · credit · pong
 *   worker -> DO:  register · hb · delta · done · error
 *   DO -> worker:  registered · active · job · cancel · credit · error
 *
 * Flow control: a client that says `flow: true` in hello acknowledges the delta bytes it has read (`ack`, cumulative
 * per job, at least every `ackBytes`); the DO keeps at most a window of unacknowledged output in flight, holds back
 * (coalesces) the rest, and cuts off a job whose client stopped reading (error `slow_client`).
 * Probe: right after `registered` the DO sends one tiny job (id `probe-…`, max_tokens 2); only a worker that answers
 * it joins the active pool (`active`).
 */
import { LIMITS } from './constants.js';

export const CREDIT_TOKEN_RE = /^[A-Za-z0-9_-]{32,64}$/;
export const JOB_ID_RE = /^[A-Za-z0-9_-]{1,64}$/;

export type Role = 'system' | 'user' | 'assistant' | 'tool';
export interface ToolCall {
  id: string;
  type: 'function';
  function: { name: string; arguments: string };
}
export interface ChatMessage {
  role: Role;
  content: string;
  /** assistant: tool calls it made (OpenAI shape) */
  tool_calls?: ToolCall[];
  /** tool: the call this message answers */
  tool_call_id?: string;
}
/** streamed tool-call fragment (OpenAI `delta.tool_calls[]`) */
export interface ToolCallDelta {
  index: number;
  id?: string;
  type?: 'function';
  function?: { name?: string; arguments?: string };
}

export interface GenParams {
  temperature?: number;
  top_p?: number;
  max_tokens?: number;
  /** thinking on/off (DeepSeek V4.1 chat template `thinking`) */
  reasoning?: boolean;
  stop?: string[];
  seed?: number;
  /** OpenAI function tools, passed to llama-server as is (size-bounded by the request limit) */
  tools?: unknown[];
  tool_choice?: unknown;
}

export interface Usage {
  prompt_tokens: number;
  completion_tokens: number;
}

export type Lane = 'priority' | 'free';
export type FinishReason = 'stop' | 'length' | 'tool_calls' | 'cancelled' | 'error';

export interface CreditInfo {
  balance: number;
  tier: number;
  tierName: string;
  /** true when the next job goes to the priority lane */
  priority: boolean;
}

// ---- client <-> DO ------------------------------------------------------------------------------------------
export type ClientToServer =
  | { t: 'hello'; token: string; client?: 'web' | 'api'; flow?: boolean }
  | { t: 'chat'; id: string; messages: ChatMessage[]; params?: GenParams; continue?: boolean }
  | { t: 'cancel'; id: string }
  /** cumulative delta bytes (UTF-8 of the c / r / tc payloads) read so far for job `id` */
  | { t: 'ack'; id: string; n: number }
  | { t: 'ping' };

export type ServerToClient =
  | { t: 'ready'; credit: CreditInfo; ackBytes?: number }
  | { t: 'queued'; id: string; lane: Lane; position: number; workers: number }
  | { t: 'start'; id: string }
  | { t: 'delta'; id: string; c?: string; r?: string; tc?: ToolCallDelta[] }
  | { t: 'requeued'; id: string; reset: boolean }
  | { t: 'done'; id: string; finish: FinishReason; usage: Usage; charged: number; credit: CreditInfo }
  | { t: 'error'; id?: string; code: string; message: string }
  | { t: 'credit'; credit: CreditInfo }
  | { t: 'pong' };

// ---- worker <-> DO ------------------------------------------------------------------------------------------
export interface WorkerSpec {
  model: string;
  vramGiB: number;
  ramGiB: number;
  ctx: number;
  slots: number;
  version: string;
  /** number of llama.cpp RPC peers the worker's llama-server spans (informational) */
  rpcPeers?: number;
}

export type WorkerToServer =
  | ({ t: 'register'; token: string } & WorkerSpec)
  | { t: 'hb'; ok: boolean }
  | { t: 'delta'; id: string; c?: string; r?: string; tc?: ToolCallDelta[] }
  | { t: 'done'; id: string; finish: 'stop' | 'length' | 'tool_calls'; usage?: Partial<Usage> }
  | { t: 'error'; id: string; code: string; message?: string };

export interface JobForWorker {
  t: 'job';
  id: string;
  messages: ChatMessage[];
  params: GenParams;
  /** continue the last assistant message (prefill) */
  continue: boolean;
}

export type ServerToWorker =
  | { t: 'registered'; workerId: string; credit: CreditInfo; heartbeatMs: number }
  /** the connection probe passed: user jobs follow */
  | { t: 'active' }
  | JobForWorker
  | { t: 'cancel'; id: string }
  | { t: 'credit'; credit: CreditInfo }
  | { t: 'error'; code: string; message: string };

// ---- validation ---------------------------------------------------------------------------------------------
export const isObj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);

type Ok<T> = { ok: true; value: T };
type Bad = { ok: false; code: string; message: string };
const bad = (code: string, message: string): Bad => ({ ok: false, code, message });

const num = (v: unknown, lo: number, hi: number): number | undefined =>
  typeof v === 'number' && Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : undefined;

/** normalise generation parameters (unknown keys dropped, numbers clamped) */
export function checkParams(p: unknown, maxTokensCap: number): GenParams {
  const o = isObj(p) ? p : {};
  const out: GenParams = {};
  const t = num(o.temperature, 0, 2);
  if (t !== undefined) out.temperature = t;
  const tp = num(o.top_p, 0, 1);
  if (tp !== undefined) out.top_p = tp;
  const mt = num(o.max_tokens, 1, maxTokensCap);
  out.max_tokens = Math.floor(mt ?? Math.min(LIMITS.defaultMaxTokens, maxTokensCap));
  if (typeof o.reasoning === 'boolean') out.reasoning = o.reasoning;
  if (Array.isArray(o.stop)) {
    const s = o.stop.filter((x): x is string => typeof x === 'string' && x.length > 0 && x.length <= 64).slice(0, 8);
    if (s.length) out.stop = s;
  }
  const seed = num(o.seed, 0, 2 ** 31 - 1);
  if (seed !== undefined) out.seed = Math.floor(seed);
  if (Array.isArray(o.tools) && o.tools.length > 0 && o.tools.length <= 128 && o.tools.every(isObj)) {
    out.tools = o.tools;
    if (o.tool_choice === 'auto' || o.tool_choice === 'none' || o.tool_choice === 'required' || isObj(o.tool_choice)) out.tool_choice = o.tool_choice;
  }
  return out;
}

export function checkMessages(v: unknown): Ok<ChatMessage[]> | Bad {
  if (!Array.isArray(v) || v.length === 0) return bad('bad_request', 'messages must be a non-empty array');
  if (v.length > LIMITS.maxMessages) return bad('too_long', `at most ${LIMITS.maxMessages} messages`);
  const out: ChatMessage[] = [];
  for (const m of v) {
    if (!isObj(m) || (m.role !== 'system' && m.role !== 'user' && m.role !== 'assistant' && m.role !== 'tool')) return bad('bad_request', 'message role must be system, user, assistant or tool');
    let content = m.content ?? '';
    // OpenAI content parts: keep the text parts only
    if (Array.isArray(content)) content = content.map((p) => (isObj(p) && p.type === 'text' && typeof p.text === 'string' ? p.text : '')).join('');
    if (typeof content !== 'string') return bad('bad_request', 'message content must be a string');
    const msg: ChatMessage = { role: m.role, content };
    if (m.role === 'assistant' && Array.isArray(m.tool_calls) && m.tool_calls.length) {
      const calls: ToolCall[] = [];
      for (const tc of m.tool_calls) {
        if (!isObj(tc) || typeof tc.id !== 'string' || !isObj(tc.function) || typeof tc.function.name !== 'string') return bad('bad_request', 'bad tool_calls entry');
        const args = tc.function.arguments;
        calls.push({ id: tc.id.slice(0, 128), type: 'function', function: { name: tc.function.name.slice(0, 128), arguments: typeof args === 'string' ? args : JSON.stringify(args ?? {}) } });
      }
      msg.tool_calls = calls;
    }
    if (m.role === 'tool') {
      if (typeof m.tool_call_id !== 'string') return bad('bad_request', 'tool message needs tool_call_id');
      msg.tool_call_id = m.tool_call_id.slice(0, 128);
    }
    out.push(msg);
  }
  return { ok: true, value: out };
}

export function checkChat(m: Record<string, unknown>): Ok<{ id: string; messages: ChatMessage[]; params: unknown; continue: boolean }> | Bad {
  if (typeof m.id !== 'string' || !JOB_ID_RE.test(m.id)) return bad('bad_request', 'id must match [A-Za-z0-9_-]{1,64}');
  const msgs = checkMessages(m.messages);
  if (!msgs.ok) return msgs;
  const cont = m.continue === true;
  if (cont && msgs.value[msgs.value.length - 1]!.role !== 'assistant') return bad('bad_request', 'continue needs a last assistant message');
  return { ok: true, value: { id: m.id, messages: msgs.value, params: m.params, continue: cont } };
}

export function checkRegister(m: Record<string, unknown>): Ok<WorkerSpec & { token: string }> | Bad {
  if (typeof m.token !== 'string' || !CREDIT_TOKEN_RE.test(m.token)) return bad('bad_token', 'token must be 32-64 chars of [A-Za-z0-9_-]');
  if (typeof m.model !== 'string' || m.model.length > 128) return bad('bad_request', 'model must be a string');
  const ctx = num(m.ctx, 0, 1 << 22);
  if (ctx === undefined || ctx < 512) return bad('bad_request', 'ctx must be >= 512');
  return {
    ok: true,
    value: {
      token: m.token,
      model: m.model,
      vramGiB: num(m.vramGiB, 0, LIMITS.maxWorkerMemGiB) ?? 0,
      ramGiB: num(m.ramGiB, 0, LIMITS.maxWorkerMemGiB) ?? 0,
      ctx: Math.floor(ctx),
      slots: Math.max(1, Math.floor(num(m.slots, 1, LIMITS.maxSlots) ?? 1)),
      version: typeof m.version === 'string' ? m.version.slice(0, 32) : '?',
      ...(typeof m.rpcPeers === 'number' ? { rpcPeers: Math.floor(num(m.rpcPeers, 0, 64) ?? 0) } : {}),
    },
  };
}

/** conservative token estimate of a text (~1 token per Japanese character, ~1 per 3 ASCII bytes) */
export function estimateTokens(s: string): number {
  let bytes = 0;
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    bytes += c < 0x80 ? 1 : c < 0x800 ? 2 : c >= 0xd800 && c < 0xdc00 ? (i++, 4) : 3;
  }
  return Math.ceil(bytes / 3);
}

export const promptTokensEstimate = (msgs: ChatMessage[], tools?: unknown[]): number =>
  msgs.reduce((a, m) => a + estimateTokens(m.content) + (m.tool_calls ? estimateTokens(JSON.stringify(m.tool_calls)) : 0) + 4, 0) +
  (tools ? estimateTokens(JSON.stringify(tools)) : 0);

/** validate streamed tool-call fragments from a worker (dropped when malformed) */
export function checkToolDeltas(v: unknown): ToolCallDelta[] | undefined {
  if (!Array.isArray(v) || v.length === 0 || v.length > 32) return undefined;
  const out: ToolCallDelta[] = [];
  for (const d of v) {
    if (!isObj(d) || typeof d.index !== 'number' || !Number.isInteger(d.index) || d.index < 0 || d.index > 127) return undefined;
    const x: ToolCallDelta = { index: d.index };
    if (typeof d.id === 'string') x.id = d.id.slice(0, 128);
    if (d.type === 'function') x.type = 'function';
    if (isObj(d.function)) {
      x.function = {};
      if (typeof d.function.name === 'string') x.function.name = d.function.name.slice(0, 128);
      if (typeof d.function.arguments === 'string') x.function.arguments = d.function.arguments;
    }
    out.push(x);
  }
  return out;
}

const enc = new TextEncoder();
/** bytes a delta counts for in flow control (the DO and the client must agree) */
export const deltaBytes = (c?: string, r?: string, tc?: ToolCallDelta[]): number =>
  (c ? enc.encode(c).length : 0) + (r ? enc.encode(r).length : 0) + (tc ? enc.encode(JSON.stringify(tc)).length : 0);

/** random url-safe id */
export function randomId(bytes = 12): string {
  const b = crypto.getRandomValues(new Uint8Array(bytes));
  let s = '';
  for (const x of b) s += String.fromCharCode(x);
  return btoa(s).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

/** a fresh anonymous credit token */
export const newCreditToken = (): string => randomId(32);
