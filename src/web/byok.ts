/**
 * Bring your own key: an OpenAI-compatible endpoint the browser calls directly when the pool has no workers (or
 * always, if the user wants). Base URL, key and model live in this browser's localStorage only; nothing about them is
 * ever sent to the NeuroMesh Worker or Durable Object. The endpoint must allow CORS (OpenAI, OpenRouter, DeepSeek and
 * llama-server do).
 */
import type { ChatMessage, GenParams } from '../pool/protocol.js';

export type ByokMode = 'auto' | 'always' | 'off';
export interface ByokConfig {
  base: string;
  key: string;
  model: string;
  mode: ByokMode;
}
export const BYOK_KEY = 'nm.byok';

export function loadByok(): ByokConfig | null {
  try {
    const v = JSON.parse(localStorage.getItem(BYOK_KEY) ?? 'null') as Partial<ByokConfig> | null;
    if (!v || typeof v.base !== 'string' || typeof v.key !== 'string') return null;
    return { base: v.base, key: v.key, model: typeof v.model === 'string' ? v.model : '', mode: v.mode === 'always' || v.mode === 'off' ? v.mode : 'auto' };
  } catch {
    return null;
  }
}

export function saveByok(c: ByokConfig): void {
  localStorage.setItem(BYOK_KEY, JSON.stringify(c));
}

export function forgetByok(): void {
  localStorage.removeItem(BYOK_KEY);
}

/** https only, except plain http to this machine (a local llama-server) */
export function validBase(base: string): boolean {
  try {
    const u = new URL(base);
    if (u.username || u.password) return false;
    return u.protocol === 'https:' || (u.protocol === 'http:' && /^(localhost|127\.0\.0\.1|\[::1\])$/.test(u.hostname));
  } catch {
    return false;
  }
}

/** `https://api.openai.com/v1` -> `https://api.openai.com/v1/chat/completions` (a full endpoint URL is kept) */
export function chatUrl(base: string): string {
  const b = base.trim().replace(/\/+$/, '');
  return /\/chat\/completions$/.test(b) ? b : `${b}/chat/completions`;
}

/** should this request go to the user's own API? */
export function useByok(c: ByokConfig | null, onlineWorkers: number | null): boolean {
  if (!c || !c.key || !validBase(c.base) || c.mode === 'off') return false;
  return c.mode === 'always' || onlineWorkers === 0;
}

export class ByokError extends Error {}

export interface ByokResult {
  finish: 'stop' | 'length' | 'cancelled';
  completionTokens?: number;
}

/** read an SSE body: one callback per `data:` payload (the `[DONE]` sentinel ends it) */
export async function readSse(body: ReadableStream<Uint8Array>, onData: (json: unknown) => void): Promise<void> {
  const reader = body.getReader();
  const dec = new TextDecoder();
  let buf = '';
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i: number;
    while ((i = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, i).replace(/\r$/, '');
      buf = buf.slice(i + 1);
      if (!line.startsWith('data:')) continue;
      const data = line.slice(5).trim();
      if (data === '[DONE]') return;
      try {
        onData(JSON.parse(data));
      } catch {
        /* keep-alive or a partial line */
      }
    }
  }
}

/** stream a chat completion from the user's endpoint (reasoning_content / reasoning arrive as `r`) */
export async function byokChat(
  c: ByokConfig,
  messages: ChatMessage[],
  params: GenParams,
  onDelta: (content: string, reasoning: string) => void,
  signal: AbortSignal,
): Promise<ByokResult> {
  const body: Record<string, unknown> = { model: c.model || 'deepseek-chat', messages, stream: true, stream_options: { include_usage: true } };
  if (params.temperature !== undefined) body.temperature = params.temperature;
  if (params.max_tokens !== undefined) body.max_tokens = params.max_tokens;
  let r: Response;
  try {
    r = await fetch(chatUrl(c.base), {
      method: 'POST',
      headers: { 'content-type': 'application/json', authorization: `Bearer ${c.key}` },
      body: JSON.stringify(body),
      signal,
      referrerPolicy: 'no-referrer',
      credentials: 'omit',
    });
  } catch (e) {
    if (signal.aborted) return { finish: 'cancelled' };
    throw new ByokError(e instanceof Error ? e.message : 'network error');
  }
  if (!r.ok || !r.body) {
    const j = (await r.json().catch(() => null)) as { error?: { message?: string } | string } | null;
    const m = typeof j?.error === 'string' ? j.error : j?.error?.message;
    throw new ByokError(`HTTP ${r.status}${m ? ` — ${m.slice(0, 200)}` : ''}`);
  }
  let finish: ByokResult['finish'] = 'stop';
  let completionTokens: number | undefined;
  try {
    await readSse(r.body, (d) => {
      const o = d as { choices?: { delta?: { content?: string; reasoning_content?: string; reasoning?: string }; finish_reason?: string | null }[]; usage?: { completion_tokens?: number } };
      const ch = o.choices?.[0];
      const delta = ch?.delta;
      const cc = typeof delta?.content === 'string' ? delta.content : '';
      const rr = typeof delta?.reasoning_content === 'string' ? delta.reasoning_content : typeof delta?.reasoning === 'string' ? delta.reasoning : '';
      if (cc || rr) onDelta(cc, rr);
      if (ch?.finish_reason === 'length') finish = 'length';
      if (typeof o.usage?.completion_tokens === 'number') completionTokens = o.usage.completion_tokens;
    });
  } catch (e) {
    if (signal.aborted) return { finish: 'cancelled', ...(completionTokens !== undefined ? { completionTokens } : {}) };
    throw new ByokError(e instanceof Error ? e.message : 'stream error');
  }
  return { finish, ...(completionTokens !== undefined ? { completionTokens } : {}) };
}
