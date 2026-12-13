/**
 * Pool client over one WSS connection to the Durable Object (browser and Node >= 22: both have a global WebSocket).
 * Multiplexes jobs by id, reconnects with backoff. A job whose connection drops fails with `disconnected` (the DO
 * cancels it on its side); callers decide whether to retry.
 */
import type { ChatMessage, CreditInfo, FinishReason, GenParams, Lane, ServerToClient, ToolCallDelta, Usage } from './protocol.js';
import { randomId } from './protocol.js';

export interface JobHandlers {
  onQueued?(lane: Lane, position: number, workers: number): void;
  onStart?(): void;
  onDelta?(content: string, reasoning: string, toolCalls?: ToolCallDelta[]): void;
  /** the worker vanished: generation restarts elsewhere (reset: discard what was shown so far) */
  onRequeued?(reset: boolean): void;
}

export interface JobResult {
  finish: FinishReason;
  usage: Usage;
  charged: number;
  credit: CreditInfo;
}

export class PoolError extends Error {
  constructor(readonly code: string, message: string) {
    super(message);
  }
}

interface Pending {
  h: JobHandlers;
  resolve(r: JobResult): void;
  reject(e: PoolError): void;
}

export interface PoolClientOptions {
  /** wss://host/ws/client */
  url: string;
  token: string;
  client?: 'web' | 'api';
  onCredit?(c: CreditInfo): void;
  onState?(s: 'connecting' | 'open' | 'closed'): void;
}

export class PoolClient {
  private ws: WebSocket | null = null;
  private opening: Promise<void> | null = null;
  private readonly jobs = new Map<string, Pending>();
  private closed = false;
  private backoff = 500;
  credit: CreditInfo | null = null;

  constructor(private readonly o: PoolClientOptions) {}

  /** connect (idempotent); resolves after `ready` */
  connect(): Promise<void> {
    if (this.ws && this.ws.readyState === 1 && this.credit) return Promise.resolve();
    if (this.opening) return this.opening;
    this.closed = false;
    this.o.onState?.('connecting');
    this.opening = new Promise<void>((resolve, reject) => {
      let settled = false;
      const ws = new WebSocket(this.o.url);
      this.ws = ws;
      const timer = setTimeout(() => {
        if (!settled) {
          settled = true;
          try { ws.close(); } catch { /* ignore */ }
          reject(new PoolError('connect_timeout', 'could not reach the pool'));
        }
      }, 15_000);
      ws.onopen = () => ws.send(JSON.stringify({ t: 'hello', token: this.o.token, client: this.o.client ?? 'web' }));
      ws.onmessage = (ev) => {
        let m: ServerToClient;
        try {
          m = JSON.parse(typeof ev.data === 'string' ? ev.data : '') as ServerToClient;
        } catch {
          return;
        }
        if (m.t === 'ready' && !settled) {
          settled = true;
          clearTimeout(timer);
          this.backoff = 500;
          this.credit = m.credit;
          this.o.onCredit?.(m.credit);
          this.o.onState?.('open');
          resolve();
          return;
        }
        if (m.t === 'error' && !m.id && !settled) {
          settled = true;
          clearTimeout(timer);
          reject(new PoolError(m.code, m.message));
          return;
        }
        this.onMessage(m);
      };
      ws.onclose = () => {
        clearTimeout(timer);
        if (this.ws === ws) this.ws = null;
        this.credit = null;
        this.opening = null;
        this.o.onState?.('closed');
        for (const [id, p] of this.jobs) {
          this.jobs.delete(id);
          p.reject(new PoolError('disconnected', 'connection to the pool was lost'));
        }
        if (!settled) {
          settled = true;
          reject(new PoolError('connect_failed', 'could not reach the pool'));
        }
      };
      ws.onerror = () => { /* onclose follows */ };
    }).finally(() => {
      this.opening = null;
    });
    return this.opening;
  }

  private onMessage(m: ServerToClient): void {
    switch (m.t) {
      case 'credit':
        this.credit = m.credit;
        this.o.onCredit?.(m.credit);
        return;
      case 'queued':
        this.jobs.get(m.id)?.h.onQueued?.(m.lane, m.position, m.workers);
        return;
      case 'start':
        this.jobs.get(m.id)?.h.onStart?.();
        return;
      case 'delta':
        this.jobs.get(m.id)?.h.onDelta?.(m.c ?? '', m.r ?? '', m.tc);
        return;
      case 'requeued':
        this.jobs.get(m.id)?.h.onRequeued?.(m.reset);
        return;
      case 'done': {
        const p = this.jobs.get(m.id);
        if (!p) return;
        this.jobs.delete(m.id);
        this.credit = m.credit;
        this.o.onCredit?.(m.credit);
        p.resolve({ finish: m.finish, usage: m.usage, charged: m.charged, credit: m.credit });
        return;
      }
      case 'error': {
        if (!m.id) return;
        const p = this.jobs.get(m.id);
        if (!p) return;
        this.jobs.delete(m.id);
        p.reject(new PoolError(m.code, m.message));
        return;
      }
    }
  }

  /** start a chat job; `cancel()` stops it (resolves with finish 'cancelled') */
  chat(messages: ChatMessage[], params: GenParams, h: JobHandlers = {}, opts: { continue?: boolean } = {}): { id: string; done: Promise<JobResult>; cancel(): void } {
    const id = randomId(9);
    const done = (async () => {
      await this.connect();
      return new Promise<JobResult>((resolve, reject) => {
        this.jobs.set(id, { h, resolve, reject });
        this.ws!.send(JSON.stringify({ t: 'chat', id, messages, params, ...(opts.continue ? { continue: true } : {}) }));
      });
    })();
    return {
      id,
      done,
      cancel: () => {
        if (this.ws?.readyState === 1 && this.jobs.has(id)) this.ws.send(JSON.stringify({ t: 'cancel', id }));
      },
    };
  }

  close(): void {
    this.closed = true;
    try { this.ws?.close(1000, 'bye'); } catch { /* ignore */ }
  }

  get isClosed(): boolean {
    return this.closed;
  }

  /** wait before the next reconnect attempt (exponential, max 15 s) */
  nextBackoff(): number {
    const b = this.backoff;
    this.backoff = Math.min(15_000, this.backoff * 2);
    return b + Math.floor(Math.random() * 250);
  }
}

/** ws(s) URL of a pool endpoint from the page/server origin (`https://x` -> `wss://x/ws/client`) */
export function poolWsUrl(origin: string, kind: 'client' | 'worker'): string {
  const u = new URL(origin);
  u.protocol = u.protocol === 'http:' || u.protocol === 'ws:' ? 'ws:' : 'wss:';
  u.pathname = `/ws/${kind}`;
  u.search = '';
  u.hash = '';
  return u.toString();
}
