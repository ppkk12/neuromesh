/**
 * Pool client over one WSS connection to the Durable Object (browser and Node >= 22: both have a global WebSocket).
 * Multiplexes jobs by id, reconnects with backoff. A job whose connection drops fails with `disconnected` (the DO
 * cancels it on its side); callers decide whether to retry.
 * Flow control: the client acknowledges the delta bytes it consumed (hello `flow: true`); a consumer that cannot keep
 * up (`canAck()` false, e.g. an HTTP response that is backed up) simply stops acknowledging and the DO holds back.
 */
import type { ChatMessage, CreditInfo, FinishReason, GenParams, Lane, ServerToClient, ToolCallDelta, Usage } from './protocol.js';
import { deltaBytes, randomId } from './protocol.js';

export interface JobHandlers {
  onQueued?(lane: Lane, position: number, workers: number): void;
  onStart?(): void;
  onDelta?(content: string, reasoning: string, toolCalls?: ToolCallDelta[]): void;
  /** the worker vanished: generation restarts elsewhere (reset: discard what was shown so far) */
  onRequeued?(reset: boolean): void;
  /** false while the consumer is backed up: acknowledgements wait (the DO then holds the stream back) */
  canAck?(): boolean;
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
  /** delta bytes received / acknowledged */
  rx: number;
  acked: number;
  ackTimer?: ReturnType<typeof setTimeout>;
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
  /** acknowledge at least every this many delta bytes (from `ready`; 0: the DO does not do flow control) */
  private ackBytes = 0;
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
      ws.onopen = () => ws.send(JSON.stringify({ t: 'hello', token: this.o.token, client: this.o.client ?? 'web', flow: true }));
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
          this.ackBytes = typeof m.ackBytes === 'number' && m.ackBytes > 0 ? m.ackBytes : 0;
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
          if (p.ackTimer) clearTimeout(p.ackTimer);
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
      case 'delta': {
        const p = this.jobs.get(m.id);
        if (!p) return;
        p.h.onDelta?.(m.c ?? '', m.r ?? '', m.tc);
        p.rx += deltaBytes(m.c, m.r, m.tc);
        this.maybeAck(m.id, p);
        return;
      }
      case 'requeued':
        this.jobs.get(m.id)?.h.onRequeued?.(m.reset);
        return;
      case 'done': {
        const p = this.jobs.get(m.id);
        if (!p) return;
        this.jobs.delete(m.id);
        if (p.ackTimer) clearTimeout(p.ackTimer);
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
        if (p.ackTimer) clearTimeout(p.ackTimer);
        p.reject(new PoolError(m.code, m.message));
        return;
      }
    }
  }

  /** acknowledge the consumed bytes of a job when enough arrived and the consumer keeps up (else retry shortly) */
  private maybeAck(id: string, p: Pending): void {
    if (!this.ackBytes || p.ackTimer || p.rx - p.acked < this.ackBytes) return;
    if (p.h.canAck && !p.h.canAck()) {
      p.ackTimer = setTimeout(() => {
        p.ackTimer = undefined;
        if (this.jobs.get(id) === p) this.maybeAck(id, p);
      }, 50);
      return;
    }
    if (this.ws?.readyState !== 1) return;
    p.acked = p.rx;
    this.ws.send(JSON.stringify({ t: 'ack', id, n: p.rx }));
  }

  /** start a chat job; `cancel()` stops it (resolves with finish 'cancelled') */
  chat(messages: ChatMessage[], params: GenParams, h: JobHandlers = {}, opts: { continue?: boolean } = {}): { id: string; done: Promise<JobResult>; cancel(): void } {
    const id = randomId(9);
    const done = (async () => {
      await this.connect();
      return new Promise<JobResult>((resolve, reject) => {
        this.jobs.set(id, { h, resolve, reject, rx: 0, acked: 0 });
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
