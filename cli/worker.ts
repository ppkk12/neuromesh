/**
 * Worker mode: keep one WSS connection to the pool's Durable Object, register this machine's llama-server, run the
 * jobs the DO dispatches and stream tokens back. Reconnects with backoff; heartbeats carry llama-server health.
 * Zero-log: prompts and outputs are never printed or written anywhere; status lines carry counts and speeds only.
 */
import { HEARTBEAT } from '../src/pool/constants.js';
import type { JobForWorker, ServerToWorker, WorkerSpec } from '../src/pool/protocol.js';
import { LlamaError, llamaChat, llamaHealthy, llamaInfo } from './llama.js';

export interface WorkerOptions {
  server: string;
  token: string;
  llamaUrl: string;
  vramGiB: number;
  ramGiB: number;
  /** override of the context per slot reported by llama-server */
  ctx?: number;
  slots?: number;
  rpcPeers: number;
  version: string;
  verbose: boolean;
  log(s: string): void;
}

export interface WorkerStats {
  jobs: number;
  tokens: number;
  balance: number;
  connected: boolean;
  /** jobs running right now */
  active: number;
  /** generation speed of the last job */
  lastTps: number;
  workerId: string;
}

export interface WorkerHandle {
  stop(): void;
  readonly stats: WorkerStats;
  /** resolves after the first successful registration */
  registered: Promise<string>;
}

export function runWorker(o: WorkerOptions): WorkerHandle {
  const stats: WorkerStats = { jobs: 0, tokens: 0, balance: 0, connected: false, active: 0, lastTps: 0, workerId: '' };
  let stopped = false;
  let ws: WebSocket | null = null;
  let backoff = 1000;
  let hbTimer: ReturnType<typeof setInterval> | null = null;
  const running = new Map<string, AbortController>();
  let resolveReg!: (id: string) => void;
  const registered = new Promise<string>((r) => (resolveReg = r));

  const send = (m: unknown) => {
    if (ws?.readyState === 1) ws.send(JSON.stringify(m));
  };

  async function job(j: JobForWorker): Promise<void> {
    const ac = new AbortController();
    running.set(j.id, ac);
    stats.active = running.size;
    const t0 = Date.now();
    let n = 0;
    try {
      const r = await llamaChat(o.llamaUrl, j.messages, j.params, j.continue, {
        onDelta(c, r, tc) {
          n++;
          send({ t: 'delta', id: j.id, ...(c ? { c } : {}), ...(r ? { r } : {}), ...(tc ? { tc } : {}) });
        },
      }, ac.signal);
      send({ t: 'done', id: j.id, finish: r.finish, usage: r.usage });
      stats.jobs++;
      stats.tokens += r.usage.completion_tokens ?? n;
      const tps = r.genTps ?? (n / Math.max(0.001, (Date.now() - t0) / 1000));
      stats.lastTps = Math.round(tps * 10) / 10;
      o.log(`job done · ${r.usage.completion_tokens ?? n} tokens · ${tps.toFixed(1)} tok/s · total ${stats.jobs} jobs`);
    } catch (e) {
      const code = e instanceof LlamaError ? e.code : 'worker_error';
      if (code !== 'cancelled') {
        send({ t: 'error', id: j.id, code });
        o.log(`job failed: ${code}`);
      }
    } finally {
      running.delete(j.id);
      stats.active = running.size;
    }
  }

  async function connect(): Promise<void> {
    if (stopped) return;
    let spec: WorkerSpec;
    try {
      const info = await llamaInfo(o.llamaUrl);
      spec = {
        model: info.model,
        vramGiB: o.vramGiB,
        ramGiB: o.ramGiB,
        ctx: o.ctx ?? info.ctx,
        slots: o.slots ?? info.slots,
        version: o.version,
        rpcPeers: o.rpcPeers,
      };
    } catch {
      o.log('llama-server not reachable, retrying…');
      return void setTimeout(connect, backoffNext());
    }
    const sock = new WebSocket(o.server);
    ws = sock;
    sock.onopen = () => sock.send(JSON.stringify({ t: 'register', token: o.token, ...spec }));
    sock.onmessage = (ev) => {
      let m: ServerToWorker;
      try {
        m = JSON.parse(String(ev.data)) as ServerToWorker;
      } catch {
        return;
      }
      switch (m.t) {
        case 'registered':
          backoff = 1000;
          stats.connected = true;
          stats.balance = m.credit.balance;
          stats.workerId = m.workerId;
          o.log(`registered as ${m.workerId} · ${spec.model} · ctx ${spec.ctx} × ${spec.slots} slot(s) · ${o.vramGiB} GiB VRAM + ${o.ramGiB} GiB RAM · credit ${m.credit.balance.toFixed(2)}`);
          resolveReg(m.workerId);
          if (hbTimer) clearInterval(hbTimer);
          hbTimer = setInterval(async () => send({ t: 'hb', ok: await llamaHealthy(o.llamaUrl) }), m.heartbeatMs || HEARTBEAT.intervalMs);
          return;
        case 'job':
          void job(m);
          return;
        case 'cancel':
          running.get(m.id)?.abort();
          return;
        case 'credit':
          stats.balance = m.credit.balance;
          if (o.verbose) o.log(`credit ${m.credit.balance.toFixed(2)} (${m.credit.tierName})`);
          return;
        case 'error':
          o.log(`pool: ${m.code} — ${m.message}`);
          if (m.code === 'wrong_model' || m.code === 'bad_token') stopped = true;
          return;
      }
    };
    sock.onclose = () => {
      stats.connected = false;
      if (hbTimer) clearInterval(hbTimer);
      hbTimer = null;
      for (const ac of running.values()) ac.abort();
      running.clear();
      stats.active = 0;
      if (ws === sock) ws = null;
      if (!stopped) {
        const wait = backoffNext();
        o.log(`disconnected, reconnecting in ${Math.round(wait / 1000)} s`);
        setTimeout(connect, wait);
      }
    };
    sock.onerror = () => { /* onclose follows */ };
  }

  function backoffNext(): number {
    const b = backoff;
    backoff = Math.min(30_000, backoff * 2);
    return b + Math.floor(Math.random() * 500);
  }

  void connect();
  return {
    stats,
    registered,
    stop() {
      stopped = true;
      if (hbTimer) clearInterval(hbTimer);
      for (const ac of running.values()) ac.abort();
      try { ws?.close(1000, 'bye'); } catch { /* ignore */ }
    },
  };
}
