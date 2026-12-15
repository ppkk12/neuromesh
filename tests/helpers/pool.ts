/** Helpers for tests against a local `wrangler dev` (tests/run-workerd.mjs sets NM_BASE). */
import { readFileSync } from 'node:fs';
import { PoolClient, poolWsUrl } from '../../src/pool/client.js';
import { PROBE_PREFIX } from '../../src/pool/constants.js';
import { sha256Hex } from '../../src/pool/credits.js';
import { newCreditToken, type JobForWorker, type ServerToWorker } from '../../src/pool/protocol.js';

export const BASE = process.env.NM_BASE ?? 'http://127.0.0.1:8799';
export const hasWorkerd = !!process.env.NM_BASE;
export const token = (): string => newCreditToken();

export async function grant(tok: string, amount: number): Promise<{ balance: number; priority: boolean }> {
  const r = await fetch(`${BASE}/api/__test/grant`, { method: 'POST', body: JSON.stringify({ token: tok, amount }) });
  return (await r.json()) as { balance: number; priority: boolean };
}
export const reset = () => fetch(`${BASE}/api/__test/reset`, { method: 'POST' });
export const dump = async (): Promise<string> => JSON.stringify(await (await fetch(`${BASE}/api/__test/dump`)).json());
export const stats = async () => (await (await fetch(`${BASE}/api/pool`)).json()) as {
  workers: number; connecting: number; slots: number; busy: number; memGiB: number; queue: { priority: number; free: number }; running: number;
};
export const credit = async (tok: string) =>
  (await (await fetch(`${BASE}/api/credit`, { headers: { authorization: `Bearer ${tok}` } })).json()) as { balance: number; priority: boolean; linked: boolean };
/** unrounded balance of a token's own account (test dump; decay over a test run is negligible) */
export async function rawBalance(tok: string): Promise<number> {
  const all = (await (await fetch(`${BASE}/api/__test/dump`)).json()) as { storage: Record<string, { b?: number }> };
  return all.storage[`a:${await sha256Hex(tok)}`]?.b ?? 0;
}
export const workerdLog = (): string => (process.env.NM_WORKERD_LOG ? readFileSync(process.env.NM_WORKERD_LOG, 'utf8') : '');

export const client = (tok = token()) => new PoolClient({ url: poolWsUrl(BASE, 'client'), token: tok, client: 'api' });

export const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

export async function until<T>(f: () => T | Promise<T>, what: string, timeoutMs = 10_000): Promise<NonNullable<T>> {
  const t0 = Date.now();
  for (;;) {
    const v = await f();
    if (v) return v as NonNullable<T>;
    if (Date.now() - t0 > timeoutMs) throw new Error(`timeout waiting for ${what}`);
    await sleep(30);
  }
}

/** a scripted worker speaking the wire protocol directly (no llama-server) */
export class FakeWorker {
  ws!: WebSocket;
  readonly jobs: JobForWorker[] = [];
  readonly cancels: string[] = [];
  readonly msgs: ServerToWorker[] = [];
  /** connection probes the DO sent (answered automatically unless `probe` says otherwise) */
  readonly probes: JobForWorker[] = [];
  active = false;
  closed = false;
  closeCode = 0;
  credit = 0;
  private hb: ReturnType<typeof setInterval> | null = null;

  constructor(readonly tok = token(), readonly spec: Record<string, unknown> = {}) {}

  /** probe: 'answer' (default, resolves once active), 'ignore' (never answers), 'empty' (answers without output) */
  async connect(opts: { heartbeat?: boolean; probe?: 'answer' | 'ignore' | 'empty' } = {}): Promise<string> {
    const probe = opts.probe ?? 'answer';
    this.ws = new WebSocket(poolWsUrl(BASE, 'worker'));
    await new Promise<void>((r, j) => {
      this.ws.onopen = () => r();
      this.ws.onerror = () => j(new Error('ws error'));
    });
    this.ws.onmessage = (ev) => {
      const m = JSON.parse(String(ev.data)) as ServerToWorker;
      this.msgs.push(m);
      if (m.t === 'job' && m.id.startsWith(PROBE_PREFIX)) {
        this.probes.push(m);
        if (probe === 'answer') {
          this.delta(m.id, 'OK');
          this.done(m.id, { prompt_tokens: 8, completion_tokens: 1 });
        } else if (probe === 'empty') this.done(m.id, { prompt_tokens: 8, completion_tokens: 0 });
        return;
      }
      if (m.t === 'active') this.active = true;
      if (m.t === 'job') this.jobs.push(m);
      if (m.t === 'cancel') this.cancels.push(m.id);
      if (m.t === 'credit' || m.t === 'registered') this.credit = m.credit.balance;
    };
    this.ws.onclose = (ev) => {
      this.closed = true;
      this.closeCode = ev.code;
      if (this.hb) clearInterval(this.hb);
    };
    this.send({ t: 'register', token: this.tok, model: 'DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00001-of-00007.gguf', vramGiB: 24, ramGiB: 76, ctx: 8192, slots: 1, version: 'test', ...this.spec });
    const reg = await until(() => this.msgs.find((m) => m.t === 'registered' || m.t === 'error'), 'registered');
    if (reg.t !== 'registered') throw new Error(`register failed: ${JSON.stringify(reg)}`);
    if (opts.heartbeat !== false) this.hb = setInterval(() => this.send({ t: 'hb', ok: true }), 700);
    if (probe === 'answer') await until(() => this.active, 'probe passed');
    return reg.workerId;
  }

  send(m: unknown): void {
    if (this.ws.readyState === 1) this.ws.send(JSON.stringify(m));
  }
  heartbeat(): void {
    this.send({ t: 'hb', ok: true });
  }
  stopHeartbeat(): void {
    if (this.hb) clearInterval(this.hb);
    this.hb = null;
  }
  private taken = 0;
  /** the next job not yet taken (or job #n, 1-based) */
  async nextJob(n?: number): Promise<JobForWorker> {
    const k = n ?? this.taken + 1;
    const j = await until(() => this.jobs[k - 1], `job #${k}`);
    this.taken = Math.max(this.taken, k);
    return j;
  }
  delta(id: string, c: string, r?: string): void {
    this.send({ t: 'delta', id, c, ...(r ? { r } : {}) });
  }
  done(id: string, usage = { prompt_tokens: 10, completion_tokens: 3 }, finish = 'stop'): void {
    this.send({ t: 'done', id, finish, usage });
  }
  close(): void {
    this.stopHeartbeat();
    try { this.ws.close(1000, 'bye'); } catch { /* closed */ }
  }
}
