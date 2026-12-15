/**
 * PoolDO: the single DeepSeek pool. Holds the online workers, the two-lane job queue, the running jobs and the
 * credit accounts, and relays token streams between clients and workers (WebSocket Hibernation API).
 *
 * State and privacy:
 *  - storage holds ONLY: `a:<account>` balances, `t:<sha256(token)>` -> account (linked devices), `l:<code>` link
 *    codes (account id + expiry, deleted on use / expiry) and `p:<code>` device pairings (hash of the launcher's
 *    poll secret, a short device label, expiry, the approving account; deleted on pickup / expiry). Never a prompt,
 *    an output or a raw token: a paired launcher's token is minted at pickup and only its hash is stored.
 *  - queued and running jobs live in memory; the text streamed so far is kept in memory while the job runs (needed
 *    to resume on another worker) and dropped when it ends.
 *  - socket attachments (survive hibernation) hold kind, account id, token hash and the worker spec.
 *  - while anything is queued, running or a worker is online an alarm ticks (heartbeat timeouts, stalled jobs,
 *    queue TTL, probe deadlines), which also keeps the object resident so the in-memory queue is not lost to
 *    hibernation.
 *
 * Robustness:
 *  - probe: a freshly registered worker gets one 2-token job (`probe-…`) and joins the active pool only after it
 *    answered it; a worker that fails or misses the deadline is disconnected.
 *  - flow control: towards clients that acknowledge (hello `flow: true`) at most a window of unacknowledged output is
 *    in flight; the rest is coalesced and held back, and a job whose client acknowledged nothing for flowStallMs
 *    while output waits is cut off (`slow_client`). The worker is still paid for what it generated.
 *  - credits: workers earn mainly for finished tokens, weighted by the generation speed this object measures; the
 *    memory x time part is a small capped availability bonus (src/pool/credits.ts).
 */
import { DurableObject } from 'cloudflare:workers';
import { HEARTBEAT, LIMITS, MODEL_ALIASES, MODEL_ID, MODEL_LABEL, POOL_ID, PROBE_PREFIX } from '../../src/pool/constants.js';
import {
  type CreditAccount,
  type CreditOp,
  applyCredit,
  balanceOf,
  clampMemGiB,
  creditInfo,
  measuredTps,
  sha256Hex,
  tokenCredit,
  workerEarn,
} from '../../src/pool/credits.js';
import { formatLinkCode, newLinkCode, normalizeLinkCode } from '../../src/pool/linkcode.js';
import {
  type ChatMessage,
  type CreditInfo,
  type FinishReason,
  type GenParams,
  type Lane,
  type ServerToClient,
  type ServerToWorker,
  type ToolCallDelta,
  type Usage,
  type WorkerSpec,
  CREDIT_TOKEN_RE,
  checkChat,
  checkParams,
  checkRegister,
  checkToolDeltas,
  deltaBytes,
  estimateTokens,
  isObj,
  promptTokensEstimate,
  newCreditToken,
  randomId,
} from '../../src/pool/protocol.js';
import { Scheduler, takeToken } from '../../src/pool/scheduler.js';
import type { Env } from './index.js';

interface Conn {
  ws: WebSocket;
  kind: 'client' | 'worker';
  ip: string;
  /** account id (set by hello / register) */
  acct?: string;
  tokHash?: string;
  dead: boolean;
  // client
  /** client job id -> server job id */
  jobs: Map<string, string>;
  /** the client acknowledges delta bytes (flow control) */
  flow: boolean;
  // worker
  workerId?: string;
  spec?: WorkerSpec;
  memGiB: number;
  hbAt: number;
  ok: boolean;
  active: Set<string>;
  /** connection probe in flight (the worker is not active until it answered) */
  probe?: { id: string; at: number; out: number };
}

interface Attachment {
  k: 'client' | 'worker';
  ip: string;
  a?: string;
  th?: string;
  wid?: string;
  spec?: WorkerSpec;
  hb?: number;
  ok?: boolean;
  f?: boolean;
  pr?: { id: string; at: number };
}

interface Job {
  id: string;
  lane: Lane;
  enqueuedAt: number;
  client: Conn;
  cid: string;
  acct: string;
  messages: ChatMessage[];
  params: GenParams;
  continue: boolean;
  promptEst: number;
  worker?: Conn;
  /** content streamed so far (memory only, for resume) */
  content: string;
  reasoningBytes: number;
  /** tool-call fragments were streamed (a lost worker then restarts the job from scratch) */
  toolBytes: number;
  outBytes: number;
  attempts: number;
  lastOut: number;
  /** first output of the current attempt (generation speed) */
  firstOut?: number;
  /** flow control: delta bytes sent to / acknowledged by the client, output held back */
  sent: number;
  acked: number;
  pend: { c: string; r: string; tc: ToolCallDelta[] } | null;
  pendBytes: number;
  /** since when output waits without the client acknowledging anything */
  holdSince: number;
}

interface LinkRecord {
  a: string;
  exp: number;
}

/** device pairing: a launcher waits for a browser to approve it (no token is ever typed or copied) */
interface PairRecord {
  /** sha256 of the launcher's poll secret */
  sh: string;
  exp: number;
  /** short label the launcher sent ("Windows · RTX 4090 24 GB"), shown in the approval dialog */
  dev: string;
  /** account that approved the pairing */
  a?: string;
}

const PAIR_DEVICE_MAX = 80;
/** how long an approved pairing waits for the launcher to pick its token up */
const PAIR_PICKUP_MS = 60_000;

const enc = new TextEncoder();
const bytesOf = (s: string): number => enc.encode(s).length;
/** a request body read once (JSON or null) */
const bodyCache = new WeakMap<Request, unknown>();
async function bodyOf(req: Request): Promise<unknown> {
  if (bodyCache.has(req)) return bodyCache.get(req);
  let v: unknown = null;
  try {
    v = await req.json();
  } catch {
    v = null;
  }
  bodyCache.set(req, v);
  return v;
}
const json = (body: unknown, status = 200): Response => Response.json(body, { status });
const err = (code: string, message: string, status: number): Response => json({ error: { code, message } }, status);

export class PoolDO extends DurableObject<Env> {
  private readonly conns = new Map<WebSocket, Conn>();
  private readonly jobs = new Map<string, Job>();
  private readonly sched = new Scheduler<Job>();
  private readonly buckets = new Map<string, { level: number; last: number }>();
  private alarmAt = 0;
  private readonly hbTimeout: number;
  private readonly stallMs: number;
  private readonly freeBurst: number;
  private readonly freePerMin: number;
  private readonly freeIpBurst: number;
  private readonly freeIpPerMin: number;
  private readonly linkTtl: number;
  private readonly pairTtl: number;
  private readonly probeTimeout: number;
  private readonly flowWindow: number;
  private readonly flowStall: number;

  constructor(ctx: DurableObjectState, env: Env) {
    super(ctx, env);
    const n = (v: string | undefined, d: number): number => (v !== undefined && Number.isFinite(Number(v)) && Number(v) > 0 ? Number(v) : d);
    this.hbTimeout = n(env.HB_TIMEOUT_MS, HEARTBEAT.timeoutMs);
    this.stallMs = n(env.STALL_MS, LIMITS.stallMs);
    this.freeBurst = n(env.FREE_BURST, 5);
    this.freePerMin = n(env.FREE_PER_MIN, 1);
    this.freeIpBurst = n(env.FREE_IP_BURST, this.freeBurst * 2);
    this.freeIpPerMin = n(env.FREE_IP_PER_MIN, this.freePerMin * 2);
    this.linkTtl = n(env.LINK_TTL_MS, LIMITS.linkTtlMs);
    this.pairTtl = n(env.PAIR_TTL_MS, LIMITS.pairTtlMs);
    this.probeTimeout = n(env.PROBE_TIMEOUT_MS, LIMITS.probeTimeoutMs);
    this.flowWindow = n(env.FLOW_WINDOW_BYTES, LIMITS.flowWindowBytes);
    this.flowStall = n(env.FLOW_STALL_MS, LIMITS.flowStallMs);
    // rebuild connections after a hibernation wake-up
    for (const ws of ctx.getWebSockets()) {
      const a = ws.deserializeAttachment() as Attachment | null;
      if (!a) continue;
      const c = this.newConn(ws, a.k, a.ip);
      if (a.a) c.acct = a.a;
      if (a.th) c.tokHash = a.th;
      if (a.f) c.flow = true;
      if (a.pr) c.probe = { id: a.pr.id, at: a.pr.at, out: 0 };
      if (a.k === 'worker' && a.spec && a.wid) {
        c.workerId = a.wid;
        c.spec = a.spec;
        c.memGiB = clampMemGiB(a.spec.vramGiB, a.spec.ramGiB);
        c.hbAt = a.hb ?? Date.now();
        c.ok = a.ok ?? true;
      }
    }
  }

  private newConn(ws: WebSocket, kind: 'client' | 'worker', ip: string): Conn {
    const c: Conn = { ws, kind, ip, dead: false, jobs: new Map(), flow: false, memGiB: 0, hbAt: Date.now(), ok: false, active: new Set() };
    this.conns.set(ws, c);
    return c;
  }

  private persist(c: Conn): void {
    const a: Attachment = { k: c.kind, ip: c.ip };
    if (c.acct) a.a = c.acct;
    if (c.tokHash) a.th = c.tokHash;
    if (c.flow) a.f = true;
    if (c.probe) a.pr = { id: c.probe.id, at: c.probe.at };
    if (c.kind === 'worker' && c.spec && c.workerId) {
      a.wid = c.workerId;
      a.spec = c.spec;
      a.hb = c.hbAt;
      a.ok = c.ok;
    }
    try {
      c.ws.serializeAttachment(a);
    } catch {
      /* closed */
    }
  }

  // ---- HTTP ---------------------------------------------------------------------------------------------------
  async fetch(req: Request): Promise<Response> {
    const url = new URL(req.url);
    const ip = req.headers.get('x-nm-ip') ?? 'local';
    const p = url.pathname;
    if (p === '/ws/client' || p === '/ws/worker') {
      if (req.headers.get('upgrade')?.toLowerCase() !== 'websocket') return new Response('websocket only', { status: 426 });
      const pair = new WebSocketPair();
      this.ctx.acceptWebSocket(pair[1]);
      const c = this.newConn(pair[1], p === '/ws/worker' ? 'worker' : 'client', ip);
      this.persist(c);
      return new Response(null, { status: 101, webSocket: pair[0] });
    }
    if (p === '/api/pool' && req.method === 'GET') return json(this.stats());
    if (p.startsWith('/api/__test/')) return this.testApi(req, p);
    if (p === '/api/pair/start' || p === '/api/pair/poll' || p === '/api/pair/info') return this.pairApi(req, p, ip);

    const token = /^Bearer\s+(\S+)$/i.exec(req.headers.get('authorization') ?? '')?.[1];
    if (!token || !CREDIT_TOKEN_RE.test(token)) return err('bad_token', 'Authorization: Bearer <credit token> required', 401);
    const th = await sha256Hex(token);
    const acct = await this.accountOf(th);
    const now = Date.now();

    if (p === '/api/credit' && req.method === 'GET') {
      const linked = (await this.ctx.storage.get<string>(`t:${th}`)) !== undefined;
      return json({ ...creditInfo(balanceOf(await this.ctx.storage.get<CreditAccount>(`a:${acct}`), now)), linked });
    }
    if (p === '/api/link' && req.method === 'POST') {
      if (!this.bucket(`link:${ip}`, 10, 10)) return err('rate_limited', 'too many link codes, wait a minute', 429);
      let code = newLinkCode();
      for (let i = 0; i < 4 && (await this.ctx.storage.get(`l:${code}`)); i++) code = newLinkCode();
      const exp = now + this.linkTtl;
      await this.ctx.storage.put<LinkRecord>(`l:${code}`, { a: acct, exp });
      this.ensureAlarm();
      return json({ code: formatLinkCode(code), expiresAt: exp, ttlMs: this.linkTtl });
    }
    if (p === '/api/link/redeem' && req.method === 'POST') {
      // brute-force guard: 31^8 codes, 5 tries per minute per address
      if (!this.bucket(`redeem:${ip}`, 5, 5)) return err('rate_limited', 'too many attempts, wait a minute', 429);
      let body: unknown;
      try {
        body = await req.json();
      } catch {
        body = null;
      }
      const code = normalizeLinkCode(isObj(body) ? body.code : null);
      if (!code) return err('invalid_code', 'code must be 8 characters (XXXX-XXXX)', 400);
      const rec = await this.ctx.storage.get<LinkRecord>(`l:${code}`);
      if (!rec || rec.exp < now) {
        if (rec) await this.ctx.storage.delete(`l:${code}`);
        return err('invalid_code', 'code is unknown, used or expired', 404);
      }
      await this.ctx.storage.delete(`l:${code}`);
      if (rec.a !== acct) {
        // the redeeming device's own balance moves to the shared account (a balance it only borrowed via an
        // earlier link stays with that account)
        if (acct === th) {
          const own = await this.ctx.storage.get<CreditAccount>(`a:${th}`);
          const b = balanceOf(own, now);
          if (own) await this.ctx.storage.delete(`a:${th}`);
          if (b > 0) await this.credit(rec.a, { op: 'merge', balance: b });
        }
        await this.ctx.storage.put(`t:${th}`, rec.a);
        await this.rebind(th, rec.a);
      }
      return json({ ok: true, ...(await this.creditOf(rec.a)) });
    }
    if (p === '/api/pair/approve' && req.method === 'POST') {
      // brute-force guard, like link codes: 31^8 codes, 5 tries per minute per address
      if (!this.bucket(`approve:${ip}`, 5, 5)) return err('rate_limited', 'too many attempts, wait a minute', 429);
      const ab = await bodyOf(req);
      const code = normalizeLinkCode(isObj(ab) ? ab.code : null);
      if (!code) return err('invalid_code', 'code must be 8 characters (XXXX-XXXX)', 400);
      const rec = await this.ctx.storage.get<PairRecord>(`p:${code}`);
      if (!rec || rec.exp < now) return err('invalid_code', 'pairing code is unknown or expired', 404);
      if (rec.a && rec.a !== acct) return err('already_approved', 'this pairing was approved by another account', 409);
      rec.a = acct;
      // an approval right before expiry must still reach the launcher (it polls every 2 s): keep an approved
      // pairing for the pickup window; only the holder of the secret can collect it
      rec.exp = Math.max(rec.exp, now + PAIR_PICKUP_MS);
      await this.ctx.storage.put(`p:${code}`, rec);
      return json({ ok: true, device: rec.dev, ...(await this.creditOf(acct)) });
    }
    if (p === '/api/link/unlink' && req.method === 'POST') {
      await this.ctx.storage.delete(`t:${th}`);
      await this.rebind(th, th);
      return json({ ok: true, ...(await this.creditOf(th)) });
    }
    return err('not_found', 'unknown endpoint', 404);
  }

  /**
   * Device pairing without Bearer auth (the launcher has no token yet):
   *   start {device}         -> {code, secret, expiresAt}: the launcher opens <origin>/?pair=<code>
   *   info  ?code=            -> {device, expiresAt, approved} for the browser's approval dialog
   *   poll  {code, secret[, token]} -> pending | approved + a freshly minted token bound to the approving account
   *         (an older launcher token's own balance moves to that account)
   */
  private async pairApi(req: Request, p: string, ip: string): Promise<Response> {
    const now = Date.now();
    if (p === '/api/pair/info' && req.method === 'GET') {
      if (!this.bucket(`pairinfo:${ip}`, 20, 20)) return err('rate_limited', 'too many requests, wait a minute', 429);
      const code = normalizeLinkCode(new URL(req.url).searchParams.get('code'));
      const rec = code ? await this.ctx.storage.get<PairRecord>(`p:${code}`) : undefined;
      if (!code || !rec || rec.exp < now) return err('invalid_code', 'pairing code is unknown or expired', 404);
      return json({ code: formatLinkCode(code), device: rec.dev, expiresAt: rec.exp, approved: rec.a !== undefined });
    }
    if (req.method !== 'POST') return err('not_found', 'unknown endpoint', 404);
    const body = await bodyOf(req);
    const b = isObj(body) ? body : {};
    if (p === '/api/pair/start') {
      if (!this.bucket(`pair:${ip}`, 10, 10)) return err('rate_limited', 'too many pairing codes, wait a minute', 429);
      const dev = typeof b.device === 'string' ? b.device.replace(/[\u0000-\u001f\u007f<>]/g, '').trim().slice(0, PAIR_DEVICE_MAX) : '';
      let code = newLinkCode();
      for (let i = 0; i < 4 && ((await this.ctx.storage.get(`p:${code}`)) || (await this.ctx.storage.get(`l:${code}`))); i++) code = newLinkCode();
      const secret = randomId(32);
      const exp = now + this.pairTtl;
      await this.ctx.storage.put<PairRecord>(`p:${code}`, { sh: await sha256Hex(secret), exp, dev: dev || 'PC' });
      this.ensureAlarm();
      return json({ code: formatLinkCode(code), secret, expiresAt: exp, ttlMs: this.pairTtl });
    }
    if (p === '/api/pair/poll') {
      if (!this.bucket(`pairpoll:${ip}`, 60, 120)) return err('rate_limited', 'polling too fast', 429);
      const code = normalizeLinkCode(b.code);
      const rec = code ? await this.ctx.storage.get<PairRecord>(`p:${code}`) : undefined;
      if (!code || !rec || rec.exp < now || typeof b.secret !== 'string' || (await sha256Hex(b.secret)) !== rec.sh) {
        return err('invalid_code', 'pairing code is unknown or expired', 404);
      }
      if (!rec.a) return json({ status: 'pending', expiresAt: rec.exp });
      await this.ctx.storage.delete(`p:${code}`);
      const token = newCreditToken();
      const th = await sha256Hex(token);
      await this.ctx.storage.put(`t:${th}`, rec.a);
      // the launcher's earlier token (credits earned before pairing) joins the account too
      if (typeof b.token === 'string' && CREDIT_TOKEN_RE.test(b.token)) {
        const oth = await sha256Hex(b.token);
        if ((await this.accountOf(oth)) === oth && oth !== rec.a) {
          const own = await this.ctx.storage.get<CreditAccount>(`a:${oth}`);
          const bal = balanceOf(own, now);
          if (own) await this.ctx.storage.delete(`a:${oth}`);
          if (bal > 0) await this.credit(rec.a, { op: 'merge', balance: bal });
          await this.ctx.storage.put(`t:${oth}`, rec.a);
          await this.rebind(oth, rec.a);
        }
      }
      return json({ status: 'approved', token, ...(await this.creditOf(rec.a)) });
    }
    return err('not_found', 'unknown endpoint', 404);
  }

  /** test-only endpoints (the Worker refuses /api/__test/* unless TEST_MODE=1) */
  private async testApi(req: Request, p: string): Promise<Response> {
    if (this.env.TEST_MODE !== '1') return new Response('not found', { status: 404 });
    if (p === '/api/__test/dump') {
      const all = await this.ctx.storage.list();
      return json({ storage: Object.fromEntries(all), attachments: this.ctx.getWebSockets().map((w) => w.deserializeAttachment()) });
    }
    if (p === '/api/__test/grant' && req.method === 'POST') {
      const b = (await req.json()) as { token: string; amount: number };
      const acct = await this.accountOf(await sha256Hex(b.token));
      await this.credit(acct, b.amount >= 0 ? { op: 'earn', amount: b.amount } : { op: 'spend', amount: -b.amount });
      return json(await this.creditOf(acct));
    }
    if (p === '/api/__test/reset' && req.method === 'POST') {
      await this.ctx.storage.deleteAll();
      this.buckets.clear();
      this.alarmAt = 0;
      if (this.workers().length || this.jobs.size) this.ensureAlarm();
      return json({ ok: true });
    }
    return new Response('not found', { status: 404 });
  }

  private stats() {
    const workers = this.workers();
    const ready = workers.filter((w) => w.ok);
    return {
      pool: POOL_ID,
      model: MODEL_ID,
      label: MODEL_LABEL,
      workers: ready.length,
      connecting: workers.length - ready.length,
      slots: ready.reduce((a, w) => a + (w.spec?.slots ?? 0), 0),
      busy: ready.reduce((a, w) => a + w.active.size, 0),
      memGiB: Math.round(ready.reduce((a, w) => a + w.memGiB, 0)),
      maxCtx: ready.reduce((a, w) => Math.max(a, w.spec?.ctx ?? 0), 0),
      queue: { priority: this.sched.count('priority'), free: this.sched.count('free') },
      running: [...this.jobs.values()].filter((j) => j.worker).length,
    };
  }

  // ---- accounts -------------------------------------------------------------------------------------------------
  private async accountOf(tokHash: string): Promise<string> {
    return (await this.ctx.storage.get<string>(`t:${tokHash}`)) ?? tokHash;
  }

  private async creditOf(acct: string): Promise<CreditInfo> {
    return creditInfo(balanceOf(await this.ctx.storage.get<CreditAccount>(`a:${acct}`), Date.now()));
  }

  /** one credit operation (serialised: the object handles one storage transaction at a time) */
  private async credit(acct: string, op: CreditOp): Promise<CreditInfo> {
    const key = `a:${acct}`;
    const now = Date.now();
    const next = applyCredit(await this.ctx.storage.get<CreditAccount>(key), op, now);
    if (next) await this.ctx.storage.put(key, next);
    return creditInfo(next ? next.b : 0);
  }

  /** tell every live connection of `acct` its balance */
  private pushCredit(acct: string, info: CreditInfo): void {
    for (const c of this.conns.values()) {
      if (c.dead || c.acct !== acct) continue;
      this.send(c, { t: 'credit', credit: info });
    }
  }

  /** a token was (un)linked: its live connections now count for `acct` */
  private async rebind(tokHash: string, acct: string): Promise<void> {
    const info = await this.creditOf(acct);
    for (const c of this.conns.values()) {
      if (c.dead || c.tokHash !== tokHash) continue;
      c.acct = acct;
      this.persist(c);
      this.send(c, { t: 'credit', credit: info });
    }
  }

  /** generic token bucket in memory; false when empty */
  private bucket(key: string, burst: number, perMin: number): boolean {
    const now = Date.now();
    const b = this.buckets.get(key) ?? { level: burst, last: now };
    const r = takeToken(b.level, b.last, now, burst, perMin);
    this.buckets.set(key, { level: r.level, last: now });
    if (this.buckets.size > 10_000) for (const k of [...this.buckets.keys()].slice(0, 5000)) this.buckets.delete(k);
    return r.ok;
  }

  // ---- sockets ---------------------------------------------------------------------------------------------------
  private send(c: Conn, m: ServerToClient | ServerToWorker): void {
    if (c.dead) return;
    try {
      c.ws.send(JSON.stringify(m));
    } catch {
      /* gone */
    }
  }

  private close(c: Conn, code: number, reason: string): void {
    try {
      c.ws.close(code, reason);
    } catch {
      /* closed */
    }
    void this.gone(c);
  }

  async webSocketClose(ws: WebSocket): Promise<void> {
    const c = this.conns.get(ws);
    if (c) await this.gone(c);
    try {
      ws.close();
    } catch {
      /* ignore */
    }
  }

  async webSocketError(ws: WebSocket): Promise<void> {
    const c = this.conns.get(ws);
    if (c) await this.gone(c);
  }

  async webSocketMessage(ws: WebSocket, data: string | ArrayBuffer): Promise<void> {
    const c = this.conns.get(ws);
    if (!c || c.dead) return;
    if (typeof data !== 'string') return this.close(c, 1003, 'text only');
    if (data.length > LIMITS.maxRequestBytes + 8192) {
      this.send(c, { t: 'error', code: 'too_large', message: `request larger than ${LIMITS.maxRequestBytes} bytes` });
      return;
    }
    let m: unknown;
    try {
      m = JSON.parse(data);
    } catch {
      return this.close(c, 1007, 'bad json');
    }
    if (!isObj(m) || typeof m.t !== 'string') return this.close(c, 1007, 'bad message');
    try {
      if (c.kind === 'client') await this.onClient(c, m);
      else await this.onWorker(c, m);
    } catch {
      // never log the message (it may contain a prompt)
      this.send(c, { t: 'error', code: 'internal', message: 'internal error' });
    }
  }

  /** a connection ended: requeue the jobs of a worker, cancel the jobs of a client. Idempotent. */
  private async gone(c: Conn): Promise<void> {
    if (c.dead) return;
    c.dead = true;
    this.conns.delete(c.ws);
    if (c.kind === 'worker') {
      if (c.acct && c.ok && c.spec) {
        const info = await this.credit(c.acct, { op: 'time', memGiB: c.memGiB, from: c.hbAt });
        this.pushCredit(c.acct, info);
      }
      for (const id of [...c.active]) {
        const j = this.jobs.get(id);
        if (j) this.workerLost(j);
      }
      c.active.clear();
      this.pump();
    } else {
      for (const sid of [...c.jobs.values()]) {
        const j = this.jobs.get(sid);
        if (j) await this.cancelJob(j, false);
      }
    }
    this.broadcastQueue();
  }

  // ---- client messages -------------------------------------------------------------------------------------------
  private async onClient(c: Conn, m: Record<string, unknown>): Promise<void> {
    switch (m.t) {
      case 'ping':
        return this.send(c, { t: 'pong' });
      case 'hello': {
        if (typeof m.token !== 'string' || !CREDIT_TOKEN_RE.test(m.token)) {
          this.send(c, { t: 'error', code: 'bad_token', message: 'token must be 32-64 chars of [A-Za-z0-9_-]' });
          return this.close(c, 1008, 'bad token');
        }
        c.tokHash = await sha256Hex(m.token);
        c.acct = await this.accountOf(c.tokHash);
        c.flow = m.flow === true;
        this.persist(c);
        return this.send(c, { t: 'ready', credit: await this.creditOf(c.acct), ...(c.flow ? { ackBytes: Math.max(1024, Math.floor(this.flowWindow / 4)) } : {}) });
      }
      case 'chat':
        return this.onChat(c, m);
      case 'cancel': {
        const sid = typeof m.id === 'string' ? c.jobs.get(m.id) : undefined;
        const j = sid ? this.jobs.get(sid) : undefined;
        if (j) await this.cancelJob(j, true);
        return;
      }
      case 'ack': {
        const sid = typeof m.id === 'string' ? c.jobs.get(m.id) : undefined;
        const j = sid ? this.jobs.get(sid) : undefined;
        if (!j || typeof m.n !== 'number' || !Number.isFinite(m.n)) return;
        const n = Math.min(m.n, j.sent);
        if (n > j.acked) {
          j.acked = n;
          j.holdSince = Date.now();
        }
        this.flush(j, false);
        return;
      }
      default:
        return this.send(c, { t: 'error', code: 'bad_request', message: `unknown type ${String(m.t).slice(0, 24)}` });
    }
  }

  private async onChat(c: Conn, m: Record<string, unknown>): Promise<void> {
    const cid = typeof m.id === 'string' ? m.id.slice(0, 64) : undefined;
    const fail = (code: string, message: string) => this.send(c, { t: 'error', ...(cid ? { id: cid } : {}), code, message });
    if (!c.acct) return fail('not_ready', 'send hello first');
    const v = checkChat(m);
    if (!v.ok) return fail(v.code, v.message);
    if (c.jobs.has(v.value.id)) return fail('duplicate_id', 'job id already in use');
    const acct = c.acct;
    const now = Date.now();
    const credit = await this.creditOf(acct);
    const lane: Lane = credit.priority ? 'priority' : 'free';
    const mine = [...this.jobs.values()].filter((j) => j.acct === acct);
    if (mine.length >= LIMITS.maxActive) return fail('too_many_jobs', `at most ${LIMITS.maxActive} jobs at a time`);
    if (lane === 'free') {
      if (mine.filter((j) => j.lane === 'free').length >= LIMITS.maxActiveFree) return fail('too_many_jobs', 'free lane: one job at a time (contribute a GPU for priority)');
      if (this.sched.count('free') >= LIMITS.maxQueueFree) return fail('queue_full', 'free queue is full, try again later');
      // both the account and the address are limited (tokens are free to make)
      const okA = this.bucket(`free:a:${acct}`, this.freeBurst, this.freePerMin);
      const okI = this.bucket(`free:i:${c.ip}`, this.freeIpBurst, this.freeIpPerMin);
      if (!okA || !okI) return fail('rate_limited', 'free lane rate limit reached: wait a minute or contribute a GPU for priority');
    }
    if (this.sched.size >= LIMITS.maxQueue) return fail('queue_full', 'queue is full, try again later');
    const params = checkParams(v.value.params, lane === 'priority' ? LIMITS.maxTokensPriority : LIMITS.maxTokensFree);
    const promptEst = promptTokensEstimate(v.value.messages, params.tools);
    const ready = this.workers().filter((w) => w.ok);
    if (ready.length > 0 && !ready.some((w) => this.fitsPrompt(promptEst, w))) {
      return fail('too_long', `prompt too long for the online workers (max context ${Math.max(...ready.map((w) => w.spec!.ctx))} tokens)`);
    }
    const j: Job = {
      id: randomId(12), lane, enqueuedAt: now, client: c, cid: v.value.id, acct, messages: v.value.messages, params,
      continue: v.value.continue, promptEst, content: '', reasoningBytes: 0, toolBytes: 0, outBytes: 0, attempts: 0, lastOut: now,
      sent: 0, acked: 0, pend: null, pendBytes: 0, holdSince: now,
    };
    this.jobs.set(j.id, j);
    c.jobs.set(j.cid, j.id);
    this.sched.enqueue(j);
    this.pump();
    this.broadcastQueue();
    this.ensureAlarm();
  }

  // ---- worker messages -------------------------------------------------------------------------------------------
  private async onWorker(c: Conn, m: Record<string, unknown>): Promise<void> {
    if (m.t === 'register') {
      if (c.spec) return this.send(c, { t: 'error', code: 'already_registered', message: 'already registered' });
      const r = checkRegister(m);
      if (!r.ok) {
        this.send(c, { t: 'error', code: r.code, message: r.message });
        return this.close(c, 1008, r.code);
      }
      const model = r.value.model.toLowerCase();
      if (!MODEL_ALIASES.some((a) => model.includes(a))) {
        this.send(c, { t: 'error', code: 'wrong_model', message: `this pool serves ${MODEL_LABEL} only; update the launcher and download the 1214 model` });
        return this.close(c, 1008, 'wrong model');
      }
      const { token, ...spec } = r.value;
      c.tokHash = await sha256Hex(token);
      c.acct = await this.accountOf(c.tokHash);
      c.spec = { ...spec, model: MODEL_ID };
      c.memGiB = clampMemGiB(spec.vramGiB, spec.ramGiB);
      c.workerId = randomId(6);
      c.hbAt = Date.now();
      // not active until it answers the probe (a dead or misconfigured llama-server never receives user jobs)
      c.ok = false;
      c.probe = { id: `${PROBE_PREFIX}${randomId(9)}`, at: Date.now(), out: 0 };
      this.persist(c);
      this.send(c, { t: 'registered', workerId: c.workerId, credit: await this.creditOf(c.acct), heartbeatMs: Math.min(HEARTBEAT.intervalMs, Math.floor(this.hbTimeout / 3)) });
      this.send(c, {
        t: 'job', id: c.probe.id, messages: [{ role: 'user', content: 'Reply with OK.' }],
        params: { max_tokens: 2, temperature: 0, reasoning: false }, continue: false,
      });
      this.broadcastQueue();
      this.ensureAlarm();
      return;
    }
    if (!c.spec || !c.acct) return this.send(c, { t: 'error', code: 'not_registered', message: 'register first' });
    if (c.probe && m.id === c.probe.id) return this.onProbe(c, m);
    const now = Date.now();
    switch (m.t) {
      case 'hb': {
        const wasOk = c.ok;
        const from = c.hbAt;
        c.hbAt = now;
        c.ok = m.ok !== false && !c.probe;
        this.persist(c);
        if (wasOk) this.send(c, { t: 'credit', credit: await this.credit(c.acct, { op: 'time', memGiB: c.memGiB, from }) });
        if (c.ok) this.pump();
        else for (const id of [...c.active]) { const j = this.jobs.get(id); if (j) this.workerLost(j); }
        return;
      }
      case 'delta': {
        const j = typeof m.id === 'string' ? this.jobs.get(m.id) : undefined;
        if (!j || j.worker !== c) return;
        const cc = typeof m.c === 'string' ? m.c : '';
        const rr = typeof m.r === 'string' ? m.r : '';
        const tc = checkToolDeltas(m.tc);
        if (!cc && !rr && !tc) return;
        j.lastOut = now;
        j.firstOut ??= now;
        j.content += cc;
        const tb = tc ? bytesOf(JSON.stringify(tc)) : 0;
        j.reasoningBytes += bytesOf(rr);
        j.toolBytes += tb;
        j.outBytes += bytesOf(cc) + bytesOf(rr) + tb;
        if (!this.relay(j, cc, rr, tc, now)) return this.slowClient(j);
        if (j.outBytes > LIMITS.maxOutputBytes) {
          this.send(c, { t: 'cancel', id: j.id });
          await this.finish(j, 'length', undefined);
        }
        return;
      }
      case 'done': {
        const j = typeof m.id === 'string' ? this.jobs.get(m.id) : undefined;
        if (!j || j.worker !== c) return;
        const u = isObj(m.usage) ? m.usage : {};
        await this.finish(j, m.finish === 'length' ? 'length' : m.finish === 'tool_calls' ? 'tool_calls' : 'stop', {
          prompt_tokens: typeof u.prompt_tokens === 'number' ? u.prompt_tokens : NaN,
          completion_tokens: typeof u.completion_tokens === 'number' ? u.completion_tokens : NaN,
        });
        return;
      }
      case 'error': {
        const j = typeof m.id === 'string' ? this.jobs.get(m.id) : undefined;
        if (!j || j.worker !== c) return;
        const code = typeof m.code === 'string' ? m.code.slice(0, 32) : 'worker_error';
        if (code === 'too_long') {
          // a client error: another worker would fail the same way
          c.active.delete(j.id);
          j.worker = undefined;
          this.drop(j);
          this.send(j.client, { t: 'error', id: j.cid, code: 'too_long', message: 'prompt exceeds the worker context' });
          this.pump();
          return;
        }
        this.workerLost(j);
        this.pump();
        return;
      }
      default:
        return this.send(c, { t: 'error', code: 'bad_request', message: `unknown type ${String(m.t).slice(0, 24)}` });
    }
  }

  // ---- scheduling ----------------------------------------------------------------------------------------------
  private workers(): Conn[] {
    return [...this.conns.values()].filter((c) => c.kind === 'worker' && !c.dead && c.spec);
  }

  private fitsPrompt(promptEst: number, w: Conn): boolean {
    // the estimate is conservative (~1 token per 3 UTF-8 bytes): allow it to exceed the context by 25%
    return promptEst * 0.8 + 128 <= (w.spec?.ctx ?? 0);
  }

  /** dispatch queued jobs to free worker slots */
  private pump(): void {
    const now = Date.now();
    for (;;) {
      const free = this.workers().filter((w) => w.ok && w.active.size < (w.spec?.slots ?? 1));
      if (free.length === 0) return;
      const j = this.sched.next(now, (job) => free.some((w) => this.fitsPrompt(job.promptEst, w)));
      if (!j) return;
      const w = free.filter((x) => this.fitsPrompt(j.promptEst, x)).sort((a, b) => a.active.size / a.spec!.slots - b.active.size / b.spec!.slots)[0]!;
      this.dispatch(j, w, now);
    }
  }

  private dispatch(j: Job, w: Conn, now: number): void {
    j.worker = w;
    j.attempts++;
    j.lastOut = now;
    j.firstOut = undefined;
    w.active.add(j.id);
    const room = Math.max(64, w.spec!.ctx - Math.ceil(j.promptEst * 0.8) - estimateTokens(j.content));
    const params: GenParams = { ...j.params, max_tokens: Math.min(j.params.max_tokens ?? LIMITS.defaultMaxTokens, room) };
    let messages = j.messages;
    let cont = j.continue;
    if (j.content) {
      // resume after a lost worker: continue the partial answer (assistant prefill)
      if (cont) {
        const last = messages[messages.length - 1]!;
        messages = [...messages.slice(0, -1), { role: 'assistant', content: last.content + j.content }];
      } else {
        messages = [...messages, { role: 'assistant', content: j.content }];
      }
      cont = true;
      params.max_tokens = Math.max(16, (params.max_tokens ?? 0) - estimateTokens(j.content));
    }
    this.send(w, { t: 'job', id: j.id, messages, params, continue: cont });
    this.send(j.client, { t: 'start', id: j.cid });
  }

  /** the worker of a running job is gone or failed: retry on another worker (resume from the streamed text) */
  private workerLost(j: Job): void {
    j.worker?.active.delete(j.id);
    if (j.worker && !j.worker.dead) this.send(j.worker, { t: 'cancel', id: j.id });
    j.worker = undefined;
    if (j.attempts >= LIMITS.maxAttempts) {
      this.drop(j);
      this.send(j.client, { t: 'error', id: j.cid, code: 'worker_lost', message: 'the workers serving this request disconnected' });
      return;
    }
    const reset = j.content.length === 0 || j.toolBytes > 0;
    if (reset) {
      j.content = '';
      j.reasoningBytes = 0;
      j.toolBytes = 0;
      j.outBytes = 0;
      j.pend = null;
      j.pendBytes = 0;
    } else this.flush(j, true);
    j.lastOut = Date.now();
    this.sched.requeueFront(j);
    this.send(j.client, { t: 'requeued', id: j.cid, reset });
  }

  private drop(j: Job): void {
    this.jobs.delete(j.id);
    this.sched.remove(j.id);
    j.client.jobs.delete(j.cid);
    j.worker?.active.delete(j.id);
    // release the text right away
    j.content = '';
    j.messages = [];
    j.pend = null;
    j.pendBytes = 0;
  }

  /** the client stopped reading: cut the job off (the worker is paid for what it generated) */
  private async slowClient(j: Job): Promise<void> {
    const client = j.client;
    const cid = j.cid;
    await this.cancelJob(j, false);
    this.send(client, { t: 'error', id: cid, code: 'slow_client', message: 'the client did not read the stream in time' });
    this.broadcastQueue();
  }

  /** send a delta to the client, or hold it back when the client is behind; false: the client stopped reading */
  private relay(j: Job, c: string, r: string, tc: ToolCallDelta[] | undefined, now: number): boolean {
    const frame = { t: 'delta' as const, id: j.cid, ...(c ? { c } : {}), ...(r ? { r } : {}), ...(tc ? { tc } : {}) };
    if (!j.client.flow) {
      this.send(j.client, frame);
      return true;
    }
    const n = deltaBytes(c, r, tc);
    if (!j.pend && j.sent - j.acked + n <= this.flowWindow) {
      // the client's silence counts from the first unacknowledged byte
      if (j.sent === j.acked) j.holdSince = now;
      j.sent += n;
      this.send(j.client, frame);
      return true;
    }
    if (!j.pend) {
      j.pend = { c: '', r: '', tc: [] };
      // the wait starts now unless the client was already silent while output was in flight
      if (j.sent === j.acked) j.holdSince = now;
    }
    const p = j.pend;
    p.c += c;
    p.r += r;
    if (tc) p.tc.push(...tc);
    j.pendBytes += n;
    return now - j.holdSince <= this.flowStall;
  }

  /** send the held-back output as one delta once the client caught up (half the window free), or now (`force`) */
  private flush(j: Job, force: boolean): void {
    const p = j.pend;
    if (!p) return;
    if (!force && j.sent - j.acked > this.flowWindow / 2) return;
    j.pend = null;
    j.pendBytes = 0;
    const tc = p.tc.length ? p.tc : undefined;
    j.sent += deltaBytes(p.c, p.r, tc);
    this.send(j.client, { t: 'delta', id: j.cid, ...(p.c ? { c: p.c } : {}), ...(p.r ? { r: p.r } : {}), ...(tc ? { tc } : {}) });
  }

  /** the worker's answer to its connection probe: any output -> active; an error or an empty answer -> disconnected */
  private onProbe(c: Conn, m: Record<string, unknown>): void {
    const pr = c.probe!;
    if (m.t === 'delta') {
      pr.out += deltaBytes(typeof m.c === 'string' ? m.c : '', typeof m.r === 'string' ? m.r : '');
      return;
    }
    const u = isObj(m.usage) ? m.usage : {};
    if (m.t === 'done' && (pr.out > 0 || (typeof u.completion_tokens === 'number' && u.completion_tokens > 0))) {
      c.probe = undefined;
      c.ok = true;
      c.hbAt = Date.now();
      this.persist(c);
      this.send(c, { t: 'active' });
      this.pump();
      this.broadcastQueue();
      return;
    }
    if (m.t === 'done' || m.t === 'error') this.probeFailed(c, 'the worker did not answer the connection probe');
  }

  private probeFailed(c: Conn, message: string): void {
    this.send(c, { t: 'error', code: 'probe_failed', message });
    this.close(c, 1011, 'probe failed');
  }

  /** usage the DO accepts: what the worker reports, capped by what the DO itself sent and relayed */
  private usageOf(j: Job, reported: Usage | undefined): Usage {
    const outEst = estimateTokens(j.content) + Math.ceil((j.reasoningBytes + j.toolBytes) / 3) + 8;
    const promptCap = j.promptEst * 2 + 64;
    const comp = reported && Number.isFinite(reported.completion_tokens) ? Math.min(Math.max(0, reported.completion_tokens), outEst) : outEst - 8;
    const prompt = reported && Number.isFinite(reported.prompt_tokens) ? Math.min(Math.max(0, reported.prompt_tokens), promptCap) : j.promptEst;
    return { prompt_tokens: Math.floor(prompt), completion_tokens: Math.max(0, Math.floor(comp)) };
  }

  private async finish(j: Job, finish: FinishReason, reported: Usage | undefined): Promise<void> {
    const w = j.worker;
    const usage = this.usageOf(j, reported);
    this.flush(j, true);
    const earned = workerEarn(usage, measuredTps(usage.completion_tokens, j.firstOut, j.lastOut));
    this.drop(j);
    const amount = tokenCredit(usage);
    let charged = 0;
    let info: CreditInfo;
    if (j.lane === 'priority' && amount > 0) {
      charged = Math.round(amount * 1000) / 1000;
      info = await this.credit(j.acct, { op: 'spend', amount });
    } else {
      info = await this.creditOf(j.acct);
    }
    // the worker earns for work done for OTHER accounts (token formula x the speed measured here)
    if (w && w.acct && w.acct !== j.acct && earned > 0) {
      this.pushCredit(w.acct, await this.credit(w.acct, { op: 'earn', amount: earned }));
    }
    this.send(j.client, { t: 'done', id: j.cid, finish, usage, charged, credit: info });
    if (j.lane === 'priority') this.pushCredit(j.acct, info);
    this.pump();
    this.broadcastQueue();
  }

  private async cancelJob(j: Job, notify: boolean): Promise<void> {
    if (j.worker) {
      this.send(j.worker, { t: 'cancel', id: j.id });
      if (notify) return this.finish(j, 'cancelled', undefined);
      // the client is gone: still pay the worker for what it generated
      const w = j.worker;
      const usage = this.usageOf(j, undefined);
      const earned = workerEarn(usage, measuredTps(usage.completion_tokens, j.firstOut, j.lastOut));
      this.drop(j);
      const amount = tokenCredit(usage);
      if (j.lane === 'priority' && amount > 0) await this.credit(j.acct, { op: 'spend', amount });
      if (w.acct && w.acct !== j.acct && earned > 0) this.pushCredit(w.acct, await this.credit(w.acct, { op: 'earn', amount: earned }));
      this.pump();
      return;
    }
    this.drop(j);
    if (notify) this.send(j.client, { t: 'done', id: j.cid, finish: 'cancelled', usage: { prompt_tokens: 0, completion_tokens: 0 }, charged: 0, credit: await this.creditOf(j.acct) });
    this.broadcastQueue();
  }

  /** queue positions to every waiting client */
  private broadcastQueue(): void {
    const pos = this.sched.positions();
    const workers = this.workers().filter((w) => w.ok).length;
    for (const j of this.sched.all()) this.send(j.client, { t: 'queued', id: j.cid, lane: j.lane, position: pos.get(j.id) ?? 0, workers });
  }

  // ---- housekeeping ------------------------------------------------------------------------------------------------
  private tickMs(): number {
    return Math.max(250, Math.min(5000, Math.floor(this.hbTimeout / 3)));
  }

  private ensureAlarm(): void {
    const at = Date.now() + this.tickMs();
    if (this.alarmAt > Date.now() && this.alarmAt <= at) return;
    this.alarmAt = at;
    void this.ctx.storage.setAlarm(at);
  }

  async alarm(): Promise<void> {
    this.alarmAt = 0;
    const now = Date.now();
    for (const w of this.workers()) {
      if (w.probe && now - w.probe.at > this.probeTimeout) {
        this.probeFailed(w, 'the worker did not answer the connection probe in time');
        continue;
      }
      if (now - w.hbAt > this.hbTimeout) {
        this.send(w, { t: 'error', code: 'heartbeat_timeout', message: 'no heartbeat' });
        this.close(w, 1011, 'heartbeat timeout');
      }
    }
    for (const j of [...this.jobs.values()]) {
      if (j.pend && now - j.holdSince > this.flowStall) await this.slowClient(j);
      else if (j.worker && now - j.lastOut > this.stallMs) this.workerLost(j);
    }
    for (const j of this.sched.expire(now, LIMITS.queueTtlMs)) {
      this.drop(j);
      this.send(j.client, { t: 'error', id: j.cid, code: 'queue_timeout', message: 'no worker became free in time' });
    }
    const links = await this.ctx.storage.list<LinkRecord>({ prefix: 'l:' });
    const pairs = await this.ctx.storage.list<PairRecord>({ prefix: 'p:' });
    const expired = [...links, ...pairs].filter(([, r]) => r.exp < now).map(([k]) => k);
    if (expired.length) await this.ctx.storage.delete(expired);
    this.pump();
    this.broadcastQueue();
    if (this.workers().length > 0 || this.jobs.size > 0 || links.size + pairs.size > expired.length) this.ensureAlarm();
  }
}
