/**
 * NeuroMesh signaling on Cloudflare: Worker (router, /health, /turn-credentials) + Durable Object `SignalingRoom`
 * (one object per room shard, WebSocket Hibernation API). Wire protocol == src/server/signaling.ts (Node):
 * join/welcome/peer-joined/peer-left/peer-updated, signal relay with server-stamped `from`, binary relay fallback,
 * `pair`. Validation rules and limit defaults come from src/server/signaling-core.ts, shared with the Node server.
 *
 * Routing: the client appends `?shard=<hash of room id>` (SignalingClient does this); every member of a room hits the
 * same Durable Object and the room id itself never appears in a URL. Without `shard` (e.g. a third-party client) the
 * connection goes to one shared object that serves all such rooms: still correct, just not sharded.
 *
 * Hibernation: the Durable Object may be evicted from memory while sockets stay connected. Per-socket state (peer,
 * room, pending pair token, meta) lives in the socket attachment (meta spills to storage when it would not fit
 * the 2 KiB attachment) and the room tables are rebuilt in the constructor. Token buckets restart full after a wake.
 *
 * Public pools and credits (src/net/credits.ts): GET /pools asks the object of each pool room for its live stats
 * (CORS limited to ALLOWED_ORIGINS, cached 10 s at the edge of this isolate). Credit accounts live in ONE object
 * (`_credits`, same class, its storage keyed by token): a room object sends it time / work / get operations and
 * stamps the returned tier on the peer. Every credit is computed here, never taken from a client as is.
 *
 * Known difference to Node: the Workers runtime does not expose `WebSocket.bufferedAmount`, so `signal_dropped` and
 * `relay_overflow` (back-pressure of a stalled receiver) cannot be detected here. The checks are kept (they fire if
 * the runtime ever reports the value); until then the runtime itself bounds buffering and disconnects dead sockets.
 */
import { DurableObject } from 'cloudflare:workers';
import {
  type PeerInfo,
  type ServerMessage,
  decodeRelay,
  encodeRelay,
  isPlainObject,
} from '../../../src/net/signaling-types.js';
import {
  type LimitOptions,
  type SignalingLimits,
  PAIR_TOKEN_ERROR,
  PAIR_TOKEN_RE,
  SHARD_RE,
  checkJoin,
  checkMeta,
  isRelayControl,
  refill,
  resolveLimits,
  shardOf,
} from '../../../src/server/signaling-core.js';
import {
  type CreditAccount,
  type CreditOp,
  type CreditView,
  type PoolStats,
  PUBLIC_POOLS,
  applyCredit,
  checkHeartbeat,
  checkWork,
  creditMessage,
  poolStats,
  workCredit,
} from '../../../src/net/credits.js';

export interface Env {
  ROOMS: DurableObjectNamespace<SignalingRoom>;
  /** comma separated browser origins allowed to call /turn-credentials ('*' = any). Default '*'. */
  ALLOWED_ORIGINS?: string;
  /** "1" lets `?limits=<json>` override the limits (tests only; NEVER set in production) */
  ALLOW_LIMIT_OVERRIDE?: string;
  /** secrets (wrangler secret put): Cloudflare Calls TURN key */
  TURN_KEY_ID?: string;
  TURN_KEY_API_TOKEN?: string;
  /** lifetime of minted TURN credentials in seconds (default 3600) */
  TURN_TTL_SECONDS?: string;
}

const LIMIT_KEYS: (keyof LimitOptions)[] = [
  'maxPeersPerRoom', 'maxMessageBytes', 'rateBurst', 'ratePerSec', 'relayMaxMessageBytes', 'relayBurstBytes',
  'relayBytesPerSec', 'relayBurstMessages', 'relayMessagesPerSec', 'relayMaxBufferedBytes',
];

/** parse the test-only `limits` query value; null when absent/invalid */
function parseLimitOverride(raw: string | null): LimitOptions | null {
  if (!raw) return null;
  try {
    const v: unknown = JSON.parse(raw);
    if (!isPlainObject(v)) return null;
    const out: Record<string, number> = {};
    for (const k of LIMIT_KEYS) {
      const x = v[k];
      if (x === undefined) continue;
      if (typeof x !== 'number' || !Number.isFinite(x) || x < 0) return null;
      out[k] = x;
    }
    return out as LimitOptions;
  } catch {
    return null;
  }
}

function corsHeaders(env: Env, req: Request): Record<string, string> {
  const allowed = (env.ALLOWED_ORIGINS ?? '*').split(',').map((s) => s.trim()).filter(Boolean);
  const origin = req.headers.get('origin');
  const h: Record<string, string> = { vary: 'origin' };
  if (allowed.includes('*')) h['access-control-allow-origin'] = '*';
  else if (origin && allowed.includes(origin)) h['access-control-allow-origin'] = origin;
  return h;
}

export default {
  async fetch(req: Request, env: Env): Promise<Response> {
    const url = new URL(req.url);
    if (url.pathname === '/health') return new Response('ok', { headers: { 'content-type': 'text/plain', 'cache-control': 'no-store' } });

    if (url.pathname === '/turn-credentials') return turnCredentials(req, env);
    if (url.pathname === '/pools') return poolsResponse(req, env);

    const override = env.ALLOW_LIMIT_OVERRIDE === '1' ? parseLimitOverride(url.searchParams.get('limits')) : null;
    const shardParam = url.searchParams.get('shard');
    // test mode with an explicit `limits` query: one object per limit set (so /__stats sees every connection)
    const shard = !override && shardParam && SHARD_RE.test(shardParam) ? shardParam : null;
    const name = `${shard ?? '_shared'}${override ? '|' + JSON.stringify(override) + '|' + (url.searchParams.get('t') ?? '') : ''}`;
    const stub = env.ROOMS.get(env.ROOMS.idFromName(name));

    if (url.pathname === '/__stats' && env.ALLOW_LIMIT_OVERRIDE === '1') return stub.fetch(new Request('https://do/stats'));

    if (url.pathname !== '/signal') return new Response('not found', { status: 404, headers: { 'content-type': 'text/plain' } });
    if (req.headers.get('upgrade')?.toLowerCase() !== 'websocket') return new Response('websocket only', { status: 426, headers: { 'content-type': 'text/plain' } });
    const fwd = new Request('https://do/ws', req);
    fwd.headers.set('x-nm-shard', shard ?? '');
    fwd.headers.set('x-nm-limits', override ? JSON.stringify(override) : '');
    return stub.fetch(fwd);
  },
} satisfies ExportedHandler<Env>;

let poolCache: { at: number; pools: PoolStats[] } | null = null;

/** GET /pools: live stats of the public pool rooms (each asked from the object that hosts it) */
async function poolsResponse(req: Request, env: Env): Promise<Response> {
  const cors = corsHeaders(env, req);
  if (req.method === 'OPTIONS') return new Response(null, { status: 204, headers: { ...cors, 'access-control-allow-methods': 'GET', 'access-control-max-age': '86400' } });
  if (req.method !== 'GET' && req.method !== 'HEAD') return new Response('method not allowed', { status: 405, headers: { ...cors, allow: 'GET, HEAD, OPTIONS' } });
  const allowed = (env.ALLOWED_ORIGINS ?? '*').split(',').map((s) => s.trim());
  const origin = req.headers.get('origin');
  if (!allowed.includes('*') && origin && !allowed.includes(origin)) return Response.json({ error: 'origin_not_allowed' }, { status: 403, headers: cors });
  const now = Date.now();
  if (!poolCache || now - poolCache.at > 10_000 || env.ALLOW_LIMIT_OVERRIDE === '1') {
    const pools = await Promise.all(
      PUBLIC_POOLS.map(async (p): Promise<PoolStats> => {
        try {
          const stub = env.ROOMS.get(env.ROOMS.idFromName(shardOf(p.id)));
          const r = await stub.fetch(new Request(`https://do/pool?room=${p.id}`));
          return r.ok ? ((await r.json()) as PoolStats) : { id: p.id, devices: 0, compute: 0, lentGiB: 0 };
        } catch {
          return { id: p.id, devices: 0, compute: 0, lentGiB: 0 };
        }
      }),
    );
    poolCache = { at: now, pools };
  }
  return Response.json({ pools: poolCache.pools }, { headers: { ...cors, 'cache-control': 'no-store' } });
}

/** Mint short-lived Cloudflare Calls TURN credentials (the API token never leaves the Worker). */
async function turnCredentials(req: Request, env: Env): Promise<Response> {
  const cors = corsHeaders(env, req);
  if (req.method === 'OPTIONS') return new Response(null, { status: 204, headers: { ...cors, 'access-control-allow-methods': 'GET', 'access-control-max-age': '86400' } });
  const json = (body: unknown, status = 200) =>
    new Response(JSON.stringify(body), { status, headers: { ...cors, 'content-type': 'application/json', 'cache-control': 'no-store' } });
  if (req.method !== 'GET') return json({ error: 'method_not_allowed' }, 405);
  if (!env.TURN_KEY_ID || !env.TURN_KEY_API_TOKEN) return json({ error: 'turn_not_configured' }, 404);
  const allowed = (env.ALLOWED_ORIGINS ?? '*').split(',').map((s) => s.trim());
  const origin = req.headers.get('origin');
  if (!allowed.includes('*') && origin && !allowed.includes(origin)) return json({ error: 'origin_not_allowed' }, 403);
  const ttl = Math.min(86400, Math.max(60, Number(env.TURN_TTL_SECONDS ?? 3600) || 3600));
  let r: Response;
  try {
    r = await fetch(`https://rtc.live.cloudflare.com/v1/turn/keys/${encodeURIComponent(env.TURN_KEY_ID)}/credentials/generate-ice-servers`, {
      method: 'POST',
      headers: { authorization: `Bearer ${env.TURN_KEY_API_TOKEN}`, 'content-type': 'application/json' },
      body: JSON.stringify({ ttl }),
    });
  } catch {
    return json({ error: 'turn_upstream_unreachable' }, 502);
  }
  if (!r.ok) return json({ error: 'turn_upstream_error', status: r.status }, 502);
  const body = (await r.json()) as { iceServers?: unknown };
  // the API returns either {iceServers:[...]} or a single object depending on version: normalise to an array
  const list = Array.isArray(body.iceServers) ? body.iceServers : body.iceServers ? [body.iceServers] : [];
  return json({ iceServers: list, ttl });
}

// ------------------------------------------------------------------------------------------------------------
interface Conn {
  ws: WebSocket;
  peer: PeerInfo | null;
  room: string | null;
  /** pending pair token (one per peer) */
  pairToken: string | null;
  tokens: number;
  last: number;
  relayBytes: number;
  relayMsgs: number;
  relayLast: number;
  dead: boolean;
  /** anonymous credit token of the device (never sent to other peers) */
  credit?: string;
  /** GiB lent (compute, server-clamped) */
  lend: number;
  /** last heartbeat (or join), ms */
  hbAt: number;
}
/** what survives hibernation (serializeAttachment, max 2 KiB) */
interface Attachment {
  i: string; // peerId
  r: string; // room
  ro: 'origin' | 'compute';
  p?: string; // paired
  tk?: string; // pending pair token
  m?: Record<string, unknown>; // meta (inline)
  ms?: 1; // meta is in storage under m:<peerId>
  ct?: string; // credit token
  lg?: number; // lent GiB
  hb?: number; // last heartbeat
  ti?: 1 | 2; // stamped tier
}

const ATTACH_MAX = 1900;
const b64url = (b: Uint8Array): string => btoa(String.fromCharCode(...b)).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
const textBytes = new TextEncoder();

export class SignalingRoom extends DurableObject<Env> {
  private limits: SignalingLimits = resolveLimits();
  private shard = '';
  private readonly conns = new Map<WebSocket, Conn>();
  private readonly rooms = new Map<string, Map<string, Conn>>();
  /** room -> token -> peerId */
  private readonly pairing = new Map<string, Map<string, string>>();
  /** changes whenever the object is (re)constructed: lets tests observe a hibernation wake-up */
  private readonly boot = crypto.randomUUID();
  private readonly counters = { messages: 0, bytes: 0, dropped: 0 };
  /** last accepted work report per room: "<origin>><compute>" -> time (lost on hibernation: then the first-report cap applies) */
  private readonly reports = new Map<string, Map<string, number>>();

  constructor(ctx: DurableObjectState, env: Env) {
    super(ctx, env);
    ctx.blockConcurrencyWhile(async () => {
      const stored = await ctx.storage.get<{ limits: LimitOptions; shard: string }>('cfg');
      if (stored) {
        this.limits = resolveLimits(stored.limits);
        this.shard = stored.shard;
      }
      const spill = new Map<string, Record<string, unknown>>();
      const sockets = ctx.getWebSockets();
      const need: string[] = [];
      for (const ws of sockets) {
        const a = ws.deserializeAttachment() as Attachment | null;
        if (a?.ms) need.push(`m:${a.i}`);
      }
      for (let i = 0; i < need.length; i += 100) {
        const got = await ctx.storage.get<Record<string, unknown>>(need.slice(i, i + 100));
        for (const [k, v] of got) spill.set(k, v);
      }
      for (const ws of sockets) {
        const c = this.newConn(ws);
        const a = ws.deserializeAttachment() as Attachment | null;
        if (!a) continue;
        c.room = a.r;
        c.peer = { peerId: a.i, role: a.ro, meta: a.m ?? spill.get(`m:${a.i}`) ?? {}, ...(a.p ? { paired: a.p } : {}), ...(a.ti ? { tier: a.ti } : {}) };
        if (a.ct) c.credit = a.ct;
        c.lend = a.lg ?? 0;
        c.hbAt = a.hb ?? Date.now();
        let members = this.rooms.get(a.r);
        if (!members) this.rooms.set(a.r, (members = new Map()));
        members.set(a.i, c);
        if (a.tk) {
          c.pairToken = a.tk;
          let w = this.pairing.get(a.r);
          if (!w) this.pairing.set(a.r, (w = new Map()));
          w.set(a.tk, a.i);
        }
      }
    });
  }

  private newConn(ws: WebSocket): Conn {
    const now = Date.now();
    const c: Conn = {
      ws, peer: null, room: null, pairToken: null, tokens: this.limits.burst, last: now,
      relayBytes: this.limits.relay?.burstBytes ?? 0, relayMsgs: this.limits.relay?.burstMessages ?? 0, relayLast: now, dead: false,
      lend: 0, hbAt: now,
    };
    this.conns.set(ws, c);
    return c;
  }

  async fetch(req: Request): Promise<Response> {
    const url = new URL(req.url);
    if (url.pathname === '/stats') {
      return Response.json({ boot: this.boot, rooms: this.rooms.size, peers: [...this.rooms.values()].reduce((a, r) => a + r.size, 0), relay: { ...this.counters } });
    }
    if (url.pathname === '/pool') {
      const room = url.searchParams.get('room') ?? '';
      const members = [...(this.rooms.get(room)?.values() ?? [])].filter((c) => !c.dead && c.peer);
      return Response.json(poolStats(room, members.map((c) => ({ peerId: c.peer!.peerId, role: c.peer!.role, paired: c.peer!.paired, token: c.credit, lend: c.lend }))));
    }
    if (url.pathname === '/credit' && req.method === 'POST') return this.creditOp(req);
    if (req.headers.get('upgrade')?.toLowerCase() !== 'websocket') return new Response('websocket only', { status: 426 });
    const lim = req.headers.get('x-nm-limits');
    const shard = req.headers.get('x-nm-shard') ?? '';
    if (!this.shard && (shard || lim)) {
      // first connection decides the object's configuration (the name already encodes it, see Worker routing)
      const limits: LimitOptions = lim ? JSON.parse(lim) : {};
      this.limits = resolveLimits(limits);
      this.shard = shard;
      await this.ctx.storage.put('cfg', { limits, shard });
    }
    const pair = new WebSocketPair();
    const [client, server] = [pair[0], pair[1]];
    this.ctx.acceptWebSocket(server);
    this.newConn(server);
    return new Response(null, { status: 101, webSocket: client });
  }

  // ---- credits (this method runs in the `_credits` object) ----------------------------------------------------
  private async creditOp(req: Request): Promise<Response> {
    const body = (await req.json()) as { token?: unknown; op?: CreditOp };
    if (typeof body.token !== 'string' || !body.op) return new Response('bad request', { status: 400 });
    const key = `c:${body.token}`;
    const r = applyCredit(await this.ctx.storage.get<CreditAccount>(key), body.op, Date.now());
    if (r.acct) await this.ctx.storage.put(key, r.acct);
    return Response.json(r.view);
  }

  /** run a credit operation in the credits object (null when it is unreachable: the room keeps working) */
  private async credit(token: string, op: CreditOp): Promise<CreditView | null> {
    try {
      const stub = this.env.ROOMS.get(this.env.ROOMS.idFromName('_credits'));
      const r = await stub.fetch(new Request('https://do/credit', { method: 'POST', body: JSON.stringify({ token, op }) }));
      return r.ok ? ((await r.json()) as CreditView) : null;
    } catch {
      return null;
    }
  }

  /** stamp the tier of every connection of `token` in `room` and tell those connections their balance */
  private creditUpdate(room: string, token: string, v: CreditView | null): void {
    if (!v) return;
    for (const o of this.rooms.get(room)?.values() ?? []) {
      if (o.credit !== token || !o.peer || o.dead) continue;
      const tier = v.tier > 0 ? (v.tier as 1 | 2) : undefined;
      if (o.peer.tier !== tier) {
        const { tier: _old, ...rest } = o.peer;
        o.peer = tier ? { ...rest, tier } : rest;
        this.persist(o);
        this.broadcastPeer(room, o, true);
      }
      this.send(o, creditMessage(v, o.lend) as ServerMessage);
    }
  }

  // ---- helpers ----------------------------------------------------------------------------------------------
  private send(c: Conn, m: ServerMessage): void {
    if (c.dead || c.ws.readyState !== 1) return;
    // not exposed by the Workers runtime today (undefined > n is false); kept for parity with the Node server
    const buffered = (c.ws as unknown as { bufferedAmount?: number }).bufferedAmount;
    if (buffered !== undefined && buffered > 2 * this.limits.relayMaxBuffered) {
      this.kill(c, 1011, 'backpressure');
      return;
    }
    try {
      c.ws.send(JSON.stringify(m));
    } catch {
      /* socket already gone */
    }
  }

  private fatal(c: Conn, code: string, message: string, wsCode = 1008): void {
    this.send(c, { type: 'error', code, message });
    this.kill(c, wsCode, code);
  }

  private kill(c: Conn, wsCode: number, reason: string): void {
    try {
      c.ws.close(wsCode, reason);
    } catch {
      /* already closed */
    }
    this.leave(c);
  }

  private persist(c: Conn): void {
    if (!c.peer || !c.room) return;
    const a: Attachment = { i: c.peer.peerId, r: c.room, ro: c.peer.role, m: c.peer.meta };
    if (c.peer.paired) a.p = c.peer.paired;
    if (c.pairToken) a.tk = c.pairToken;
    if (c.credit) a.ct = c.credit;
    if (c.lend) a.lg = c.lend;
    a.hb = c.hbAt;
    if (c.peer.tier) a.ti = c.peer.tier;
    if (JSON.stringify(a).length > ATTACH_MAX) {
      delete a.m;
      a.ms = 1;
      void this.ctx.storage.put(`m:${c.peer.peerId}`, c.peer.meta);
    } else {
      void this.ctx.storage.delete(`m:${c.peer.peerId}`);
    }
    c.ws.serializeAttachment(a);
  }

  private broadcastPeer(room: string, c: Conn, includeSelf: boolean): void {
    for (const o of this.rooms.get(room)?.values() ?? []) if (includeSelf || o !== c) this.send(o, { type: 'peer-updated', peer: c.peer! });
  }

  /** a connection ended (close, error or fatal): same bookkeeping as the Node `close` handler. Idempotent. */
  private leave(c: Conn): void {
    if (c.dead) return;
    c.dead = true;
    this.conns.delete(c.ws);
    if (!c.peer || !c.room) return;
    const room = c.room;
    const members = this.rooms.get(room);
    if (!members) return;
    // the last stretch of a live contribution is paid (bounded by the grace period like any gap)
    if (c.credit && c.peer.role === 'compute') void this.credit(c.credit, { op: 'time', lend: c.lend, from: c.hbAt });
    members.delete(c.peer.peerId);
    void this.ctx.storage.delete(`m:${c.peer.peerId}`);
    const rep = this.reports.get(room);
    if (rep) for (const k of rep.keys()) if (k.startsWith(`${c.peer.peerId}>`) || k.endsWith(`>${c.peer.peerId}`)) rep.delete(k);
    const waiting = this.pairing.get(room);
    if (waiting) for (const [t, id] of waiting) if (id === c.peer.peerId) waiting.delete(t);
    if (members.size === 0) {
      this.rooms.delete(room);
      this.pairing.delete(room);
      this.reports.delete(room);
    } else {
      const left = c.peer.peerId;
      for (const o of members.values()) this.send(o, { type: 'peer-left', peerId: left });
      // its partner is unpaired (and may pair again)
      for (const o of members.values()) {
        if (o.peer?.paired !== left) continue;
        const { paired: _gone, ...rest } = o.peer;
        o.peer = rest;
        this.persist(o);
        this.broadcastPeer(room, o, true);
      }
    }
  }

  // ---- hibernation handlers ---------------------------------------------------------------------------------
  webSocketClose(ws: WebSocket): void {
    const c = this.conns.get(ws);
    if (c) this.leave(c);
    try {
      ws.close();
    } catch {
      /* ignore */
    }
  }

  webSocketError(ws: WebSocket): void {
    const c = this.conns.get(ws);
    if (c) this.leave(c);
    try {
      ws.close(1011, 'error');
    } catch {
      /* ignore */
    }
  }

  webSocketMessage(ws: WebSocket, data: string | ArrayBuffer): void {
    const c = this.conns.get(ws) ?? this.newConn(ws);
    if (c.dead || ws.readyState !== 1) return; // already closing (fatal): ignore the rest of a burst
    const L = this.limits;
    const isBinary = typeof data !== 'string';
    const size = isBinary ? data.byteLength : textBytes.encode(data).length;
    // ws `maxPayload` of the Node server: admits relay messages (+256 header room) but nothing bigger
    if (size > Math.max(L.maxBytes, L.relay ? L.relayMax + 256 : 0)) return this.kill(c, 1009, 'too_big');
    if (isBinary) return this.onRelay(c, new Uint8Array(data));

    const now = Date.now();
    c.tokens = refill(c.tokens, L.burst, (now - c.last) / 1000, L.perSec);
    c.last = now;
    if (--c.tokens < 0) return this.fatal(c, 'rate_limited', 'too many messages');
    if (size > L.maxBytes) return this.fatal(c, 'too_big', `message larger than ${L.maxBytes} B`, 1009);
    let m: unknown;
    try {
      m = JSON.parse(data as string);
    } catch {
      return this.fatal(c, 'bad_message', 'invalid JSON');
    }
    if (!isPlainObject(m) || typeof m.type !== 'string') return this.fatal(c, 'bad_message', 'missing type');

    switch (m.type) {
      case 'join': {
        if (c.peer) return this.fatal(c, 'already_joined', 'already joined');
        const j = checkJoin(m);
        if (!j.ok) return this.fatal(c, j.code, j.message);
        // a socket routed by shard may only join rooms of that shard (keeps every room on its own object)
        if (this.shard && shardOf(j.room) !== this.shard) return this.fatal(c, 'bad_room', 'room does not belong to this shard');
        let members = this.rooms.get(j.room);
        if (members && members.size >= L.maxPeers) return this.fatal(c, 'room_full', `room has ${L.maxPeers} peers`);
        if (!members) this.rooms.set(j.room, (members = new Map()));
        let peerId: string;
        do peerId = b64url(crypto.getRandomValues(new Uint8Array(9)));
        while (members.has(peerId));
        c.peer = { peerId, role: j.role, meta: j.meta };
        c.room = j.room;
        c.lend = j.lend;
        c.hbAt = now;
        if (j.credit) c.credit = j.credit;
        const others = [...members.values()].map((x) => x.peer!);
        members.set(peerId, c);
        this.persist(c);
        this.send(c, L.relay ? { type: 'welcome', peerId, peers: others, relay: L.relay } : { type: 'welcome', peerId, peers: others });
        for (const o of members.values()) if (o !== c) this.send(o, { type: 'peer-joined', peer: c.peer });
        // the balance (and tier) arrive a moment later: the credits object is another Durable Object
        if (j.credit) {
          const tok = j.credit, room = j.room;
          void this.credit(tok, { op: 'get' }).then((v) => this.creditUpdate(room, tok, v));
        }
        return;
      }
      case 'signal': {
        if (!c.peer || !c.room) return this.fatal(c, 'not_joined', 'join first');
        if (typeof m.to !== 'string') return this.fatal(c, 'bad_message', 'signal.to must be a string');
        const target = this.rooms.get(c.room)?.get(m.to);
        if (!target) return this.send(c, { type: 'error', code: 'unknown_peer', message: m.to.slice(0, 64) });
        const buffered = (target.ws as unknown as { bufferedAmount?: number }).bufferedAmount;
        if (buffered !== undefined && buffered > L.relayMaxBuffered && !isRelayControl(m.data)) {
          return this.send(c, { type: 'error', code: 'signal_dropped', message: m.to.slice(0, 64) });
        }
        this.send(target, { type: 'signal', from: c.peer.peerId, data: m.data });
        return;
      }
      case 'meta': {
        if (!c.peer || !c.room) return this.fatal(c, 'not_joined', 'join first');
        const mm = checkMeta(m);
        if (!mm.ok) return this.fatal(c, mm.code, mm.message);
        c.peer = { ...c.peer, meta: mm.meta };
        this.persist(c);
        for (const o of this.rooms.get(c.room)!.values()) if (o !== c) this.send(o, { type: 'peer-updated', peer: c.peer });
        return;
      }
      case 'pair': {
        if (!c.peer || !c.room) return this.fatal(c, 'not_joined', 'join first');
        if (typeof m.token !== 'string' || !PAIR_TOKEN_RE.test(m.token)) return this.fatal(c, 'bad_message', PAIR_TOKEN_ERROR);
        if (c.peer.paired) return this.send(c, { type: 'error', code: 'already_paired', message: c.peer.paired });
        let waiting = this.pairing.get(c.room);
        if (!waiting) this.pairing.set(c.room, (waiting = new Map()));
        const otherId = waiting.get(m.token);
        const other = otherId ? this.rooms.get(c.room)?.get(otherId) : undefined;
        if (!other || other === c || other.peer?.paired) {
          // one pending token per peer (bounded by the room size: nobody can fill the table)
          for (const [t, id] of waiting) if (id === c.peer.peerId) waiting.delete(t);
          waiting.set(m.token, c.peer.peerId);
          c.pairToken = m.token;
          this.persist(c);
          return;
        }
        waiting.delete(m.token);
        other.pairToken = null;
        c.pairToken = null;
        c.peer = { ...c.peer, paired: other.peer!.peerId };
        other.peer = { ...other.peer!, paired: c.peer.peerId };
        this.persist(c);
        this.persist(other);
        this.broadcastPeer(c.room, c, true);
        this.broadcastPeer(c.room, other, true);
        return;
      }
      case 'hb': {
        if (!c.peer || !c.room) return this.fatal(c, 'not_joined', 'join first');
        if (c.peer.role !== 'compute') return;
        const h = checkHeartbeat(m);
        const from = c.hbAt;
        const lend = c.lend;
        c.hbAt = now;
        if (h.lend !== undefined) c.lend = h.lend;
        this.persist(c);
        if (c.credit) {
          const tok = c.credit, room = c.room;
          void this.credit(tok, { op: 'time', lend, from }).then((v) => this.creditUpdate(room, tok, v));
        }
        return;
      }
      case 'work': {
        if (!c.peer || !c.room) return this.fatal(c, 'not_joined', 'join first');
        const w = checkWork(m);
        if (!w) return this.fatal(c, 'bad_message', 'work needs peer and layerTok >= 0');
        const target = this.rooms.get(c.room)?.get(w.peer);
        // only an origin pays, only a compute peer of the room earns, never the same device
        if (c.peer.role !== 'origin' || !c.credit || !target || target === c || target.peer?.role !== 'compute' || !target.credit) return;
        if (target.credit === c.credit || c.peer.paired === target.peer.peerId) return;
        let last = this.reports.get(c.room);
        if (!last) this.reports.set(c.room, (last = new Map()));
        const key = `${c.peer.peerId}>${target.peer.peerId}`;
        const prev = last.get(key);
        const wc = workCredit(w.layerTok, prev === undefined ? undefined : now - prev);
        last.set(key, now);
        if (wc.credit > 0) {
          const tok = target.credit, room = c.room;
          void this.credit(tok, { op: 'work', amount: wc.credit }).then((v) => this.creditUpdate(room, tok, v));
        }
        return;
      }
      default:
        return this.fatal(c, 'bad_message', `unknown type ${String(m.type).slice(0, 32)}`);
    }
  }

  private onRelay(c: Conn, buf: Uint8Array): void {
    const relay = this.limits.relay;
    if (!relay) return this.fatal(c, 'bad_message', 'binary messages not allowed (relay disabled)');
    if (!c.peer || !c.room) return this.fatal(c, 'bad_message', 'relay requires join');
    const now = Date.now();
    const dt = (now - c.relayLast) / 1000;
    c.relayLast = now;
    c.relayBytes = refill(c.relayBytes, relay.burstBytes, dt, relay.bytesPerSec) - buf.length;
    c.relayMsgs = refill(c.relayMsgs, relay.burstMessages, dt, relay.messagesPerSec) - 1;
    if (c.relayBytes < 0 || c.relayMsgs < 0) return this.fatal(c, 'rate_limited', 'relay rate exceeded');
    const r = decodeRelay(buf);
    if (!r) return this.fatal(c, 'bad_message', 'bad relay header');
    if (r.payload.length > relay.maxMessageBytes) return this.fatal(c, 'too_big', `relay payload > ${relay.maxMessageBytes} B`, 1009);
    const target = this.rooms.get(c.room)?.get(r.peerId);
    if (!target || target === c) return this.send(c, { type: 'error', code: 'unknown_peer', message: r.peerId.slice(0, 64) });
    if (target.dead || target.ws.readyState !== 1) return;
    const buffered = (target.ws as unknown as { bufferedAmount?: number }).bufferedAmount;
    if (buffered !== undefined && buffered > this.limits.relayMaxBuffered) {
      this.counters.dropped++;
      return this.send(c, { type: 'error', code: 'relay_overflow', message: r.peerId });
    }
    try {
      target.ws.send(encodeRelay(c.peer.peerId, r.payload));
    } catch {
      return;
    }
    this.counters.messages++;
    this.counters.bytes += r.payload.length;
  }
}
