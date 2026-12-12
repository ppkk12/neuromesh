/**
 * Ultra-light signaling server (rooms + SDP/ICE/meta exchange) with an optional binary RELAY for peers that
 * cannot open a WebRTC DataChannel (symmetric NAT / no UDP). Wire format: src/net/signaling-types.ts.
 *
 * Rules: room id must match ROOM_ID_RE (>= 16 chars base64url/hex); one `join` per connection; at most
 * `maxPeersPerRoom` (64) peers per room; TEXT messages above `maxMessageBytes` (64 KiB) close the connection (1009,
 * checked manually because ws maxPayload must admit relay messages); per-connection token bucket for TEXT messages
 * (`rateBurst` 100, refill `ratePerSec` 50/s) - exceeding it closes the connection (1008). `signal` is forwarded ONLY
 * to a peer in the sender's own room. Disconnect -> peer-left to the room; empty rooms are deleted.
 *
 * Relay (BINARY messages, `relayMaxMessageBytes` > 0, default 256 KiB): `[u8 idLen][to][payload]` is forwarded as
 * `[u8 idLen][from][payload]` to `to` if it is a member of the sender's room (else error `unknown_peer`, message = to).
 * Requires `join` (else close 1008 bad_message). payload > relayMaxMessageBytes -> close 1009 (ws maxPayload is
 * relayMax + 256 so the id header fits). Relay traffic does NOT consume the text-message bucket; it has its own
 * byte bucket (`relayBurstBytes` 64 MiB, `relayBytesPerSec` 32 MiB/s) and message bucket (`relayBurstMessages` 4096,
 * `relayMessagesPerSec` 2048/s) - exceeding either closes the connection (1008 rate_limited). The limits are announced
 * in `welcome.relay` so clients pace themselves. If the target's socket already buffers more than
 * `relayMaxBufferedBytes` (16 MiB, a stalled receiver) the message is dropped and the sender gets error
 * `relay_overflow` (message = target peerId): the client must then close its reliable relay link(s) to that peer.
 * Privacy: the relay sees exactly what a compute node sees (int8/f16 activations inside link fragments), never
 * prompt text, token ids or logits; it does not inspect or store payloads.
 *
 * Public pools and credits (src/net/credits.ts): GET /pools -> JSON stats of the public pool rooms (CORS *). A `join`
 * with `credit` gets `credit` messages; compute heartbeats (`hb`) pay lent GiB x time, origins' `work` reports pay
 * the compute peer (capped); the balance's tier is stamped as PeerInfo.tier. The book is in memory (a restart
 * forgets it; the Cloudflare Worker persists it in a Durable Object).
 *
 * Standalone it creates its own http server (GET /health -> "ok", GET /pools); pass `server` (+`path`) to share a
 * port with the static server (and route /pools to `handlePools`).
 */
import http from 'node:http';
import { randomBytes } from 'node:crypto';
import { WebSocketServer, type WebSocket } from 'ws';
import {
  type PeerInfo,
  type PeerMeta,
  type RelayLimits,
  decodeRelay,
  encodeRelay,
  isPlainObject,
  type ServerMessage,
} from '../net/signaling-types.js';
import { CreditBook, PUBLIC_POOLS, type CreditView, type PoolStats, checkHeartbeat, checkWork, creditMessage, poolStats, workCredit } from '../net/credits.js';
import { type LimitOptions, MAX_META_BYTES, PAIR_TOKEN_ERROR, PAIR_TOKEN_RE, checkJoin, checkMeta, isRelayControl, resolveLimits } from './signaling-core.js';

export { MAX_META_BYTES };

export interface SignalingOptions extends LimitOptions {
  port?: number;
  host?: string;
  /** attach to an existing http server instead of listening */
  server?: http.Server;
  path?: string;
  /** clock (tests) */
  now?: () => number;
  /** credit book (default: a new in-memory one) */
  credits?: CreditBook;
}

interface Conn {
  ws: WebSocket;
  peer: PeerInfo | null;
  room: string | null;
  tokens: number;
  last: number;
  relayBytes: number;
  relayMsgs: number;
  relayLast: number;
  /** anonymous credit token of the device (never sent to other peers) */
  credit?: string;
  /** GiB lent (compute; server-clamped) */
  lend: number;
  /** last heartbeat (or join) */
  hbAt: number;
}

export interface SignalingServer {
  url: string;
  port: number;
  close(): Promise<void>;
  /** current number of non-empty rooms / connected peers (diagnostics, tests) */
  stats(): { rooms: number; peers: number };
  /** relayed traffic since start (diagnostics, tests) */
  relayStats(): { messages: number; bytes: number; dropped: number };
  /** limits announced in welcome (null = relay disabled) */
  readonly relay: RelayLimits | null;
  /** stats of the public pools */
  pools(): PoolStats[];
  /** GET /pools handler (CORS *) */
  handlePools(req: http.IncomingMessage, res: http.ServerResponse): void;
  readonly credits: CreditBook;
}

function sendPools(res: http.ServerResponse, method: string | undefined, body: () => unknown): void {
  const cors = { 'access-control-allow-origin': '*', vary: 'origin' };
  if (method === 'OPTIONS') {
    res.writeHead(204, { ...cors, 'access-control-allow-methods': 'GET', 'access-control-max-age': '86400' });
    return void res.end();
  }
  if (method !== 'GET' && method !== 'HEAD') {
    res.writeHead(405, { ...cors, allow: 'GET, HEAD, OPTIONS' });
    return void res.end();
  }
  res.writeHead(200, { ...cors, 'content-type': 'application/json', 'cache-control': 'no-store' });
  res.end(method === 'HEAD' ? undefined : JSON.stringify(body()));
}

export async function createSignalingServer(opts: SignalingOptions = {}): Promise<SignalingServer> {
  const { maxPeers, maxBytes, burst, perSec, relayMax, relay, relayMaxBuffered } = resolveLimits(opts);
  const host = opts.host ?? '127.0.0.1';
  const clock = opts.now ?? (() => Date.now());
  const book = opts.credits ?? new CreditBook(clock);
  const relayCounters = { messages: 0, bytes: 0, dropped: 0 };

  const ownServer = opts.server === undefined;
  const httpServer =
    opts.server ??
    http.createServer((req, res) => {
      if (req.url?.split('?')[0] === '/pools') return handlePools(req, res);
      if (req.url === '/health') {
        res.writeHead(200, { 'content-type': 'text/plain' });
        res.end('ok');
      } else {
        res.writeHead(426, { 'content-type': 'text/plain' });
        res.end('websocket only');
      }
    });
  const wss = new WebSocketServer({ server: httpServer, path: opts.path, maxPayload: Math.max(maxBytes, relay ? relayMax + 256 : 0), perMessageDeflate: false });
  if (ownServer) {
    await new Promise<void>((res, rej) => {
      httpServer.once('error', rej);
      httpServer.listen(opts.port ?? 0, host, () => res());
    });
  }
  const addr = httpServer.address();
  const port = typeof addr === 'object' && addr ? addr.port : (opts.port ?? 0);
  const urlHost = host.includes(':') ? `[${host}]` : host;

  const rooms = new Map<string, Map<string, Conn>>();
  /** last accepted work report per room: "<origin peerId>><compute peerId>" -> time */
  const reports = new Map<string, Map<string, number>>();
  const pools = (): PoolStats[] =>
    PUBLIC_POOLS.map((p) => poolStats(p.id, [...(rooms.get(p.id)?.values() ?? [])].map((c) => ({ peerId: c.peer!.peerId, role: c.peer!.role, paired: c.peer!.paired, token: c.credit, lend: c.lend }))));
  function handlePools(req: http.IncomingMessage, res: http.ServerResponse): void {
    sendPools(res, req.method, () => ({ pools: pools() }));
  }
  /** stamp the tier of every connection of `token` in `room` and tell its connections their balance */
  const creditUpdate = (room: string, token: string, v: CreditView): void => {
    for (const o of rooms.get(room)?.values() ?? []) {
      if (o.credit !== token || !o.peer) continue;
      const tier = v.tier > 0 ? (v.tier as 1 | 2) : undefined;
      if (o.peer.tier !== tier) {
        const { tier: _old, ...rest } = o.peer;
        o.peer = tier ? { ...rest, tier } : rest;
        broadcastPeer(room, o, true);
      }
      send(o, creditMessage(v, o.lend) as ServerMessage);
    }
  };
  /** pairing tokens waiting for their second peer: room -> token -> peerId */
  const pairing = new Map<string, Map<string, string>>();
  const broadcastPeer = (room: string, c: Conn, includeSelf: boolean): void => {
    for (const o of rooms.get(room)?.values() ?? []) if (includeSelf || o !== c) send(o, { type: 'peer-updated', peer: c.peer! });
  };

  const send = (c: Conn, m: ServerMessage): void => {
    if (c.ws.readyState !== 1) return;
    // a connection that stopped reading must not grow the server's buffers without bound
    if (c.ws.bufferedAmount > 2 * relayMaxBuffered) {
      c.ws.terminate();
      return;
    }
    c.ws.send(JSON.stringify(m));
  };
  const fatal = (c: Conn, code: string, message: string, wsCode = 1008): void => {
    send(c, { type: 'error', code, message });
    c.ws.close(wsCode, code);
  };

  wss.on('connection', (ws) => {
    const now0 = Date.now();
    const c: Conn = {
      ws,
      peer: null,
      room: null,
      tokens: burst,
      last: now0,
      relayBytes: relay?.burstBytes ?? 0,
      relayMsgs: relay?.burstMessages ?? 0,
      relayLast: now0,
      lend: 0,
      hbAt: clock(),
    };

    const onRelay = (buf: Buffer): void => {
      if (!relay) return fatal(c, 'bad_message', 'binary messages not allowed (relay disabled)');
      if (!c.peer || !c.room) return fatal(c, 'bad_message', 'relay requires join');
      const now = Date.now();
      const dt = (now - c.relayLast) / 1000;
      c.relayLast = now;
      c.relayBytes = Math.min(relay.burstBytes, c.relayBytes + dt * relay.bytesPerSec) - buf.length;
      c.relayMsgs = Math.min(relay.burstMessages, c.relayMsgs + dt * relay.messagesPerSec) - 1;
      if (c.relayBytes < 0 || c.relayMsgs < 0) return fatal(c, 'rate_limited', 'relay rate exceeded');
      const r = decodeRelay(buf);
      if (!r) return fatal(c, 'bad_message', 'bad relay header');
      if (r.payload.length > relay.maxMessageBytes) return fatal(c, 'too_big', `relay payload > ${relay.maxMessageBytes} B`, 1009);
      const target = rooms.get(c.room)?.get(r.peerId);
      if (!target || target === c) return send(c, { type: 'error', code: 'unknown_peer', message: r.peerId.slice(0, 64) });
      if (target.ws.readyState !== 1) return;
      if (target.ws.bufferedAmount > relayMaxBuffered) {
        relayCounters.dropped++;
        return send(c, { type: 'error', code: 'relay_overflow', message: r.peerId });
      }
      target.ws.send(encodeRelay(c.peer.peerId, r.payload));
      relayCounters.messages++;
      relayCounters.bytes += r.payload.length;
    };

    ws.on('message', (data, isBinary) => {
      if (c.ws.readyState !== 1) return; // already closing (fatal): ignore the rest of a burst
      const buf = Array.isArray(data) ? Buffer.concat(data) : Buffer.isBuffer(data) ? data : Buffer.from(data as ArrayBuffer);
      if (isBinary) return onRelay(buf);
      const now = Date.now();
      c.tokens = Math.min(burst, c.tokens + ((now - c.last) / 1000) * perSec);
      c.last = now;
      if (--c.tokens < 0) return fatal(c, 'rate_limited', 'too many messages');
      if (buf.length > maxBytes) return fatal(c, 'too_big', `message larger than ${maxBytes} B`, 1009);
      let m: unknown;
      try {
        m = JSON.parse(buf.toString('utf8'));
      } catch {
        return fatal(c, 'bad_message', 'invalid JSON');
      }
      if (!isPlainObject(m) || typeof m.type !== 'string') return fatal(c, 'bad_message', 'missing type');

      switch (m.type) {
        case 'join': {
          if (c.peer) return fatal(c, 'already_joined', 'already joined');
          const j = checkJoin(m);
          if (!j.ok) return fatal(c, j.code, j.message);
          const { room, meta } = j;
          let members = rooms.get(room);
          if (members && members.size >= maxPeers) return fatal(c, 'room_full', `room has ${maxPeers} peers`);
          if (!members) rooms.set(room, (members = new Map()));
          let peerId: string;
          do peerId = randomBytes(9).toString('base64url');
          while (members.has(peerId));
          c.peer = { peerId, role: j.role, meta: meta as PeerMeta };
          c.room = room;
          c.lend = j.lend;
          c.hbAt = clock();
          let view: CreditView | null = null;
          if (j.credit) {
            c.credit = j.credit;
            view = book.apply(j.credit, { op: 'get' });
            if (view.tier > 0) c.peer.tier = view.tier as 1 | 2;
          }
          const others = [...members.values()].map((x) => x.peer!);
          members.set(peerId, c);
          send(c, relay ? { type: 'welcome', peerId, peers: others, relay } : { type: 'welcome', peerId, peers: others });
          for (const o of members.values()) if (o !== c) send(o, { type: 'peer-joined', peer: c.peer });
          if (view) send(c, creditMessage(view, c.lend) as ServerMessage);
          return;
        }
        case 'signal': {
          if (!c.peer || !c.room) return fatal(c, 'not_joined', 'join first');
          if (typeof m.to !== 'string') return fatal(c, 'bad_message', 'signal.to must be a string');
          const target = rooms.get(c.room)?.get(m.to);
          if (!target) return send(c, { type: 'error', code: 'unknown_peer', message: m.to.slice(0, 64) });
          // a congested target loses signals (bounded memory), except relay-* control messages: they are small
          // and tell it to tear down links that lost data (send() still cuts a target that stopped reading)
          const relayCtl = isRelayControl(m.data);
          if (target.ws.bufferedAmount > relayMaxBuffered && !relayCtl) return send(c, { type: 'error', code: 'signal_dropped', message: m.to.slice(0, 64) });
          send(target, { type: 'signal', from: c.peer.peerId, data: m.data });
          return;
        }
        case 'meta': {
          if (!c.peer || !c.room) return fatal(c, 'not_joined', 'join first');
          const mm = checkMeta(m);
          if (!mm.ok) return fatal(c, mm.code, mm.message);
          c.peer = { ...c.peer, meta: mm.meta as PeerMeta };
          for (const o of rooms.get(c.room)!.values()) if (o !== c) send(o, { type: 'peer-updated', peer: c.peer });
          return;
        }
        case 'pair': {
          // Two connections of one device (its origin and its compute node) present the same secret token;
          // the server then stamps each with the other's peerId (PeerInfo.paired). Only the holder of the
          // token can pair, and a peer pairs once: other peers cannot claim a device's contribution.
          if (!c.peer || !c.room) return fatal(c, 'not_joined', 'join first');
          if (typeof m.token !== 'string' || !PAIR_TOKEN_RE.test(m.token)) return fatal(c, 'bad_message', PAIR_TOKEN_ERROR);
          if (c.peer.paired) return send(c, { type: 'error', code: 'already_paired', message: c.peer.paired });
          let waiting = pairing.get(c.room);
          if (!waiting) pairing.set(c.room, (waiting = new Map()));
          const otherId = waiting.get(m.token);
          const other = otherId ? rooms.get(c.room)?.get(otherId) : undefined;
          if (!other || other === c || other.peer?.paired) {
            // one pending token per peer (bounded by the room size: nobody can fill the table)
            for (const [t, id] of waiting) if (id === c.peer.peerId) waiting.delete(t);
            waiting.set(m.token, c.peer.peerId);
            return;
          }
          waiting.delete(m.token);
          c.peer = { ...c.peer, paired: other.peer!.peerId };
          other.peer = { ...other.peer!, paired: c.peer.peerId };
          broadcastPeer(c.room, c, true);
          broadcastPeer(c.room, other, true);
          return;
        }
        case 'hb': {
          if (!c.peer || !c.room) return fatal(c, 'not_joined', 'join first');
          if (c.peer.role !== 'compute') return;
          const h = checkHeartbeat(m);
          const t = clock();
          // the time since the last heartbeat is paid at the amount lent during it; a new amount applies from now
          const view = c.credit ? book.apply(c.credit, { op: 'time', lend: c.lend, from: c.hbAt }) : null;
          c.hbAt = t;
          if (h.lend !== undefined) c.lend = h.lend;
          if (view) creditUpdate(c.room, c.credit!, view);
          return;
        }
        case 'work': {
          if (!c.peer || !c.room) return fatal(c, 'not_joined', 'join first');
          const w = checkWork(m);
          if (!w) return fatal(c, 'bad_message', 'work needs peer and layerTok >= 0');
          const target = rooms.get(c.room)?.get(w.peer);
          // only an origin pays, only a compute peer of the room earns, never the same device
          if (c.peer.role !== 'origin' || !c.credit || !target || target === c || target.peer?.role !== 'compute' || !target.credit) return;
          if (target.credit === c.credit || c.peer.paired === target.peer.peerId) return;
          let last = reports.get(c.room);
          if (!last) reports.set(c.room, (last = new Map()));
          const key = `${c.peer.peerId}>${target.peer.peerId}`;
          const t = clock();
          const prev = last.get(key);
          const wc = workCredit(w.layerTok, prev === undefined ? undefined : t - prev);
          last.set(key, t);
          if (wc.credit > 0) creditUpdate(c.room, target.credit, book.apply(target.credit, { op: 'work', amount: wc.credit }));
          return;
        }
        default:
          return fatal(c, 'bad_message', `unknown type ${String(m.type).slice(0, 32)}`);
      }
    });

    ws.on('close', () => {
      if (!c.peer || !c.room) return;
      const members = rooms.get(c.room);
      if (!members) return;
      // the last stretch of a live contribution is paid (bounded by the grace period like any gap)
      if (c.credit && c.peer.role === 'compute') book.apply(c.credit, { op: 'time', lend: c.lend, from: c.hbAt });
      members.delete(c.peer.peerId);
      const rep = reports.get(c.room);
      if (rep) for (const k of rep.keys()) if (k.startsWith(`${c.peer.peerId}>`) || k.endsWith(`>${c.peer.peerId}`)) rep.delete(k);
      const waiting = pairing.get(c.room);
      if (waiting) for (const [t, id] of waiting) if (id === c.peer.peerId) waiting.delete(t);
      if (members.size === 0) {
        rooms.delete(c.room);
        pairing.delete(c.room);
        reports.delete(c.room);
      } else {
        const left = c.peer.peerId;
        for (const o of members.values()) send(o, { type: 'peer-left', peerId: left });
        // its partner is unpaired (and may pair again, e.g. when the device re-joins as a contributor)
        for (const o of members.values()) {
          if (o.peer?.paired !== left) continue;
          const { paired: _gone, ...rest } = o.peer;
          o.peer = rest;
          broadcastPeer(c.room, o, true);
        }
      }
    });
    ws.on('error', () => ws.terminate());
  });

  return {
    url: `ws://${urlHost}:${port}${opts.path ?? ''}`,
    port,
    relay,
    stats: () => ({ rooms: rooms.size, peers: [...rooms.values()].reduce((a, r) => a + r.size, 0) }),
    relayStats: () => ({ ...relayCounters }),
    pools,
    handlePools,
    credits: book,
    close: () =>
      new Promise<void>((res) => {
        for (const c of wss.clients) c.terminate();
        wss.close(() => {
          if (ownServer) httpServer.close(() => res());
          else res();
        });
        if (ownServer) httpServer.closeAllConnections?.();
      }),
  };
}
