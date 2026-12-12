/**
 * Pure signaling-protocol logic shared by the Node server (signaling.ts) and the Cloudflare Worker
 * (deploy/cloudflare-signaling). No I/O, no Node/Workers APIs: only validation rules and limit defaults, so both
 * implementations accept and reject exactly the same messages.
 */
import { CREDIT_TOKEN_RE, clampLendGiB } from '../net/credits.js';
import { type PeerMeta, type PeerRole, type RelayLimits, ROOM_ID_RE, isPlainObject } from '../net/signaling-types.js';

/** peer meta is broadcast to the whole room: keep it small (node id, address, capabilities) */
export const MAX_META_BYTES = 2048;

export interface LimitOptions {
  maxPeersPerRoom?: number;
  maxMessageBytes?: number;
  rateBurst?: number;
  ratePerSec?: number;
  /** relay payload limit per message; 0 disables the relay (default 256 KiB) */
  relayMaxMessageBytes?: number;
  relayBurstBytes?: number;
  relayBytesPerSec?: number;
  relayBurstMessages?: number;
  relayMessagesPerSec?: number;
  /** drop relay messages (error relay_overflow) when the target socket buffers more than this (default 16 MiB) */
  relayMaxBufferedBytes?: number;
}

export interface SignalingLimits {
  maxPeers: number;
  maxBytes: number;
  burst: number;
  perSec: number;
  relayMax: number;
  relay: RelayLimits | null;
  relayMaxBuffered: number;
}

export function resolveLimits(opts: LimitOptions = {}): SignalingLimits {
  const relayMax = opts.relayMaxMessageBytes ?? 256 * 1024;
  const relay: RelayLimits | null =
    relayMax > 0
      ? {
          maxMessageBytes: relayMax,
          burstBytes: opts.relayBurstBytes ?? 64 * 1024 * 1024,
          bytesPerSec: opts.relayBytesPerSec ?? 32 * 1024 * 1024,
          burstMessages: opts.relayBurstMessages ?? 4096,
          messagesPerSec: opts.relayMessagesPerSec ?? 2048,
        }
      : null;
  return {
    maxPeers: opts.maxPeersPerRoom ?? 64,
    maxBytes: opts.maxMessageBytes ?? 65536,
    burst: opts.rateBurst ?? 100,
    perSec: opts.ratePerSec ?? 50,
    relayMax,
    relay,
    relayMaxBuffered: opts.relayMaxBufferedBytes ?? 16 * 1024 * 1024,
  };
}

export type Checked<T> = ({ ok: true } & T) | { ok: false; code: string; message: string };

/** `join` message validation (everything except room capacity and peer id allocation) */
export function checkJoin(m: Record<string, unknown>): Checked<{ room: string; role: PeerRole; meta: PeerMeta; credit?: string; lend: number }> {
  const room = m.room;
  if (typeof room !== 'string' || !ROOM_ID_RE.test(room)) return { ok: false, code: 'bad_room', message: 'room id must be 16-128 chars of [A-Za-z0-9_-]' };
  if (m.role !== 'origin' && m.role !== 'compute') return { ok: false, code: 'bad_role', message: 'role must be origin|compute' };
  const meta = m.meta === undefined ? {} : m.meta;
  if (!isPlainObject(meta)) return { ok: false, code: 'bad_meta', message: 'meta must be an object' };
  if (JSON.stringify(meta).length > MAX_META_BYTES) return { ok: false, code: 'bad_meta', message: `meta larger than ${MAX_META_BYTES} B` };
  if (m.credit !== undefined && (typeof m.credit !== 'string' || !CREDIT_TOKEN_RE.test(m.credit)))
    return { ok: false, code: 'bad_message', message: 'credit must be 32-64 chars of [A-Za-z0-9_-]' };
  // only compute connections lend memory
  const lend = m.role === 'compute' ? clampLendGiB(m.lend) : 0;
  return { ok: true, room, role: m.role, meta: meta as PeerMeta, ...(typeof m.credit === 'string' ? { credit: m.credit } : {}), lend };
}

/** `meta` message validation */
export function checkMeta(m: Record<string, unknown>): Checked<{ meta: PeerMeta }> {
  if (!isPlainObject(m.meta)) return { ok: false, code: 'bad_meta', message: 'meta must be an object' };
  if (JSON.stringify(m.meta).length > MAX_META_BYTES) return { ok: false, code: 'bad_meta', message: `meta larger than ${MAX_META_BYTES} B` };
  return { ok: true, meta: m.meta as PeerMeta };
}

export const PAIR_TOKEN_RE = /^[A-Za-z0-9_-]{22,64}$/;
export const PAIR_TOKEN_ERROR = 'pair.token must be 22-64 chars of [A-Za-z0-9_-]';

/**
 * relay-open/ok/close control messages are small and tell a peer to tear down links that lost data, so they are
 * delivered even to a congested target (the other signals are dropped with `signal_dropped`).
 */
export function isRelayControl(data: unknown): boolean {
  return (
    isPlainObject(data) &&
    (data.nm === 'relay-close' || data.nm === 'relay-ok' || data.nm === 'relay-open') &&
    Number.isInteger(data.cid) &&
    JSON.stringify(data).length <= 256
  );
}

/** Token-bucket refill: tokens after `dtSec` seconds, capped at `burst`. */
export function refill(tokens: number, burst: number, dtSec: number, perSec: number): number {
  return Math.min(burst, tokens + dtSec * perSec);
}

const FNV_PRIME = 0x01000193;
function fnv1a(s: string, seed: number): number {
  let h = seed >>> 0;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, FNV_PRIME) >>> 0;
  }
  return h >>> 0;
}
/**
 * Routing key of a room for the Cloudflare deployment (one Durable Object per shard): 16 hex chars, a pure function
 * of the room id so every member of a room lands on the same object without putting the (secret) room id in the URL.
 * Runs in every browser (no crypto.subtle needed: http LAN pages are not secure contexts).
 */
export function shardOf(room: string): string {
  return fnv1a(room, 0x811c9dc5).toString(16).padStart(8, '0') + fnv1a(room, 0x9747b28c).toString(16).padStart(8, '0');
}
export const SHARD_RE = /^[0-9a-f]{16}$/;
