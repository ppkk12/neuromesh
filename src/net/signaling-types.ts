/**
 * Signaling wire types, shared by server and client.
 *
 * TEXT messages (JSON, <= maxMessageBytes = 64 KiB):
 * client -> server: {type:'join', room, role, meta} | {type:'signal', to, data} | {type:'meta', meta} | {type:'pair', token}
 *   pair: a device's two connections (origin + compute node, mutual-aid mode) send the same secret token;
 *   the server sets PeerInfo.paired on both (server-stamped, never taken from meta) and sends peer-updated.
 * server -> client: {type:'welcome', peerId, peers, relay?} | {type:'peer-joined', peer} | {type:'peer-left', peerId}
 *                   | {type:'peer-updated', peer} | {type:'signal', from, data} | {type:'error', code, message}
 * Room id: >= 16 chars of [A-Za-z0-9_-] (base64url / hex of a >= 96 bit random token), or a public pool id
 * (`public-<model>`, src/net/credits.ts).
 *
 * Contribution credits (src/net/credits.ts; no login): `join` may carry `credit` (the device's anonymous token, never
 * shown to other peers) and, for compute, `lend` (GiB of GPU memory lent, clamped by the server).
 *   client -> server: {type:'hb', lend?} (compute, every ~20 s: pays lent GiB x time) | {type:'work', peer, layerTok}
 *                     (origin: what compute `peer` of the room processed for it; capped by the server)
 *   server -> client: {type:'credit', balance, tier, tierName, next, lend, rate} (after join, heartbeats and credits)
 *   PeerInfo.tier (1 Contributor, 2 Priority) is stamped by the server from the balance; compute nodes weight their
 *   scheduler with it. Never taken from meta.
 *
 * BINARY messages = relay (fallback transport when WebRTC cannot connect, see relay-link.ts):
 *   client -> server: [u8 idLen][to peerId utf8][payload]
 *   server -> client: [u8 idLen][from peerId utf8][payload]
 * The server forwards only to a peer of the sender's own room and stamps `from` itself (unspoofable).
 * payload <= relay.maxMessageBytes; per-connection byte and message token buckets (`welcome.relay` tells
 * the client the limits so it can pace itself; exceeding them closes the connection with 1008).
 * `welcome.relay` is absent when the server has relaying disabled.
 * Privacy: relayed payloads are link fragments of protocol frames, i.e. the same int8/f16 activations a
 * compute node sees - never prompt text, token ids or logits (those do not exist in the protocol).
 *
 * `signal.data` payloads used by MeshConnector / RelayHub (opaque to the server), all tagged with `nm`:
 *   {nm:'rtc', cid, sdp:{type,sdp}} | {nm:'rtc', cid, cand:{candidate,sdpMid,sdpMLineIndex}} | {nm:'rtc-bye', cid, reason}
 *   {nm:'relay-open', cid} | {nm:'relay-ok', cid} | {nm:'relay-close', cid, reason}
 */
export type PeerRole = 'origin' | 'compute';
export type PeerMeta = Record<string, unknown>;
export interface PeerInfo {
  peerId: string;
  role: PeerRole;
  meta: PeerMeta;
  /** the other connection of the same device (set by the server after a successful `pair`) */
  paired?: string;
  /** server-stamped credit tier of the device (absent = Standard) */
  tier?: 1 | 2;
}
export const ROOM_ID_RE = /^[A-Za-z0-9_-]{16,128}$/;

/** Relay limits enforced by the server for each connection (sent in `welcome`). */
export interface RelayLimits {
  /** max payload bytes of one relay message (excluding the id header) */
  maxMessageBytes: number;
  /** byte token bucket: burst and refill per second (header bytes count) */
  burstBytes: number;
  bytesPerSec: number;
  /** relay message-count token bucket (separate from the text-message bucket) */
  burstMessages: number;
  messagesPerSec: number;
}

export type ClientMessage =
  | { type: 'join'; room: string; role: PeerRole; meta: PeerMeta; credit?: string; lend?: number }
  | { type: 'hb'; lend?: number }
  | { type: 'work'; peer: string; layerTok: number }
  | { type: 'signal'; to: string; data: unknown }
  | { type: 'meta'; meta: PeerMeta }
  | { type: 'pair'; token: string };

export type ServerMessage =
  | { type: 'welcome'; peerId: string; peers: PeerInfo[]; relay?: RelayLimits }
  | { type: 'peer-joined'; peer: PeerInfo }
  | { type: 'peer-left'; peerId: string }
  | { type: 'peer-updated'; peer: PeerInfo }
  | { type: 'signal'; from: string; data: unknown }
  | { type: 'credit'; balance: number; tier: 0 | 1 | 2; tierName: string; next: number | null; lend: number; rate: number }
  | { type: 'error'; code: string; message: string };

export function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

const enc = new TextEncoder();
const dec = new TextDecoder('utf-8', { fatal: true, ignoreBOM: false });

/** [u8 idLen][peerId utf8][payload] */
export function encodeRelay(peerId: string, payload: Uint8Array): Uint8Array {
  const id = enc.encode(peerId);
  if (id.length === 0 || id.length > 255) throw new Error(`relay peer id must be 1..255 bytes (got ${id.length})`);
  const out = new Uint8Array(1 + id.length + payload.length);
  out[0] = id.length;
  out.set(id, 1);
  out.set(payload, 1 + id.length);
  return out;
}

/** Inverse of encodeRelay; null if malformed. `payload` is a view into `bytes`. */
export function decodeRelay(bytes: Uint8Array): { peerId: string; payload: Uint8Array } | null {
  if (bytes.length < 2) return null;
  const n = bytes[0];
  if (n === 0 || 1 + n > bytes.length) return null;
  let peerId: string;
  try {
    peerId = dec.decode(bytes.subarray(1, 1 + n));
  } catch {
    return null;
  }
  return { peerId, payload: bytes.subarray(1 + n) };
}
