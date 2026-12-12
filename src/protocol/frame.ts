/**
 * NeuroMesh binary protocol v1 - frame layer (little-endian).
 *
 *   off size field
 *   0   2    magic = 0x4E4D ("NM", stored LE so bytes are 0x4D 0x4E)
 *   2   1    version = 1
 *   3   1    type (MsgType)
 *   4   4    requestId (u32)  - correlates a request with its reply; 0 = no correlation
 *   8   4    seqId     (u32)  - inference sequence id; 0 for control traffic
 *   12  4    payloadLength (u32)
 *   16  ..   payload
 *
 * One frame == one transport message (WebSocket message / DataChannel message after
 * reassembly, see fragment.ts). The decoder is strict: it rejects bad magic/version/type,
 * a declared length that differs from the actual size, and frames above `maxFrameBytes`.
 *
 * Privacy: the MsgType table is closed. There is deliberately no type that carries prompt
 * text, token ids, logits or generated text.
 */

export const MAGIC = 0x4e4d;
export const VERSION = 1;
export const HEADER_BYTES = 16;
/** Default upper bound for a whole frame (header + payload): 64 MiB. */
export const DEFAULT_MAX_FRAME_BYTES = 64 * 1024 * 1024;

export enum MsgType {
  HELLO = 0x01,
  ASSIGN = 0x02,
  READY = 0x03,
  BYE = 0x04,
  FORWARD = 0x10,
  TRUNCATE = 0x11,
  ACK = 0x12,
  KV_EXPORT = 0x20,
  KV_DATA = 0x21,
  KV_IMPORT = 0x22,
  PING = 0x30,
  PONG = 0x31,
  STATS = 0x40,
  ERROR = 0x7f,
}

const KNOWN_TYPES: ReadonlySet<number> = new Set(
  Object.values(MsgType).filter((v): v is number => typeof v === 'number'),
);

export function isMsgType(n: number): n is MsgType {
  return KNOWN_TYPES.has(n);
}

export function msgTypeName(t: number): string {
  return (MsgType as unknown as Record<number, string>)[t] ?? `0x${t.toString(16)}`;
}

export type ProtocolErrorCode =
  | 'bad_magic'
  | 'bad_version'
  | 'bad_type'
  | 'truncated'
  | 'length_mismatch'
  | 'oversize'
  | 'bad_payload'
  | 'bad_fragment'
  | 'unexpected_reply'
  | 'timeout'
  | 'closed';

export class ProtocolError extends Error {
  readonly code: ProtocolErrorCode;
  constructor(code: ProtocolErrorCode, message: string) {
    super(`${code}: ${message}`);
    this.name = 'ProtocolError';
    this.code = code;
  }
}

export interface Frame {
  type: MsgType;
  requestId: number;
  seqId: number;
  /** View into the decoded buffer (not a copy). */
  payload: Uint8Array;
}

export interface EncodeFrameInput {
  type: MsgType;
  requestId?: number;
  seqId?: number;
  payload?: Uint8Array;
}

function checkU32(name: string, v: number): void {
  if (!Number.isInteger(v) || v < 0 || v > 0xffffffff) throw new ProtocolError('bad_payload', `${name} not a u32: ${v}`);
}

export function encodeFrame(f: EncodeFrameInput, maxFrameBytes: number = DEFAULT_MAX_FRAME_BYTES): Uint8Array {
  if (!isMsgType(f.type)) throw new ProtocolError('bad_type', `unknown type ${f.type}`);
  const requestId = f.requestId ?? 0;
  const seqId = f.seqId ?? 0;
  checkU32('requestId', requestId);
  checkU32('seqId', seqId);
  const payload = f.payload ?? new Uint8Array(0);
  const total = HEADER_BYTES + payload.length;
  if (total > maxFrameBytes) throw new ProtocolError('oversize', `frame ${total} B > max ${maxFrameBytes} B`);
  const out = new Uint8Array(total);
  const dv = new DataView(out.buffer);
  dv.setUint16(0, MAGIC, true);
  dv.setUint8(2, VERSION);
  dv.setUint8(3, f.type);
  dv.setUint32(4, requestId, true);
  dv.setUint32(8, seqId, true);
  dv.setUint32(12, payload.length, true);
  out.set(payload, HEADER_BYTES);
  return out;
}

export interface DecodeOptions {
  maxFrameBytes?: number;
}

export function decodeFrame(bytes: Uint8Array, opts: DecodeOptions = {}): Frame {
  const max = opts.maxFrameBytes ?? DEFAULT_MAX_FRAME_BYTES;
  if (bytes.length > max) throw new ProtocolError('oversize', `frame ${bytes.length} B > max ${max} B`);
  if (bytes.length < HEADER_BYTES) throw new ProtocolError('truncated', `${bytes.length} B < header ${HEADER_BYTES} B`);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (dv.getUint16(0, true) !== MAGIC) throw new ProtocolError('bad_magic', 'magic mismatch');
  const version = dv.getUint8(2);
  if (version !== VERSION) throw new ProtocolError('bad_version', `version ${version}`);
  const type = dv.getUint8(3);
  if (!isMsgType(type)) throw new ProtocolError('bad_type', `unknown type 0x${type.toString(16)}`);
  const len = dv.getUint32(12, true);
  if (len !== bytes.length - HEADER_BYTES) {
    throw new ProtocolError('length_mismatch', `declared payload ${len} B, actual ${bytes.length - HEADER_BYTES} B`);
  }
  return {
    type,
    requestId: dv.getUint32(4, true),
    seqId: dv.getUint32(8, true),
    payload: bytes.subarray(HEADER_BYTES),
  };
}
