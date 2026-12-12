/**
 * Thin adapter between the node runtimes and the protocol module: frame builders keyed by
 * requestId / seqId and typed accessors for the payloads the runtimes consume.
 */
import type { KvSnapshot } from '../core/executor.js';
import type { ActCodec } from '../protocol/activation.js';
import { decodeFrame, MsgType, type Frame } from '../protocol/frame.js';
import { decodeKvPayload, type KvCodec } from '../protocol/kv.js';
import {
  buildAck,
  buildAssign,
  buildBye,
  parseBye,
  buildError,
  buildForward,
  buildHello,
  buildKvData,
  buildKvImport,
  buildPing,
  buildPong,
  buildReady,
  buildStats,
  buildTruncate,
  parseAssign,
  parseError,
  parseForward,
  parseHello,
  parseReady,
  parseStats,
  parseTruncate,
  type AckInfo,
  type AssignInfo,
  type ReadyInfo,
  type StatsInfo,
} from '../protocol/messages.js';
import { encodeFrame } from '../protocol/frame.js';

export type { Frame };
export type AssignMsg = AssignInfo;

export interface HelloMsg {
  nodeId: string;
  name: string;
  backend: 'cpu' | 'webgpu' | 'native';
  memBudgetBytes: number;
  relSpeed: number;
  /** accelerator name for the UI */
  gpu?: string;
}

export const parse = (bytes: Uint8Array): Frame => decodeFrame(bytes);

export function hello(requestId: number, h: HelloMsg): Uint8Array {
  return buildHello(
    { nodeId: h.nodeId, name: h.name, backend: h.backend, protocol: 1, caps: { memBudgetBytes: h.memBudgetBytes, maxBufferSize: 0, features: [], relSpeed: h.relSpeed, ...(h.gpu ? { gpu: h.gpu.slice(0, 128) } : {}) } },
    { requestId },
  );
}

export function helloInfo(f: Frame): HelloMsg {
  const h = parseHello(f);
  return { nodeId: h.nodeId, name: h.name, backend: h.backend, memBudgetBytes: h.caps.memBudgetBytes, relSpeed: h.caps.relSpeed ?? 1, ...(h.caps.gpu ? { gpu: h.caps.gpu } : {}) };
}

export const assign = (requestId: number, a: AssignInfo, seqId = 0) => buildAssign(a, { requestId, seqId });
export const assignInfo = (f: Frame): AssignInfo => parseAssign(f);
export const ready = (requestId: number, r: ReadyInfo) => buildReady(r, { requestId });
export const readyInfo = (f: Frame): ReadyInfo => parseReady(f);
export const ack = (requestId: number, seqId: number, a: AckInfo) => buildAck(a, { requestId, seqId });
export const error = (requestId: number, seqId: number, code: string, message: string) => buildError({ code: code.slice(0, 64), message: message.slice(0, 1000) }, { requestId, seqId });
export const errorInfo = (f: Frame) => parseError(f);
export const bye = (requestId: number, reason: string) => buildBye({ reason }, { requestId });
export const byeInfo = (f: Frame) => parseBye(f);
export const ping = (requestId: number, bytes: Uint8Array) => buildPing(bytes, { requestId });
export const pong = (requestId: number, bytes: Uint8Array) => buildPong(bytes, { requestId });
/** STATS: origin -> stage status for the node's UI (latency, plan position); privacy-checked keys only. */
export const stats = (requestId: number, info: StatsInfo) => buildStats(info, { requestId });
export const statsInfo = (f: Frame): StatsInfo => parseStats(f);
export const truncate = (requestId: number, seqId: number, len: number) => buildTruncate(len, { requestId, seqId });
export const truncateLength = (f: Frame): number => parseTruncate(f);

export function forward(requestId: number, seqId: number, p: { pos0: number; nTok: number; hidden: number; codec: ActCodec; hop: number; x: Float32Array }): Uint8Array {
  return buildForward({ pos0: p.pos0, nTok: p.nTok, hidden: p.hidden, codec: p.codec, hop: p.hop, data: p.x }, { requestId, seqId });
}
export const activation = (f: Frame) => parseForward(f);

/** KV_EXPORT payload: optional 1 byte, 0 = f32 (default), 1 = f16 — the codec of the KV_DATA reply. */
export function kvExport(requestId: number, seqId: number, codec: KvCodec): Uint8Array {
  return encodeFrame({ type: MsgType.KV_EXPORT, requestId, seqId, payload: codec === 'f16' ? Uint8Array.of(1) : new Uint8Array(0) });
}
export const kvCodecOf = (f: Frame): KvCodec => (f.payload.length > 0 && f.payload[0] === 1 ? 'f16' : 'f32');
export const kvData = (requestId: number, seqId: number, s: KvSnapshot, codec: KvCodec) => buildKvData(s, codec, { requestId, seqId });
export const kvImport = (requestId: number, seqId: number, s: KvSnapshot, codec: KvCodec) => buildKvImport(s, codec, { requestId, seqId });
export const kvSnapshot = (f: Frame): KvSnapshot => decodeKvPayload(f.payload);
