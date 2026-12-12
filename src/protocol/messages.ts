/**
 * Typed builders / parsers for every protocol v1 message.
 *
 * - `buildX(...)` returns a complete encoded frame (Uint8Array).
 * - `parseX(frame)` validates the payload shape at runtime and returns a typed object
 *   (throws ProtocolError 'bad_payload' / 'length_mismatch' / 'bad_type').
 * - `decodeMessage(frame)` is a discriminated-union dispatcher.
 *
 * Privacy: the closed MsgType table has no type for prompt text, token ids, logits or generated
 * text. STATS is free-form JSON, therefore it is restricted to flat/nested numbers, booleans and
 * short strings and keys that look like content carriers (prompt, text, token(s), logits, ...) are rejected.
 */
import type { BackendKind, KvSnapshot } from '../core/executor.js';
import { type ActCodec, decodeActivationPayload, encodeActivationPayload, type ActivationPayloadInput, type DecodedActivationPayload } from './activation.js';
import { encodeFrame, type Frame, MsgType, ProtocolError } from './frame.js';
import { decodeKvPayload, encodeKvPayload, type KvCodec } from './kv.js';

export interface FrameIds {
  requestId?: number;
  seqId?: number;
}

export interface HelloInfo {
  nodeId: string;
  name: string;
  backend: BackendKind;
  protocol: 1;
  /**
   * relSpeed: optional relative throughput hint for the shard planner (default 1).
   * gpu: optional human-readable accelerator name for the UI (e.g. "intel gen-12lp"), <= 128 chars.
   */
  caps: { memBudgetBytes: number; maxBufferSize: number; features: string[]; relSpeed?: number; gpu?: string };
}
export interface AssignInfo {
  pipelineId: string;
  modelId: string;
  manifestUrl: string;
  range: { start: number; end: number };
  maxSeq: number;
  codec: ActCodec;
  /** peerId of the next hop (null = the ring returns to the origin over the same link) */
  nextPeer: string | null;
  /** optional direct-link address of nextPeer (direct WebSocket transport; the mesh resolves peers via signaling) */
  nextUrl?: string;
  /** node id of the stage that sends this stage its input (the origin's id for the first remote stage) */
  prevPeer?: string;
  stageIndex: number;
}
export interface ReadyInfo {
  range: { start: number; end: number };
  backend: BackendKind;
  loadMs: number;
  bytesFetched: number;
  cachedShards: number;
}
export interface ByeInfo {
  reason: string;
}
export type JsonValue = null | boolean | number | string | JsonValue[] | { [k: string]: JsonValue };
export interface AckInfo {
  ok: boolean;
  info?: JsonValue;
}
export type StatsInfo = { [k: string]: number | boolean | string | { [k: string]: number | boolean | string } };
export interface ErrorInfo {
  code: string;
  message: string;
}

const BACKENDS: readonly string[] = ['cpu', 'webgpu', 'native'];
const CODECS: readonly string[] = ['f32', 'f16', 'q8', 'q8o'];
const MAX_STR = 4096;
const FORBIDDEN_STATS_KEY = /^(prompt|text|token|tokens|tokenids?|token_ids?|logits?|completion|content|output|input|message|messages|answer)$/i;

const bad = (m: string): never => {
  throw new ProtocolError('bad_payload', m);
};
const dec = new TextDecoder('utf-8', { fatal: true });
const enc = new TextEncoder();

function parseJson(payload: Uint8Array): unknown {
  try {
    return JSON.parse(dec.decode(payload));
  } catch {
    return bad('payload is not valid UTF-8 JSON');
  }
}
function isObj(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}
function obj(v: unknown, what: string): Record<string, unknown> {
  return isObj(v) ? v : bad(`${what} must be an object`);
}
function str(v: unknown, what: string, max = MAX_STR): string {
  if (typeof v !== 'string' || v.length > max) bad(`${what} must be a string (<= ${max} chars)`);
  return v as string;
}
function nonEmptyStr(v: unknown, what: string): string {
  const s = str(v, what);
  if (s.length === 0) bad(`${what} must not be empty`);
  return s;
}
function uint(v: unknown, what: string, max = Number.MAX_SAFE_INTEGER): number {
  if (typeof v !== 'number' || !Number.isInteger(v) || v < 0 || v > max) bad(`${what} must be an integer in [0, ${max}]`);
  return v as number;
}
function num(v: unknown, what: string): number {
  if (typeof v !== 'number' || !Number.isFinite(v) || v < 0) bad(`${what} must be a finite number >= 0`);
  return v as number;
}
function backend(v: unknown, what: string): BackendKind {
  if (typeof v !== 'string' || !BACKENDS.includes(v)) bad(`${what} must be one of ${BACKENDS.join('|')}`);
  return v as BackendKind;
}
function range(v: unknown, what: string): { start: number; end: number } {
  const o = obj(v, what);
  const start = uint(o.start, `${what}.start`, 0xffffffff);
  const end = uint(o.end, `${what}.end`, 0xffffffff);
  if (end < start) bad(`${what}.end < start`);
  return { start, end };
}
function jsonValue(v: unknown, depth = 0): JsonValue {
  if (depth > 8) bad('json too deep');
  if (v === null || typeof v === 'boolean' || typeof v === 'string') return v;
  if (typeof v === 'number') return Number.isFinite(v) ? v : bad('non-finite number');
  if (Array.isArray(v)) return v.map((e) => jsonValue(e, depth + 1));
  if (isObj(v)) {
    const o: { [k: string]: JsonValue } = {};
    for (const [k, e] of Object.entries(v)) o[k] = jsonValue(e, depth + 1);
    return o;
  }
  return bad('unsupported json value');
}

function jsonFrame(type: MsgType, v: unknown, ids: FrameIds): Uint8Array {
  return encodeFrame({ type, requestId: ids.requestId, seqId: ids.seqId, payload: enc.encode(JSON.stringify(v)) });
}
function expectType(f: Frame, t: MsgType): void {
  if (f.type !== t) throw new ProtocolError('bad_type', `expected ${MsgType[t]}, got ${MsgType[f.type] ?? f.type}`);
}

// ---------------- validators (also used on the build side so invalid objects never reach the wire) ----------------
export function validateHello(v: unknown): HelloInfo {
  const o = obj(v, 'hello');
  if (o.protocol !== 1) bad('hello.protocol must be 1');
  const caps = obj(o.caps, 'hello.caps');
  const features = caps.features;
  if (!Array.isArray(features) || features.length > 64) bad('caps.features must be an array (<= 64)');
  return {
    nodeId: nonEmptyStr(o.nodeId, 'nodeId'),
    name: str(o.name, 'name', 256),
    backend: backend(o.backend, 'backend'),
    protocol: 1,
    caps: {
      memBudgetBytes: num(caps.memBudgetBytes, 'caps.memBudgetBytes'),
      maxBufferSize: num(caps.maxBufferSize, 'caps.maxBufferSize'),
      features: (features as unknown[]).map((f, i) => str(f, `caps.features[${i}]`, 128)),
      ...(caps.relSpeed === undefined ? {} : { relSpeed: num(caps.relSpeed, 'caps.relSpeed') }),
      ...(caps.gpu === undefined ? {} : { gpu: str(caps.gpu, 'caps.gpu', 128) }),
    },
  };
}
export function validateAssign(v: unknown): AssignInfo {
  const o = obj(v, 'assign');
  const codec = o.codec;
  if (typeof codec !== 'string' || !CODECS.includes(codec)) bad('assign.codec invalid');
  const np = o.nextPeer;
  if (np !== null && typeof np !== 'string') bad('assign.nextPeer must be string|null');
  return {
    pipelineId: nonEmptyStr(o.pipelineId, 'pipelineId'),
    modelId: nonEmptyStr(o.modelId, 'modelId'),
    manifestUrl: nonEmptyStr(o.manifestUrl, 'manifestUrl'),
    range: range(o.range, 'range'),
    maxSeq: uint(o.maxSeq, 'maxSeq', 0xffffffff),
    codec: codec as ActCodec,
    nextPeer: np as string | null,
    ...(o.nextUrl === undefined ? {} : { nextUrl: nonEmptyStr(o.nextUrl, 'nextUrl') }),
    ...(o.prevPeer === undefined ? {} : { prevPeer: nonEmptyStr(o.prevPeer, 'prevPeer') }),
    stageIndex: uint(o.stageIndex, 'stageIndex', 255),
  };
}
export function validateReady(v: unknown): ReadyInfo {
  const o = obj(v, 'ready');
  return {
    range: range(o.range, 'range'),
    backend: backend(o.backend, 'backend'),
    loadMs: num(o.loadMs, 'loadMs'),
    bytesFetched: num(o.bytesFetched, 'bytesFetched'),
    cachedShards: uint(o.cachedShards, 'cachedShards'),
  };
}
export function validateBye(v: unknown): ByeInfo {
  return { reason: str(obj(v, 'bye').reason, 'reason', 1024) };
}
export function validateAck(v: unknown): AckInfo {
  const o = obj(v, 'ack');
  if (typeof o.ok !== 'boolean') bad('ack.ok must be boolean');
  const r: AckInfo = { ok: o.ok as boolean };
  if (o.info !== undefined) r.info = jsonValue(o.info);
  return r;
}
export function validateError(v: unknown): ErrorInfo {
  const o = obj(v, 'error');
  return { code: nonEmptyStr(o.code, 'code'), message: str(o.message, 'message', 1024) };
}
export function validateStats(v: unknown): StatsInfo {
  const o = obj(v, 'stats');
  const out: StatsInfo = {};
  const scalar = (x: unknown, where: string): number | boolean | string => {
    if (typeof x === 'number') return Number.isFinite(x) ? x : bad(`${where} non-finite`);
    if (typeof x === 'boolean') return x;
    if (typeof x === 'string') return x.length <= 256 ? x : bad(`${where} string too long`);
    return bad(`${where} must be number|boolean|string`);
  };
  for (const [k, x] of Object.entries(o)) {
    if (FORBIDDEN_STATS_KEY.test(k)) bad(`stats key "${k}" is not allowed (privacy)`);
    if (isObj(x)) {
      const inner: { [k: string]: number | boolean | string } = {};
      for (const [k2, y] of Object.entries(x)) {
        if (FORBIDDEN_STATS_KEY.test(k2)) bad(`stats key "${k2}" is not allowed (privacy)`);
        inner[k2] = scalar(y, `stats.${k}.${k2}`);
      }
      out[k] = inner;
    } else out[k] = scalar(x, `stats.${k}`);
  }
  return out;
}

// ---------------- builders ----------------
export const buildHello = (i: HelloInfo, ids: FrameIds = {}) => jsonFrame(MsgType.HELLO, validateHello(i), ids);
export const buildAssign = (i: AssignInfo, ids: FrameIds = {}) => jsonFrame(MsgType.ASSIGN, validateAssign(i), ids);
export const buildReady = (i: ReadyInfo, ids: FrameIds = {}) => jsonFrame(MsgType.READY, validateReady(i), ids);
export const buildBye = (i: ByeInfo, ids: FrameIds = {}) => jsonFrame(MsgType.BYE, validateBye(i), ids);
export const buildAck = (i: AckInfo, ids: FrameIds = {}) => jsonFrame(MsgType.ACK, validateAck(i), ids);
export const buildStats = (i: StatsInfo, ids: FrameIds = {}) => jsonFrame(MsgType.STATS, validateStats(i), ids);
export const buildError = (i: ErrorInfo, ids: FrameIds = {}) => jsonFrame(MsgType.ERROR, validateError(i), ids);

export function buildTruncate(length: number, ids: FrameIds = {}): Uint8Array {
  uint(length, 'length', 0xffffffff);
  const p = new Uint8Array(4);
  new DataView(p.buffer).setUint32(0, length, true);
  return encodeFrame({ type: MsgType.TRUNCATE, ...ids, payload: p });
}
export const buildPing = (bytes: Uint8Array = new Uint8Array(0), ids: FrameIds = {}) => encodeFrame({ type: MsgType.PING, ...ids, payload: bytes });
export const buildPong = (bytes: Uint8Array = new Uint8Array(0), ids: FrameIds = {}) => encodeFrame({ type: MsgType.PONG, ...ids, payload: bytes });
export const buildForward = (p: ActivationPayloadInput, ids: FrameIds = {}) =>
  encodeFrame({ type: MsgType.FORWARD, ...ids, payload: encodeActivationPayload(p) });
export const buildKvExport = (ids: FrameIds = {}, codec: KvCodec = 'f32') =>
  encodeFrame({ type: MsgType.KV_EXPORT, ...ids, payload: codec === 'f16' ? Uint8Array.of(1) : new Uint8Array(0) });
export const buildKvData = (s: KvSnapshot, codec: KvCodec, ids: FrameIds = {}) =>
  encodeFrame({ type: MsgType.KV_DATA, ...ids, payload: encodeKvPayload(s, codec) });
export const buildKvImport = (s: KvSnapshot, codec: KvCodec, ids: FrameIds = {}) =>
  encodeFrame({ type: MsgType.KV_IMPORT, ...ids, payload: encodeKvPayload(s, codec) });

// ---------------- parsers ----------------
export function parseHello(f: Frame): HelloInfo {
  expectType(f, MsgType.HELLO);
  return validateHello(parseJson(f.payload));
}
export function parseAssign(f: Frame): AssignInfo {
  expectType(f, MsgType.ASSIGN);
  return validateAssign(parseJson(f.payload));
}
export function parseReady(f: Frame): ReadyInfo {
  expectType(f, MsgType.READY);
  return validateReady(parseJson(f.payload));
}
export function parseBye(f: Frame): ByeInfo {
  expectType(f, MsgType.BYE);
  return validateBye(parseJson(f.payload));
}
export function parseAck(f: Frame): AckInfo {
  expectType(f, MsgType.ACK);
  return validateAck(parseJson(f.payload));
}
export function parseStats(f: Frame): StatsInfo {
  expectType(f, MsgType.STATS);
  return validateStats(parseJson(f.payload));
}
export function parseError(f: Frame): ErrorInfo {
  expectType(f, MsgType.ERROR);
  return validateError(parseJson(f.payload));
}
export function parseTruncate(f: Frame): number {
  expectType(f, MsgType.TRUNCATE);
  if (f.payload.length !== 4) throw new ProtocolError('length_mismatch', `TRUNCATE payload ${f.payload.length} B != 4`);
  return new DataView(f.payload.buffer, f.payload.byteOffset, 4).getUint32(0, true);
}
export function parsePing(f: Frame): Uint8Array {
  expectType(f, MsgType.PING);
  return f.payload;
}
export function parsePong(f: Frame): Uint8Array {
  expectType(f, MsgType.PONG);
  return f.payload;
}
export function parseForward(f: Frame): DecodedActivationPayload {
  expectType(f, MsgType.FORWARD);
  return decodeActivationPayload(f.payload);
}
export function parseKv(f: Frame): KvSnapshot {
  if (f.type !== MsgType.KV_DATA && f.type !== MsgType.KV_IMPORT) throw new ProtocolError('bad_type', 'expected KV_DATA/KV_IMPORT');
  return decodeKvPayload(f.payload);
}

export type Message =
  | { type: MsgType.HELLO; info: HelloInfo }
  | { type: MsgType.ASSIGN; info: AssignInfo }
  | { type: MsgType.READY; info: ReadyInfo }
  | { type: MsgType.BYE; info: ByeInfo }
  | { type: MsgType.ACK; info: AckInfo }
  | { type: MsgType.STATS; info: StatsInfo }
  | { type: MsgType.ERROR; info: ErrorInfo }
  | { type: MsgType.TRUNCATE; length: number }
  | { type: MsgType.PING; bytes: Uint8Array }
  | { type: MsgType.PONG; bytes: Uint8Array }
  | { type: MsgType.FORWARD; act: DecodedActivationPayload }
  | { type: MsgType.KV_EXPORT }
  | { type: MsgType.KV_DATA; kv: KvSnapshot }
  | { type: MsgType.KV_IMPORT; kv: KvSnapshot };

export function decodeMessage(f: Frame): Message {
  switch (f.type) {
    case MsgType.HELLO: return { type: f.type, info: parseHello(f) };
    case MsgType.ASSIGN: return { type: f.type, info: parseAssign(f) };
    case MsgType.READY: return { type: f.type, info: parseReady(f) };
    case MsgType.BYE: return { type: f.type, info: parseBye(f) };
    case MsgType.ACK: return { type: f.type, info: parseAck(f) };
    case MsgType.STATS: return { type: f.type, info: parseStats(f) };
    case MsgType.ERROR: return { type: f.type, info: parseError(f) };
    case MsgType.TRUNCATE: return { type: f.type, length: parseTruncate(f) };
    case MsgType.PING: return { type: f.type, bytes: parsePing(f) };
    case MsgType.PONG: return { type: f.type, bytes: parsePong(f) };
    case MsgType.FORWARD: return { type: f.type, act: parseForward(f) };
    case MsgType.KV_EXPORT:
      // optional 1-byte reply codec: 0 = f32 (default), 1 = f16
      if (f.payload.length > 1 || (f.payload.length === 1 && f.payload[0] > 1)) throw new ProtocolError('length_mismatch', 'KV_EXPORT payload must be empty or one codec byte (0|1)');
      return { type: f.type };
    case MsgType.KV_DATA: return { type: f.type, kv: parseKv(f) };
    case MsgType.KV_IMPORT: return { type: f.type, kv: parseKv(f) };
  }
}
