import { describe, expect, it } from 'vitest';
import { decodeFrame, encodeFrame, HEADER_BYTES, MsgType, ProtocolError } from '../../src/protocol/frame.js';
import * as M from '../../src/protocol/messages.js';
import type { KvSnapshot } from '../../src/core/executor.js';

const dec = (b: Uint8Array) => decodeFrame(b);
function code(fn: () => unknown): string {
  try {
    fn();
  } catch (e) {
    if (e instanceof ProtocolError) return e.code;
    throw e;
  }
  return 'none';
}

describe('frame', () => {
  it('round trips header fields and payload', () => {
    const p = new Uint8Array([1, 2, 3, 4, 5]);
    const b = encodeFrame({ type: MsgType.PING, requestId: 0xdeadbeef, seqId: 7, payload: p });
    expect(b.length).toBe(HEADER_BYTES + 5);
    expect([b[0], b[1], b[2], b[3]]).toEqual([0x4d, 0x4e, 1, MsgType.PING]);
    const f = dec(b);
    expect(f.type).toBe(MsgType.PING);
    expect(f.requestId).toBe(0xdeadbeef);
    expect(f.seqId).toBe(7);
    expect([...f.payload]).toEqual([1, 2, 3, 4, 5]);
  });
  it('rejects malformed frames', () => {
    const good = encodeFrame({ type: MsgType.PING, payload: new Uint8Array(8) });
    const mut = (i: number, v: number) => {
      const c = good.slice();
      c[i] = v;
      return c;
    };
    expect(code(() => dec(mut(0, 0)))).toBe('bad_magic');
    expect(code(() => dec(mut(2, 2)))).toBe('bad_version');
    expect(code(() => dec(mut(3, 0x55)))).toBe('bad_type');
    expect(code(() => dec(good.subarray(0, 10)))).toBe('truncated');
    expect(code(() => dec(good.subarray(0, good.length - 1)))).toBe('length_mismatch');
    expect(code(() => dec(new Uint8Array([...good, 0])))).toBe('length_mismatch');
    expect(code(() => decodeFrame(good, { maxFrameBytes: 20 }))).toBe('oversize');
    expect(code(() => encodeFrame({ type: MsgType.PING, payload: new Uint8Array(100) }, 50))).toBe('oversize');
    expect(code(() => encodeFrame({ type: 0x99 as MsgType }))).toBe('bad_type');
    expect(code(() => encodeFrame({ type: MsgType.PING, requestId: -1 }))).toBe('bad_payload');
  });
  it('decodes subarray views with non-zero byteOffset', () => {
    const b = encodeFrame({ type: MsgType.PONG, requestId: 3, payload: new Uint8Array([9]) });
    const big = new Uint8Array(40);
    big.set(b, 13);
    expect(dec(big.subarray(13, 13 + b.length)).requestId).toBe(3);
  });
});

const hello: M.HelloInfo = {
  nodeId: 'n1',
  name: 'laptop',
  backend: 'webgpu',
  protocol: 1,
  caps: { memBudgetBytes: 2e9, maxBufferSize: 2 ** 30, features: ['shader-f16'] },
};
const assign: M.AssignInfo = {
  pipelineId: 'p1',
  modelId: 'qwen3-0.6b',
  manifestUrl: 'http://x/manifest.json',
  range: { start: 4, end: 20 },
  maxSeq: 512,
  codec: 'q8o',
  nextPeer: null,
  stageIndex: 1,
};
const ready: M.ReadyInfo = { range: { start: 4, end: 20 }, backend: 'cpu', loadMs: 12.5, bytesFetched: 1000, cachedShards: 3 };

describe('messages', () => {
  it('round trips every JSON message', () => {
    const ids = { requestId: 5, seqId: 9 };
    const f1 = dec(M.buildHello(hello, ids));
    expect(f1.requestId).toBe(5);
    expect(f1.seqId).toBe(9);
    expect(M.parseHello(f1)).toEqual(hello);
    expect(M.parseAssign(dec(M.buildAssign(assign)))).toEqual(assign);
    expect(M.parseAssign(dec(M.buildAssign({ ...assign, nextPeer: 'abc' }))).nextPeer).toBe('abc');
    expect(M.parseReady(dec(M.buildReady(ready)))).toEqual(ready);
    expect(M.parseBye(dec(M.buildBye({ reason: 'tab closed' })))).toEqual({ reason: 'tab closed' });
    expect(M.parseAck(dec(M.buildAck({ ok: true })))).toEqual({ ok: true });
    expect(M.parseAck(dec(M.buildAck({ ok: false, info: { why: 'x', n: [1, 2] } })))).toEqual({ ok: false, info: { why: 'x', n: [1, 2] } });
    const stats = { tokPerSec: 12.5, hop: { ms: 3, bytes: 1088 }, backend: 'cpu', warm: true };
    expect(M.parseStats(dec(M.buildStats(stats)))).toEqual(stats);
    expect(M.parseError(dec(M.buildError({ code: 'oops', message: 'bad' })))).toEqual({ code: 'oops', message: 'bad' });
  });
  it('round trips binary messages', () => {
    expect(M.parseTruncate(dec(M.buildTruncate(123456)))).toBe(123456);
    expect([...M.parsePing(dec(M.buildPing(new Uint8Array([1, 2, 3]))))]).toEqual([1, 2, 3]);
    expect([...M.parsePong(dec(M.buildPong(new Uint8Array([4]))))]).toEqual([4]);
    const x = new Float32Array(64).map((_, i) => Math.sin(i));
    const fw = M.parseForward(dec(M.buildForward({ pos0: 3, nTok: 2, hidden: 32, codec: 'f32', hop: 1, data: x })));
    expect(fw.pos0).toBe(3);
    expect(fw.hop).toBe(1);
    expect(Array.from(fw.x)).toEqual(Array.from(x));
    const kv: KvSnapshot = {
      range: { start: 0, end: 2 },
      length: 3,
      numKvHeads: 2,
      headDim: 4,
      k: [new Float32Array(24).fill(1), new Float32Array(24).fill(2)],
      v: [new Float32Array(24).fill(3), new Float32Array(24).fill(4)],
    };
    expect(M.parseKv(dec(M.buildKvData(kv, 'f32'))).v[1][5]).toBe(4);
    expect(M.parseKv(dec(M.buildKvImport(kv, 'f32'))).k[0][5]).toBe(1);
    expect(dec(M.buildKvExport()).payload.length).toBe(0);
  });
  it('decodeMessage dispatches all types', () => {
    const frames = [
      M.buildHello(hello), M.buildAssign(assign), M.buildReady(ready), M.buildBye({ reason: 'x' }), M.buildAck({ ok: true }),
      M.buildStats({ a: 1 }), M.buildError({ code: 'c', message: 'm' }), M.buildTruncate(1), M.buildPing(), M.buildPong(),
      M.buildForward({ pos0: 0, nTok: 1, hidden: 32, codec: 'q8', hop: 0, data: new Float32Array(32) }), M.buildKvExport(),
    ];
    const types = frames.map((b) => M.decodeMessage(dec(b)).type);
    expect(types).toEqual([0x01, 0x02, 0x03, 0x04, 0x12, 0x40, 0x7f, 0x11, 0x30, 0x31, 0x10, 0x20]);
  });
  it('rejects bad payload shapes', () => {
    const raw = (type: MsgType, s: string) => dec(encodeFrame({ type, payload: new TextEncoder().encode(s) }));
    expect(code(() => M.parseHello(raw(MsgType.HELLO, 'not json')))).toBe('bad_payload');
    expect(code(() => M.parseHello(raw(MsgType.HELLO, '[]')))).toBe('bad_payload');
    expect(code(() => M.parseHello(raw(MsgType.HELLO, JSON.stringify({ ...hello, protocol: 2 }))))).toBe('bad_payload');
    expect(code(() => M.parseHello(raw(MsgType.HELLO, JSON.stringify({ ...hello, backend: 'tpu' }))))).toBe('bad_payload');
    expect(code(() => M.parseHello(raw(MsgType.HELLO, JSON.stringify({ ...hello, caps: { ...hello.caps, features: 'x' } }))))).toBe('bad_payload');
    expect(code(() => M.parseAssign(raw(MsgType.ASSIGN, JSON.stringify({ ...assign, codec: 'zip' }))))).toBe('bad_payload');
    expect(code(() => M.parseAssign(raw(MsgType.ASSIGN, JSON.stringify({ ...assign, range: { start: 5, end: 2 } }))))).toBe('bad_payload');
    expect(code(() => M.parseAssign(raw(MsgType.ASSIGN, JSON.stringify({ ...assign, maxSeq: -1 }))))).toBe('bad_payload');
    expect(code(() => M.parseReady(raw(MsgType.READY, '{}')))).toBe('bad_payload');
    expect(code(() => M.parseAck(raw(MsgType.ACK, '{"ok":1}')))).toBe('bad_payload');
    expect(code(() => M.parseError(raw(MsgType.ERROR, '{"code":""}')))).toBe('bad_payload');
    expect(code(() => M.parseHello(new Uint8Array(0) && dec(encodeFrame({ type: MsgType.HELLO, payload: new Uint8Array([0xff, 0xfe, 0xfd]) }))))).toBe('bad_payload');
    expect(code(() => M.parseTruncate(dec(encodeFrame({ type: MsgType.TRUNCATE, payload: new Uint8Array(3) }))))).toBe('length_mismatch');
    expect(code(() => M.parseBye(dec(M.buildPing())))).toBe('bad_type');
    expect(code(() => M.decodeMessage(dec(encodeFrame({ type: MsgType.KV_EXPORT, payload: new Uint8Array(2) }))))).toBe('length_mismatch');
    expect(code(() => M.decodeMessage(dec(encodeFrame({ type: MsgType.KV_EXPORT, payload: Uint8Array.of(7) }))))).toBe('length_mismatch');
    // 0 or 1 codec byte is valid (1 = f16 reply)
    expect(M.decodeMessage(dec(M.buildKvExport({}, 'f16'))).type).toBe(MsgType.KV_EXPORT);
    expect(M.decodeMessage(dec(M.buildKvExport())).type).toBe(MsgType.KV_EXPORT);
    // builder side refuses invalid objects too
    expect(code(() => M.buildHello({ ...hello, backend: 'x' as never }))).toBe('bad_payload');
  });
  it('privacy: closed type table and STATS content filter', () => {
    const names = Object.keys(MsgType).filter((k) => Number.isNaN(Number(k)));
    expect(names.sort()).toEqual(['ACK', 'ASSIGN', 'BYE', 'ERROR', 'FORWARD', 'HELLO', 'KV_DATA', 'KV_EXPORT', 'KV_IMPORT', 'PING', 'PONG', 'READY', 'STATS', 'TRUNCATE'].sort());
    expect(code(() => M.buildStats({ prompt: 'hi' }))).toBe('bad_payload');
    expect(code(() => M.buildStats({ nested: { logits: 1 } }))).toBe('bad_payload');
    expect(code(() => M.buildStats({ Tokens: 1 }))).toBe('bad_payload');
    expect(code(() => M.buildStats({ arr: [1] as never }))).toBe('bad_payload');
  });
});
