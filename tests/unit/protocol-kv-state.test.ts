import { describe, expect, it } from 'vitest';
import { decodeKvPayload, encodeKvPayload, KV_HEADER_BYTES } from '../../src/protocol/kv.js';
import { ProtocolError } from '../../src/protocol/frame.js';
import { bitEqual } from '../../src/core/math.js';
import type { KvSnapshot } from '../../src/core/executor.js';

function f16ish(n: number, seed: number): Float32Array {
  // values exactly representable in f16 so both codecs are lossless
  return Float32Array.from({ length: n }, (_, i) => ((i * 7 + seed) % 64) / 16 - 2);
}
function hybrid(): KvSnapshot {
  const per = 3 * 2 * 4;
  return {
    range: { start: 2, end: 6 },
    length: 3,
    numKvHeads: 2,
    headDim: 4,
    k: [new Float32Array(0), f16ish(per, 1), new Float32Array(0), f16ish(per, 2)],
    v: [new Float32Array(0), f16ish(per, 3), new Float32Array(0), f16ish(per, 4)],
    states: [Float32Array.from({ length: 50 }, (_, i) => Math.fround(Math.sin(i) * 1e-3 + i)), null, Float32Array.from({ length: 50 }, (_, i) => Math.fround(-i / 7)), null],
  };
}

describe('KV payload with recurrent states', () => {
  it('round trips states bit-exactly (any codec) and keeps k/v of attention layers', () => {
    const s = hybrid();
    for (const codec of ['f32', 'f16'] as const) {
      const b = decodeKvPayload(encodeKvPayload(s, codec));
      expect(b.range).toEqual(s.range);
      expect(b.length).toBe(3);
      b.states!.forEach((st, i) => (s.states![i] ? expect(bitEqual(st!, s.states![i]!)).toBe(true) : expect(st).toBeNull()));
      b.k.forEach((a, i) => expect(bitEqual(a, s.k[i])).toBe(true));
      b.v.forEach((a, i) => expect(bitEqual(a, s.v[i])).toBe(true));
    }
    expect(encodeKvPayload(s, 'f32').length).toBe(KV_HEADER_BYTES + 4 + 4 + 2 * 50 * 4 + 2 * 2 * 24 * 4);
  });

  it('payloads without states keep the v1 layout byte for byte', () => {
    const s: KvSnapshot = { range: { start: 0, end: 2 }, length: 2, numKvHeads: 1, headDim: 2, k: [f16ish(4, 1), f16ish(4, 2)], v: [f16ish(4, 3), f16ish(4, 4)] };
    const p = encodeKvPayload(s, 'f32');
    expect(p.length).toBe(KV_HEADER_BYTES + 2 * 2 * 4 * 4);
    expect(p[17]).toBe(0);
    expect(decodeKvPayload(p).states).toBeUndefined();
    // all-null states == no states
    expect(encodeKvPayload({ ...s, states: [null, null] }, 'f32')).toEqual(p);
  });

  it('rejects malformed payloads strictly', () => {
    const p = encodeKvPayload(hybrid(), 'f32');
    expect(() => decodeKvPayload(p.subarray(0, p.length - 1))).toThrow(ProtocolError);
    expect(() => decodeKvPayload(new Uint8Array([...p, 0]))).toThrow(ProtocolError);
    const flags = p.slice();
    flags[17] = 2;
    expect(() => decodeKvPayload(flags)).toThrow(/flags/);
    const kind = p.slice();
    kind[KV_HEADER_BYTES + 4] = 7;
    expect(() => decodeKvPayload(kind)).toThrow(/kind/);
    const big = p.slice();
    new DataView(big.buffer).setUint32(KV_HEADER_BYTES, 0xffffffff, true); // declares 16 GiB of state in a 1 KiB payload
    expect(() => decodeKvPayload(big)).toThrow(/length|implies/);
    expect(() => decodeKvPayload(p.subarray(0, KV_HEADER_BYTES + 2))).toThrow(ProtocolError);
    const rsv = p.slice();
    rsv[18] = 1;
    expect(() => decodeKvPayload(rsv)).toThrow(/reserved/);
    expect(() => encodeKvPayload({ ...hybrid(), states: [new Float32Array(3), null, new Float32Array(4), null] }, 'f32')).toThrow(/differ/);
  });
});
