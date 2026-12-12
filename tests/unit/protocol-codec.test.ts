import { describe, expect, it } from 'vitest';
import {
  bytesPerToken, decodeActivationPayload, decodeActivations, encodeActivationPayload, encodeActivations, type ActCodec,
} from '../../src/protocol/activation.js';
import { decodeKvPayload, encodeKvPayload } from '../../src/protocol/kv.js';
import { fragment, Reassembler, FRAG_HEADER_BYTES } from '../../src/protocol/fragment.js';
import { ProtocolError } from '../../src/protocol/frame.js';
import type { KvSnapshot } from '../../src/core/executor.js';

function rng(seed: number) {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
}
function gauss(r: () => number) {
  return Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());
}
function cosine(a: ArrayLike<number>, b: ArrayLike<number>) {
  let d = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return d / (Math.sqrt(na * nb) || 1);
}
function rows(nTok: number, hidden: number, seed: number, outliers = false) {
  const r = rng(seed);
  const x = new Float32Array(nTok * hidden);
  for (let t = 0; t < nTok; t++) {
    for (let i = 0; i < hidden; i++) x[t * hidden + i] = gauss(r);
    if (outliers) for (const [k, m] of [[7, 500], [101, -800], [555, 400], [900, 1000]] as const) x[t * hidden + k] = m * (0.8 + 0.4 * r());
  }
  return x;
}
function errCode(fn: () => unknown): string {
  try { fn(); } catch (e) { if (e instanceof ProtocolError) return e.code; throw e; }
  return 'none';
}

describe('activation codecs', () => {
  const hidden = 1024, nTok = 6;
  it('byte sizes', () => {
    expect(bytesPerToken(1024, 'q8')).toBe(1088);
    expect(bytesPerToken(4096, 'q8')).toBe(4352);
    expect(bytesPerToken(1024, 'f32')).toBe(4096);
    expect(bytesPerToken(1024, 'f16')).toBe(2048);
    expect(bytesPerToken(1024, 'q8o')).toBe(1090);
    expect(bytesPerToken(1024, 'q8o', 4)).toBe(1114);
    const x = rows(nTok, hidden, 1);
    expect(encodeActivations(x, nTok, hidden, 'q8').length).toBe(nTok * 1088);
    expect(encodeActivations(x, nTok, hidden, 'f16').length).toBe(nTok * 2048);
    // gaussian rows: no 6-sigma outliers -> q8o == q8 + 2 B/token
    expect(encodeActivations(x, nTok, hidden, 'q8o').length).toBe(nTok * 1090);
    const p = encodeActivationPayload({ pos0: 0, nTok, hidden, codec: 'q8', hop: 0, data: x });
    expect(p.length).toBe(20 + nTok * 1088);
  });
  it('f32 is bit exact (incl. NaN/Inf/-0), f16 bounded', () => {
    const x = rows(nTok, hidden, 2);
    x[3] = NaN; x[4] = Infinity; x[5] = -Infinity; x[6] = -0;
    const y = decodeActivations(encodeActivations(x, nTok, hidden, 'f32'), nTok, hidden, 'f32');
    expect(Buffer.from(y.buffer).equals(Buffer.from(x.buffer))).toBe(true);
    const x2 = rows(nTok, hidden, 3);
    const z = decodeActivations(encodeActivations(x2, nTok, hidden, 'f16'), nTok, hidden, 'f16');
    for (let i = 0; i < x2.length; i++) expect(Math.abs(z[i] - x2[i])).toBeLessThanOrEqual(Math.abs(x2[i]) * 2 ** -10 + 1e-7);
  });
  it('q8 cosine > 0.9999 on gaussian rows (per row)', () => {
    const x = rows(nTok, hidden, 4);
    for (const codec of ['q8', 'q8o'] as ActCodec[]) {
      const y = decodeActivations(encodeActivations(x, nTok, hidden, codec), nTok, hidden, codec);
      for (let t = 0; t < nTok; t++) expect(cosine(x.subarray(t * hidden, (t + 1) * hidden), y.subarray(t * hidden, (t + 1) * hidden))).toBeGreaterThan(0.9999);
    }
  });
  it('q8o protects residual-stream-like rows with huge outlier channels', () => {
    const x = rows(nTok, hidden, 5, true);
    const outIdx = new Set([7, 101, 555, 900]);
    const q8 = decodeActivations(encodeActivations(x, nTok, hidden, 'q8'), nTok, hidden, 'q8');
    const q8o = decodeActivations(encodeActivations(x, nTok, hidden, 'q8o'), nTok, hidden, 'q8o');
    const relErr = (y: Float32Array, t: number, onlyNon: boolean) => {
      let e = 0, n = 0;
      for (let i = 0; i < hidden; i++) {
        if (onlyNon && outIdx.has(i)) continue;
        const d = y[t * hidden + i] - x[t * hidden + i];
        e += d * d; n += x[t * hidden + i] ** 2;
      }
      return Math.sqrt(e / n);
    };
    for (let t = 0; t < nTok; t++) {
      const row = (y: Float32Array) => y.subarray(t * hidden, (t + 1) * hidden);
      expect(cosine(x.subarray(t * hidden, (t + 1) * hidden), row(q8o))).toBeGreaterThan(0.9999);
      const eo = relErr(q8o, t, true), eq = relErr(q8, t, true);
      expect(eo).toBeLessThan(0.02); // plain int8 gaussian error ~ 1/127/sqrt(3)*.. ~ 0.5%
      expect(eo).toBeLessThan(eq);
      expect(eq).toBeGreaterThan(eo * 2); // plain q8 visibly degrades the non-outlier channels
      for (const i of outIdx) expect(q8o[t * hidden + i]).toBe(x[t * hidden + i]); // outliers exact (f32)
    }
  });
  it('edge cases: all-zero rows, NaN/Inf, tiny and huge values', () => {
    const x = new Float32Array(3 * 64);
    x.set(rows(1, 64, 6), 64); // row 0 zeros, row 1 data, row 2 zeros
    x[64 + 1] = NaN; x[64 + 2] = Infinity; x[64 + 3] = -Infinity;
    for (const codec of ['q8', 'q8o'] as ActCodec[]) {
      const y = decodeActivations(encodeActivations(x, 3, 64, codec), 3, 64, codec);
      for (let i = 0; i < 64; i++) { expect(y[i]).toBe(0); expect(y[128 + i]).toBe(0); }
      for (let i = 0; i < 64; i++) expect(Number.isFinite(y[64 + i])).toBe(true);
      expect(y[65]).toBe(0);
      expect(y[66]).toBe(0);
    }
    const big = new Float32Array(32).fill(1e9);
    const yb = decodeActivations(encodeActivations(big, 1, 32, 'q8'), 1, 32, 'q8');
    expect(yb.every((v) => Number.isFinite(v) && v > 0)).toBe(true);
    const tiny = new Float32Array(32).fill(1e-30);
    expect(decodeActivations(encodeActivations(tiny, 1, 32, 'q8'), 1, 32, 'q8').every((v) => v === 0)).toBe(true);
    expect(decodeActivations(encodeActivations(new Float32Array(0), 0, 32, 'q8o'), 0, 32, 'q8o').length).toBe(0);
  });
  it('payload round trip and strict validation', () => {
    const x = rows(3, 64, 7);
    for (const codec of ['f32', 'f16', 'q8', 'q8o'] as ActCodec[]) {
      const b = encodeActivationPayload({ pos0: 17, nTok: 3, hidden: 64, codec, hop: 2, data: x });
      const d = decodeActivationPayload(b);
      expect([d.pos0, d.nTok, d.hidden, d.codec, d.hop]).toEqual([17, 3, 64, codec, 2]);
      expect(d.dataBytes).toBe(b.length - 20);
      expect(cosine(x, d.x)).toBeGreaterThan(0.9999);
      expect(errCode(() => decodeActivationPayload(b.subarray(0, b.length - 1)))).not.toBe('none');
      expect(errCode(() => decodeActivationPayload(new Uint8Array([...b, 0])))).toBe('length_mismatch');
    }
    const b = encodeActivationPayload({ pos0: 0, nTok: 1, hidden: 64, codec: 'q8', hop: 0, data: x.subarray(0, 64) });
    const bad = b.slice(); bad[12] = 9;
    expect(errCode(() => decodeActivationPayload(bad))).toBe('bad_payload');
    const huge = b.slice(); new DataView(huge.buffer).setUint32(4, 0x7fffffff, true);
    expect(errCode(() => decodeActivationPayload(huge))).toBe('oversize');
    const lie = b.slice(); new DataView(lie.buffer).setUint32(4, 100000, true); // claims many tokens, little data
    expect(errCode(() => decodeActivationPayload(lie))).toBe('truncated');
    expect(errCode(() => encodeActivations(new Float32Array(33), 1, 33, 'q8'))).toBe('bad_payload');
    expect(errCode(() => encodeActivations(new Float32Array(10), 2, 4, 'f32'))).toBe('bad_payload');
  });
});

describe('kv codec', () => {
  const r = rng(9);
  const mk = (): KvSnapshot => ({
    range: { start: 3, end: 6 }, length: 5, numKvHeads: 2, headDim: 8,
    k: [0, 1, 2].map(() => Float32Array.from({ length: 80 }, () => gauss(r))),
    v: [0, 1, 2].map(() => Float32Array.from({ length: 80 }, () => gauss(r))),
  });
  it('f32 bit exact', () => {
    const s = mk();
    const b = encodeKvPayload(s, 'f32');
    expect(b.length).toBe(20 + 3 * 2 * 80 * 4);
    const d = decodeKvPayload(b);
    expect(d.range).toEqual(s.range);
    expect([d.length, d.numKvHeads, d.headDim]).toEqual([5, 2, 8]);
    for (let l = 0; l < 3; l++) {
      expect(Buffer.from(d.k[l].buffer).equals(Buffer.from(s.k[l].buffer))).toBe(true);
      expect(Buffer.from(d.v[l].buffer).equals(Buffer.from(s.v[l].buffer))).toBe(true);
    }
  });
  it('f16 bounded, half size', () => {
    const s = mk();
    const b = encodeKvPayload(s, 'f16');
    expect(b.length).toBe(20 + 3 * 2 * 80 * 2);
    const d = decodeKvPayload(b);
    for (let l = 0; l < 3; l++) for (let i = 0; i < 80; i++) {
      expect(Math.abs(d.k[l][i] - s.k[l][i])).toBeLessThanOrEqual(Math.abs(s.k[l][i]) * 2 ** -10 + 1e-7);
    }
  });
  it('rejects malformed', () => {
    const b = encodeKvPayload(mk(), 'f32');
    expect(errCode(() => decodeKvPayload(b.subarray(0, 10)))).toBe('truncated');
    expect(errCode(() => decodeKvPayload(b.subarray(0, b.length - 4)))).toBe('length_mismatch');
    const c = b.slice(); c[16] = 5;
    expect(errCode(() => decodeKvPayload(c))).toBe('bad_payload');
    expect(errCode(() => encodeKvPayload({ ...mk(), k: [] }, 'f32'))).toBe('bad_payload');
    const e = encodeKvPayload({ range: { start: 0, end: 0 }, length: 0, numKvHeads: 1, headDim: 1, k: [], v: [] }, 'f16');
    expect(decodeKvPayload(e).k.length).toBe(0);
  });
});

describe('fragmentation', () => {
  const bytes = (n: number, seed: number) => { const r = rng(seed); return Uint8Array.from({ length: n }, () => (r() * 256) | 0); };
  it('round trips, incl. tiny / empty / exact-multiple frames', () => {
    for (const n of [0, 1, 100, 984, 985, 5000]) {
      const f = bytes(n, n + 1);
      const parts = fragment(f, 100, 42);
      expect(parts.every((p) => p.length <= 100)).toBe(true);
      const re = new Reassembler();
      let out: Uint8Array | null = null;
      parts.forEach((p, i) => { const r = re.push(p); if (i < parts.length - 1) expect(r).toBeNull(); else out = r; });
      expect(Buffer.from(out!).equals(Buffer.from(f))).toBe(true);
      expect(re.partialCount).toBe(0);
      expect(re.bufferedBytes).toBe(0);
    }
  });
  it('out-of-order arrival of two interleaved messages', () => {
    const a = bytes(1000, 1), b = bytes(777, 2);
    const pa = fragment(a, 64, 1), pb = fragment(b, 64, 2);
    const mixed: Uint8Array[] = [];
    const ra = rng(5);
    const all = [...pa, ...pb];
    while (all.length) mixed.push(all.splice((ra() * all.length) | 0, 1)[0]);
    const re = new Reassembler();
    const done: Uint8Array[] = [];
    for (const m of mixed) { const r = re.push(m); if (r) done.push(r); }
    expect(done.length).toBe(2);
    const has = (x: Uint8Array) => done.some((d) => Buffer.from(d).equals(Buffer.from(x)));
    expect(has(a) && has(b)).toBe(true);
  });
  it('limits and malformed input', () => {
    const f = bytes(500, 3);
    expect(errCode(() => fragment(f, FRAG_HEADER_BYTES, 1))).toBe('bad_fragment');
    expect(errCode(() => new Reassembler({ maxTotalBytes: 100 }).push(fragment(f, 100, 1)[0]))).toBe('oversize');
    expect(errCode(() => new Reassembler().push(new Uint8Array(4)))).toBe('bad_fragment');
    const bad = fragment(f, 100, 1)[0].slice(); bad[0] = 0;
    expect(errCode(() => new Reassembler().push(bad))).toBe('bad_fragment');
    const parts = fragment(f, 100, 1);
    const re = new Reassembler();
    re.push(parts[0]);
    expect(errCode(() => re.push(parts[0]))).toBe('bad_fragment'); // duplicate
    expect(re.partialCount).toBe(0);
    // evicts oldest partials beyond the concurrency bound; memory stays bounded
    const re2 = new Reassembler({ maxPartialMessages: 3 });
    for (let id = 0; id < 10; id++) re2.push(fragment(f, 100, id)[0]);
    expect(re2.partialCount).toBe(3);
    expect(re2.evicted).toBe(7);
    expect(re2.bufferedBytes).toBeLessThanOrEqual(3 * 100);
    // frame needing > 65535 fragments is refused
    expect(errCode(() => fragment(new Uint8Array(70000 * 2), 17, 1))).toBe('oversize');
  });
});
