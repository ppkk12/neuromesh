import { createHash, randomBytes } from 'node:crypto';
import { describe, expect, it } from 'vitest';
import { Sha256, sha256HexJs } from '../../src/model/sha256.js';
import { sha256Backend, sha256Hex } from '../../src/model/package.js';

const ref = (b: Uint8Array) => createHash('sha256').update(b).digest('hex');
const rnd = (n: number) => new Uint8Array(randomBytes(n));

describe('sha256 (pure JS)', () => {
  it('known vectors', () => {
    expect(sha256HexJs(new Uint8Array(0))).toBe('e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855');
    expect(sha256HexJs(new TextEncoder().encode('abc'))).toBe('ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');
  });

  it('equals node:crypto for lengths 0..300', () => {
    for (let n = 0; n <= 300; n++) {
      const b = rnd(n);
      expect(sha256HexJs(b), `len ${n}`).toBe(ref(b));
    }
  });

  it('equals node:crypto for large random sizes (incl. subarray with offset)', () => {
    for (const n of [1000, 65535, 65536, 65537, 1 << 20, 5 * (1 << 20)]) {
      const b = rnd(n);
      expect(sha256HexJs(b), `len ${n}`).toBe(ref(b));
    }
    const big = rnd(4096);
    const sub = big.subarray(13, 3001);
    expect(sha256HexJs(sub)).toBe(ref(sub));
  });

  it('incremental update at odd boundaries equals one-shot', () => {
    const b = rnd(100_003);
    const want = ref(b);
    for (const step of [1, 3, 7, 55, 56, 63, 64, 65, 119, 1000, 4097]) {
      const h = new Sha256();
      for (let i = 0; i < b.length; i += step) h.update(b.subarray(i, Math.min(b.length, i + step)));
      expect(h.digestHex(), `step ${step}`).toBe(want);
    }
    const h = new Sha256();
    h.update(b.subarray(0, 0)).update(b.subarray(0, 1)).update(b.subarray(1, 64)).update(b.subarray(64));
    expect(h.digestHex()).toBe(want);
  });

  it('rejects use after digest', () => {
    const h = new Sha256();
    h.digestHex();
    expect(() => h.update(new Uint8Array(1))).toThrow();
  });

  it('sha256Hex falls back to the JS implementation when crypto.subtle is hidden', async () => {
    const b = rnd(70_000);
    expect(sha256Backend()).toBe('webcrypto');
    expect(await sha256Hex(b)).toBe(ref(b));
    const desc = Object.getOwnPropertyDescriptor(globalThis, 'crypto');
    Object.defineProperty(globalThis, 'crypto', { value: { subtle: undefined }, configurable: true, writable: true });
    try {
      expect(sha256Backend()).toBe('js');
      expect(await sha256Hex(b)).toBe(ref(b));
    } finally {
      if (desc) Object.defineProperty(globalThis, 'crypto', desc);
      else delete (globalThis as { crypto?: unknown }).crypto;
    }
    expect(sha256Backend()).toBe('webcrypto');
  });

  it('throughput (logged)', () => {
    const b = rnd(64 << 20);
    sha256HexJs(b.subarray(0, 1 << 20)); // warm-up
    const t0 = performance.now();
    const hex = sha256HexJs(b);
    const dt = (performance.now() - t0) / 1000;
    const t1 = performance.now();
    ref(b);
    const dn = (performance.now() - t1) / 1000;
    console.log(`sha256 js: ${(64 / dt).toFixed(1)} MiB/s (64 MiB in ${dt.toFixed(2)}s); node:crypto: ${(64 / dn).toFixed(0)} MiB/s`);
    expect(hex).toBe(ref(b));
  });
});
