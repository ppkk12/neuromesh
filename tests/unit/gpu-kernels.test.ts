/**
 * Every WGSL kernel vs the CPU reference kernels (src/cpu/kernels.ts), on the real GPU.
 * Tolerance: |gpu - cpu| <= tol * max|cpu| with tol ~1e-5 (GPU accumulates in f32, CPU in f64).
 * KV caches are f16 on both backends: the cache write must round exactly like f32ToF16 (RNE) and
 * attention is compared against the CPU kernel run on the same f16-rounded K/V.
 */
import { beforeAll, describe, expect, it } from 'vitest';
import { getGpuContext, type GpuContext } from '../../src/gpu/device.js';
import { gpuAttention, gpuDecodeHalf, gpuMatmul, gpuQkvPost, gpuRmsnorm, gpuSiluMul } from '../../src/gpu/ops.js';
import { attention, matmul, prepareMatrix, rmsnorm, rope, siluMul, toF16Bits } from '../../src/cpu/kernels.js';
import { bf16ToF32, encodeTensor, F16_TABLE, f16ToF32, f32ToF16 } from '../../src/model/quant.js';
import { ropeTable } from '../../src/model/rope.js';
import { bitEqual, maxAbs, maxAbsDiff } from '../../src/core/math.js';
import type { WeightDType } from '../../src/model/config.js';
import type { WeightTensor } from '../../src/model/weights.js';

let ctx: GpuContext;
beforeAll(async () => {
  ctx = await getGpuContext();
});

/** Fast deterministic normals (mulberry32 + Box-Muller) for large test tensors. */
function randn(n: number, seed: number, std = 1): Float32Array {
  let s = seed >>> 0;
  const u = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (((t ^ (t >>> 14)) >>> 0) + 0.5) / 4294967296;
  };
  const a = new Float32Array(n);
  for (let i = 0; i < n; i += 2) {
    const r = Math.sqrt(-2 * Math.log(u()));
    const th = 2 * Math.PI * u();
    a[i] = r * Math.cos(th) * std;
    if (i + 1 < n) a[i + 1] = r * Math.sin(th) * std;
  }
  return a;
}

function mkTensor(name: string, rows: number, cols: number, dtype: WeightDType, seed: number): WeightTensor {
  return { name, dtype, shape: [rows, cols], data: encodeTensor(randn(rows * cols, seed, 1 / Math.sqrt(cols)), rows, cols, dtype) };
}

function relErr(gpu: Float32Array, cpu: Float32Array): number {
  return maxAbsDiff(gpu, cpu) / Math.max(maxAbs(cpu), 1e-30);
}

function u16Equal(a: Uint16Array, b: Uint16Array): boolean {
  return a.length === b.length && a.every((x, i) => x === b[i]);
}

const DTYPES: WeightDType[] = ['f32', 'f16', 'bf16', 'q8_0', 'q4_0'];

describe('16-bit decode helpers', () => {
  it('f16 decode is exact for every finite bit pattern (incl. subnormals)', async () => {
    const bits = new Uint16Array(65536).map((_, i) => i);
    const out = await gpuDecodeHalf(ctx, bits, 'f16');
    let bad = 0;
    for (let h = 0; h < 65536; h++) {
      const ref = F16_TABLE[h];
      if (!Number.isFinite(ref)) continue;
      if (!Object.is(out[h], ref) && !(out[h] === 0 && ref === 0)) bad++;
    }
    expect(bad).toBe(0);
  });
  it('bf16 decode is exact for every finite bit pattern', async () => {
    const bits = new Uint16Array(65536).map((_, i) => i);
    const out = await gpuDecodeHalf(ctx, bits, 'bf16');
    let bad = 0;
    for (let h = 0; h < 65536; h++) {
      const ref = bf16ToF32(h);
      if (!Number.isFinite(ref)) continue;
      const isSub = (h & 0x7f80) === 0 && (h & 0x7f) !== 0;
      if (isSub) continue; // f32 subnormals may be flushed by the GPU (never produced by real weights' scale)
      if (out[h] !== ref) bad++;
    }
    expect(bad).toBe(0);
  });
});

describe('matmul', () => {
  for (const dt of DTYPES) {
    for (const T of [1, 7]) {
      it(`${dt} T=${T} matches CPU (300 x 1024)`, async () => {
        const w = mkTensor('w', 300, 1024, dt, 11);
        const x = randn(T * 1024, 5 + T);
        const cpu = matmul(prepareMatrix(w), x, T);
        const gpu = await gpuMatmul(ctx, w, x, T);
        const e = relErr(gpu, cpu);
        expect(e).toBeLessThan(1e-5);
      });
    }
  }

  it('batch invariance: row t of a T=7 product is bit-identical to a T=1 product', async () => {
    for (const dt of DTYPES) {
      const w = mkTensor('w', 96, 640, dt, 3);
      const x = randn(7 * 640, 9);
      const all = await gpuMatmul(ctx, w, x, 7);
      for (const t of [0, 3, 6]) {
        const one = await gpuMatmul(ctx, w, x.slice(t * 640, (t + 1) * 640), 1);
        expect(bitEqual(one, all.slice(t * 96, (t + 1) * 96)), `${dt} t=${t}`).toBe(true);
      }
    }
  });

  it('vocab-sized output (151936 rows, q8_0) matches CPU', async () => {
    const w = mkTensor('lm', 151936, 64, 'q8_0', 21);
    const x = randn(2 * 64, 22);
    const cpu = matmul(prepareMatrix(w), x, 2);
    const gpu = await gpuMatmul(ctx, w, x, 2);
    expect(relErr(gpu, cpu)).toBeLessThan(1e-5);
  });

  it('>65535 row-groups (2D dispatch fold, 600000 rows q4_0) matches CPU', async () => {
    const w = mkTensor('big', 600000, 32, 'q4_0', 31);
    const x = randn(32, 32);
    const cpu = matmul(prepareMatrix(w), x, 1);
    const gpu = await gpuMatmul(ctx, w, x, 1);
    expect(relErr(gpu, cpu)).toBeLessThan(1e-5);
    expect(gpu[599999]).toBeCloseTo(cpu[599999], 5);
  });

  it('row-split and mixed-dtype fused matrices are bit-identical to single parts', async () => {
    const q = mkTensor('q', 64, 256, 'q8_0', 41);
    const k = mkTensor('k', 32, 256, 'q4_0', 42);
    const v = mkTensor('v', 32, 256, 'f16', 43);
    const x = randn(3 * 256, 44);
    const fused = await gpuMatmul(ctx, [q, k, v], x, 3);
    const split = await gpuMatmul(ctx, [q, k, v], x, 3, { maxBindingBytes: 20 * 256 }); // forces many row parts
    expect(bitEqual(fused, split)).toBe(true);
    const parts = [await gpuMatmul(ctx, q, x, 3), await gpuMatmul(ctx, k, x, 3), await gpuMatmul(ctx, v, x, 3)];
    for (let t = 0; t < 3; t++) {
      let o = 0;
      for (const p of parts) {
        const r = p.length / 3;
        expect(bitEqual(fused.slice(t * 128 + o, t * 128 + o + r), p.slice(t * r, (t + 1) * r))).toBe(true);
        o += r;
      }
    }
  });

  it('accumulate mode adds the product to the existing output (residual)', async () => {
    const w = mkTensor('o', 128, 256, 'q8_0', 51);
    const x = randn(2 * 256, 52);
    const y0 = randn(2 * 128, 53, 10);
    const prod = await gpuMatmul(ctx, w, x, 2);
    const acc = await gpuMatmul(ctx, w, x, 2, { accumulateInto: y0 });
    const exp = new Float32Array(y0.length);
    for (let i = 0; i < exp.length; i++) exp[i] = y0[i] + prod[i];
    expect(bitEqual(acc, exp)).toBe(true);
  });
});

describe('rmsnorm', () => {
  for (const n of [256, 1024, 1056]) {
    it(`rows of ${n} match CPU`, async () => {
      const rows = 5;
      const x = randn(rows * n, n);
      for (let i = 0; i < rows; i++) x[i * n + 3] = 60; // outlier channel
      const w = randn(n, n + 1, 0.2).map((v) => 1 + v);
      const cpu = rmsnorm(x, rows, n, w, 1e-6);
      const gpu = await gpuRmsnorm(ctx, x, rows, n, w, 1e-6);
      expect(relErr(gpu, cpu)).toBeLessThan(1e-5);
    });
  }
});

describe('qkv-post (QK-norm + RoPE + KV write)', () => {
  for (const style of ['neox', 'normal'] as const) {
    for (const qkNorm of [true, false]) {
      for (const hd of [64, 128, 256]) {
        it(`${style} qkNorm=${qkNorm} hd=${hd}`, async () => {
          const nH = 4;
          const nKv = 2;
          const T = 3;
          const pos0 = 5;
          const maxSeq = 16;
          const table = ropeTable(1_000_000, hd, maxSeq);
          const stride = (nH + 2 * nKv) * hd;
          const qkv = randn(T * stride, hd + T);
          const nw = qkNorm ? randn(2 * hd, 7, 0.2).map((v) => 1 + v) : null;
          const kc0 = randn(maxSeq * nKv * hd, 8);
          const vc0 = randn(maxSeq * nKv * hd, 9);
          const gpu = await gpuQkvPost(ctx, { qkv, T, pos0, nH, nKv, hd, maxSeq, rope: table, style, qkNorm: nw, eps: 1e-6, kc: kc0, vc: vc0 });
          // CPU reference
          const q = new Float32Array(T * nH * hd);
          const k = new Float32Array(T * nKv * hd);
          const v = new Float32Array(T * nKv * hd);
          for (let t = 0; t < T; t++) {
            q.set(qkv.subarray(t * stride, t * stride + nH * hd), t * nH * hd);
            k.set(qkv.subarray(t * stride + nH * hd, t * stride + (nH + nKv) * hd), t * nKv * hd);
            v.set(qkv.subarray(t * stride + (nH + nKv) * hd, (t + 1) * stride), t * nKv * hd);
          }
          if (nw) {
            rmsnorm(q, T * nH, hd, nw.subarray(0, hd), 1e-6, q);
            rmsnorm(k, T * nKv, hd, nw.subarray(hd), 1e-6, k);
          }
          rope(q, T, nH, hd, pos0, table, style);
          rope(k, T, nKv, hd, pos0, table, style);
          const kc = kc0.slice();
          const vc = vc0.slice();
          kc.set(k, pos0 * nKv * hd);
          vc.set(v, pos0 * nKv * hd);
          const kRef = toF16Bits(kc);
          const vRef = toF16Bits(vc);
          expect(relErr(gpu.q, q)).toBeLessThan(1e-5);
          // V is a pure copy: the stored halves are exactly f32ToF16 of the inputs
          expect(u16Equal(gpu.vcBits, vRef)).toBe(true);
          // K went through RMSNorm + RoPE in f32 on the GPU (f64 on the CPU): the halves equal
          // f32ToF16(CPU k) except where the tiny f32 difference crosses an f16 rounding boundary (1 ulp)
          let mismatches = 0;
          for (let i = 0; i < kRef.length; i++) {
            if (gpu.kcBits[i] === kRef[i]) continue;
            mismatches++;
            expect(gpu.kcBits[i] & 0x8000).toBe(kRef[i] & 0x8000);
            expect(Math.abs(gpu.kcBits[i] - kRef[i])).toBe(1);
          }
          expect(mismatches).toBeLessThanOrEqual(Math.ceil(T * nKv * hd * 0.01));
          expect(relErr(gpu.kc, kc)).toBeLessThan(2 ** -10); // <= 1.5 f16 ulp
          expect(gpu.kc.every((x, i) => x === f16ToF32(gpu.kcBits[i]))).toBe(true);
          // positions outside [pos0, pos0+T) untouched
          const lo = pos0 * nKv * hd;
          const hi = (pos0 + T) * nKv * hd;
          expect(u16Equal(gpu.kcBits.subarray(0, lo), kRef.subarray(0, lo))).toBe(true);
          expect(u16Equal(gpu.kcBits.subarray(hi), kRef.subarray(hi))).toBe(true);
        });
      }
    }
  }

  it('the f16 cache write rounds exactly like f32ToF16 (RNE ties, subnormals, overflow)', async () => {
    // Every value is pushed through a V head (pure copy + rounding). Values: every finite f16, the
    // midpoint between neighbours (a tie) and the f32 values just above / below it, both signs, plus
    // overflow / underflow edges and random f32 bit patterns over the f16 range.
    const vals: number[] = [];
    const f = new Float32Array(1);
    const u = new Uint32Array(f.buffer);
    const step = (v: number, d: number) => {
      f[0] = v;
      u[0] += d;
      return f[0];
    };
    for (let h = 0; h < 0x7c00; h++) {
      const a = f16ToF32(h);
      const mid = Math.fround((a + f16ToF32(h + 1)) / 2);
      for (const sg of [1, -1]) vals.push(sg * a, sg * mid, sg * step(mid, 1), sg * step(mid, -1));
    }
    for (const v of [65504, 65505, 65519, 65519.996, 65520, 65536, 1e5, 3e38, Infinity, 2 ** -24, 2 ** -25, Math.fround(2 ** -25 * 1.0000001), 2 ** -26, 1e-30, 2 ** -14, 2 ** -15, 0])
      vals.push(v, -v);
    let seed = 99;
    for (let i = 0; i < 100000; i++) {
      seed = (Math.imul(seed, 1103515245) + 12345) >>> 0;
      const e = 100 + (seed % 44);
      seed = (Math.imul(seed, 1103515245) + 12345) >>> 0;
      u[0] = ((seed & 1) << 31) | (e << 23) | (seed >>> 9);
      vals.push(f[0]);
    }
    const nH = 1;
    const nKv = 8;
    const hd = 256;
    const per = nKv * hd;
    const T = Math.ceil(vals.length / per);
    const stride = (nH + 2 * nKv) * hd;
    const qkv = new Float32Array(T * stride);
    const want = new Float32Array(T * per);
    for (let i = 0; i < vals.length; i++) want[i] = vals[i];
    for (let t = 0; t < T; t++) qkv.set(want.subarray(t * per, (t + 1) * per), t * stride + (nH + nKv) * hd);
    for (const style of ['neox', 'normal'] as const) {
      const gpu = await gpuQkvPost(ctx, {
        qkv, T, pos0: 0, nH, nKv, hd, maxSeq: T, rope: ropeTable(10000, hd, T), style, qkNorm: null, eps: 1e-6,
        kc: new Float32Array(T * per), vc: new Float32Array(T * per),
      });
      let bad = 0;
      const ex: string[] = [];
      for (let i = 0; i < want.length; i++) {
        const ref = f32ToF16(want[i]);
        if (gpu.vcBits[i] !== ref) {
          bad++;
          if (ex.length < 5) ex.push(`${want[i]}: gpu ${gpu.vcBits[i].toString(16)} ref ${ref.toString(16)}`);
        }
      }
      expect(bad, `${style} ${ex.join('; ')}`).toBe(0);
    }
  });
});

describe('attention', () => {
  const cases = [
    { nH: 8, nKv: 2, hd: 128, T: 1, pos0: 700, name: 'decode at position 700, GQA 8/2, hd 128' },
    { nH: 8, nKv: 2, hd: 128, T: 5, pos0: 600, name: 'prefill 5 tokens at 600, GQA 8/2' },
    { nH: 4, nKv: 1, hd: 256, T: 3, pos0: 61, name: 'hd 256, MQA, chunk boundary 64' },
    { nH: 4, nKv: 4, hd: 64, T: 70, pos0: 0, name: 'MHA hd 64, causal prefill of 70 from 0' },
    { nH: 6, nKv: 2, hd: 128, T: 4, pos0: 254, name: 'tokens straddling the 256-key segment boundary (split-K merge)' },
    { nH: 2, nKv: 1, hd: 80, T: 2, pos0: 1030, name: 'hd 80 (non power of two), 5 segments' },
  ];
  for (const c of cases) {
    it(c.name, async () => {
      const n = c.pos0 + c.T;
      const kc = randn(n * c.nKv * c.hd, 100 + n, 1);
      const vc = randn(n * c.nKv * c.hd, 200 + n, 1);
      const q = randn(c.T * c.nH * c.hd, 300 + n, 1.5);
      // the GPU rounds the caches to f16 on upload (same as the KV write); the CPU reference reads the same halves
      const cpu = attention(q, c.T, c.nH, c.nKv, c.hd, toF16Bits(kc), toF16Bits(vc), c.pos0);
      const gpu = await gpuAttention(ctx, q, c.T, c.nH, c.nKv, c.hd, kc, vc, c.pos0);
      expect(relErr(gpu, cpu)).toBeLessThan(1e-5);
      // ...and the f16 rounding is really there: vs an f32 cache the error is far larger
      const cpu32 = attention(q, c.T, c.nH, c.nKv, c.hd, kc, vc, c.pos0);
      expect(relErr(gpu, cpu32)).toBeGreaterThan(10 * relErr(gpu, cpu));
    });
  }

  it('batch invariance: each prefill row equals a single-token run at its position (bit-identical)', async () => {
    const nH = 4;
    const nKv = 2;
    const hd = 128;
    const T = 6;
    const pos0 = 125;
    const n = pos0 + T;
    const kc = randn(n * nKv * hd, 1);
    const vc = randn(n * nKv * hd, 2);
    const q = randn(T * nH * hd, 3, 1.5);
    const all = await gpuAttention(ctx, q, T, nH, nKv, hd, kc, vc, pos0);
    for (let t = 0; t < T; t++) {
      const one = await gpuAttention(ctx, q.slice(t * nH * hd, (t + 1) * nH * hd), 1, nH, nKv, hd, kc, vc, pos0 + t);
      expect(bitEqual(one, all.slice(t * nH * hd, (t + 1) * nH * hd))).toBe(true);
    }
  });
});

describe('silu * mul', () => {
  it('matches CPU incl. large negative / positive inputs', async () => {
    const T = 3;
    const I = 640;
    const g = randn(T * I, 61, 4);
    g[0] = -120;
    g[1] = 95;
    g[2] = -0.0;
    g[3] = 1e-8;
    const u = randn(T * I, 62);
    const cpu = siluMul(g, u);
    const gpu = await gpuSiluMul(ctx, g, u, T, I);
    expect(relErr(gpu, cpu)).toBeLessThan(1e-5);
    expect(Number.isFinite(gpu[0])).toBe(true);
  });
});
