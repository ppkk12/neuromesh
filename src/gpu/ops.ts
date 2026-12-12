/**
 * One-shot runners for individual GPU kernels: upload inputs, record the same pipelines/bind-group
 * layouts the executors use, submit once, read back, free. Used by the kernel unit tests (each kernel
 * vs src/cpu/kernels.ts) and by tools/bench-gpu.ts. Not used on the inference hot path.
 *
 * KV caches cross this API as Float32Array [maxSeq, nKv, hd]; the GPU side is the executors' f16
 * cache (packed u32 half pairs): inputs are rounded with f32ToF16 (RNE) when uploaded, results are
 * widened exactly, and gpuQkvPost also returns the raw f16 bits the kernel wrote.
 */
import type { WeightTensor } from '../model/weights.js';
import type { RopeTable } from '../model/rope.js';
import { withErrorScopes, type GpuContext } from './device.js';
import { destroyMatrix, planMatmul, uploadMatrix } from './matrix.js';
import { attnScratchBytes, planAttention } from './attention.js';
import { deviceKernels, encodeDispatches, packParams, ParamArena, qkvPipeline, rmsnormPipeline, siluPipeline, StepUniform, type Dispatch } from './pipelines.js';
import { EW_WG, F16_DECODE_WGSL } from './shaders/elementwise.js';
import { F16_TABLE, f32ToF16 } from '../model/quant.js';

const F32 = 4;

function buf(device: GPUDevice, data: Float32Array | number, extra = 0): GPUBuffer {
  const bytes = typeof data === 'number' ? data * F32 : data.byteLength;
  const b = device.createBuffer({ size: Math.max(16, Math.ceil(bytes / 16) * 16), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST | extra, mappedAtCreation: typeof data !== 'number' });
  if (typeof data !== 'number') {
    new Float32Array(b.getMappedRange(), 0, data.length).set(data);
    b.unmap();
  }
  return b;
}

/** f16 KV-cache buffer [maxSeq, nKv, hd] from f32 values (RNE rounding). `vals.length` must be even. */
function kvBuf(device: GPUDevice, vals: Float32Array): GPUBuffer {
  if (vals.length % 2 !== 0) throw new Error('kv cache length must be even');
  const b = device.createBuffer({ size: Math.max(16, Math.ceil((vals.length * 2) / 16) * 16), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, mappedAtCreation: true });
  const u = new Uint16Array(b.getMappedRange(), 0, vals.length);
  for (let i = 0; i < vals.length; i++) u[i] = f32ToF16(vals[i]);
  b.unmap();
  return b;
}

/** Copy `bytes` (multiple of 4) of each source into one readback buffer; returns one ArrayBuffer per source. */
async function readRaw(device: GPUDevice, srcs: { b: GPUBuffer; bytes: number }[], enc: GPUCommandEncoder): Promise<ArrayBuffer[]> {
  const total = srcs.reduce((s, x) => s + x.bytes, 0);
  const size = Math.max(16, Math.ceil(total / 4) * 4);
  const rb = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  let off = 0;
  for (const s of srcs) {
    if (s.bytes % 4 !== 0) throw new Error('readRaw: size must be a multiple of 4');
    if (s.bytes > 0) enc.copyBufferToBuffer(s.b, 0, rb, off, s.bytes);
    off += s.bytes;
  }
  device.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ, 0, size);
  const all = rb.getMappedRange(0, size).slice(0);
  rb.unmap();
  rb.destroy();
  const out: ArrayBuffer[] = [];
  off = 0;
  for (const s of srcs) {
    out.push(all.slice(off, off + s.bytes));
    off += s.bytes;
  }
  return out;
}

async function readBuffers(device: GPUDevice, srcs: { b: GPUBuffer; n: number }[], enc: GPUCommandEncoder): Promise<Float32Array[]> {
  const raw = await readRaw(device, srcs.map((s) => ({ b: s.b, bytes: s.n * F32 })), enc);
  return raw.map((r) => new Float32Array(r));
}

function encodeRun(ctx: GpuContext, ops: Dispatch[], T: number, pos0: number, step: StepUniform): GPUCommandEncoder {
  const bg = step.write([{ T, pos0 }]);
  const enc = ctx.device.createCommandEncoder();
  const pass = enc.beginComputePass();
  encodeDispatches(pass, ops, bg, 0, T, pos0);
  pass.end();
  return enc;
}

async function run(ctx: GpuContext, ops: Dispatch[], T: number, pos0: number, outs: { b: GPUBuffer; n: number }[], step: StepUniform): Promise<Float32Array[]> {
  return readBuffers(ctx.device, outs, encodeRun(ctx, ops, T, pos0, step));
}

/** out[t, r] = sum_c W[r, c] x[t, c] using the executor's matmul pipelines. */
async function gpuMatmulImpl(ctx: GpuContext, t: WeightTensor | WeightTensor[], x: Float32Array, T: number, opts: { maxBindingBytes?: number; accumulateInto?: Float32Array } = {}): Promise<Float32Array> {
  const device = ctx.device;
  const ts = Array.isArray(t) ? t : [t];
  const m = uploadMatrix(device, 'op.matmul', ts, opts.maxBindingBytes);
  const xb = buf(device, x);
  const yb = opts.accumulateInto ? buf(device, opts.accumulateInto) : buf(device, T * m.rows);
  const arena = new ParamArena();
  const plan = planMatmul(device, arena, m, { x: xb, y: yb, outStride: m.rows, accumulate: !!opts.accumulateInto });
  arena.finalize(device, 'op.params');
  const step = new StepUniform(device, 'op.step');
  try {
    const [y] = await run(ctx, plan(), T, 0, [{ b: yb, n: T * m.rows }], step);
    return y;
  } finally {
    destroyMatrix(m);
    [xb, yb].forEach((b) => b.destroy());
    arena.destroy();
    step.destroy();
  }
}

/** Row RMSNorm of `rows` rows of length n. */
async function gpuRmsnormImpl(ctx: GpuContext, x: Float32Array, rows: number, n: number, w: Float32Array, eps: number): Promise<Float32Array> {
  const device = ctx.device;
  const xb = buf(device, x);
  const yb = buf(device, rows * n);
  const wb = buf(device, w);
  const arena = new ParamArena();
  const slot = arena.add(packParams([n / 4, { f: eps }, 0, 0]));
  arena.finalize(device, 'op.params');
  const step = new StepUniform(device, 'op.step');
  const op: Dispatch = {
    label: 'op.rmsnorm',
    pipelines: [rmsnormPipeline(device)],
    bindGroup: device.createBindGroup({
      layout: deviceKernels(device).layouts.rmsnorm,
      entries: [
        { binding: 0, resource: arena.binding(slot) },
        { binding: 1, resource: { buffer: xb } },
        { binding: 2, resource: { buffer: yb } },
        { binding: 3, resource: { buffer: wb } },
      ],
    }),
    workgroups: (T) => [T, 1, 1],
  };
  try {
    const [y] = await run(ctx, [op], rows, 0, [{ b: yb, n: rows * n }], step);
    return y;
  } finally {
    [xb, yb, wb].forEach((b) => b.destroy());
    arena.destroy();
    step.destroy();
  }
}

export interface QkvPostArgs {
  /** [T, (nH + 2 nKv) * hd] */
  qkv: Float32Array;
  T: number;
  pos0: number;
  nH: number;
  nKv: number;
  hd: number;
  maxSeq: number;
  rope: RopeTable;
  style: 'neox' | 'normal';
  /** rotated dims (partial rotary); default hd. `rope` must be built for this many dims. */
  rotDim?: number;
  /** [q_norm(hd) | k_norm(hd)] or null (no QK-norm) */
  qkNorm: Float32Array | null;
  eps: number;
  /** existing caches [maxSeq, nKv, hd] (rounded to f16 on upload) */
  kc: Float32Array;
  vc: Float32Array;
}

export interface QkvPostResult {
  /** [T, nH*hd] f32 */
  q: Float32Array;
  /** updated caches [maxSeq, nKv, hd], f16 values widened to f32 */
  kc: Float32Array;
  vc: Float32Array;
  /** the same caches as raw f16 bits, exactly as the kernel stored them */
  kcBits: Uint16Array;
  vcBits: Uint16Array;
}

/** QK-norm + RoPE + f16 KV write. Returns q [T, nH*hd] and the updated caches. */
async function gpuQkvPostImpl(ctx: GpuContext, a: QkvPostArgs): Promise<QkvPostResult> {
  const device = ctx.device;
  const half = a.hd / 2;
  const rh = (a.rotDim ?? a.hd) / 2;
  if (a.rope.half !== rh) throw new Error(`qkv-post: rope table half ${a.rope.half} != rotDim/2 ${rh}`);
  const ropeData = new Float32Array(2 * a.maxSeq * rh);
  ropeData.set(a.rope.cos.subarray(0, a.maxSeq * rh), 0);
  ropeData.set(a.rope.sin.subarray(0, a.maxSeq * rh), a.maxSeq * rh);
  const stride = (a.nH + 2 * a.nKv) * a.hd;
  const inb = buf(device, a.qkv);
  const qb = buf(device, a.T * a.nH * a.hd);
  const kb = kvBuf(device, a.kc);
  const vb = kvBuf(device, a.vc);
  const rb = buf(device, ropeData);
  const nb = buf(device, a.qkNorm ?? new Float32Array(2 * a.hd));
  const arena = new ParamArena();
  const slot = arena.add(packParams([a.nH, a.nKv, a.hd, half, stride, a.maxSeq, a.qkNorm ? 1 : 0, a.style === 'neox' ? 1 : 0, { f: a.eps }, rh, 0, 0]));
  arena.finalize(device, 'op.params');
  const step = new StepUniform(device, 'op.step');
  const op: Dispatch = {
    label: 'op.qkv',
    pipelines: [qkvPipeline(device)],
    bindGroup: device.createBindGroup({
      layout: deviceKernels(device).layouts.qkv,
      entries: [
        { binding: 0, resource: arena.binding(slot) },
        { binding: 1, resource: { buffer: inb } },
        { binding: 2, resource: { buffer: qb } },
        { binding: 3, resource: { buffer: kb } },
        { binding: 4, resource: { buffer: vb } },
        { binding: 5, resource: { buffer: rb } },
        { binding: 6, resource: { buffer: nb } },
      ],
    }),
    workgroups: (T) => [a.nH + 2 * a.nKv, T, 1],
  };
  try {
    const [q, k, v] = await readRaw(device, [
      { b: qb, bytes: a.T * a.nH * a.hd * F32 },
      { b: kb, bytes: a.kc.length * 2 },
      { b: vb, bytes: a.vc.length * 2 },
    ], encodeRun(ctx, [op], a.T, a.pos0, step));
    const kcBits = new Uint16Array(k);
    const vcBits = new Uint16Array(v);
    const widen = (bits: Uint16Array) => Float32Array.from(bits, (h) => F16_TABLE[h]);
    return { q: new Float32Array(q), kc: widen(kcBits), vc: widen(vcBits), kcBits, vcBits };
  } finally {
    [inb, qb, kb, vb, rb, nb].forEach((b) => b.destroy());
    arena.destroy();
    step.destroy();
  }
}

/** Causal GQA attention; caches (f32 values, rounded to f16 on upload) hold positions 0 .. pos0+T-1. Returns [T, nH*hd]. */
async function gpuAttentionImpl(ctx: GpuContext, q: Float32Array, T: number, nH: number, nKv: number, hd: number, kc: Float32Array, vc: Float32Array, pos0: number, maxSeq = pos0 + T): Promise<Float32Array> {
  const device = ctx.device;
  const shape = { nH, nKv, hd, maxSeq };
  const qb = buf(device, q);
  const kb = kvBuf(device, kc);
  const vb = kvBuf(device, vc);
  const ob = buf(device, T * nH * hd);
  const pb = buf(device, attnScratchBytes(shape, T) / F32);
  const arena = new ParamArena();
  const plan = planAttention(device, arena, shape, { q: qb, kc: kb, vc: vb, part: pb, out: ob }, 'op');
  arena.finalize(device, 'op.params');
  const step = new StepUniform(device, 'op.step');
  try {
    const [o] = await run(ctx, plan(), T, pos0, [{ b: ob, n: T * nH * hd }], step);
    return o;
  } finally {
    [qb, kb, vb, ob, pb].forEach((b) => b.destroy());
    arena.destroy();
    step.destroy();
  }
}

/** silu(g) * u for T rows of I values (g, u are [T, I]). */
async function gpuSiluMulImpl(ctx: GpuContext, g: Float32Array, u: Float32Array, T: number, I: number): Promise<Float32Array> {
  const device = ctx.device;
  const gu = new Float32Array(T * 2 * I);
  for (let t = 0; t < T; t++) {
    gu.set(g.subarray(t * I, (t + 1) * I), t * 2 * I);
    gu.set(u.subarray(t * I, (t + 1) * I), t * 2 * I + I);
  }
  const gb = buf(device, gu);
  const ab = buf(device, T * I);
  const arena = new ParamArena();
  const FOLD = 32768;
  const slot = arena.add(packParams([I / 4, FOLD, 0, 0]));
  arena.finalize(device, 'op.params');
  const step = new StepUniform(device, 'op.step');
  const op: Dispatch = {
    label: 'op.silu',
    pipelines: [siluPipeline(device)],
    bindGroup: device.createBindGroup({
      layout: deviceKernels(device).layouts.silu,
      entries: [
        { binding: 0, resource: arena.binding(slot) },
        { binding: 1, resource: { buffer: gb } },
        { binding: 2, resource: { buffer: ab } },
      ],
    }),
    workgroups: (TT) => {
      const n = Math.ceil((TT * I) / 4 / EW_WG);
      return n <= 65535 ? [n, 1, 1] : [FOLD, Math.ceil(n / FOLD), 1];
    },
  };
  try {
    const [a] = await run(ctx, [op], T, 0, [{ b: ab, n: T * I }], step);
    return a;
  } finally {
    [gb, ab].forEach((b) => b.destroy());
    arena.destroy();
    step.destroy();
  }
}

/** Decode 16-bit floats (`mode` 'f16' | 'bf16') with the matmul's WGSL helpers. `bits.length` % 4 == 0. */
async function gpuDecodeHalfImpl(ctx: GpuContext, bits: Uint16Array, mode: 'f16' | 'bf16'): Promise<Float32Array> {
  const device = ctx.device;
  if (bits.length % 4 !== 0) throw new Error('gpuDecodeHalf: length must be a multiple of 4');
  const inb = device.createBuffer({ size: bits.byteLength, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
  new Uint16Array(inb.getMappedRange()).set(bits);
  inb.unmap();
  const outb = buf(device, bits.length);
  const mb = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM, mappedAtCreation: true });
  new Uint32Array(mb.getMappedRange())[0] = mode === 'f16' ? 0 : 1;
  mb.unmap();
  const module = device.createShaderModule({ code: F16_DECODE_WGSL });
  const pipe = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const bg = device.createBindGroup({
    layout: pipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: inb } },
      { binding: 1, resource: { buffer: outb } },
      { binding: 2, resource: { buffer: mb } },
    ],
  });
  const n = bits.length / 4;
  const groups = Math.ceil(n / 64);
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipe);
  pass.setBindGroup(0, bg);
  pass.dispatchWorkgroups(Math.min(groups, 65535), Math.ceil(groups / 65535));
  pass.end();
  try {
    const [o] = await readBuffers(device, [{ b: outb, n: bits.length }], enc);
    return o;
  } finally {
    [inb, outb, mb].forEach((b) => b.destroy());
  }
}

/** Every runner executes inside validation/OOM error scopes so WGSL or binding errors throw. */
function scoped<A extends unknown[], R>(name: string, fn: (ctx: GpuContext, ...a: A) => Promise<R>): (ctx: GpuContext, ...a: A) => Promise<R> {
  return (ctx, ...a) => withErrorScopes(ctx.device, name, () => fn(ctx, ...a));
}

/** out[t, r] = sum_c W[r, c] x[t, c] using the executor's matmul pipelines (optionally Y += ...). */
export const gpuMatmul = scoped('gpuMatmul', gpuMatmulImpl);
/** Row RMSNorm of `rows` rows of length n. */
export const gpuRmsnorm = scoped('gpuRmsnorm', gpuRmsnormImpl);
/** QK-norm + RoPE + f16 KV write. Returns q, the updated caches (widened to f32) and their raw f16 bits. */
export const gpuQkvPost = scoped('gpuQkvPost', gpuQkvPostImpl);
/** Causal GQA attention (split-K, 2 passes) over the f16 cache; caches (f32, rounded to f16 on upload) hold positions 0 .. pos0+T-1. */
export const gpuAttention = scoped('gpuAttention', gpuAttentionImpl);
/** silu(g) * u for T rows of I values. */
export const gpuSiluMul = scoped('gpuSiluMul', gpuSiluMulImpl);
/** Decode 16-bit floats ('f16' | 'bf16') with the matmul's WGSL helpers. */
export const gpuDecodeHalf = scoped('gpuDecodeHalf', gpuDecodeHalfImpl);
