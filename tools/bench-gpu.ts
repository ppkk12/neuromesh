/**
 * WebGPU decode / prefill benchmark with Qwen3-0.6B layer dimensions
 * (hidden 1024, intermediate 3072, 16 heads, 8 KV heads, headDim 128, vocab 151936, QK-norm).
 *
 * Weights are real tensors filled with random normals (fast mulberry32 generator, quantized with the
 * same GGUF-compatible encoders as everything else); the GPU runs the real kernels. Timings are wall
 * clock per forward() call, i.e. including writeBuffer + submit + mapAsync readback, which is what a
 * pipeline stage pays per token.
 *
 * Method: decode latency is measured for executors holding 1 and N layers; the slope
 * (t_N - t_1)/(N - 1) is the per-layer cost and the intercept is the fixed per-call overhead.
 *
 * Usage: npx tsx tools/bench-gpu.ts [--layers 4] [--ctx 128] [--iters 40] [--dtypes q8_0,q4_0] [--no-head] [--no-micro] [--micro-only]
 *        [--tune '{"lanes":32,"decode":{"rg":2,"rpt":4,"tt":1},"prefill":{"rg":2,"rpt":4,"tt":4}}']
 */
import { getGpuContext, type GpuContext } from '../src/gpu/device.js';
import { destroyMatrix, planMatmul, uploadMatrix } from '../src/gpu/matrix.js';
import { encodeDispatches, ParamArena, StepUniform } from '../src/gpu/pipelines.js';
import { attnScratchBytes, planAttention } from '../src/gpu/attention.js';
import { GpuHeadExecutor, GpuLayerExecutor } from '../src/gpu/executor.js';
import { layerTensorNames, expectedShape, TensorNames, type ModelConfig, type WeightDType } from '../src/model/config.js';
import { encodeTensor, f32ToF16, quantizeQ8_0, rowBytes, tensorBytes } from '../src/model/quant.js';
import type { ModelWeights, WeightTensor } from '../src/model/weights.js';
import { MATMUL_TUNING, setMatmulTuning } from '../src/gpu/shaders/matmul.js';

function arg(name: string, def: string): string {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : def;
}
const flag = (name: string) => process.argv.includes(`--${name}`);

const NLAYERS = Number(arg('layers', '4'));
const CTX = Number(arg('ctx', '128'));
const ITERS = Number(arg('iters', '40'));
const DTYPES = arg('dtypes', 'q8_0,q4_0').split(',') as WeightDType[];

const QWEN3_06B: ModelConfig = {
  arch: 'qwen3',
  vocabSize: 151936,
  hiddenSize: 1024,
  intermediateSize: 3072,
  numLayers: NLAYERS,
  numHeads: 16,
  numKvHeads: 8,
  headDim: 128,
  rmsNormEps: 1e-6,
  ropeTheta: 1_000_000,
  ropeStyle: 'neox',
  qkNorm: true,
  tieWordEmbeddings: true,
  maxPositionEmbeddings: 40960,
  eosTokenIds: [151645],
};

let seed = 0x1234567;
function u(): number {
  seed = (seed + 0x6d2b79f5) >>> 0;
  let t = seed;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return (((t ^ (t >>> 14)) >>> 0) + 0.5) / 4294967296;
}
function randn(n: number, std: number): Float32Array<ArrayBuffer> {
  const a = new Float32Array(n);
  for (let i = 0; i < n; i += 2) {
    const r = Math.sqrt(-2 * Math.log(u())) * std;
    const th = 2 * Math.PI * u();
    a[i] = r * Math.cos(th);
    if (i + 1 < n) a[i + 1] = r * Math.sin(th);
  }
  return a;
}

function makeLayers(cfg: ModelConfig, dtype: WeightDType): ModelWeights {
  const tensors = new Map<string, WeightTensor>();
  for (let i = 0; i < cfg.numLayers; i++) {
    for (const name of layerTensorNames(cfg, i)) {
      const shape = expectedShape(cfg, name);
      if (shape.length === 1) {
        const v = randn(shape[0], 0.1).map((x) => 1 + x);
        tensors.set(name, { name, dtype: 'f32', shape, data: new Uint8Array(v.buffer) });
      } else {
        const [r, c] = shape;
        tensors.set(name, { name, dtype, shape, data: encodeTensor(randn(r * c, 1 / Math.sqrt(c)), r, c, dtype) });
      }
    }
  }
  return { config: cfg, tensors };
}

/** 151936 x 1024 q8_0 embedding (tied LM head), quantized in row chunks to keep memory low. */
function makeHead(cfg: ModelConfig): ModelWeights {
  const V = cfg.vocabSize;
  const H = cfg.hiddenSize;
  const data = new Uint8Array(tensorBytes('q8_0', [V, H]));
  const rb = rowBytes('q8_0', H);
  const CH = 4096;
  for (let r = 0; r < V; r += CH) {
    const n = Math.min(CH, V - r);
    quantizeQ8_0(randn(n * H, 1), data.subarray(r * rb, (r + n) * rb));
  }
  const norm = randn(H, 0.1).map((x) => 1 + x);
  const tensors = new Map<string, WeightTensor>([
    [TensorNames.embed, { name: TensorNames.embed, dtype: 'q8_0', shape: [V, H], data }],
    [TensorNames.finalNorm, { name: TensorNames.finalNorm, dtype: 'f32', shape: [H], data: new Uint8Array(norm.buffer) }],
  ]);
  return { config: cfg, tensors };
}

function median(a: number[]): number {
  const s = [...a].sort((x, y) => x - y);
  return s[Math.floor(s.length / 2)];
}

async function decodeLatency(ex: GpuLayerExecutor, H: number): Promise<number> {
  const prompt = randn(CTX * H, 1);
  await ex.forward(prompt, CTX, 0);
  const x = randn(H, 1);
  const times: number[] = [];
  for (let i = 0; i < ITERS; i++) {
    const t0 = performance.now();
    await ex.forward(x, 1, CTX); // same position every time (implicit rollback): constant context length
    times.push(performance.now() - t0);
  }
  return median(times);
}

async function prefillTime(ex: GpuLayerExecutor, H: number, n: number): Promise<number> {
  const x = randn(n * H, 1);
  await ex.forward(x, n, 0); // warm-up
  const times: number[] = [];
  for (let i = 0; i < 5; i++) {
    const t0 = performance.now();
    await ex.forward(x, n, 0);
    times.push(performance.now() - t0);
  }
  return median(times);
}

/**
 * GPU-throughput microbench of one matmul shape: REPS back-to-back dispatches in a single submit
 * (amortizes submit/readback), reported as µs per dispatch and weight GB/s.
 */
async function matmulMicro(ctx: GpuContext, dtype: WeightDType, rows: number, cols: number, T: number): Promise<string> {
  const device = ctx.device;
  const t: WeightTensor = { name: 'w', dtype, shape: [rows, cols], data: encodeTensor(randn(rows * cols, 1 / Math.sqrt(cols)), rows, cols, dtype) };
  const m = uploadMatrix(device, 'micro', [t]);
  const xb = device.createBuffer({ size: T * cols * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(xb, 0, randn(T * cols, 1));
  const yb = device.createBuffer({ size: T * rows * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const arena = new ParamArena();
  const plan = planMatmul(device, arena, m, { x: xb, y: yb, outStride: rows });
  arena.finalize(device, 'micro.params');
  const ops = plan();
  const step = new StepUniform(device, 'micro.step');
  const REPS = 50;
  const runOnce = async () => {
    const bg = step.write([{ T, pos0: 0 }]);
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    for (let i = 0; i < REPS; i++) encodeDispatches(pass, ops, bg, 0, T);
    pass.end();
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
  };
  await runOnce();
  const times: number[] = [];
  for (let i = 0; i < 5; i++) {
    const t0 = performance.now();
    await runOnce();
    times.push(performance.now() - t0);
  }
  const us = (median(times) / REPS) * 1e3;
  destroyMatrix(m);
  xb.destroy();
  yb.destroy();
  arena.destroy();
  step.destroy();
  return `${dtype} ${rows}x${cols} T=${T}: ${us.toFixed(1)} us/dispatch, ${(m.bytes / (us * 1e-6) / 1e9).toFixed(1)} GB/s weights`;
}

/** GPU-throughput microbench of the attention kernel (f16 KV cache) for T tokens at context `n`. */
async function attentionMicro(ctx: GpuContext, n: number, T: number): Promise<string> {
  const device = ctx.device;
  const { nH, nKv, hd } = { nH: 16, nKv: 8, hd: 128 };
  const mk = (len: number) => {
    const b = device.createBuffer({ size: len * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(b, 0, randn(len, 1));
    return b;
  };
  // f16 KV cache: packed half pairs, 2 bytes per element
  const mkKv = (len: number) => {
    const b = device.createBuffer({ size: len * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(b, 0, Uint16Array.from(randn(len, 1), f32ToF16));
    return b;
  };
  const qb = mk(T * nH * hd);
  const kb = mkKv(n * nKv * hd);
  const vb = mkKv(n * nKv * hd);
  const ob = mk(T * nH * hd);
  const pb = device.createBuffer({ size: attnScratchBytes({ nH, nKv, hd, maxSeq: n }, T), usage: GPUBufferUsage.STORAGE });
  const arena = new ParamArena();
  const plan = planAttention(device, arena, { nH, nKv, hd, maxSeq: n }, { q: qb, kc: kb, vc: vb, part: pb, out: ob }, 'attn');
  arena.finalize(device, 'attn.params');
  const ops = plan();
  const step = new StepUniform(device, 'attn.step');
  const REPS = 50;
  const runOnce = async () => {
    const bg = step.write([{ T, pos0: n - T }]);
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    for (let i = 0; i < REPS; i++) encodeDispatches(pass, ops, bg, 0, T, n - T);
    pass.end();
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
  };
  await runOnce();
  const times: number[] = [];
  for (let i = 0; i < 5; i++) {
    const t0 = performance.now();
    await runOnce();
    times.push(performance.now() - t0);
  }
  [qb, kb, vb, ob, pb].forEach((b) => b.destroy());
  arena.destroy();
  step.destroy();
  return `attention ctx=${n} T=${T} (16/8 heads, hd 128): ${((median(times) / REPS) * 1e3).toFixed(1)} us/dispatch`;
}

async function main(): Promise<void> {
  const ctx = await getGpuContext();
  const cfg = QWEN3_06B;
  const H = cfg.hiddenSize;
  console.log(`adapter: ${JSON.stringify(ctx.adapterInfo)} runtime=${ctx.runtime}`);
  const tune = arg('tune', '');
  if (tune) setMatmulTuning(JSON.parse(tune));
  console.log(`matmul tuning: ${JSON.stringify(MATMUL_TUNING)}`);
  console.log(`dims: hidden ${H}, inter ${cfg.intermediateSize}, heads ${cfg.numHeads}/${cfg.numKvHeads}, hd ${cfg.headDim}; context ${CTX}; ${ITERS} iters\n`);
  if (!flag('no-micro')) {
    console.log('matmul microbench (GPU only, 50 dispatches per submit):');
    for (const dtype of DTYPES) {
      for (const [r, c] of [
        [4096, 1024],
        [6144, 1024],
        [1024, 3072],
      ]) {
        for (const T of arg('micro-t', '1,8,64').split(',').map(Number)) console.log('  ' + (await matmulMicro(ctx, dtype, r, c, T)));
      }
    }
    for (const n of arg("attn-ctx", "128,512,2048").split(",").map(Number)) console.log('  ' + (await attentionMicro(ctx, n, 1)));
    console.log('  ' + (await attentionMicro(ctx, 512, 8)));
    console.log('');
    if (flag('micro-only')) {
      ctx.device.destroy();
      process.exit(0);
    }
  }
  for (const dtype of DTYPES) {
    const tg = performance.now();
    const w = makeLayers(cfg, dtype);
    const genMs = performance.now() - tg;
    const one = await GpuLayerExecutor.create(ctx, w, { start: 0, end: 1 }, CTX + 64);
    const many = await GpuLayerExecutor.create(ctx, w, { start: 0, end: NLAYERS }, CTX + 64);
    const t1 = await decodeLatency(one, H);
    const tN = await decodeLatency(many, H);
    const perLayer = (tN - t1) / (NLAYERS - 1);
    const overhead = t1 - perLayer;
    const gbps = one.weightBytes / (perLayer * 1e-3) / 1e9;
    const p128 = await prefillTime(many, H, 128);
    console.log(`[${dtype}] weights/layer ${(one.weightBytes / 1e6).toFixed(2)} MB (gen ${genMs.toFixed(0)} ms)`);
    console.log(`  decode: 1 layer ${t1.toFixed(3)} ms, ${NLAYERS} layers ${tN.toFixed(3)} ms -> ${perLayer.toFixed(3)} ms/layer/token, fixed overhead ${overhead.toFixed(3)} ms/call, effective weight bandwidth ${gbps.toFixed(1)} GB/s`);
    console.log(`  28-layer Qwen3-0.6B estimate (layers only): ${(overhead + 28 * perLayer).toFixed(2)} ms/token`);
    console.log(`  prefill 128 tokens x ${NLAYERS} layers: ${p128.toFixed(1)} ms -> ${((128 * NLAYERS) / (p128 / 1e3)).toFixed(0)} token-layers/s, ${(p128 / NLAYERS).toFixed(2)} ms/layer per 128 tokens\n`);
    one.dispose();
    many.dispose();
  }
  if (!flag('no-head')) {
    const th = performance.now();
    const hw = makeHead(cfg);
    console.log(`LM head 151936 x 1024 q8_0 (${(hw.tensors.get('embed')!.data.byteLength / 1e6).toFixed(1)} MB) generated in ${(performance.now() - th).toFixed(0)} ms`);
    const head = await GpuHeadExecutor.create(ctx, hw);
    const x = randn(H, 1);
    await head.logits(x, 1);
    const times: number[] = [];
    for (let i = 0; i < ITERS; i++) {
      const t0 = performance.now();
      await head.logits(x, 1);
      times.push(performance.now() - t0);
    }
    const tHead = median(times);
    console.log(`  head (final norm + LM head + 607 KB logits readback): ${tHead.toFixed(3)} ms/token, ${(head.weightBytes / (tHead * 1e-3) / 1e9).toFixed(1)} GB/s effective`);
    const x4 = randn(4 * H, 1);
    await head.logits(x4, 4);
    const t4: number[] = [];
    for (let i = 0; i < 10; i++) {
      const t0 = performance.now();
      await head.logits(x4, 4);
      t4.push(performance.now() - t0);
    }
    console.log(`  head for 4 tokens (speculative verify batch): ${median(t4).toFixed(3)} ms`);
    head.dispose();
  }
  ctx.device.destroy();
  process.exit(0);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
