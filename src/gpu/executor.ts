/**
 * WebGPU executors — same semantics and math as src/cpu/executor.ts (see its header for the layer formula).
 *
 * Per layer, one compute pass records 10 dispatches (fewer buffers, no host round trips):
 *   1 rmsnorm(x, attn_norm)            -> h
 *   2 matmul [q;k;v] (fused when dtypes match)           h -> qkv
 *   3 qkv-post: QK-norm + RoPE(table) + f16 KV write     qkv -> q, Kc[pos], Vc[pos]
 *   4 attention, 2 dispatches (split-K over 256-key segments + ordered combine)  q, Kc, Vc -> a
 *   5 matmul o with residual accumulate                  x += a Wo^T
 *   6 rmsnorm(x, ffn_norm)             -> h
 *   7 matmul [gate;up] (fused)                           h -> gu
 *   8 silu(gate) * up                                    gu -> act
 *   9 matmul down with residual accumulate               x += act Wd^T
 *
 * Other layer kinds (same math as the CPU reference, see shaders/moe.ts and shaders/deltanet.ts):
 *   - full attention with cfg.attnOutputGate: + matmul h Wq_gate^T and a *= sigmoid(gate) before the o matmul;
 *   - gated_delta_net mixer (src/gpu/deltanet.ts): proj matmul, conv+silu, history update, l2norm, sequential
 *     recurrence (one workgroup per v-head), output norm * silu(z), out matmul with residual. State = one f32 buffer
 *     per layer (S, then conv history); a forward() of <= ROLLBACK_WINDOW tokens also writes the state before every
 *     token into a snapshot buffer, so truncate(len) restores any len inside the last forward (else
 *     NonRestorableError, like the CPU executor). No KV cache on those layers;
 *   - MoE FFN (src/gpu/moe.ts): router matmul, top-k kernel, gathered gate/up/down matvecs (rows of the selected
 *     expert per (token, slot)), shared expert through the regular matmul path, ordered weighted combine + residual.
 *   Every kernel stays batch invariant (token t depends only on token t's inputs and the state before it).
 *
 * Looped models (cfg.loop, Nanbeige4.3): logical layer l uses the weights of physical layer l % P (uploaded ONCE per executor, shared
 * by every logical layer of the stage that uses it: norms, qk-norm, qkv/o and gate-up/down matrices) with its own KV cache;
 * after a logical layer where endsLoop() two extra dispatches apply the loop norm to the residual stream
 * (rmsnorm(x, loop_norm) -> h, then h -> x copy; the rmsnorm kernel is not in place).
 *
 * Qwen4 (cfg.hyper / cfg.ple, src/gpu/hyper.ts): the stage input/output is the residual stream [T, c·H]; every block
 * is wrapped by a hyper-connection mix (replacing the pre-norm) and an injection, and the PLE layer adds the n-gram
 * embedding (rows looked up on the host from the token ids given by setTokenIds) before its attention mix.
 *
 * forward(): one command encoder, one submit, one readback. Prefill longer than the chunk size
 * (default 128 tokens) is processed chunk by chunk inside the same submit — chunk c runs all layers
 * and attends to the KV entries earlier chunks wrote. Every chunk has its own Step uniform slot
 * (dynamic offset), so no parameter is overwritten within a submit. Because every kernel is batch
 * invariant (see shaders/matmul.ts, shaders/attention.ts) chunking does not change any bit.
 *
 * Pipelines, buffers and bind groups are created once in create(); forward() only writes the input,
 * the Step slots and encodes. Calls are serialized internally (a stage is a sequential resource).
 * The KV cache is f16 [maxSeq, nKv, hd] per layer (K and V each maxSeq·nKv·hd·2 bytes, see
 * kvCacheBytes), stored as packed u32 half pairs so no `shader-f16` feature is needed; values are
 * rounded RNE after QK-norm + RoPE and attention reads them back for every key (same semantics as
 * src/cpu/executor.ts). exportKV widens the halves to f32 (exact); importKV rounds with f32ToF16
 * (exact for exportKV output), so the 'f16' KV wire codec is lossless.
 */
import { TensorNames, deltaNetConvDim, endsLoop, physicalLayer, ropeDimOf, isMoeLayer, layerKind, residualWidth, type ModelConfig } from '../model/config.js';
import { ngramEmbeddings, type NgramTable } from '../model/ngram.js';
import { planHyper, planPle, type HyperBuffers } from './hyper.js';
import { ropeTable } from '../model/rope.js';
import { checkLayers, f32Vector, getTensor, lmHeadTensor, type ModelWeights } from '../model/weights.js';
import { kvCacheBytes, NonRestorableError, ROLLBACK_WINDOW, type CapturedLayers, type HeadExecutor, type KvSnapshot, type LayerExecutor, type LayerRange } from '../core/executor.js';
import { F16_TABLE, f32ToF16 } from '../model/quant.js';
import { withErrorScopes, type GpuContext } from './device.js';
import type { PhysWeightCache } from '../core/phys-cache.js';
import { destroyMatrix, planMatmul, uploadMatrix, type GpuMatrix } from './matrix.js';
import { attnScratchBytes, planAttention } from './attention.js';
import { dnProjStride, planDeltaNet } from './deltanet.js';
import { planMoe, SILU_FOLD, type MoeBuffers } from './moe.js';
import {
  deviceKernels,
  encodeDispatches,
  copyPipeline,
  gateMulPipeline,
  packParams,
  ParamArena,
  qkvPipeline,
  rmsnormPipeline,
  siluPipeline,
  StepUniform,
  type Dispatch,
} from './pipelines.js';
import { EW_WG } from './shaders/elementwise.js';

export interface GpuExecutorOptions {
  /** Max tokens per internal chunk (activation buffers are sized for this). Layer default 128, head default 16. */
  chunk?: number;
  /** Override the max bytes per weight buffer binding (testing the row-split path). */
  maxBindingBytes?: number;
  /**
   * Looped models: share the physical layers' GPU weights with the other executors given the same cache (ref-counted; a
   * physical layer already in the cache is not uploaded again and is freed with its last holder). Same model + device only.
   */
  physCache?: PhysWeightCache;
  /**
   * Called once per physical layer right after its weights reached the GPU (the upload queue drained). The browser origin
   * uses it to drop the host copy of that layer at once, so host + GPU copies of the whole range never coexist.
   */
  onPhysicalUploaded?: (physicalLayer: number) => void;
  /**
   * Streaming load (src/model/shard-stream.ts): awaited before the weights of a physical layer are first read, so the
   * layer's shard may still be downloading when create() starts. The tensors are then checked layer by layer instead of
   * all up front.
   */
  awaitPhysical?: (physicalLayer: number) => Promise<void>;
}

const F32 = 4;
const F16 = 2;
/** token x layers per submission of a multi-token forward (see forwardLocked) */
const SUBMIT_TOKEN_LAYERS = 256;

function storage(device: GPUDevice, label: string, bytes: number, extra = 0): GPUBuffer {
  return device.createBuffer({ label, size: Math.max(16, Math.ceil(bytes / 16) * 16), usage: GPUBufferUsage.STORAGE | extra });
}

function storageInit(device: GPUDevice, label: string, data: Float32Array, extra = 0): GPUBuffer {
  const buf = device.createBuffer({ label, size: Math.max(16, Math.ceil(data.byteLength / 16) * 16), usage: GPUBufferUsage.STORAGE | extra, mappedAtCreation: true });
  new Float32Array(buf.getMappedRange(), 0, data.length).set(data);
  buf.unmap();
  return buf;
}

/** One profiled dispatch: its label and GPU time (timestamp-query). */
export interface OpTiming {
  label: string;
  ns: number;
}

/**
 * Profiling only (tools/profile.ts): run `ops` once with every dispatch in its own compute pass bracketed by
 * timestamps. Needs the 'timestamp-query' feature. The split into passes adds barriers, so the sum is an upper bound
 * of the batched time; the shares per kind of op are what it is for.
 */
async function timeOps(device: GPUDevice, ops: Dispatch[], stepBG: GPUBindGroup, T: number, pos0: number, whole = false): Promise<OpTiming[]> {
  if (!device.features.has('timestamp-query')) throw new Error('profiling needs the timestamp-query feature');
  if (whole) {
    // one pass as in forward(): the batched GPU time, plus the CPU time to encode it
    const qs = device.createQuerySet({ type: 'timestamp', count: 2 });
    const res = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const rb = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const t0 = performance.now();
    const enc = device.createCommandEncoder({ label: 'nm.profile.whole' });
    const pass = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } });
    encodeDispatches(pass, ops, stepBG, 0, T, pos0);
    pass.end();
    enc.resolveQuerySet(qs, 0, 2, res, 0);
    enc.copyBufferToBuffer(res, 0, rb, 0, 16);
    const cb = enc.finish();
    const encodeMs = performance.now() - t0;
    device.queue.submit([cb]);
    await rb.mapAsync(GPUMapMode.READ);
    const t = new BigUint64Array(rb.getMappedRange().slice(0));
    rb.unmap();
    qs.destroy();
    res.destroy();
    rb.destroy();
    return [{ label: 'whole.gpu', ns: Number(t[1] - t[0]) }, { label: 'whole.encode', ns: encodeMs * 1e6 }];
  }
  const n = ops.length;
  const qs = device.createQuerySet({ type: 'timestamp', count: 2 * n });
  const res = device.createBuffer({ size: 16 * n, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const rb = device.createBuffer({ size: 16 * n, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder({ label: 'nm.profile' });
  ops.forEach((op, i) => {
    const pass = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } });
    encodeDispatches(pass, [op], stepBG, 0, T, pos0);
    pass.end();
  });
  enc.resolveQuerySet(qs, 0, 2 * n, res, 0);
  enc.copyBufferToBuffer(res, 0, rb, 0, 16 * n);
  device.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const t = new BigUint64Array(rb.getMappedRange().slice(0));
  rb.unmap();
  qs.destroy();
  res.destroy();
  rb.destroy();
  return ops.map((op, i) => ({ label: op.label, ns: Number(t[2 * i + 1] - t[2 * i]) }));
}

/** Serializes async calls on one executor. */
class Mutex {
  private tail: Promise<unknown> = Promise.resolve();
  run<T>(fn: () => Promise<T>): Promise<T> {
    const r = this.tail.then(fn, fn);
    this.tail = r.catch(() => undefined);
    return r;
  }
}

/** Shared chunked-run plumbing: input staging, readback buffer, step slots. */
class ChunkIO {
  private inStage: GPUBuffer | null = null;
  private readBuf: GPUBuffer | null = null;
  readonly step: StepUniform;
  constructor(
    private readonly device: GPUDevice,
    private readonly label: string,
  ) {
    this.step = new StepUniform(device, `${label}.step`);
  }

  /** Staging buffer holding the whole input when it spans several chunks. */
  stage(data: Float32Array): GPUBuffer {
    const bytes = data.byteLength;
    if (!this.inStage || this.inStage.size < bytes) {
      this.inStage?.destroy();
      this.inStage = this.device.createBuffer({ label: `${this.label}.in`, size: Math.ceil(bytes / 16) * 16, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    }
    this.device.queue.writeBuffer(this.inStage, 0, data.buffer, data.byteOffset, bytes);
    return this.inStage;
  }

  readback(bytes: number): GPUBuffer {
    if (!this.readBuf || this.readBuf.size < bytes) {
      this.readBuf?.destroy();
      this.readBuf = this.device.createBuffer({ label: `${this.label}.read`, size: Math.ceil(bytes / 16) * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    }
    return this.readBuf;
  }

  async read(bytes: number): Promise<Float32Array> {
    return new Float32Array(await this.readRaw(bytes));
  }

  async readRaw(bytes: number): Promise<ArrayBuffer> {
    const rb = this.readBuf!;
    await rb.mapAsync(GPUMapMode.READ, 0, bytes);
    try {
      return rb.getMappedRange(0, bytes).slice(0);
    } finally {
      rb.unmap();
    }
  }

  destroy(): void {
    this.inStage?.destroy();
    this.readBuf?.destroy();
    this.step.destroy();
    this.inStage = this.readBuf = null;
  }
}

interface GpuLayer {
  ops: Dispatch[];
  /** f16 KV cache (full-attention layers only) */
  kc?: GPUBuffer;
  vc?: GPUBuffer;
  owned: GPUBuffer[];
  mats: GpuMatrix[];
  /** recurrent state + rollback snapshots (Gated DeltaNet layers only) */
  dn?: { state: GPUBuffer; snap: GPUBuffer; stateLen: number };
}

/** Weights of one physical layer, uploaded once and shared by all logical layers using it (looped models). */
interface PhysicalWeights {
  attnNorm?: GPUBuffer;
  ffnNorm?: GPUBuffer;
  qkNorm?: GPUBuffer;
  mQkv?: GpuMatrix;
  mO?: GpuMatrix;
  mGu?: GpuMatrix;
  mDown?: GpuMatrix;
  loopNorm?: GPUBuffer;
}

function freePhysical(pw: PhysicalWeights): void {
  for (const b of [pw.attnNorm, pw.ffnNorm, pw.qkNorm, pw.loopNorm]) b?.destroy();
  for (const m of [pw.mQkv, pw.mO, pw.mGu, pw.mDown]) if (m) destroyMatrix(m);
}

export class GpuLayerExecutor implements LayerExecutor {
  readonly range: LayerRange;
  readonly maxSeq: number;
  readonly chunk: number;
  /** GPU bytes held by weights (excl. KV cache and activations). */
  readonly weightBytes: number;
  /** physical layers whose weights this executor uploaded (looped models upload each once however many logical layers use it) */
  readonly uploadedPhysicalLayers: number[];
  private len = 0;
  private readonly cfg: ModelConfig;
  private readonly ctx: GpuContext;
  private readonly layers: GpuLayer[];
  private readonly shared: GPUBuffer[];
  /** stage input / output buffer [chunk, residualWidth] */
  private readonly xBuf: GPUBuffer;
  private readonly width: number;
  private readonly arena: ParamArena;
  private readonly io: ChunkIO;
  private readonly mutex = new Mutex();
  private readonly hasDn: boolean;
  /** n-gram layer: table, token ids per position (valid below idsLen), chunk embedding buffer and its staging */
  private readonly ple?: { table: NgramTable; ids: Int32Array; emb: GPUBuffer; dim: number };
  private idsLen = 0;
  private embStage: GPUBuffer | null = null;
  /** rollback window of the DeltaNet states: slot k holds the state at position snapPos0 + k, k < snapN */
  private snapPos0 = 0;
  private snapN = 0;
  private disposed = false;
  /** shared-weight cache and the physical layers this executor holds a reference to */
  private readonly physCache?: PhysWeightCache;
  private readonly physHeld: number[];

  private constructor(init: {
    physCache?: PhysWeightCache;
    physHeld: number[];
    ctx: GpuContext;
    cfg: ModelConfig;
    range: LayerRange;
    maxSeq: number;
    chunk: number;
    layers: GpuLayer[];
    shared: GPUBuffer[];
    xBuf: GPUBuffer;
    arena: ParamArena;
    weightBytes: number;
    uploaded: number[];
    ple?: { table: NgramTable; ids: Int32Array; emb: GPUBuffer; dim: number };
  }) {
    this.physCache = init.physCache;
    this.physHeld = init.physHeld;
    this.ctx = init.ctx;
    this.cfg = init.cfg;
    this.range = { ...init.range };
    this.maxSeq = init.maxSeq;
    this.chunk = init.chunk;
    this.layers = init.layers;
    this.shared = init.shared;
    this.xBuf = init.xBuf;
    this.arena = init.arena;
    this.weightBytes = init.weightBytes;
    this.uploadedPhysicalLayers = init.uploaded;
    this.hasDn = init.layers.some((L) => L.dn);
    this.width = residualWidth(init.cfg);
    this.ple = init.ple;
    this.io = new ChunkIO(init.ctx.device, `nm.L${init.range.start}-${init.range.end}`);
  }

  static async create(ctx: GpuContext, w: ModelWeights, range: LayerRange, maxSeq: number, opts: GpuExecutorOptions = {}): Promise<GpuLayerExecutor> {
    const device = ctx.device;
    const c = w.config;
    if (range.start < 0 || range.end > c.numLayers || range.start > range.end) throw new Error(`GpuLayerExecutor: bad range [${range.start}, ${range.end})`);
    if (!Number.isInteger(maxSeq) || maxSeq < 1) throw new Error(`GpuLayerExecutor: bad maxSeq ${maxSeq}`);
    const layerIdx: number[] = [];
    for (let li = range.start; li < range.end; li++) layerIdx.push(li);
    const isDn = (li: number) => layerKind(c, li) === 'gated_delta_net';
    const hasAttn = layerIdx.some((li) => !isDn(li));
    const hasDn = layerIdx.some(isDn);
    const hasMoe = layerIdx.some((li) => isMoeLayer(c, li));
    const hasDense = layerIdx.some((li) => !isMoeLayer(c, li));
    if (hasAttn && (c.headDim > 256 || c.headDim % 4 !== 0)) throw new Error(`GpuLayerExecutor: headDim ${c.headDim} unsupported`);
    // one binding = K (or V) of one layer: half of the per-layer f16 KV size (checked before any allocation)
    const kvBytes = kvCacheBytes(c, 1, maxSeq) / 2;
    if (hasAttn && kvBytes > ctx.limits.maxStorageBufferBindingSize)
      throw new Error(`f16 KV cache of ${kvBytes} B per layer (K or V) exceeds this device's storage binding limit (${ctx.limits.maxStorageBufferBindingSize} B): lower maxSeq`);
    if (!opts.awaitPhysical) checkLayers(w, range.start, range.end);
    const dn = c.deltaNet;
    const moe = c.moe;
    if (hasDn && !dn) throw new Error('GpuLayerExecutor: gated_delta_net layers need a deltaNet config');
    if (hasMoe && !moe) throw new Error('GpuLayerExecutor: MoE layers need a moe config');
    if (hasDn && dn!.headVDim > 256) throw new Error(`GpuLayerExecutor: deltaNet headVDim ${dn!.headVDim} unsupported`);
    const pc = c.loop ? opts.physCache : undefined;
    const held: number[] = [];
    const build = () => withErrorScopes(device, 'GpuLayerExecutor.create', async () => {
      const H = c.hiddenSize;
      const I = c.intermediateSize;
      const hd = c.headDim;
      const half = hd / 2;
      const nH = c.numHeads;
      const nKv = c.numKvHeads;
      const qd = nH * hd;
      const kvd = nKv * hd;
      const qkvStride = qd + 2 * kvd;
      const attnShape = { nH, nKv, hd, maxSeq };
      const limit = ctx.limits.maxStorageBufferBindingSize;
      const Ie = moe?.expertIntermediateSize ?? 0;
      const Is = moe?.sharedExpertIntermediateSize ?? 0;
      const kTop = moe?.numExpertsPerTok ?? 1;
      const nExp = moe?.numExperts ?? 0;
      const convDim = dn ? deltaNetConvDim(dn) : 0;
      const vd = dn ? dn.numVHeads * dn.headVDim : 0;
      const PS = dn ? dnProjStride(c) : 0;
      // chunk: default 128 tokens, capped so every per-chunk buffer fits one storage binding, the attention scratch
      // stays <= 64 MiB and every grid dimension stays <= 65535 (chunking never changes results)
      const hyper = c.hyper;
      const W = residualWidth(c);
      const nc = hyper?.count ?? 1;
      const pleHere = c.ple && c.ple.layer >= range.start && c.ple.layer < range.end ? c.ple : undefined;
      if (pleHere && !w.ngram) throw new Error(`layer ${pleHere.layer} needs the n-gram embedding table (package ngram)`);
      const E = pleHere?.embedDim ?? 0;
      const perTok = Math.max(
        W,
        E,
        hasAttn ? qkvStride : 0,
        hasDense ? 2 * I : 0,
        hasMoe ? Math.max(nExp, 2 * kTop * Ie, kTop * H, 2 * Is) : 0,
        hasDn ? Math.max(PS, convDim, vd) : 0,
        c.attnOutputGate && hasAttn ? qd : 0,
      ) * F32;
      const scratchCap = hasAttn ? Math.max(1, Math.floor((64 << 20) / attnScratchBytes(attnShape, 1))) : 65535;
      const gridCap = Math.min(hasMoe ? Math.floor(65535 / kTop) : 65535, hasDn ? Math.floor(65535 / dn!.numVHeads) : 65535);
      const CH = Math.max(1, Math.min(maxSeq, opts.chunk ?? 128, 65535, scratchCap, gridCap, Math.floor(limit / perTok)));
      const lbl = `nm.L${range.start}-${range.end}`;
      const dk = deviceKernels(device);

      // with hyper-connections ioBuf is the residual stream [CH, c·H] and xBuf the block output accumulator [CH, H]
      const ioBuf = storage(device, `${lbl}.io`, CH * W * F32, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
      const xBuf = hyper ? storage(device, `${lbl}.z`, CH * H * F32) : ioBuf;
      const hBuf = storage(device, `${lbl}.h`, CH * H * F32);
      const shared: GPUBuffer[] = hyper ? [ioBuf, xBuf, hBuf] : [ioBuf, hBuf];
      const mk = (name: string, bytes: number): GPUBuffer => {
        const b = storage(device, `${lbl}.${name}`, bytes);
        shared.push(b);
        return b;
      };
      const hcBufs: HyperBuffers | null = hyper
        ? { r: ioBuf, h: hBuf, z: xBuf, n: mk('hcn', CH * W * F32), m: mk('hcm', CH * W * F32), d: mk('hcd', CH * hyper.lowRank * F32), inj: mk('hcinj', CH * nc * F32) }
        : null;
      const embBuf = pleHere ? storage(device, `${lbl}.emb`, CH * E * F32, GPUBufferUsage.COPY_DST) : null;
      if (embBuf) shared.push(embBuf);
      const pleBufs = pleHere
        ? { r: ioBuf, emb: embBuf!, k: mk('plek', CH * W * F32), kn: mk('plekn', CH * W * F32), qn: hcBufs!.n, v: mk('plev', CH * W * F32), val: mk('pleval', CH * H * F32) }
        : null;
      const qkvBuf = hasAttn ? mk('qkv', CH * qkvStride * F32) : xBuf;
      const qBuf = hasAttn ? mk('q', CH * qd * F32) : xBuf;
      const aBuf = hasAttn ? mk('a', CH * qd * F32) : xBuf;
      const gtBuf = hasAttn && c.attnOutputGate ? mk('gate', CH * qd * F32) : xBuf;
      const partBuf = hasAttn ? mk('attnpart', attnScratchBytes(attnShape, CH)) : xBuf;
      const guRow = Math.max(hasDense ? 2 * I : 0, hasMoe && Is > 0 ? 2 * Is : 0);
      const actRow = Math.max(hasDense ? I : 0, hasMoe ? Is : 0);
      const guBuf = mk('gu', CH * Math.max(guRow, 4) * F32);
      const actBuf = mk('act', CH * Math.max(actRow, 4) * F32);
      let ropeBuf = xBuf;
      if (hasAttn) {
        const rt = ropeTable(c.ropeTheta, ropeDimOf(c), maxSeq);
        const ropeData = new Float32Array(2 * maxSeq * rt.half);
        ropeData.set(rt.cos, 0);
        ropeData.set(rt.sin, maxSeq * rt.half);
        ropeBuf = storageInit(device, `${lbl}.rope`, ropeData);
        shared.push(ropeBuf);
      }
      const moeBufs: MoeBuffers | null = hasMoe
        ? {
            x: xBuf,
            h: hBuf,
            rt: mk('rt', CH * nExp * F32),
            sel: mk('sel', 2 * CH * kTop * F32),
            egu: mk('egu', CH * kTop * 2 * Ie * F32),
            eact: mk('eact', CH * kTop * Ie * F32),
            contrib: mk('contrib', CH * kTop * H * F32),
            gu: guBuf,
            act: actBuf,
            sh: mk('sh', CH * H * F32),
          }
        : null;
      const dnBufs = hasDn
        ? { x: xBuf, h: hBuf, proj: mk('dnproj', CH * PS * F32), y: mk('dny', CH * convDim * F32), o: mk('dno', CH * vd * F32), on: mk('dnon', CH * vd * F32) }
        : null;

      const arena = new ParamArena();
      const normSlot = arena.add(packParams([H / 4, { f: c.rmsNormEps }, 0, 0]));
      const qkvSlot = arena.add(packParams([nH, nKv, hd, half, qkvStride, maxSeq, c.qkNorm ? 1 : 0, c.ropeStyle === 'neox' ? 1 : 0, { f: c.rmsNormEps }, ropeDimOf(c) / 2, 0, 0]));
      const siluSlot = arena.add(packParams([I / 4, SILU_FOLD, 0, 0]));
      const gateSlot = arena.add(packParams([qd, SILU_FOLD, 0, 0]));

      const n = TensorNames;
      let weightBytes = 0;
      const builders: (() => GpuLayer)[] = [];
      // looped models: weights are uploaded once per physical layer; the first logical layer using it owns (destroys) them
      const phys = new Map<number, PhysicalWeights>();
      const uploaded: number[] = [];
      const loopSlot = arena.add(packParams([H, SILU_FOLD, 0, 0]));
      for (let ll = range.start; ll < range.end; ll++) {
        const li = physicalLayer(c, ll); // tensor index (physical); ll is the logical layer (own KV cache, labels)
        const localReuse = phys.get(li);
        let pw = localReuse;
        let isNew = false;
        if (!pw) {
          const hit = pc?.acquire<PhysicalWeights>(li); // another executor already uploaded this physical layer
          if (pc) held.push(li);
          pw = hit ?? {};
          isNew = !hit;
          phys.set(li, pw);
          if (isNew) uploaded.push(li);
        }
        if (isNew && opts.awaitPhysical) {
          await opts.awaitPhysical(li);
          checkLayers(w, ll, ll + 1);
        }
        const reuse = !isNew; // this executor does not upload this physical layer
        const own = isNew && !pc; // (with a shared cache the cache entry, not this layer, frees what was uploaded)
        const attnNorm = hyper ? null : (pw.attnNorm ??= storageInit(device, `${lbl}.${li}.attn_norm`, f32Vector(getTensor(w, n.attnNorm(li)))));
        const ffnNorm = hyper ? null : (pw.ffnNorm ??= storageInit(device, `${lbl}.${li}.ffn_norm`, f32Vector(getTensor(w, n.ffnNorm(li)))));
        const owned: GPUBuffer[] = attnNorm && ffnNorm && own ? [attnNorm, ffnNorm] : [];
        const mats: GpuMatrix[] = [];
        const layerLbl = `${lbl}.${ll}`;
        const hcPlan = (b: 'attn' | 'ffn') => {
          const pl = planHyper(device, arena, w, { norm: n.hcNorm(li, b), down: n.hcDown(li, b), up: n.hcUp(li, b), inject: n.hcInject(li, b) }, hcBufs!, `${layerLbl}.hc_${b}`, opts.maxBindingBytes);
          owned.push(...pl.owned);
          mats.push(...pl.mats);
          weightBytes += pl.weightBytes;
          return pl;
        };
        const hcA = hyper ? hcPlan('attn') : null;
        const hcF = hyper ? hcPlan('ffn') : null;
        let pleBuild: (() => Dispatch[]) | null = null;
        if (pleHere && pleHere.layer === li) {
          const pl = planPle(device, arena, w, li, pleBufs!, maxSeq, `${layerLbl}.ple`, opts.maxBindingBytes);
          owned.push(...pl.owned);
          mats.push(...pl.mats);
          weightBytes += pl.weightBytes;
          pleBuild = () => pl.build();
        }
        const normOp = (wb: GPUBuffer, label: string): Dispatch => ({
          label,
          pipelines: [rmsnormPipeline(device)],
          bindGroup: device.createBindGroup({
            label,
            layout: dk.layouts.rmsnorm,
            entries: [
              { binding: 0, resource: arena.binding(normSlot) },
              { binding: 1, resource: { buffer: xBuf } },
              { binding: 2, resource: { buffer: hBuf } },
              { binding: 3, resource: { buffer: wb } },
            ],
          }),
          workgroups: (T) => [T, 1, 1],
        });
        const siluOp = (label: string): Dispatch => ({
          label,
          pipelines: [siluPipeline(device)],
          bindGroup: device.createBindGroup({
            label,
            layout: dk.layouts.silu,
            entries: [
              { binding: 0, resource: arena.binding(siluSlot) },
              { binding: 1, resource: { buffer: guBuf } },
              { binding: 2, resource: { buffer: actBuf } },
            ],
          }),
          workgroups: (T) => {
            const g = Math.ceil((T * I) / 4 / EW_WG);
            return g <= 65535 ? [g, 1, 1] : [SILU_FOLD, Math.ceil(g / SILU_FOLD), 1];
          },
        });

        // ---- token mixer
        let mixer: () => Dispatch[];
        let kc: GPUBuffer | undefined;
        let vc: GPUBuffer | undefined;
        let dnState: GpuLayer['dn'];
        if (isDn(li)) {
          const plan = planDeltaNet(device, arena, w, li, dnBufs!, layerLbl, opts.maxBindingBytes, limit);
          weightBytes += plan.weightBytes;
          owned.push(...plan.owned);
          mats.push(...plan.mats);
          dnState = { state: plan.state, snap: plan.snap, stateLen: plan.stateLen };
          mixer = () => plan.build();
        } else {
          const nw = new Float32Array(2 * hd);
          if (c.qkNorm) {
            nw.set(f32Vector(getTensor(w, n.qNorm(li))), 0);
            nw.set(f32Vector(getTensor(w, n.kNorm(li))), hd);
          }
          const qkNormBuf = (pw.qkNorm ??= storageInit(device, `${layerLbl}.qk_norm`, nw));
          kc = storage(device, `${layerLbl}.kc`, kvBytes, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
          vc = storage(device, `${layerLbl}.vc`, kvBytes, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
          owned.push(kc, vc);
          if (own) owned.push(qkNormBuf);
          const mQkv = (pw.mQkv ??= uploadMatrix(device, `${layerLbl}.qkv`, [getTensor(w, n.q(li)), getTensor(w, n.k(li)), getTensor(w, n.v(li))], opts.maxBindingBytes));
          const mO = (pw.mO ??= uploadMatrix(device, `${layerLbl}.o`, [getTensor(w, n.o(li))], opts.maxBindingBytes));
          if (own) mats.push(mQkv, mO);
          const pQkv = planMatmul(device, arena, mQkv, { x: hBuf, y: qkvBuf, outStride: qkvStride });
          const pO = planMatmul(device, arena, mO, { x: aBuf, y: xBuf, outStride: H, accumulate: true });
          const pAttn = planAttention(device, arena, attnShape, { q: qBuf, kc, vc, part: partBuf, out: aBuf }, layerLbl);
          let pGate: (() => Dispatch[]) | null = null;
          if (c.attnOutputGate) {
            const mG = uploadMatrix(device, `${layerLbl}.qgate`, [getTensor(w, n.qGate(li))], opts.maxBindingBytes);
            mats.push(mG);
            pGate = planMatmul(device, arena, mG, { x: hBuf, y: gtBuf, outStride: qd });
          }
          const kcb = kc;
          const vcb = vc;
          mixer = () => {
            const qkvPost: Dispatch = {
              label: `${layerLbl}.qkvpost`,
              pipelines: [qkvPipeline(device)],
              bindGroup: device.createBindGroup({
                label: `${layerLbl}.qkvpost`,
                layout: dk.layouts.qkv,
                entries: [
                  { binding: 0, resource: arena.binding(qkvSlot) },
                  { binding: 1, resource: { buffer: qkvBuf } },
                  { binding: 2, resource: { buffer: qBuf } },
                  { binding: 3, resource: { buffer: kcb } },
                  { binding: 4, resource: { buffer: vcb } },
                  { binding: 5, resource: { buffer: ropeBuf } },
                  { binding: 6, resource: { buffer: qkNormBuf } },
                ],
              }),
              workgroups: (T) => [nH + 2 * nKv, T, 1],
            };
            const gateMul: Dispatch = {
              label: `${layerLbl}.gatemul`,
              pipelines: [gateMulPipeline(device)],
              bindGroup: device.createBindGroup({
                label: `${layerLbl}.gatemul`,
                layout: dk.layouts.silu,
                entries: [
                  { binding: 0, resource: arena.binding(gateSlot) },
                  { binding: 1, resource: { buffer: gtBuf } },
                  { binding: 2, resource: { buffer: aBuf } },
                ],
              }),
              workgroups: (T) => {
                const g = Math.ceil((T * qd) / EW_WG);
                return g <= 65535 ? [g, 1, 1] : [SILU_FOLD, Math.ceil(g / SILU_FOLD), 1];
              },
            };
            return [...pQkv(), qkvPost, ...pAttn(), ...(pGate ? [...pGate(), gateMul] : []), ...pO()];
          };
          if (isNew) weightBytes += mQkv.bytes + mO.bytes;
          if (pGate) weightBytes += mats[mats.length - 1].bytes;
        }

        // ---- feed-forward
        let ffn: () => Dispatch[];
        if (isMoeLayer(c, li)) {
          const plan = planMoe(device, arena, w, li, moeBufs!, CH, layerLbl, opts.maxBindingBytes);
          weightBytes += plan.weightBytes;
          owned.push(...plan.owned);
          mats.push(...plan.mats);
          ffn = () => plan.build();
        } else {
          const mGu = (pw.mGu ??= uploadMatrix(device, `${layerLbl}.gu`, [getTensor(w, n.gate(li)), getTensor(w, n.up(li))], opts.maxBindingBytes));
          const mDown = (pw.mDown ??= uploadMatrix(device, `${layerLbl}.down`, [getTensor(w, n.down(li))], opts.maxBindingBytes));
          if (own) mats.push(mGu, mDown);
          if (isNew) weightBytes += mGu.bytes + mDown.bytes;
          const pGu = planMatmul(device, arena, mGu, { x: hBuf, y: guBuf, outStride: 2 * I });
          const pDown = planMatmul(device, arena, mDown, { x: actBuf, y: xBuf, outStride: H, accumulate: true });
          ffn = () => [...pGu(), siluOp(`${layerLbl}.silu`), ...pDown()];
        }

        // between loops: x = rmsnorm(x, loop_norm) (rmsnorm -> h, copy h -> x)
        let loopOps: () => Dispatch[] = () => [];
        if (endsLoop(c, ll)) {
          const fresh = !pw.loopNorm;
          const loopNorm = (pw.loopNorm ??= storageInit(device, `${lbl}.${li}.loop_norm`, f32Vector(getTensor(w, n.loopNorm(li)))));
          if (fresh && !pc) owned.push(loopNorm);
          loopOps = () => [
            normOp(loopNorm, `${layerLbl}.loop_norm`),
            {
              label: `${layerLbl}.loop_copy`,
              pipelines: [copyPipeline(device)],
              bindGroup: device.createBindGroup({
                label: `${layerLbl}.loop_copy`,
                layout: dk.layouts.silu,
                entries: [
                  { binding: 0, resource: arena.binding(loopSlot) },
                  { binding: 1, resource: { buffer: hBuf } },
                  { binding: 2, resource: { buffer: xBuf } },
                ],
              }),
              workgroups: (T) => {
                const g = Math.ceil((T * H) / EW_WG);
                return g <= 65535 ? [g, 1, 1] : [SILU_FOLD, Math.ceil(g / SILU_FOLD), 1];
              },
            },
          ];
        }
        builders.push(() => ({
          ops:
            hcA && hcF
              ? [...(pleBuild ? pleBuild() : []), ...hcA.mix(), ...mixer(), ...hcA.inject!(), ...hcF.mix(), ...ffn(), ...hcF.inject!()]
              : [normOp(attnNorm!, `${layerLbl}.attn_norm`), ...mixer(), normOp(ffnNorm!, `${layerLbl}.ffn_norm`), ...ffn(), ...loopOps()],
          kc,
          vc,
          owned,
          mats,
          dn: dnState,
        }));
        // let the uploads of this layer drain before the next one: in a browser every mappedAtCreation buffer holds a
        // shared-memory staging copy until the GPU process has consumed it, and queueing a whole multi-GB range at
        // once exhausted an 8 GB machine (Nanbeige4.3-3B: "Failed to allocate memory to map ErrorBuffer")
        if (isNew) pc?.add(li, pw, () => freePhysical(pw));
        if (isNew && (ll + 1 < range.end || opts.onPhysicalUploaded)) await device.queue.onSubmittedWorkDone();
        if (isNew) opts.onPhysicalUploaded?.(li);
      }
      arena.finalize(device, `${lbl}.params`);
      const layers = builders.map((b) => b());
      const ple = pleHere ? { table: w.ngram!, ids: new Int32Array(maxSeq), emb: embBuf!, dim: E } : undefined;
      return new GpuLayerExecutor({ ctx, cfg: c, range, maxSeq, chunk: CH, layers, shared, xBuf: ioBuf, arena, weightBytes, uploaded, ple, physCache: pc, physHeld: held });
    });
    try {
      return await (pc ? pc.run(build) : build());
    } catch (e) {
      for (const k of held) pc!.release(k);
      throw e;
    }
  }

  get length(): number {
    return this.len;
  }

  /** Total dispatches recorded per chunk (diagnostics / benchmarks). */
  get dispatchesPerChunk(): number {
    return this.layers.reduce((s, L) => s + L.ops.length, 0);
  }

  get setTokenIds(): ((ids: ArrayLike<number>, pos0: number) => void) | undefined {
    const p = this.ple;
    if (!p) return undefined;
    return (ids, pos0) => {
      if (pos0 > this.idsLen) throw new Error(`setTokenIds: pos0 ${pos0} leaves a gap after ${this.idsLen} known ids`);
      if (pos0 + ids.length > this.maxSeq) throw new Error('setTokenIds: beyond maxSeq');
      for (let i = 0; i < ids.length; i++) p.ids[pos0 + i] = ids[i];
      this.idsLen = pos0 + ids.length;
    };
  }

  forward(xIn: Float32Array, nTok: number, pos0: number): Promise<Float32Array> {
    return this.mutex.run(() => this.forwardLocked(xIn, nTok, pos0));
  }

  /** LayerExecutor.setCapture: logical layers (in range) whose output stream the next forward()s also copy out (see takeCapture). */
  private capIds: number[] = [];
  private capBuf: GPUBuffer | null = null;
  private pendingCapture: { rb: GPUBuffer; pos0: number; nTok: number; ids: number[] } | null = null;

  setCapture(layers: readonly number[]): void {
    const ids = [...new Set(layers)].filter((l) => l >= this.range.start && l < this.range.end).sort((a, b) => a - b);
    for (const l of ids) if (endsLoop(this.cfg, l)) throw new Error(`setCapture: layer ${l} ends a loop (its output is normed in place)`);
    this.capIds = ids;
    this.dropCapture();
  }

  private dropCapture(): void {
    this.pendingCapture?.rb.destroy();
    this.pendingCapture = null;
  }

  async takeCapture(): Promise<CapturedLayers | null> {
    const p = this.pendingCapture;
    if (!p) return null;
    this.pendingCapture = null;
    await p.rb.mapAsync(GPUMapMode.READ);
    const all = new Float32Array(p.rb.getMappedRange().slice(0));
    p.rb.unmap();
    p.rb.destroy();
    const n = p.nTok * this.width;
    return { pos0: p.pos0, nTok: p.nTok, layers: new Map(p.ids.map((id, i) => [id, all.subarray(i * n, (i + 1) * n)])) };
  }

  /**
   * forward() + head in ONE submission (src/core/executor.ts forwardWithHead): the head reads the last `rows` rows of the
   * stage output straight from this executor's buffer and only the logits come back. Same kernels and inputs as the two
   * separate calls, so the logits are bit-identical; saves the hidden-state readback, a second submit and the CPU <-> GPU
   * gap between the two. null when the head is not a WebGPU head on the same device, or the rows are not all in the
   * last chunk.
   */
  forwardWithHead(xIn: Float32Array, nTok: number, pos0: number, head: HeadExecutor, rows: number): Promise<Float32Array> | null {
    if (!(head instanceof GpuHeadExecutor) || head.device !== this.ctx.device || this.layers.length === 0) return null;
    if (!Number.isInteger(nTok) || nTok < 1 || !Number.isInteger(rows) || rows < 1 || rows > head.chunk) return null;
    const lastT = nTok - Math.floor((nTok - 1) / this.chunk) * this.chunk;
    if (rows > lastT || residualWidth(head.config) !== this.width) return null;
    return this.mutex.run(() => head.exclusive(() => this.forwardLocked(xIn, nTok, pos0, { head, rows, lastT })));
  }

  private async forwardLocked(xIn: Float32Array, nTok: number, pos0: number, fused?: { head: GpuHeadExecutor; rows: number; lastT: number }): Promise<Float32Array> {
    this.checkAlive();
    const H = this.width;
    if (!Number.isInteger(nTok) || nTok < 0) throw new Error(`forward: bad nTok ${nTok}`);
    if (xIn.length !== nTok * H) throw new Error(`forward: x has ${xIn.length} values, expected ${nTok * H}`);
    if (pos0 > this.len) throw new Error(`forward: pos0 ${pos0} > cached length ${this.len}`);
    if (pos0 + nTok > this.maxSeq) throw new Error(`forward: ${pos0 + nTok} positions exceed maxSeq ${this.maxSeq}`);
    if (this.ple && pos0 + nTok > this.idsLen) throw new Error(`forward: the n-gram layer needs the token ids of positions ${pos0}..${pos0 + nTok - 1} (setTokenIds)`);
    if (pos0 < this.len) this.truncate(pos0);
    if (nTok === 0) return new Float32Array(0);
    // n-gram embeddings of all positions (verified table reads on the host), staged for per-chunk copies
    let embStage: GPUBuffer | null = null;
    if (this.ple) {
      const emb = await ngramEmbeddings(this.cfg.ple!, this.ple.table, this.ple.ids, pos0, nTok);
      if (!this.embStage || this.embStage.size < emb.byteLength) {
        this.embStage?.destroy();
        this.embStage = this.ctx.device.createBuffer({ label: 'nm.ple.embstage', size: Math.ceil(emb.byteLength / 16) * 16, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      }
      this.ctx.device.queue.writeBuffer(this.embStage, 0, emb.buffer, emb.byteOffset, emb.byteLength);
      embStage = this.embStage;
    }
    if (this.layers.length === 0) {
      this.len = pos0 + nTok;
      return Float32Array.from(xIn);
    }
    const device = this.ctx.device;
    // DeltaNet layers snapshot the state before every token of a forward() of <= ROLLBACK_WINDOW tokens
    const keepSnaps = this.hasDn && nTok <= ROLLBACK_WINDOW;
    const steps: { T: number; pos0: number; snapBase: number; snapOn: boolean }[] = [];
    for (let c = 0; c < nTok; c += this.chunk) steps.push({ T: Math.min(this.chunk, nTok - c), pos0: pos0 + c, snapBase: pos0, snapOn: keepSnaps });
    const stepBG = this.io.step.write(steps);
    const multi = steps.length > 1;
    const stage = multi ? this.io.stage(xIn) : null;
    if (!multi) device.queue.writeBuffer(this.xBuf, 0, xIn.buffer, xIn.byteOffset, xIn.byteLength);
    const outBytes = nTok * H * F32;
    const rb = fused ? null : this.io.readback(outBytes);
    let enc = device.createCommandEncoder({ label: 'nm.layers.forward' });
    // Multi-token forwards are cut into several submissions (~SUBMIT_TOKEN_LAYERS token x layers each): one command buffer
    // with a whole long prefill of a 3B model runs for seconds, and Windows' GPU watchdog (TDR) then removes the device
    // (DXGI_ERROR_DEVICE_HUNG, seen in 1 of 4 Nanbeige prefills on Iris Xe). Decode (T = 1) stays one submission.
    let pending = 0;
    // captured layers: [layer slot, token, width] in one buffer, copied out of xBuf right after the layer's dispatches
    const capIds = this.capIds;
    let capBuf: GPUBuffer | null = null;
    if (capIds.length) {
      const bytes = capIds.length * nTok * H * F32;
      if (!this.capBuf || this.capBuf.size < bytes) {
        this.capBuf?.destroy();
        this.capBuf = device.createBuffer({ label: 'nm.layers.capture', size: Math.ceil(bytes / 16) * 16, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      }
      capBuf = this.capBuf;
    }
    steps.forEach((s, ci) => {
      const off = ci * this.chunk * H * F32;
      const bytes = s.T * H * F32;
      if (stage) enc.copyBufferToBuffer(stage, off, this.xBuf, 0, bytes);
      if (embStage) enc.copyBufferToBuffer(embStage, ci * this.chunk * this.ple!.dim * F32, this.ple!.emb, 0, s.T * this.ple!.dim * F32);
      let pass = enc.beginComputePass({ label: `nm.layers.chunk${ci}` });
      for (let li = 0; li < this.layers.length; li++) {
        encodeDispatches(pass, this.layers[li].ops, stepBG, ci, s.T, s.pos0);
        pending += s.T;
        if (s.T > 1 && pending >= SUBMIT_TOKEN_LAYERS && li + 1 < this.layers.length) {
          pass.end();
          device.queue.submit([enc.finish()]);
          enc = device.createCommandEncoder({ label: 'nm.layers.forward' });
          pass = enc.beginComputePass({ label: `nm.layers.chunk${ci}.s${li}` });
          pending = 0;
        }
        const slot = capBuf ? capIds.indexOf(this.range.start + li) : -1;
        if (slot >= 0) {
          pass.end();
          enc.copyBufferToBuffer(this.xBuf, 0, capBuf!, (slot * nTok + ci * this.chunk) * H * F32, bytes);
          pass = enc.beginComputePass({ label: `nm.layers.chunk${ci}.c${li}` });
        }
      }
      pass.end();
      if (rb) enc.copyBufferToBuffer(this.xBuf, 0, rb, off, bytes);
    });
    if (fused) fused.head.encodeFused(enc, this.xBuf, (fused.lastT - fused.rows) * H * F32, fused.rows);
    this.dropCapture();
    if (capBuf) {
      const rbc = device.createBuffer({ label: 'nm.layers.capture.rb', size: Math.ceil((capIds.length * nTok * H * F32) / 16) * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      enc.copyBufferToBuffer(capBuf, 0, rbc, 0, capIds.length * nTok * H * F32);
      this.pendingCapture = { rb: rbc, pos0, nTok, ids: capIds };
    }
    device.queue.submit([enc.finish()]);
    const out = fused ? await fused.head.readFused(fused.rows) : await this.io.read(outBytes);
    if (this.hasDn) {
      this.snapPos0 = pos0;
      this.snapN = keepSnaps ? nTok : 0;
    }
    this.len = pos0 + nTok;
    return out;
  }

  /** Profiling only: one decode token (T = 1) at position `pos0` with per-dispatch GPU timings (see timeOps). */
  profileDecode(xIn: Float32Array, pos0: number, whole = false): Promise<OpTiming[]> {
    return this.mutex.run(async () => {
      this.checkAlive();
      if (this.ple) throw new Error('profileDecode: not for n-gram layers');
      if (pos0 < this.len) this.truncate(pos0);
      if (pos0 !== this.len) throw new Error('profileDecode: pos0 must be the cached length');
      const device = this.ctx.device;
      const stepBG = this.io.step.write([{ T: 1, pos0, snapBase: pos0, snapOn: this.hasDn }]);
      device.queue.writeBuffer(this.xBuf, 0, xIn.buffer, xIn.byteOffset, xIn.byteLength);
      const r = await timeOps(device, this.layers.flatMap((L) => L.ops), stepBG, 1, pos0, whole);
      if (this.hasDn) {
        this.snapPos0 = pos0;
        this.snapN = 1;
      }
      this.len = pos0 + 1;
      return r;
    });
  }

  /**
   * Drop positions >= len. Full-attention layers just forget KV entries. DeltaNet layers restore the state
   * after `len` tokens: possible for len = 0 (fresh state), len = length, and len inside the most recent forward()
   * call when that call had <= ROLLBACK_WINDOW tokens (per-token snapshots); else NonRestorableError.
   */
  truncate(len: number): void {
    if (len < 0 || len > this.len) throw new Error(`truncate(${len}) with length ${this.len}`);
    if (len === this.len) return;
    if (this.hasDn) {
      const inWindow = len >= this.snapPos0 && len < this.snapPos0 + this.snapN;
      if (len !== 0 && !inWindow) {
        throw new NonRestorableError(
          `truncate(${len}): recurrent state only restorable to 0, ${this.len} or [${this.snapPos0}, ${this.snapPos0 + this.snapN}] (last forward had ${this.snapN} tokens)`,
        );
      }
      const enc = this.ctx.device.createCommandEncoder({ label: 'nm.dn.restore' });
      for (const L of this.layers) {
        if (!L.dn) continue;
        const bytes = L.dn.stateLen * F32;
        if (inWindow) enc.copyBufferToBuffer(L.dn.snap, (len - this.snapPos0) * bytes, L.dn.state, 0, bytes);
        else enc.clearBuffer(L.dn.state);
      }
      this.ctx.device.queue.submit([enc.finish()]);
      const base = inWindow ? this.snapPos0 : 0;
      this.snapN = inWindow ? len - base : 0;
      this.snapPos0 = base;
    }
    this.len = len;
  }

  exportKV(): Promise<KvSnapshot> {
    return this.mutex.run(async () => {
      this.checkAlive();
      if (this.ple) throw new Error('exportKV: the n-gram layer state (conv history, token ids) is never exported');
      const c = this.cfg;
      const n = this.len * c.numKvHeads * c.headDim;
      const snap: KvSnapshot = { range: { ...this.range }, length: this.len, numKvHeads: c.numKvHeads, headDim: c.headDim, k: [], v: [] };
      const per = n * F16; // n = len·nKv·hd is even (hd % 4 == 0), so per is a multiple of 4
      // readback layout: per attention layer K then V (per bytes each), then per DeltaNet layer its state
      let total = 0;
      const offs: number[] = [];
      for (const L of this.layers) {
        offs.push(total);
        total += L.dn ? L.dn.stateLen * F32 : L.kc ? 2 * per : 0;
      }
      let bits = new Uint16Array(0);
      let raw = new ArrayBuffer(0);
      if (total > 0) {
        const rb = this.io.readback(total);
        const enc = this.ctx.device.createCommandEncoder({ label: 'nm.kv.export' });
        this.layers.forEach((L, i) => {
          if (L.dn) enc.copyBufferToBuffer(L.dn.state, 0, rb, offs[i], L.dn.stateLen * F32);
          else if (L.kc && per > 0) {
            enc.copyBufferToBuffer(L.kc, 0, rb, offs[i], per);
            enc.copyBufferToBuffer(L.vc!, 0, rb, offs[i] + per, per);
          }
        });
        this.ctx.device.queue.submit([enc.finish()]);
        raw = await this.io.readRaw(total);
        bits = new Uint16Array(raw);
      }
      const widen = (byteOff: number) => {
        const f = new Float32Array(n);
        for (let j = 0; j < n; j++) f[j] = F16_TABLE[bits[byteOff / 2 + j]];
        return f;
      };
      const states: (Float32Array | null)[] = [];
      this.layers.forEach((L, i) => {
        if (L.dn) {
          snap.k.push(new Float32Array(0));
          snap.v.push(new Float32Array(0));
          states.push(new Float32Array(raw.slice(offs[i], offs[i] + L.dn.stateLen * F32)));
        } else {
          snap.k.push(n > 0 ? widen(offs[i]) : new Float32Array(0));
          snap.v.push(n > 0 ? widen(offs[i] + per) : new Float32Array(0));
          states.push(null);
        }
      });
      if (this.hasDn) snap.states = states;
      return snap;
    });
  }

  importKV(s: KvSnapshot): Promise<void> {
    return this.mutex.run(async () => {
      this.checkAlive();
      if (this.ple) throw new Error('importKV: a stage with the n-gram layer cannot import state');
      const c = this.cfg;
      if (s.range.start !== this.range.start || s.range.end !== this.range.end) throw new Error('importKV: range mismatch');
      if (s.numKvHeads !== c.numKvHeads || s.headDim !== c.headDim) throw new Error('importKV: shape mismatch');
      if (s.length > this.maxSeq) throw new Error('importKV: too long');
      if (s.k.length !== this.layers.length || s.v.length !== this.layers.length) throw new Error('importKV: layer count mismatch');
      if (s.states && s.states.length !== this.layers.length) throw new Error('importKV: state count mismatch');
      const n = s.length * c.numKvHeads * c.headDim;
      this.layers.forEach((L, i) => {
        if (L.dn) {
          const st = s.states?.[i];
          if (!st || st.length !== L.dn.stateLen) throw new Error(`importKV: layer ${this.range.start + i} needs a recurrent state of ${L.dn.stateLen} values`);
        } else {
          if (s.k[i].length !== n || s.v[i].length !== n) throw new Error('importKV: size mismatch');
          if (s.states?.[i]) throw new Error(`importKV: layer ${this.range.start + i} is full attention but the snapshot has a state`);
        }
      });
      const q = this.ctx.device.queue;
      const bits = new Uint16Array(n);
      const put = (dst: GPUBuffer, src: Float32Array) => {
        for (let j = 0; j < n; j++) bits[j] = f32ToF16(src[j]);
        q.writeBuffer(dst, 0, bits.buffer, 0, n * F16); // copied at call time, so `bits` can be reused
      };
      this.layers.forEach((L, i) => {
        if (L.dn) {
          const st = s.states![i]!;
          q.writeBuffer(L.dn.state, 0, st.buffer, st.byteOffset, st.byteLength);
        } else if (n > 0) {
          put(L.kc!, s.k[i]);
          put(L.vc!, s.v[i]);
        }
      });
      await q.onSubmittedWorkDone();
      this.len = s.length;
      this.snapPos0 = s.length;
      this.snapN = 0;
    });
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const L of this.layers) {
      L.owned.forEach((b) => b.destroy());
      L.mats.forEach(destroyMatrix);
    }
    this.layers.length = 0;
    this.shared.forEach((b) => b.destroy());
    this.embStage?.destroy();
    this.capBuf?.destroy();
    this.dropCapture();
    this.arena.destroy();
    this.io.destroy();
    for (const k of this.physHeld) this.physCache!.release(k);
    this.physHeld.length = 0;
  }

  private checkAlive(): void {
    if (this.disposed) throw new Error('GpuLayerExecutor: disposed');
    if (this.ctx.lost) throw new Error(`GpuLayerExecutor: device lost (${this.ctx.lost.message})`);
  }
}

export class GpuHeadExecutor implements HeadExecutor {
  readonly chunk: number;
  readonly vocab: number;
  readonly weightBytes: number;
  private readonly cfg: ModelConfig;
  private readonly ctx: GpuContext;
  private readonly ops: Dispatch[];
  private readonly xBuf: GPUBuffer;
  private readonly logitsBuf: GPUBuffer;
  private readonly owned: GPUBuffer[];
  private readonly mat: GpuMatrix;
  private readonly extraMats: GpuMatrix[];
  private readonly arena: ParamArena;
  private readonly io: ChunkIO;
  private readonly mutex = new Mutex();
  private disposed = false;

  private constructor(init: {
    ctx: GpuContext;
    cfg: ModelConfig;
    chunk: number;
    ops: Dispatch[];
    xBuf: GPUBuffer;
    logitsBuf: GPUBuffer;
    owned: GPUBuffer[];
    mat: GpuMatrix;
    extraMats: GpuMatrix[];
    arena: ParamArena;
  }) {
    this.extraMats = init.extraMats;
    this.ctx = init.ctx;
    this.cfg = init.cfg;
    this.chunk = init.chunk;
    this.ops = init.ops;
    this.xBuf = init.xBuf;
    this.logitsBuf = init.logitsBuf;
    this.owned = init.owned;
    this.mat = init.mat;
    this.arena = init.arena;
    this.vocab = init.mat.rows;
    this.weightBytes = init.mat.bytes + init.extraMats.reduce((a, m) => a + m.bytes, 0);
    this.io = new ChunkIO(init.ctx.device, 'nm.head');
  }

  static async create(ctx: GpuContext, w: ModelWeights, opts: GpuExecutorOptions = {}): Promise<GpuHeadExecutor> {
    const device = ctx.device;
    const c = w.config;
    const head = lmHeadTensor(w);
    const normW = c.hyper ? null : f32Vector(getTensor(w, TensorNames.finalNorm));
    if (head.shape[1] !== c.hiddenSize || (normW && normW.length !== c.hiddenSize)) throw new Error('GpuHeadExecutor: shape mismatch');
    return withErrorScopes(device, 'GpuHeadExecutor.create', () => {
      const H = c.hiddenSize;
      const W = residualWidth(c);
      const V = head.shape[0];
      const CH = Math.max(1, Math.min(opts.chunk ?? 16, 65535));
      const dk = deviceKernels(device);
      const xBuf = storage(device, 'nm.head.x', CH * W * F32, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
      const hBuf = storage(device, 'nm.head.h', CH * H * F32);
      const logitsBuf = storage(device, 'nm.head.logits', CH * V * F32, GPUBufferUsage.COPY_SRC);
      const mat = uploadMatrix(device, 'nm.head.lm', [head], opts.maxBindingBytes);
      const arena = new ParamArena();
      const pLm = planMatmul(device, arena, mat, { x: hBuf, y: logitsBuf, outStride: V });
      if (c.hyper) {
        // hyper-connection mixer (no inject, no final norm) then lm_head
        const scratch = [
          storage(device, 'nm.head.hcn', CH * W * F32),
          storage(device, 'nm.head.hcm', CH * W * F32),
          storage(device, 'nm.head.hcd', CH * c.hyper.lowRank * F32),
        ];
        const hb: HyperBuffers = { r: xBuf, h: hBuf, z: dk.dummy, n: scratch[0], m: scratch[1], d: scratch[2], inj: dk.dummy };
        const mix = planHyper(device, arena, w, { norm: TensorNames.hcMixNorm, down: TensorNames.hcMixDown, up: TensorNames.hcMixUp }, hb, 'nm.head.hc_mix', opts.maxBindingBytes);
        arena.finalize(device, 'nm.head.params');
        const ops = [...mix.mix(), ...pLm()];
        return new GpuHeadExecutor({ ctx, cfg: c, chunk: CH, ops, xBuf, logitsBuf, owned: [xBuf, hBuf, logitsBuf, ...scratch, ...mix.owned], mat, extraMats: mix.mats, arena });
      }
      const normBuf = storageInit(device, 'nm.head.norm', normW!);
      const normSlot = arena.add(packParams([H / 4, { f: c.rmsNormEps }, 0, 0]));
      arena.finalize(device, 'nm.head.params');
      const ops: Dispatch[] = [
        {
          label: 'nm.head.norm',
          pipelines: [rmsnormPipeline(device)],
          bindGroup: device.createBindGroup({
            label: 'nm.head.norm',
            layout: dk.layouts.rmsnorm,
            entries: [
              { binding: 0, resource: arena.binding(normSlot) },
              { binding: 1, resource: { buffer: xBuf } },
              { binding: 2, resource: { buffer: hBuf } },
              { binding: 3, resource: { buffer: normBuf } },
            ],
          }),
          workgroups: (T) => [T, 1, 1],
        },
        ...pLm(),
      ];
      return new GpuHeadExecutor({ ctx, cfg: c, chunk: CH, ops, xBuf, logitsBuf, owned: [xBuf, hBuf, logitsBuf, normBuf], mat, extraMats: [], arena });
    });
  }

  get device(): GPUDevice {
    return this.ctx.device;
  }
  get config(): ModelConfig {
    return this.cfg;
  }

  /** Run `fn` holding this head's lock (fused stage + head submissions). */
  exclusive<T>(fn: () => Promise<T>): Promise<T> {
    return this.mutex.run(fn);
  }

  /** Fused path (GpuLayerExecutor.forwardWithHead, called under this head's lock): encode the head on `rows` rows of `src`. */
  encodeFused(enc: GPUCommandEncoder, src: GPUBuffer, srcOffset: number, rows: number): void {
    if (this.disposed) throw new Error('GpuHeadExecutor: disposed');
    const H = residualWidth(this.cfg);
    const V = this.vocab;
    const stepBG = this.io.step.write([{ T: rows, pos0: 0 }]);
    enc.copyBufferToBuffer(src, srcOffset, this.xBuf, 0, rows * H * F32);
    const pass = enc.beginComputePass({ label: 'nm.head.fused' });
    encodeDispatches(pass, this.ops, stepBG, 0, rows);
    pass.end();
    enc.copyBufferToBuffer(this.logitsBuf, 0, this.io.readback(rows * V * F32), 0, rows * V * F32);
  }

  readFused(rows: number): Promise<Float32Array> {
    return this.io.read(rows * this.vocab * F32);
  }

  logits(x: Float32Array, nTok: number): Promise<Float32Array> {
    return this.mutex.run(async () => {
      if (this.disposed) throw new Error('GpuHeadExecutor: disposed');
      if (this.ctx.lost) throw new Error(`GpuHeadExecutor: device lost (${this.ctx.lost.message})`);
      const H = residualWidth(this.cfg);
      const V = this.vocab;
      if (!Number.isInteger(nTok) || nTok < 0) throw new Error(`logits: bad nTok ${nTok}`);
      if (x.length < nTok * H) throw new Error(`logits: x has ${x.length} values, need ${nTok * H}`);
      if (nTok === 0) return new Float32Array(0);
      const xs = x.subarray(0, nTok * H);
      const device = this.ctx.device;
      const steps: { T: number; pos0: number }[] = [];
      for (let c = 0; c < nTok; c += this.chunk) steps.push({ T: Math.min(this.chunk, nTok - c), pos0: 0 });
      const stepBG = this.io.step.write(steps);
      const stage = steps.length > 1 ? this.io.stage(xs) : null;
      if (!stage) device.queue.writeBuffer(this.xBuf, 0, xs.buffer, xs.byteOffset, xs.byteLength);
      const outBytes = nTok * V * F32;
      const rb = this.io.readback(outBytes);
      const enc = device.createCommandEncoder({ label: 'nm.head.logits' });
      steps.forEach((s, ci) => {
        if (stage) enc.copyBufferToBuffer(stage, ci * this.chunk * H * F32, this.xBuf, 0, s.T * H * F32);
        const pass = enc.beginComputePass({ label: `nm.head.chunk${ci}` });
        encodeDispatches(pass, this.ops, stepBG, ci, s.T);
        pass.end();
        enc.copyBufferToBuffer(this.logitsBuf, 0, rb, ci * this.chunk * V * F32, s.T * V * F32);
      });
      device.queue.submit([enc.finish()]);
      return this.io.read(outBytes);
    });
  }

  /** Profiling only: logits of one row with per-dispatch GPU timings (see timeOps). */
  profileLogits(x: Float32Array, whole = false): Promise<OpTiming[]> {
    return this.mutex.run(async () => {
      const device = this.ctx.device;
      const H = residualWidth(this.cfg);
      const stepBG = this.io.step.write([{ T: 1, pos0: 0 }]);
      device.queue.writeBuffer(this.xBuf, 0, x.buffer, x.byteOffset, H * F32);
      return timeOps(device, this.ops, stepBG, 1, 0, whole);
    });
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.owned.forEach((b) => b.destroy());
    destroyMatrix(this.mat);
    this.extraMats.forEach(destroyMatrix);
    this.arena.destroy();
    this.io.destroy();
  }
}
