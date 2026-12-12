/**
 * WebGPU backbone of the DFlash2 drafter — same math as src/cpu/dflash.ts (spec: header of src/engine/dflash.ts).
 *
 * Weights are uploaded once (any dtype the matmul kernel supports; the package default is q8_0). Matrix products reuse the shared
 * matmul kernel (planMatmul / ParamArena / Step uniform); the glue kernels are in shaders/dflash.ts. The K/V cache of the
 * context is f32 [maxSeq + blockSize, kvHeads * headDim] per layer, K already normalized and rotated.
 *
 *   appendContext (chunks of CTX_CHUNK rows, one submit each):  fc -> hidden_norm -> per layer: [k;v] matmul -> k-norm + RoPE -> cache
 *   block (one submit, one readback of [blockSize, H]):         per layer: norm, conv-pre, q / [k;v] matmuls, QK-post (writes the
 *                                                               block's K/V behind the context), attention, o matmul, conv-post + residual,
 *                                                               norm, conv-pre, [gate;up], silu, down, conv-post + residual
 */
import { ropeTable } from '../model/rope.js';
import { decodeTensor } from '../model/quant.js';
import { DflashNames, dflashTensor, type DflashConfig, type DflashWeights } from '../model/dflash.js';
import type { DflashBackbone } from '../cpu/dflash.js';
import { withErrorScopes, type GpuContext } from './device.js';
import { destroyMatrix, planMatmul, uploadMatrix, type GpuMatrix } from './matrix.js';
import { encodeDispatches, packParams, ParamArena, StepUniform, type Dispatch } from './pipelines.js';
import { DF_ATTN_WGSL, DF_CONV_WGSL, DF_QKPOST_WGSL, DF_RMSNORM_WGSL, DF_SILU_WGSL, DF_WG } from './shaders/dflash.js';

const F32 = 4;
/** context rows projected per submit */
export const CTX_CHUNK = 64;

type Op = { pipeline: GPUComputePipeline; bind: GPUBindGroup; groups: (n: number) => [number, number, number] } | { mm: Dispatch[] };

interface GLayer {
  mats: GpuMatrix[];
  bufs: GPUBuffer[];
  /** ops of the block pass */
  block: Op[];
  /** ops of the context pass (n rows) */
  ctx: Op[];
}

export class GpuDflashBackbone implements DflashBackbone {
  readonly config: DflashConfig;
  private len = 0;
  private disposed = false;
  private chain: Promise<unknown> = Promise.resolve();

  private constructor(
    private readonly gctx: GpuContext,
    cfg: DflashConfig,
    readonly maxSeq: number,
    private readonly p: {
      layers: GLayer[];
      fc: GpuMatrix;
      fcCtx: Dispatch[];
      normCtx: Op;
      owned: GPUBuffer[];
      mats: GpuMatrix[];
      arena: ParamArena;
      step: StepUniform;
      dyn: GPUBuffer;
      ctxIn: GPUBuffer;
      x: GPUBuffer;
      xRead: GPUBuffer;
      weightBytes: number;
    },
  ) {
    this.config = cfg;
  }

  get weightBytes(): number {
    return this.p.weightBytes;
  }

  get length(): number {
    return this.len;
  }

  static async create(gctx: GpuContext, w: DflashWeights, maxSeq: number): Promise<GpuDflashBackbone> {
    const device = gctx.device;
    const c = w.config;
    const H = c.hiddenSize;
    const B = c.blockSize;
    const hd = c.headDim;
    if (hd > 256 || hd % 2 !== 0) throw new Error(`GpuDflashBackbone: headDim ${hd} unsupported`);
    return withErrorScopes(device, 'GpuDflashBackbone.create', async () => {
      const nH = c.numHeads;
      const nKv = c.numKvHeads;
      const qd = nH * hd;
      const kvd = nKv * hd;
      const I = c.intermediateSize;
      const taps = c.convKernelSize;
      const groups = H / c.convGroupSize;
      const dCols = 2 * taps * groups;
      const cap = maxSeq + B;
      const nT = c.targetLayerIds.length;
      const owned: GPUBuffer[] = [];
      const mats: GpuMatrix[] = [];
      let weightBytes = 0;
      const mkbuf = (label: string, bytes: number, extra = 0): GPUBuffer => {
        const b = device.createBuffer({ label: `nm.df.${label}`, size: Math.max(16, Math.ceil(bytes / 16) * 16), usage: GPUBufferUsage.STORAGE | extra });
        owned.push(b);
        return b;
      };
      const f32buf = (label: string, data: Float32Array): GPUBuffer => {
        const b = device.createBuffer({ label: `nm.df.${label}`, size: Math.max(16, Math.ceil(data.byteLength / 16) * 16), usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
        new Float32Array(b.getMappedRange(), 0, data.length).set(data);
        b.unmap();
        owned.push(b);
        weightBytes += b.size;
        return b;
      };
      const vec = (name: string) => {
        const t = dflashTensor(w, name);
        return f32buf(name, decodeTensor(t.data, t.dtype, t.shape));
      };
      const upload = (label: string, names: string[]): GpuMatrix => {
        const m = uploadMatrix(device, `nm.df.${label}`, names.map((n) => dflashTensor(w, n)));
        mats.push(m);
        weightBytes += m.bytes;
        return m;
      };
      const arena = new ParamArena();
      const step = new StepUniform(device, 'nm.df.step');
      const dyn = device.createBuffer({ label: 'nm.df.dyn', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      owned.push(dyn);
      const uni = (words: (number | { f: number })[]): GPUBuffer => {
        const data = packParams(words);
        const b = device.createBuffer({ label: 'nm.df.u', size: data.byteLength, usage: GPUBufferUsage.UNIFORM, mappedAtCreation: true });
        new Uint8Array(b.getMappedRange()).set(data);
        b.unmap();
        owned.push(b);
        return b;
      };
      const pipes = new Map<string, GPUComputePipeline>();
      const pipe = (key: string, code: string) => {
        let p = pipes.get(key);
        if (!p) pipes.set(key, (p = device.createComputePipeline({ label: `nm.df.${key}`, layout: 'auto', compute: { module: device.createShaderModule({ label: `nm.df.${key}`, code }), entryPoint: 'main' } })));
        return p;
      };
      const op = (key: string, code: string, params: (number | { f: number })[], res: GPUBuffer[], groups: (n: number) => [number, number, number]): Op => {
        const pipeline = pipe(key, code);
        const bind = device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: { buffer: uni(params) } }, { binding: 1, resource: { buffer: dyn } }, ...res.map((b, i) => ({ binding: 2 + i, resource: { buffer: b } }))],
        });
        return { pipeline, bind, groups };
      };
      const fold = (n: number): [number, number, number] => {
        const g = Math.ceil(n / DF_WG);
        return g <= 65535 ? [g, 1, 1] : [65535, Math.ceil(g / 65535), 1];
      };

      // ---- shared activations
      const x = mkbuf('x', B * H * F32, GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
      const h = mkbuf('h', B * H * F32);
      const hc = mkbuf('hc', B * H * F32);
      const dA = mkbuf('dA', B * dCols * F32);
      const dM = mkbuf('dM', B * dCols * F32);
      const q = mkbuf('q', B * qd * F32);
      const kv = mkbuf('kv', B * 2 * kvd * F32);
      const a = mkbuf('a', B * qd * F32);
      const o = mkbuf('o', B * H * F32);
      const gu = mkbuf('gu', B * 2 * I * F32);
      const act = mkbuf('act', B * I * F32);
      const dn = mkbuf('dn', B * H * F32);
      const dummy = mkbuf('dummy', 16);
      const ctxIn = mkbuf('ctxIn', CTX_CHUNK * nT * H * F32, GPUBufferUsage.COPY_DST);
      const cx = mkbuf('cx', CTX_CHUNK * H * F32);
      const cn = mkbuf('cn', CTX_CHUNK * H * F32);
      const ckv = mkbuf('ckv', CTX_CHUNK * 2 * kvd * F32);
      const xRead = device.createBuffer({ label: 'nm.df.xread', size: B * H * F32, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      owned.push(xRead);
      const rt = ropeTable(c.ropeTheta, hd, cap);
      const cosB = f32buf('cos', rt.cos);
      const sinB = f32buf('sin', rt.sin);

      const fc = upload('fc', [DflashNames.fc]);
      const fcCtx = planMatmul(device, arena, fc, { x: ctxIn, y: cx, outStride: H });
      const hiddenNorm = vec(DflashNames.hiddenNorm);
      const normCtx = op('rms', DF_RMSNORM_WGSL, [H, { f: c.rmsNormEps }], [cx, cn, hiddenNorm], (n) => [n, 1, 1]);

      const layerPlans: (() => GLayer)[] = [];
      for (let l = 0; l < c.numLayers; l++) {
        const mAproj = upload(`l${l}.aproj`, [DflashNames.attnConvProj(l)]);
        const mQ = upload(`l${l}.q`, [DflashNames.q(l)]);
        const mKV = upload(`l${l}.kv`, [DflashNames.k(l), DflashNames.v(l)]);
        const mO = upload(`l${l}.o`, [DflashNames.o(l)]);
        const mMproj = upload(`l${l}.mproj`, [DflashNames.mlpConvProj(l)]);
        const mGU = upload(`l${l}.gu`, [DflashNames.gate(l), DflashNames.up(l)]);
        const mDown = upload(`l${l}.down`, [DflashNames.down(l)]);
        const attnNorm = vec(DflashNames.attnNorm(l));
        const ffnNorm = vec(DflashNames.ffnNorm(l));
        const qNorm = vec(DflashNames.qNorm(l));
        const kNorm = vec(DflashNames.kNorm(l));
        const aBase = vec(DflashNames.attnConvBase(l));
        const mBase = vec(DflashNames.mlpConvBase(l));
        const kc = mkbuf(`l${l}.kc`, cap * kvd * F32);
        const vc = mkbuf(`l${l}.vc`, cap * kvd * F32);
        const pAproj = planMatmul(device, arena, mAproj, { x: h, y: dA, outStride: dCols });
        const pQ = planMatmul(device, arena, mQ, { x: hc, y: q, outStride: qd });
        const pKV = planMatmul(device, arena, mKV, { x: hc, y: kv, outStride: 2 * kvd });
        const pO = planMatmul(device, arena, mO, { x: a, y: o, outStride: H });
        const pMproj = planMatmul(device, arena, mMproj, { x: h, y: dM, outStride: dCols });
        const pGU = planMatmul(device, arena, mGU, { x: hc, y: gu, outStride: 2 * I });
        const pDown = planMatmul(device, arena, mDown, { x: act, y: dn, outStride: H });
        const pCtxKV = planMatmul(device, arena, mKV, { x: cn, y: ckv, outStride: 2 * kvd });
        const convP = (side: number, acc: number) => [H, c.convGroupSize, taps, side, acc, B, groups, B * H];
        const conv = (src: GPUBuffer, dst: GPUBuffer, delta: GPUBuffer, base: GPUBuffer, side: number, acc: number) =>
          op('conv', DF_CONV_WGSL, convP(side, acc), [src, dst, delta, base], () => fold(B * H));
        layerPlans.push(() => {
          const block: Op[] = [
            op('rms', DF_RMSNORM_WGSL, [H, { f: c.rmsNormEps }], [x, h, attnNorm], () => [B, 1, 1]),
            { mm: pAproj() },
            conv(h, hc, dA, aBase, 0, 0),
            { mm: pQ() },
            { mm: pKV() },
            op('qkpost', DF_QKPOST_WGSL, [nH, nKv, hd, qd, 2 * kvd, kvd, { f: c.rmsNormEps }, 0], [q, kv, qNorm, kNorm, cosB, sinB, kc, vc], () => [B, nH + nKv, 1]),
            op('attn', DF_ATTN_WGSL, [nH, nKv, hd, qd, kvd, qd, { f: 1 / Math.sqrt(hd) }, 0], [q, kc, vc, a], () => [B, nH, 1]),
            { mm: pO() },
            conv(o, x, dA, aBase, 1, 1),
            op('rms', DF_RMSNORM_WGSL, [H, { f: c.rmsNormEps }], [x, h, ffnNorm], () => [B, 1, 1]),
            { mm: pMproj() },
            conv(h, hc, dM, mBase, 0, 0),
            { mm: pGU() },
            op('silu', DF_SILU_WGSL, [I, B * I], [gu, act], () => fold(B * I)),
            { mm: pDown() },
            conv(dn, x, dM, mBase, 1, 1),
          ];
          const ctx: Op[] = [
            { mm: pCtxKV() },
            op('qkpost', DF_QKPOST_WGSL, [0, nKv, hd, qd, 2 * kvd, kvd, { f: c.rmsNormEps }, 0], [dummy, ckv, qNorm, kNorm, cosB, sinB, kc, vc], (n) => [n, nKv, 1]),
          ];
          return { mats: [], bufs: [], block, ctx };
        });
      }
      arena.finalize(device, 'nm.df.params');
      const layers = layerPlans.map((f) => f());
      return new GpuDflashBackbone(gctx, c, maxSeq, { layers, fc, fcCtx: fcCtx(), normCtx, owned, mats, arena, step, dyn, ctxIn, x, xRead, weightBytes });
    });
  }

  private run<T>(fn: () => Promise<T>): Promise<T> {
    const r = this.chain.then(fn, fn);
    this.chain = r.catch(() => {});
    return r;
  }

  private encode(pass: GPUComputePassEncoder, ops: Op[], stepBG: GPUBindGroup, T: number): void {
    for (const o of ops) {
      if ('mm' in o) encodeDispatches(pass, o.mm, stepBG, 0, T, 0);
      else {
        pass.setPipeline(o.pipeline);
        pass.setBindGroup(0, o.bind);
        const [x, y, z] = o.groups(T);
        pass.dispatchWorkgroups(x, y, z);
      }
    }
  }

  appendContext(feats: Float32Array, n: number, pos0: number): Promise<void> {
    return this.run(async () => {
      this.check();
      const c = this.config;
      const H = c.hiddenSize;
      const nT = c.targetLayerIds.length;
      if (pos0 > this.len) throw new Error(`dflash: appendContext pos0 ${pos0} > length ${this.len}`);
      if (pos0 + n > this.maxSeq) throw new Error(`dflash: context ${pos0 + n} exceeds maxSeq ${this.maxSeq}`);
      if (feats.length !== n * nT * H) throw new Error('dflash: appendContext size mismatch');
      this.len = pos0;
      const device = this.gctx.device;
      const p = this.p;
      for (let r0 = 0; r0 < n; r0 += CTX_CHUNK) {
        const m = Math.min(CTX_CHUNK, n - r0);
        device.queue.writeBuffer(p.ctxIn, 0, feats.buffer, feats.byteOffset + r0 * nT * H * F32, m * nT * H * F32);
        device.queue.writeBuffer(p.dyn, 0, new Uint32Array([pos0 + r0, 0, 0, 0]));
        const stepBG = p.step.write([{ T: m, pos0: 0 }]);
        const enc = device.createCommandEncoder({ label: 'nm.df.ctx' });
        const pass = enc.beginComputePass({ label: 'nm.df.ctx' });
        encodeDispatches(pass, p.fcCtx, stepBG, 0, m, 0);
        this.encode(pass, [p.normCtx], stepBG, m);
        for (const L of p.layers) this.encode(pass, L.ctx, stepBG, m);
        pass.end();
        device.queue.submit([enc.finish()]);
      }
      this.len = pos0 + n;
    });
  }

  block(emb: Float32Array): Promise<Float32Array> {
    return this.run(async () => {
      this.check();
      const c = this.config;
      const B = c.blockSize;
      const H = c.hiddenSize;
      if (emb.length !== B * H) throw new Error(`dflash: block input must be [${B}, ${H}]`);
      const device = this.gctx.device;
      const p = this.p;
      device.queue.writeBuffer(p.x, 0, emb.buffer, emb.byteOffset, emb.byteLength);
      device.queue.writeBuffer(p.dyn, 0, new Uint32Array([this.len, this.len + B, 0, 0]));
      const stepBG = p.step.write([{ T: B, pos0: 0 }]);
      const enc = device.createCommandEncoder({ label: 'nm.df.block' });
      const pass = enc.beginComputePass({ label: 'nm.df.block' });
      for (const L of p.layers) this.encode(pass, L.block, stepBG, B);
      pass.end();
      enc.copyBufferToBuffer(p.x, 0, p.xRead, 0, B * H * F32);
      device.queue.submit([enc.finish()]);
      await p.xRead.mapAsync(GPUMapMode.READ);
      const out = new Float32Array(p.xRead.getMappedRange().slice(0));
      p.xRead.unmap();
      return out;
    });
  }

  private check(): void {
    if (this.disposed) throw new Error('GpuDflashBackbone: disposed');
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const m of this.p.mats) destroyMatrix(m);
    for (const b of this.p.owned) b.destroy();
    this.p.arena.destroy();
    this.p.step.destroy();
  }
}
