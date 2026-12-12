/**
 * Dispatch planning of one Gated DeltaNet mixer layer (math: src/cpu/kernels.ts deltaNetMixer; kernels:
 * shaders/deltanet.ts):
 *
 *   matmul [qkv; z; b; a]     h -> proj [T, PS]
 *   conv + silu               proj, state(history) -> y [T, convDim]     (+ history snapshots before every token)
 *   history update            state(history) <- last K-1 inputs
 *   l2norm q, k               y in place
 *   recurrence                state(S) += ..., y, proj(b, a) -> o [T, nV·dV]   (+ S snapshots before every token)
 *   output norm * silu(z)     o, proj(z) -> on
 *   matmul out (+ residual)   x += on Wout^T
 */
import { TensorNames, deltaNetConvDim, type ModelConfig } from '../model/config.js';
import { f32Vector, getTensor, type ModelWeights } from '../model/weights.js';
import { ROLLBACK_WINDOW } from '../core/executor.js';
import { planMatmul, uploadMatrix, type GpuMatrix } from './matrix.js';
import { deviceKernels, dnConvPipeline, dnHistPipeline, dnNormPipeline, dnPrepPipeline, dnRecPipeline, packParams, type Dispatch, type ParamArena } from './pipelines.js';
import { DN_WG } from './shaders/deltanet.js';

/** f32 values of one layer's recurrent state: S [nV, dK, dV] then the conv history [K-1, convDim]. */
export function dnStateLen(cfg: ModelConfig): number {
  const d = cfg.deltaNet!;
  return d.numVHeads * d.headKDim * d.headVDim + (d.convKernel - 1) * deltaNetConvDim(d);
}

/** Row stride of the projection buffer [qkv | z | b | a]. */
export function dnProjStride(cfg: ModelConfig): number {
  const d = cfg.deltaNet!;
  return deltaNetConvDim(d) + d.numVHeads * d.headVDim + 2 * d.numVHeads;
}

export interface DnBuffers {
  x: GPUBuffer;
  h: GPUBuffer;
  /** [cap, PS] */
  proj: GPUBuffer;
  /** [cap, convDim] */
  y: GPUBuffer;
  /** [cap, nV·dV] raw recurrence output, then the normalized+gated output */
  o: GPUBuffer;
  on: GPUBuffer;
}

export interface DnPlan {
  build(): Dispatch[];
  owned: GPUBuffer[];
  mats: GpuMatrix[];
  weightBytes: number;
  /** recurrent state (S then history) and the ROLLBACK_WINDOW snapshots */
  state: GPUBuffer;
  snap: GPUBuffer;
  stateLen: number;
}

function storageInit(device: GPUDevice, label: string, data: Float32Array): GPUBuffer {
  const buf = device.createBuffer({ label, size: Math.max(16, Math.ceil(data.byteLength / 16) * 16), usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
  new Float32Array(buf.getMappedRange(), 0, data.length).set(data);
  buf.unmap();
  return buf;
}

export function planDeltaNet(device: GPUDevice, arena: ParamArena, w: ModelWeights, li: number, b: DnBuffers, label: string, maxBindingBytes: number | undefined, bindingLimit: number): DnPlan {
  const c = w.config;
  const d = c.deltaNet!;
  const n = TensorNames;
  const nK = d.numKHeads;
  const nV = d.numVHeads;
  const dK = d.headKDim;
  const dV = d.headVDim;
  const K = d.convKernel;
  const convDim = deltaNetConvDim(d);
  const vd = nV * dV;
  const PS = dnProjStride(c);
  const sLen = nV * dK * dV;
  const stateLen = dnStateLen(c);
  const H = c.hiddenSize;
  if (ROLLBACK_WINDOW * stateLen * 4 > bindingLimit) throw new Error(`DeltaNet rollback snapshots (${ROLLBACK_WINDOW * stateLen * 4} B) exceed the storage binding limit (${bindingLimit} B)`);

  const mProj = uploadMatrix(device, `${label}.proj`, [getTensor(w, n.dnQkv(li)), getTensor(w, n.dnZ(li)), getTensor(w, n.dnB(li)), getTensor(w, n.dnA(li))], maxBindingBytes);
  const mOut = uploadMatrix(device, `${label}.out`, [getTensor(w, n.dnOut(li))], maxBindingBytes);
  const conv = storageInit(device, `${label}.conv`, f32Vector(getTensor(w, n.dnConv(li))));
  const dnp = new Float32Array(2 * nV);
  dnp.set(f32Vector(getTensor(w, n.dnALog(li))), 0);
  dnp.set(f32Vector(getTensor(w, n.dnDtBias(li))), nV);
  const dnpBuf = storageInit(device, `${label}.dnp`, dnp);
  const normBuf = storageInit(device, `${label}.dnnorm`, f32Vector(getTensor(w, n.dnNorm(li))));
  const state = device.createBuffer({ label: `${label}.state`, size: Math.ceil((stateLen * 4) / 16) * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  const snap = device.createBuffer({ label: `${label}.snap`, size: Math.ceil((ROLLBACK_WINDOW * stateLen * 4) / 16) * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });

  const pProj = planMatmul(device, arena, mProj, { x: b.h, y: b.proj, outStride: PS });
  const pOut = planMatmul(device, arena, mOut, { x: b.on, y: b.x, outStride: H, accumulate: true });
  const convSlot = arena.add(packParams([convDim, K, PS, sLen, stateLen, 0, 0, 0]));
  const histSlot = arena.add(packParams([convDim, K, PS, sLen]));
  const prepSlot = arena.add(packParams([nK, dK, convDim, nK * dK, { f: Math.sqrt(dK) }, 0, 0, 0]));
  const recSlot = arena.add(packParams([nK, nV, dK, dV, convDim, PS, stateLen, convDim + vd, convDim + vd + nV, 0, 0, 0]));
  const normSlot = arena.add(packParams([nV, dV, PS, convDim, { f: c.rmsNormEps }, d.gateAct === 'sigmoid' ? 1 : 0, 0, 0]));

  return {
    owned: [conv, dnpBuf, normBuf, state, snap],
    mats: [mProj, mOut],
    weightBytes: mProj.bytes + mOut.bytes,
    state,
    snap,
    stateLen,
    build() {
      const dk = deviceKernels(device);
      const bg = (kind: keyof typeof dk.layouts, name: string, bufs: ({ b: GPUBuffer } | number)[]): GPUBindGroup =>
        device.createBindGroup({
          label: `${label}.${name}`,
          layout: dk.layouts[kind],
          entries: bufs.map((r, i) => ({ binding: i, resource: typeof r === 'number' ? arena.binding(r) : { buffer: r.b } })),
        });
      const convOp: Dispatch = {
        label: `${label}.conv`,
        pipelines: [dnConvPipeline(device)],
        bindGroup: bg('dnconv', 'conv', [convSlot, { b: b.proj }, { b: state }, { b: conv }, { b: b.y }, { b: snap }]),
        workgroups: (T) => [Math.ceil(convDim / DN_WG), T, 1],
      };
      const histOp: Dispatch = {
        label: `${label}.hist`,
        pipelines: [dnHistPipeline(device)],
        bindGroup: bg('dnhist', 'hist', [histSlot, { b: b.proj }, { b: state }]),
        workgroups: () => [Math.ceil(convDim / DN_WG), 1, 1],
      };
      const prepOp: Dispatch = {
        label: `${label}.prep`,
        pipelines: [dnPrepPipeline(device)],
        bindGroup: bg('dnprep', 'prep', [prepSlot, { b: b.y }]),
        workgroups: (T) => [2 * nK, T, 1],
      };
      const recOp: Dispatch = {
        label: `${label}.rec`,
        pipelines: [dnRecPipeline(device, dV)],
        bindGroup: bg('dnrec', 'rec', [recSlot, { b: state }, { b: snap }, { b: b.y }, { b: b.proj }, { b: dnpBuf }, { b: b.o }]),
        workgroups: () => [nV, 1, 1],
      };
      const normOp: Dispatch = {
        label: `${label}.outnorm`,
        pipelines: [dnNormPipeline(device)],
        bindGroup: bg('dnnorm', 'outnorm', [normSlot, { b: b.o }, { b: b.proj }, { b: normBuf }, { b: b.on }]),
        workgroups: (T) => [T * nV, 1, 1],
      };
      return [...pProj(), convOp, histOp, prepOp, recOp, normOp, ...pOut()];
    },
  };
}
