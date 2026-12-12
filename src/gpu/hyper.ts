/**
 * Dispatch planning of the Qwen4 hyper-connections and the per-layer n-gram embedding (math: src/cpu/hyper.ts,
 * kernels: shaders/hyper.ts).
 *
 * Hyper-connection around a block (the residual stream r is [T, c·H]; the block reads h [T, H] and accumulates
 * its output into z [T, H], which the mix zeroes first):
 *   hc_norm  r -> n [T, c·H]  |  matmul down n -> d [T, R]  |  d = silu(d / c)  |  matmul up d -> m [T, c·H]
 *   mix      (n, m, inject) -> h, inj [T, c], z = 0
 *   ... block ... (z += block output)
 *   inject   r += z ⊗ inj
 * PLE (before the attention mix of its layer; the n-gram embeddings `emb` [T, E] are looked up on the host):
 *   matmul key emb -> k [T, c·H]; hc_norm k -> kn | matmul value emb -> val [T, H] | hc_norm r -> qn
 *   gate (kn, qn, val) -> v [T, c·H] | hc_norm v -> hist[pos0 + t] | conv (v, hist) -> r += v + silu(conv)
 */
import { TensorNames } from '../model/config.js';
import { f32Vector, getTensor, type ModelWeights } from '../model/weights.js';
import { planMatmul, uploadMatrix, type GpuMatrix } from './matrix.js';
import {
  deviceKernels,
  hcInjectPipeline,
  hcMixPipeline,
  hcNormPipeline,
  hcScaleSiluPipeline,
  packParams,
  pleConvPipeline,
  pleGatePipeline,
  type Dispatch,
  type ParamArena,
} from './pipelines.js';
import { HC_WG } from './shaders/hyper.js';
import { SILU_FOLD as SILU_FOLD_GROUPS } from './moe.js';

export interface HyperBuffers {
  /** residual stream [CH, c·H] */
  r: GPUBuffer;
  /** block input [CH, H] */
  h: GPUBuffer;
  /** block output accumulator [CH, H] */
  z: GPUBuffer;
  /** [CH, c·H] scratch: normalized copies */
  n: GPUBuffer;
  /** [CH, c·H] scratch: mix weights (pre-sigmoid) */
  m: GPUBuffer;
  /** [CH, lowRank] */
  d: GPUBuffer;
  /** [CH, c] injection weights */
  inj: GPUBuffer;
}

export interface HyperPlan {
  owned: GPUBuffer[];
  mats: GpuMatrix[];
  weightBytes: number;
  /** norm, down, silu, up, mix (h, inj, z = 0) */
  mix(): Dispatch[];
  /** r += z ⊗ inj (absent for the head mixer) */
  inject?(): Dispatch[];
}

function storageInit(device: GPUDevice, label: string, data: Float32Array): GPUBuffer {
  const buf = device.createBuffer({ label, size: Math.max(16, Math.ceil(data.byteLength / 16) * 16), usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
  new Float32Array(buf.getMappedRange(0, data.byteLength)).set(data);
  buf.unmap();
  return buf;
}

const fold = (g: number): [number, number, number] => (g <= 65535 ? [g, 1, 1] : [SILU_FOLD_GROUPS, Math.ceil(g / SILU_FOLD_GROUPS), 1]);

/**
 * Plan one hyper-connection: tensors `names` (norm, down, up, inject?) of `w`. Without `inject` this is the head
 * mixer (h only).
 */
export function planHyper(
  device: GPUDevice,
  arena: ParamArena,
  w: ModelWeights,
  names: { norm: string; down: string; up: string; inject?: string },
  b: HyperBuffers,
  label: string,
  maxBindingBytes?: number,
): HyperPlan {
  const c = w.config;
  const nc = c.hyper!.count;
  const R = c.hyper!.lowRank;
  const H = c.hiddenSize;
  const cH = nc * H;
  const norm = storageInit(device, `${label}.norm`, f32Vector(getTensor(w, names.norm)));
  const inj = names.inject ? storageInit(device, `${label}.inject`, f32Vector(getTensor(w, names.inject))) : null;
  const mDown = uploadMatrix(device, `${label}.down`, [getTensor(w, names.down)], maxBindingBytes);
  const mUp = uploadMatrix(device, `${label}.up`, [getTensor(w, names.up)], maxBindingBytes);
  const pDown = planMatmul(device, arena, mDown, { x: b.n, y: b.d, outStride: R });
  const pUp = planMatmul(device, arena, mUp, { x: b.d, y: b.m, outStride: cH });
  const normSlot = arena.add(packParams([H / 4, { f: c.rmsNormEps }, nc, 0]));
  const siluSlot = arena.add(packParams([R, SILU_FOLD_GROUPS, { f: 1 / nc }, 0]));
  const mixSlot = arena.add(packParams([H, nc, inj ? 1 : 0, 0]));
  const injSlot = arena.add(packParams([H, nc, SILU_FOLD_GROUPS, 0]));
  // the head mixer writes neither INJ nor Z, but two writable bindings may not alias: give it two tiny unused buffers
  const unused = inj ? [] : [0, 1].map((k) => device.createBuffer({ label: `${label}.unused${k}`, size: 16, usage: GPUBufferUsage.STORAGE }));
  const owned = inj ? [norm, inj] : [norm, ...unused];
  const bg = (kind: 'rmsnorm' | 'silu' | 'hcmix' | 'hcinj', name: string, res: (GPUBuffer | number)[]): GPUBindGroup =>
    device.createBindGroup({
      label: `${label}.${name}`,
      layout: deviceKernels(device).layouts[kind],
      entries: res.map((r, i) => ({ binding: i, resource: typeof r === 'number' ? arena.binding(r) : { buffer: r } })),
    });
  const plan: HyperPlan = {
    owned,
    mats: [mDown, mUp],
    weightBytes: mDown.bytes + mUp.bytes,
    mix() {
      const dummy = deviceKernels(device).dummy;
      return [
        { label: `${label}.norm`, pipelines: [hcNormPipeline(device)], bindGroup: bg('rmsnorm', 'norm', [normSlot, b.r, b.n, norm]), workgroups: (T) => [nc, T, 1] },
        ...pDown(),
        { label: `${label}.silu`, pipelines: [hcScaleSiluPipeline(device)], bindGroup: bg('silu', 'silu', [siluSlot, dummy, b.d]), workgroups: (T) => fold(Math.ceil((T * R) / HC_WG)) },
        ...pUp(),
        { label: `${label}.mix`, pipelines: [hcMixPipeline(device)], bindGroup: bg('hcmix', 'mix', [mixSlot, b.n, b.m, inj ?? dummy, b.h, inj ? b.inj : unused[0], inj ? b.z : unused[1]]), workgroups: (T) => [T, 1, 1] },
      ];
    },
  };
  if (inj)
    plan.inject = () => [
      { label: `${label}.inj`, pipelines: [hcInjectPipeline(device)], bindGroup: bg('hcinj', 'inj', [injSlot, b.z, b.inj, b.r]), workgroups: (T) => fold(Math.ceil((T * cH) / HC_WG)) },
    ];
  return plan;
}

export interface PleBuffers {
  r: GPUBuffer;
  /** n-gram embeddings of the chunk [CH, E] */
  emb: GPUBuffer;
  /** [CH, c·H] scratch x3 */
  k: GPUBuffer;
  kn: GPUBuffer;
  qn: GPUBuffer;
  v: GPUBuffer;
  /** [CH, H] */
  val: GPUBuffer;
}

export interface PlePlan {
  owned: GPUBuffer[];
  mats: GpuMatrix[];
  weightBytes: number;
  /** normalized conv input of every position [maxSeq, c·H] */
  hist: GPUBuffer;
  build(): Dispatch[];
}

export function planPle(device: GPUDevice, arena: ParamArena, w: ModelWeights, li: number, b: PleBuffers, maxSeq: number, label: string, maxBindingBytes?: number): PlePlan {
  const c = w.config;
  const p = c.ple!;
  const nc = c.hyper!.count;
  const H = c.hiddenSize;
  const cH = nc * H;
  const n = TensorNames;
  const mKey = uploadMatrix(device, `${label}.key`, [getTensor(w, n.pleKey(li))], maxBindingBytes);
  const mVal = uploadMatrix(device, `${label}.value`, [getTensor(w, n.pleValue(li))], maxBindingBytes);
  const nKey = storageInit(device, `${label}.nkey`, f32Vector(getTensor(w, n.pleNormKey(li))));
  const nQuery = storageInit(device, `${label}.nquery`, f32Vector(getTensor(w, n.pleNormQuery(li))));
  const nConv = storageInit(device, `${label}.nconv`, f32Vector(getTensor(w, n.pleNormConv(li))));
  const conv = storageInit(device, `${label}.conv`, f32Vector(getTensor(w, n.pleConv(li))));
  const histBytes = maxSeq * cH * 4;
  if (histBytes > device.limits.maxStorageBufferBindingSize) throw new Error(`PLE history (${histBytes} B) exceeds the storage binding limit: lower maxSeq`);
  const hist = device.createBuffer({ label: `${label}.hist`, size: Math.max(16, histBytes), usage: GPUBufferUsage.STORAGE });
  const pKey = planMatmul(device, arena, mKey, { x: b.emb, y: b.k, outStride: cH });
  const pVal = planMatmul(device, arena, mVal, { x: b.emb, y: b.val, outStride: H });
  const normSlot = arena.add(packParams([H / 4, { f: c.rmsNormEps }, nc, 0]));
  const histSlot = arena.add(packParams([H / 4, { f: c.rmsNormEps }, nc, 1]));
  const gateSlot = arena.add(packParams([H, nc, { f: 1 / Math.sqrt(H) }, 0]));
  const convSlot = arena.add(packParams([cH, p.convKernel, p.ngramSize, SILU_FOLD_GROUPS]));
  return {
    owned: [nKey, nQuery, nConv, conv, hist],
    mats: [mKey, mVal],
    weightBytes: mKey.bytes + mVal.bytes,
    hist,
    build() {
      const dk = deviceKernels(device);
      const bg = (kind: 'rmsnorm' | 'ple4', name: string, res: (GPUBuffer | number)[]): GPUBindGroup =>
        device.createBindGroup({
          label: `${label}.${name}`,
          layout: dk.layouts[kind],
          entries: res.map((r, i) => ({ binding: i, resource: typeof r === 'number' ? arena.binding(r) : { buffer: r } })),
        });
      const norm = (name: string, slot: number, x: GPUBuffer, y: GPUBuffer, wn: GPUBuffer): Dispatch => ({
        label: `${label}.${name}`,
        pipelines: [hcNormPipeline(device)],
        bindGroup: bg('rmsnorm', name, [slot, x, y, wn]),
        workgroups: (T) => [nc, T, 1],
      });
      return [
        ...pKey(),
        norm('nkey', normSlot, b.k, b.kn, nKey),
        ...pVal(),
        norm('nquery', normSlot, b.r, b.qn, nQuery),
        { label: `${label}.gate`, pipelines: [pleGatePipeline(device)], bindGroup: bg('ple4', 'gate', [gateSlot, b.kn, b.qn, b.val, b.v]), workgroups: (T) => [nc, T, 1] },
        norm('nconv', histSlot, b.v, hist, nConv),
        { label: `${label}.conv`, pipelines: [pleConvPipeline(device)], bindGroup: bg('ple4', 'conv', [convSlot, b.v, hist, conv, b.r]), workgroups: (T) => fold(Math.ceil((T * cH) / HC_WG)) },
      ];
    },
  };
}
