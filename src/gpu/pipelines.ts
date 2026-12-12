/**
 * Per-device kernel infrastructure: explicit bind-group layouts, a compute-pipeline cache, the static
 * parameter arena and the dynamic "step" uniform.
 *
 * Layouts are explicit (not 'auto') because group(1) needs `hasDynamicOffset`, and so one bind group
 * works with both the T=1 and the prefill variant of a pipeline. Pipelines and layouts are cached per
 * GPUDevice, so several executors on the same device (e.g. a 3-way split in one process) share the
 * exact same compiled programs — a prerequisite for bit-identical results across splits.
 *
 * ParamArena: every dispatch's static parameters (shapes, strides, flags) live in one uniform buffer,
 * one 256-byte slot each (minUniformBufferOffsetAlignment), deduplicated by content and written once.
 *
 * StepUniform: `Step { T, pos0 }` per prefill chunk, one 256-byte slot per chunk, bound at group(1)
 * with a dynamic offset. All slots of a forward are written with one writeBuffer before the submit.
 */
import type { WeightDType } from '../model/config.js';
import { STEP_BYTES, UNIFORM_SLOT } from './shaders/common.js';
import { matmulSharedBytes, matmulVariant, matmulVariantIndex, matmulVariantKey, matmulWGSL } from './shaders/matmul.js';
import { RMSNORM_WGSL } from './shaders/norm.js';
import { QKV_POST_WGSL } from './shaders/qkv.js';
import { attentionCombineWGSL, attentionPartWGSL } from './shaders/attention.js';
import { COPY_WGSL, GATE_MUL_WGSL, SILU_MUL_WGSL } from './shaders/elementwise.js';
import { gatherVariantKey, gatherWGSL, MOE_COMBINE_WGSL, TOPK_WGSL } from './shaders/moe.js';
import { HC_INJECT_WGSL, HC_MIX_WGSL, HC_NORM_WGSL, HC_SCALE_SILU_WGSL, PLE_CONV_WGSL, PLE_GATE_WGSL } from './shaders/hyper.js';
import { DN_CONV_WGSL, DN_HIST_WGSL, DN_OUTNORM_WGSL, DN_PREP_WGSL, dnRecWGSL } from './shaders/deltanet.js';

export type KernelKind = 'matmul' | 'rmsnorm' | 'qkv' | 'attn' | 'combine' | 'silu' | 'gather' | 'topk' | 'moecomb' | 'dnconv' | 'dnhist' | 'dnprep' | 'dnrec' | 'dnnorm' | 'hcmix' | 'hcinj' | 'ple4';

interface DeviceKernels {
  step: GPUBindGroupLayout;
  layouts: Record<KernelKind, GPUBindGroupLayout>;
  pipelineLayouts: Record<KernelKind, GPUPipelineLayout>;
  pipes: Map<string, GPUComputePipeline>;
  dummy: GPUBuffer;
}

const perDevice = new WeakMap<GPUDevice, DeviceKernels>();

function bgl(device: GPUDevice, label: string, kinds: ('uniform' | 'ro' | 'rw')[]): GPUBindGroupLayout {
  return device.createBindGroupLayout({
    label,
    entries: kinds.map((k, i) => ({
      binding: i,
      visibility: GPUShaderStage.COMPUTE,
      buffer: { type: k === 'uniform' ? 'uniform' : k === 'ro' ? 'read-only-storage' : 'storage' },
    })),
  });
}

export function deviceKernels(device: GPUDevice): DeviceKernels {
  let k = perDevice.get(device);
  if (k) return k;
  const step = device.createBindGroupLayout({
    label: 'nm.step',
    entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: STEP_BYTES } }],
  });
  const layouts: Record<KernelKind, GPUBindGroupLayout> = {
    matmul: bgl(device, 'nm.matmul', ['uniform', 'ro', 'rw', 'ro', 'ro']),
    rmsnorm: bgl(device, 'nm.rmsnorm', ['uniform', 'ro', 'rw', 'ro']),
    qkv: bgl(device, 'nm.qkv', ['uniform', 'ro', 'rw', 'rw', 'rw', 'ro', 'ro']),
    attn: bgl(device, 'nm.attn', ['uniform', 'ro', 'ro', 'ro', 'rw']),
    combine: bgl(device, 'nm.combine', ['uniform', 'ro', 'rw']),
    silu: bgl(device, 'nm.silu', ['uniform', 'ro', 'rw']),
    gather: bgl(device, 'nm.gather', ['uniform', 'ro', 'rw', 'ro', 'ro', 'ro']),
    topk: bgl(device, 'nm.topk', ['uniform', 'ro', 'rw']),
    moecomb: bgl(device, 'nm.moecomb', ['uniform', 'rw', 'ro', 'ro', 'ro', 'ro', 'ro']),
    dnconv: bgl(device, 'nm.dnconv', ['uniform', 'ro', 'ro', 'ro', 'rw', 'rw']),
    dnhist: bgl(device, 'nm.dnhist', ['uniform', 'ro', 'rw']),
    dnprep: bgl(device, 'nm.dnprep', ['uniform', 'rw']),
    dnrec: bgl(device, 'nm.dnrec', ['uniform', 'rw', 'rw', 'ro', 'ro', 'ro', 'rw']),
    dnnorm: bgl(device, 'nm.dnnorm', ['uniform', 'ro', 'ro', 'ro', 'rw']),
    hcmix: bgl(device, 'nm.hcmix', ['uniform', 'ro', 'ro', 'ro', 'rw', 'rw', 'rw']),
    hcinj: bgl(device, 'nm.hcinj', ['uniform', 'ro', 'ro', 'rw']),
    ple4: bgl(device, 'nm.ple4', ['uniform', 'ro', 'ro', 'ro', 'rw']),
  };
  const pipelineLayouts = Object.fromEntries(
    (Object.keys(layouts) as KernelKind[]).map((kk) => [kk, device.createPipelineLayout({ label: `nm.${kk}`, bindGroupLayouts: [layouts[kk], step] })]),
  ) as Record<KernelKind, GPUPipelineLayout>;
  const dummy = device.createBuffer({ label: 'nm.dummy', size: 16, usage: GPUBufferUsage.STORAGE });
  k = { step, layouts, pipelineLayouts, pipes: new Map(), dummy };
  perDevice.set(device, k);
  return k;
}

function pipeline(device: GPUDevice, kind: KernelKind, key: string, code: () => string): GPUComputePipeline {
  const dk = deviceKernels(device);
  const full = `${kind}:${key}`;
  let p = dk.pipes.get(full);
  if (!p) {
    const module = device.createShaderModule({ label: `nm.${full}`, code: code() });
    p = device.createComputePipeline({ label: `nm.${full}`, layout: dk.pipelineLayouts[kind], compute: { module, entryPoint: 'main' } });
    dk.pipes.set(full, p);
  }
  return p;
}

/** Matmul pipeline for a chunk of T tokens (decode variant for T == 1, prefill variant otherwise). */
export function matmulPipeline(device: GPUDevice, dtype: WeightDType, T: number, rows = 0, cols = 0): GPUComputePipeline {
  let v = matmulVariant(T, rows, cols);
  // devices with less workgroup memory than the x-tile variant needs run the plain variant (same numerics)
  if (v.slm && matmulSharedBytes(v) > device.limits.maxComputeWorkgroupStorageSize) v = { ...v, slm: false };
  return pipeline(device, 'matmul', matmulVariantKey(dtype, v), () => matmulWGSL(dtype, v));
}
export function rmsnormPipeline(device: GPUDevice): GPUComputePipeline {
  return pipeline(device, 'rmsnorm', '', () => RMSNORM_WGSL);
}
export function qkvPipeline(device: GPUDevice): GPUComputePipeline {
  return pipeline(device, 'qkv', '', () => QKV_POST_WGSL);
}
/** Attention pass 1 (per 256-key segment partials). */
export function attentionPipeline(device: GPUDevice, headDim: number): GPUComputePipeline {
  return pipeline(device, 'attn', String(headDim), () => attentionPartWGSL(headDim));
}
/** Attention pass 2 (ordered merge of the segment partials). */
export function attentionCombinePipeline(device: GPUDevice, headDim: number): GPUComputePipeline {
  return pipeline(device, 'combine', String(headDim), () => attentionCombineWGSL(headDim));
}
export function siluPipeline(device: GPUDevice): GPUComputePipeline {
  return pipeline(device, 'silu', '', () => SILU_MUL_WGSL);
}
/** sigmoid-gate multiply A *= sigmoid(G) (binds with the 'silu' layout). */
export function gateMulPipeline(device: GPUDevice): GPUComputePipeline {
  return pipeline(device, 'silu', 'gatemul', () => GATE_MUL_WGSL);
}
/** elementwise copy Y = X (binds with the 'silu' layout). */
export function copyPipeline(device: GPUDevice): GPUComputePipeline {
  return pipeline(device, 'silu', 'copy', () => COPY_WGSL);
}
/** Gathered (per-slot expert) matvec for one weight dtype. */
export function gatherPipeline(device: GPUDevice, dtype: WeightDType): GPUComputePipeline {
  return pipeline(device, 'gather', gatherVariantKey(dtype), () => gatherWGSL(dtype));
}
export function topkPipeline(device: GPUDevice): GPUComputePipeline {
  return pipeline(device, 'topk', '', () => TOPK_WGSL);
}
export function moeCombinePipeline(device: GPUDevice): GPUComputePipeline {
  return pipeline(device, 'moecomb', '', () => MOE_COMBINE_WGSL);
}
export function dnConvPipeline(device: GPUDevice): GPUComputePipeline {
  return pipeline(device, 'dnconv', '', () => DN_CONV_WGSL);
}
export function dnHistPipeline(device: GPUDevice): GPUComputePipeline {
  return pipeline(device, 'dnhist', '', () => DN_HIST_WGSL);
}
export function dnPrepPipeline(device: GPUDevice): GPUComputePipeline {
  return pipeline(device, 'dnprep', '', () => DN_PREP_WGSL);
}
export function dnRecPipeline(device: GPUDevice, dV: number): GPUComputePipeline {
  return pipeline(device, 'dnrec', String(dV), () => dnRecWGSL(dV));
}
export function dnNormPipeline(device: GPUDevice): GPUComputePipeline {
  return pipeline(device, 'dnnorm', '', () => DN_OUTNORM_WGSL);
}

/** Grouped RMSNorm of the hyper-connection copies (binds with the 'rmsnorm' layout). */
export function hcNormPipeline(device: GPUDevice): GPUComputePipeline {
  return pipeline(device, 'rmsnorm', 'hc', () => HC_NORM_WGSL);
}
/** D = silu(D / c) (binds with the 'silu' layout). */
export function hcScaleSiluPipeline(device: GPUDevice): GPUComputePipeline {
  return pipeline(device, 'silu', 'hcsilu', () => HC_SCALE_SILU_WGSL);
}
export function hcMixPipeline(device: GPUDevice): GPUComputePipeline {
  return pipeline(device, 'hcmix', '', () => HC_MIX_WGSL);
}
export function hcInjectPipeline(device: GPUDevice): GPUComputePipeline {
  return pipeline(device, 'hcinj', '', () => HC_INJECT_WGSL);
}
export function pleGatePipeline(device: GPUDevice): GPUComputePipeline {
  return pipeline(device, 'ple4', 'gate', () => PLE_GATE_WGSL);
}
export function pleConvPipeline(device: GPUDevice): GPUComputePipeline {
  return pipeline(device, 'ple4', 'conv', () => PLE_CONV_WGSL);
}

/** Pack a uniform record: integers as u32, `{ f: x }` as f32. */
export function packParams(words: (number | { f: number })[]): Uint8Array {
  const buf = new ArrayBuffer(Math.max(16, Math.ceil((words.length * 4) / 16) * 16));
  const u = new Uint32Array(buf);
  const f = new Float32Array(buf);
  words.forEach((w, i) => {
    if (typeof w === 'number') {
      if (!Number.isInteger(w) || w < 0 || w > 0xffffffff) throw new Error(`packParams: bad u32 ${w}`);
      u[i] = w;
    } else f[i] = w.f;
  });
  return new Uint8Array(buf);
}

/** Static uniforms of many dispatches in one buffer (two-phase: add() everything, then finalize()). */
export class ParamArena {
  private readonly records: Uint8Array[] = [];
  private readonly index = new Map<string, number>();
  private buffer: GPUBuffer | null = null;

  add(rec: Uint8Array): number {
    if (this.buffer) throw new Error('ParamArena: already finalized');
    if (rec.byteLength > UNIFORM_SLOT) throw new Error('ParamArena: record too large');
    const key = Array.from(rec).join(',');
    let slot = this.index.get(key);
    if (slot === undefined) {
      slot = this.records.length;
      this.records.push(rec);
      this.index.set(key, slot);
    }
    return slot;
  }

  finalize(device: GPUDevice, label: string): GPUBuffer {
    const size = Math.max(1, this.records.length) * UNIFORM_SLOT;
    const buf = device.createBuffer({ label, size, usage: GPUBufferUsage.UNIFORM, mappedAtCreation: true });
    const dst = new Uint8Array(buf.getMappedRange());
    this.records.forEach((r, i) => dst.set(r, i * UNIFORM_SLOT));
    buf.unmap();
    this.buffer = buf;
    return buf;
  }

  binding(slot: number): GPUBufferBinding {
    if (!this.buffer) throw new Error('ParamArena: not finalized');
    return { buffer: this.buffer, offset: slot * UNIFORM_SLOT, size: this.records[slot].byteLength };
  }

  destroy(): void {
    this.buffer?.destroy();
    this.buffer = null;
  }
}

/** Per-forward dynamic uniform `Step { T, pos0 }`, one slot per chunk. */
export class StepUniform {
  private buffer: GPUBuffer | null = null;
  private bg: GPUBindGroup | null = null;
  private slots = 0;
  constructor(
    private readonly device: GPUDevice,
    private readonly label: string,
  ) {}

  /** Write the slots for this forward (grows the buffer if needed) and return the bind group. */
  write(steps: { T: number; pos0: number; snapBase?: number; snapOn?: boolean }[]): GPUBindGroup {
    if (steps.length > this.slots || !this.buffer || !this.bg) {
      this.buffer?.destroy();
      this.slots = Math.max(steps.length, this.slots * 2, 4);
      this.buffer = this.device.createBuffer({ label: this.label, size: this.slots * UNIFORM_SLOT, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.bg = this.device.createBindGroup({
        label: this.label,
        layout: deviceKernels(this.device).step,
        entries: [{ binding: 0, resource: { buffer: this.buffer, offset: 0, size: STEP_BYTES } }],
      });
    }
    const data = new Uint32Array((steps.length * UNIFORM_SLOT) / 4);
    steps.forEach((s, i) => {
      data[(i * UNIFORM_SLOT) / 4] = s.T;
      data[(i * UNIFORM_SLOT) / 4 + 1] = s.pos0;
      data[(i * UNIFORM_SLOT) / 4 + 2] = s.snapBase ?? 0;
      data[(i * UNIFORM_SLOT) / 4 + 3] = s.snapOn ? 1 : 0;
    });
    this.device.queue.writeBuffer(this.buffer, 0, data);
    return this.bg;
  }

  destroy(): void {
    this.buffer?.destroy();
    this.buffer = null;
    this.bg = null;
    this.slots = 0;
  }
}

/** One recorded dispatch. `pipelines[0]` is used for T == 1, `pipelines[1]` (if any) for T > 1. */
export interface Dispatch {
  label: string;
  /** [T == 1, T > 1] or, for matmuls, [T == 1, 1 < T <= smallT, T > smallT] (encodeDispatches picks by T) */
  pipelines: [GPUComputePipeline, GPUComputePipeline?, GPUComputePipeline?];
  bindGroup: GPUBindGroup;
  /** Workgroup counts for a chunk of T tokens. */
  workgroups(T: number): [number, number, number];
  /** Position-dependent grid (overrides workgroups when present), e.g. attention segments. */
  workgroupsAt?(T: number, pos0: number): [number, number, number];
}

export function encodeDispatches(pass: GPUComputePassEncoder, ops: Dispatch[], step: GPUBindGroup, slot: number, T: number, pos0 = 0): void {
  // group 1 (the step uniform) has the same layout in every pipeline layout, so it stays bound across setPipeline:
  // set it once per call; consecutive dispatches of the same pipeline skip setPipeline (fewer API calls per token)
  pass.setBindGroup(1, step, [slot * UNIFORM_SLOT]);
  let last: GPUComputePipeline | null = null;
  const vi = matmulVariantIndex(T);
  for (const op of ops) {
    // pipelines = [T == 1, small T (matmuls only), large T]; ops with two variants use [T == 1, T > 1]
    const p = (vi === 2 ? op.pipelines[2] : undefined) ?? (vi >= 1 ? op.pipelines[1] : undefined) ?? op.pipelines[0];
    if (p !== last) pass.setPipeline(p);
    last = p;
    pass.setBindGroup(0, op.bindGroup);
    const [x, y, z] = op.workgroupsAt ? op.workgroupsAt(T, pos0) : op.workgroups(T);
    pass.dispatchWorkgroups(x, y, z);
  }
}

