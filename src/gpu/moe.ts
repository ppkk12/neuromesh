/**
 * Dispatch planning of the MoE FFN of one layer (math: src/cpu/kernels.ts moeFfn; kernels: shaders/moe.ts).
 *
 *   router matmul  h2 -> rt [T, E]                      (regular f32-output matmul)
 *   topk           rt -> sel (expert ids + weights per token)
 *   gather gate, up  h2 -> egu [T·k, 2·Ie]              (per slot: the rows of its expert)
 *   silu·mul       egu -> eact [T·k, Ie]
 *   gather down    eact -> contrib [T·k, H]
 *   [shared expert: matmul [gate;up] -> gu, silu·mul -> act, matmul down -> sh]    (regular path)
 *   combine        x += Σ_j w_j contrib[t,j] [+ sigmoid(h2·shared_gate)·sh]
 */
import { TensorNames } from '../model/config.js';
import { f32Vector, getTensor, type ModelWeights } from '../model/weights.js';
import { destroyMatrix, planMatmul, uploadMatrix, type GpuMatrix } from './matrix.js';
import { deviceKernels, gatherPipeline, moeCombinePipeline, packParams, siluPipeline, topkPipeline, type Dispatch, type ParamArena } from './pipelines.js';
import { EW_WG } from './shaders/elementwise.js';
import { gatherWorkgroups } from './shaders/moe.js';

export const SILU_FOLD = 32768;

/** Buffers the MoE block of one layer works on (shared by all layers of an executor). */
export interface MoeBuffers {
  /** residual stream [T, H] */
  x: GPUBuffer;
  /** rmsnorm(x, ffn_norm) [T, H] */
  h: GPUBuffer;
  /** router logits [T, E] */
  rt: GPUBuffer;
  /** expert ids [cap·k] u32 then weights [cap·k] f32 */
  sel: GPUBuffer;
  /** [cap·k, 2·Ie] */
  egu: GPUBuffer;
  /** [cap·k, Ie] */
  eact: GPUBuffer;
  /** [cap·k, H] */
  contrib: GPUBuffer;
  /** shared expert scratch [cap, 2·Is] / [cap, Is] / output [cap, H] */
  gu: GPUBuffer;
  act: GPUBuffer;
  sh: GPUBuffer;
}

export interface MoePlan {
  build(): Dispatch[];
  owned: GPUBuffer[];
  mats: GpuMatrix[];
  weightBytes: number;
}

function storageInit(device: GPUDevice, label: string, data: Float32Array): GPUBuffer {
  const buf = device.createBuffer({ label, size: Math.max(16, Math.ceil(data.byteLength / 16) * 16), usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
  new Float32Array(buf.getMappedRange(), 0, data.length).set(data);
  buf.unmap();
  return buf;
}

/** Elementwise silu(gate)·up of `rowMul` (0 = 1) rows per token, rows of 2·i elements [gate | up]. */
export function planSilu(device: GPUDevice, arena: ParamArena, gu: GPUBuffer, act: GPUBuffer, i: number, rowMul: number, label: string): () => Dispatch {
  const slot = arena.add(packParams([i / 4, SILU_FOLD, rowMul, 0]));
  return () => ({
    label,
    pipelines: [siluPipeline(device)],
    bindGroup: device.createBindGroup({
      label,
      layout: deviceKernels(device).layouts.silu,
      entries: [
        { binding: 0, resource: arena.binding(slot) },
        { binding: 1, resource: { buffer: gu } },
        { binding: 2, resource: { buffer: act } },
      ],
    }),
    workgroups: (T) => {
      const g = Math.ceil((T * Math.max(rowMul, 1) * i) / 4 / EW_WG);
      return g <= 65535 ? [g, 1, 1] : [SILU_FOLD, Math.ceil(g / SILU_FOLD), 1];
    },
  });
}

interface GatherBinding {
  x: GPUBuffer;
  y: GPUBuffer;
  sel: GPUBuffer;
  outStride: number;
  outCol0: number;
  /** rows of one expert in the stacked matrix */
  rpe: number;
  /** x row of slot s = s / xDiv */
  xDiv: number;
  /** slots per token (dispatch size = T · k) */
  k: number;
}

function planGather(device: GPUDevice, arena: ParamArena, m: GpuMatrix, b: GatherBinding): () => Dispatch[] {
  const nb = m.cols / 32;
  const slots = m.parts.map((p) => arena.add(packParams([p.rows, nb, m.cols / 4, b.outStride, b.outCol0, b.rpe, p.outCol0, b.xDiv])));
  return () => {
    const dk = deviceKernels(device);
    return m.parts.map((p, i) => ({
      label: `${m.label}.p${i}`,
      pipelines: [gatherPipeline(device, p.dtype)],
      bindGroup: device.createBindGroup({
        label: `${m.label}.p${i}`,
        layout: dk.layouts.gather,
        entries: [
          { binding: 0, resource: arena.binding(slots[i]) },
          { binding: 1, resource: { buffer: b.x } },
          { binding: 2, resource: { buffer: b.y } },
          { binding: 3, resource: { buffer: p.w } },
          { binding: 4, resource: { buffer: p.sc ?? dk.dummy } },
          { binding: 5, resource: { buffer: b.sel } },
        ],
      }),
      workgroups: (T: number) => gatherWorkgroups(b.rpe, T * b.k),
    }));
  };
}

/**
 * Upload the weights of the MoE FFN of layer `li` and register its uniforms. `cap` = max tokens per chunk (the SEL
 * weight region starts at cap·k). Call build() after arena.finalize().
 */
export function planMoe(device: GPUDevice, arena: ParamArena, w: ModelWeights, li: number, b: MoeBuffers, cap: number, label: string, maxBindingBytes?: number): MoePlan {
  const c = w.config;
  const m = c.moe!;
  const n = TensorNames;
  const H = c.hiddenSize;
  const Ie = m.expertIntermediateSize;
  const Is = m.sharedExpertIntermediateSize;
  const E = m.numExperts;
  const k = m.numExpertsPerTok;
  const mats: GpuMatrix[] = [];
  const owned: GPUBuffer[] = [];
  const up = (name: string, tensors: ReturnType<typeof getTensor>[], align = 1): GpuMatrix => {
    const mat = uploadMatrix(device, `${label}.${name}`, tensors, maxBindingBytes, align);
    mats.push(mat);
    return mat;
  };
  const mRouter = up('router', [getTensor(w, n.router(li))]);
  const mEg = up('egate', [getTensor(w, n.expGate(li))], Ie);
  const mEu = up('eup', [getTensor(w, n.expUp(li))], Ie);
  const mEd = up('edown', [getTensor(w, n.expDown(li))], H);
  const hasShared = Is > 0;
  const hasGate = hasShared && m.sharedExpertGate;
  const mShGu = hasShared ? up('shgu', [getTensor(w, n.shGate(li)), getTensor(w, n.shUp(li))]) : null;
  const mShDown = hasShared ? up('shdown', [getTensor(w, n.shDown(li))]) : null;
  let sgBuf: GPUBuffer | null = null;
  if (hasGate) {
    sgBuf = storageInit(device, `${label}.shared_gate`, f32Vector(getTensor(w, n.shScale(li))));
    owned.push(sgBuf);
  }
  const weightBytes = mats.reduce((s, x) => s + x.bytes, 0);

  const pRouter = planMatmul(device, arena, mRouter, { x: b.h, y: b.rt, outStride: E });
  const pEg = planGather(device, arena, mEg, { x: b.h, y: b.egu, sel: b.sel, outStride: 2 * Ie, outCol0: 0, rpe: Ie, xDiv: k, k });
  const pEu = planGather(device, arena, mEu, { x: b.h, y: b.egu, sel: b.sel, outStride: 2 * Ie, outCol0: Ie, rpe: Ie, xDiv: k, k });
  const pEd = planGather(device, arena, mEd, { x: b.eact, y: b.contrib, sel: b.sel, outStride: H, outCol0: 0, rpe: H, xDiv: 1, k });
  const pSilu = planSilu(device, arena, b.egu, b.eact, Ie, k, `${label}.esilu`);
  const pShGu = mShGu ? planMatmul(device, arena, mShGu, { x: b.h, y: b.gu, outStride: 2 * Is }) : null;
  const pShSilu = hasShared ? planSilu(device, arena, b.gu, b.act, Is, 0, `${label}.shsilu`) : null;
  const pShDown = mShDown ? planMatmul(device, arena, mShDown, { x: b.act, y: b.sh, outStride: H }) : null;
  const topkSlot = arena.add(packParams([E, k, m.normTopkProb ? 1 : 0, cap * k]));
  const combSlot = arena.add(packParams([H, k, cap * k, (hasShared ? 1 : 0) | (hasGate ? 2 : 0)]));

  return {
    owned,
    mats,
    weightBytes,
    build() {
      const dk = deviceKernels(device);
      const topk: Dispatch = {
        label: `${label}.topk`,
        pipelines: [topkPipeline(device)],
        bindGroup: device.createBindGroup({
          label: `${label}.topk`,
          layout: dk.layouts.topk,
          entries: [
            { binding: 0, resource: arena.binding(topkSlot) },
            { binding: 1, resource: { buffer: b.rt } },
            { binding: 2, resource: { buffer: b.sel } },
          ],
        }),
        workgroups: (T) => [Math.ceil(T / 64), 1, 1],
      };
      const comb: Dispatch = {
        label: `${label}.combine`,
        pipelines: [moeCombinePipeline(device)],
        bindGroup: device.createBindGroup({
          label: `${label}.combine`,
          layout: dk.layouts.moecomb,
          entries: [
            { binding: 0, resource: arena.binding(combSlot) },
            { binding: 1, resource: { buffer: b.x } },
            { binding: 2, resource: { buffer: b.h } },
            { binding: 3, resource: { buffer: b.contrib } },
            { binding: 4, resource: { buffer: b.sel } },
            { binding: 5, resource: { buffer: hasShared ? b.sh : dk.dummy } },
            { binding: 6, resource: { buffer: sgBuf ?? dk.dummy } },
          ],
        }),
        workgroups: (T) => [T, 1, 1],
      };
      return [
        ...pRouter(),
        topk,
        ...pEg(),
        ...pEu(),
        pSilu(),
        ...pEd(),
        ...(pShGu ? [...pShGu(), pShSilu!(), ...pShDown!()] : []),
        comb,
      ];
    },
  };
}

export { destroyMatrix };
