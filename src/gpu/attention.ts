/**
 * Dispatch planning for the two-pass split-K attention (shaders/attention.ts), shared by the layer
 * executor and the one-shot runner in ops.ts.
 *
 * Scratch PART layout: [T, nH, nSeg, hd/4 + 1] vec4 (record = (m, l, 0, 0) then the hd accumulators),
 * nSeg = ceil(maxSeq / 256). Pass 1 grid = (nH, T, ceil((pos0+T)/256)), pass 2 grid = (nH, T).
 */
import { attentionCombinePipeline, attentionPipeline, deviceKernels, packParams, type Dispatch, type ParamArena } from './pipelines.js';
import { ATTN_SEG, attnPartStride4 } from './shaders/attention.js';

export interface AttentionShape {
  nH: number;
  nKv: number;
  hd: number;
  maxSeq: number;
}

export function attnSegments(maxSeq: number): number {
  return Math.ceil(maxSeq / ATTN_SEG);
}

/** Bytes of the PART scratch for `tokens` tokens. */
export function attnScratchBytes(s: AttentionShape, tokens: number): number {
  return tokens * s.nH * attnSegments(s.maxSeq) * attnPartStride4(s.hd) * 16;
}

export interface AttentionBuffers {
  q: GPUBuffer;
  /** f16 KV cache [maxSeq, nKv, hd] as packed u32 half pairs (maxSeq·nKv·hd·2 bytes) */
  kc: GPUBuffer;
  vc: GPUBuffer;
  part: GPUBuffer;
  out: GPUBuffer;
}

/** Register the uniform; the returned builder creates the two dispatches after arena.finalize(). */
export function planAttention(device: GPUDevice, arena: ParamArena, s: AttentionShape, b: AttentionBuffers, label: string): () => Dispatch[] {
  const nSeg = attnSegments(s.maxSeq);
  const slot = arena.add(packParams([s.nH, s.nKv, s.nH / s.nKv, { f: 1 / Math.sqrt(s.hd) }, nSeg, 0, 0, 0]));
  return () => {
    const dk = deviceKernels(device);
    const part: Dispatch = {
      label: `${label}.attn`,
      pipelines: [attentionPipeline(device, s.hd)],
      bindGroup: device.createBindGroup({
        label: `${label}.attn`,
        layout: dk.layouts.attn,
        entries: [
          { binding: 0, resource: arena.binding(slot) },
          { binding: 1, resource: { buffer: b.q } },
          { binding: 2, resource: { buffer: b.kc } },
          { binding: 3, resource: { buffer: b.vc } },
          { binding: 4, resource: { buffer: b.part } },
        ],
      }),
      // the segment count depends on pos0, which the encoder supplies via workgroupsAt()
      workgroups: (T) => [s.nH, T, nSeg],
      workgroupsAt: (T, pos0) => [s.nH, T, Math.ceil((pos0 + T) / ATTN_SEG)],
    };
    const combine: Dispatch = {
      label: `${label}.combine`,
      pipelines: [attentionCombinePipeline(device, s.hd)],
      bindGroup: device.createBindGroup({
        label: `${label}.combine`,
        layout: dk.layouts.combine,
        entries: [
          { binding: 0, resource: arena.binding(slot) },
          { binding: 1, resource: { buffer: b.part } },
          { binding: 2, resource: { buffer: b.out } },
        ],
      }),
      workgroups: (T) => [s.nH, T, 1],
    };
    return [part, combine];
  };
}
