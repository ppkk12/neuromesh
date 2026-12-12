/**
 * Weight-matrix upload and repacking for the matmul kernel (see shaders/matmul.ts for the GPU layout).
 *
 * A *logical* matrix is the row-concatenation of one or more tensors that share the input dimension,
 * e.g. [q; k; v] or [gate; up]; its output row r lands in Y[t, outCol0 + r]. It is stored as *parts*:
 *  - consecutive tensors with the same dtype are fused into one part (one dispatch instead of three),
 *  - a part never exceeds the device's max storage binding size, so large matrices (LM head
 *    151936 x 1024 f32 = 622 MB on a 128 MiB browser limit) are split by rows into several parts.
 * Each output row is computed by exactly the same code with the same reduction order whatever the
 * part structure, so fusing/splitting never changes a single bit of the result.
 *
 * Repacking (byte layouts from src/model/quant.ts):
 *   f32 / f16 / bf16 : raw rows copied as is (already 4-byte aligned per 32-column block)
 *   q8_0             : 34-byte blocks -> f32 scale array + 32 quant bytes per block
 *   q4_0             : 18-byte blocks -> f32 scale array + 16 nibble bytes per block
 * Data is written straight into mappedAtCreation buffers (no intermediate full-size copy).
 */
import type { WeightDType } from '../model/config.js';
import { F16_TABLE, Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK, rowBytes } from '../model/quant.js';
import type { WeightTensor } from '../model/weights.js';
import { deviceKernels, matmulPipeline, packParams, type Dispatch, type ParamArena } from './pipelines.js';
import { isQuantDType, MATMUL_TUNING, matmulWorkgroups } from './shaders/matmul.js';

export interface GpuMatrixPart {
  dtype: WeightDType;
  rows: number;
  /** column of the logical output where this part's row 0 goes */
  outCol0: number;
  w: GPUBuffer;
  sc: GPUBuffer | null;
}

export interface GpuMatrix {
  label: string;
  rows: number;
  cols: number;
  parts: GpuMatrixPart[];
  /** GPU bytes held */
  bytes: number;
}

/** GPU bytes per row of the packed quant / weight array. */
export function gpuRowBytes(dtype: WeightDType, cols: number): number {
  const nb = cols / QK;
  switch (dtype) {
    case 'f32':
      return cols * 4;
    case 'f16':
    case 'bf16':
      return cols * 2;
    case 'q8_0':
      return nb * 32;
    case 'q4_0':
      return nb * 16;
  }
}

interface Segment {
  t: WeightTensor;
  row0: number;
  rows: number;
}

function fillPart(dtype: WeightDType, cols: number, segs: Segment[], wDst: Uint8Array, scDst: Float32Array | null): void {
  const nb = cols / QK;
  let rowOut = 0;
  for (const s of segs) {
    const data = s.t.data;
    const srb = rowBytes(dtype, cols);
    if (!isQuantDType(dtype)) {
      const n = s.rows * srb;
      wDst.set(data.subarray(s.row0 * srb, s.row0 * srb + n), rowOut * srb);
    } else {
      const bb = dtype === 'q8_0' ? Q8_0_BLOCK_BYTES : Q4_0_BLOCK_BYTES;
      const qb = bb - 2;
      const blocks = s.rows * nb;
      const src0 = s.row0 * srb;
      const dstBlock0 = rowOut * nb;
      for (let b = 0; b < blocks; b++) {
        const o = src0 + b * bb;
        scDst![dstBlock0 + b] = F16_TABLE[data[o] | (data[o + 1] << 8)];
        const d = (dstBlock0 + b) * qb;
        for (let j = 0; j < qb; j++) wDst[d + j] = data[o + 2 + j];
      }
    }
    rowOut += s.rows;
  }
}

/**
 * Upload `tensors` (all [*, cols]) as one logical matrix. `maxBindingBytes` defaults to the device's
 * min(maxStorageBufferBindingSize, maxBufferSize); tests pass a small value to exercise row splitting.
 * `rowAlign` (MoE expert stacks): every part except the last holds a multiple of `rowAlign` rows, so a part never
 * cuts an expert in two (single tensor per call).
 */
export function uploadMatrix(device: GPUDevice, label: string, tensors: WeightTensor[], maxBindingBytes?: number, rowAlign = 1): GpuMatrix {
  if (tensors.length === 0) throw new Error('uploadMatrix: no tensors');
  const cols = tensors[0].shape[1];
  for (const t of tensors) {
    if (t.shape.length !== 2 || t.shape[1] !== cols) throw new Error(`uploadMatrix ${label}: ${t.name} shape [${t.shape}] incompatible`);
    if (cols % QK !== 0) throw new Error(`uploadMatrix ${label}: cols ${cols} not a multiple of 32`);
    if (t.data.byteLength !== t.shape[0] * rowBytes(t.dtype, cols)) throw new Error(`uploadMatrix ${label}: ${t.name} byte size mismatch`);
  }
  const limit = Math.min(maxBindingBytes ?? Infinity, device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
  // build parts: lists of row segments with a common dtype, each within the binding limit
  const groups: { dtype: WeightDType; rows: number; segs: Segment[] }[] = [];
  for (const t of tensors) {
    let maxRows = Math.floor(limit / gpuRowBytes(t.dtype, cols));
    if (rowAlign > 1) maxRows = Math.floor(maxRows / rowAlign) * rowAlign;
    if (maxRows < 1) throw new Error(`uploadMatrix ${label}: ${rowAlign > 1 ? `one expert (${rowAlign} rows)` : 'one row'} exceeds the binding limit`);
    if (rowAlign > 1 && (tensors.length > 1 || t.shape[0] % rowAlign !== 0)) throw new Error(`uploadMatrix ${label}: rowAlign ${rowAlign} needs one tensor with a multiple of ${rowAlign} rows`);
    let row0 = 0;
    while (row0 < t.shape[0]) {
      let g = groups[groups.length - 1];
      if (!g || g.dtype !== t.dtype || g.rows >= maxRows) {
        g = { dtype: t.dtype, rows: 0, segs: [] };
        groups.push(g);
      }
      const take = Math.min(t.shape[0] - row0, maxRows - g.rows);
      g.segs.push({ t, row0, rows: take });
      g.rows += take;
      row0 += take;
    }
  }
  const parts: GpuMatrixPart[] = [];
  let outCol0 = 0;
  let bytes = 0;
  groups.forEach((g, gi) => {
    const wSize = g.rows * gpuRowBytes(g.dtype, cols);
    const w = device.createBuffer({ label: `${label}.w${gi}`, size: wSize, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
    let sc: GPUBuffer | null = null;
    let scArr: Float32Array | null = null;
    if (isQuantDType(g.dtype)) {
      sc = device.createBuffer({ label: `${label}.s${gi}`, size: g.rows * (cols / QK) * 4, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
      scArr = new Float32Array(sc.getMappedRange());
    }
    fillPart(g.dtype, cols, g.segs, new Uint8Array(w.getMappedRange()), scArr);
    w.unmap();
    sc?.unmap();
    bytes += wSize + (sc ? sc.size : 0);
    parts.push({ dtype: g.dtype, rows: g.rows, outCol0, w, sc });
    outCol0 += g.rows;
  });
  return { label, rows: outCol0, cols, parts, bytes };
}

export function destroyMatrix(m: GpuMatrix): void {
  for (const p of m.parts) {
    p.w.destroy();
    p.sc?.destroy();
  }
  m.parts = [];
}

export interface MatmulBinding {
  /** input activations [T, cols] (row stride = cols) */
  x: GPUBuffer;
  /** output buffer; element (t, c) at t*outStride + c */
  y: GPUBuffer;
  outStride: number;
  /** column offset of the logical matrix inside the output row */
  outCol0?: number;
  /** Y += result (residual add) instead of Y = result */
  accumulate?: boolean;
}

/** Add the static params of `m`'s parts to `arena`; returns a function that builds the dispatches after finalize(). */
export function planMatmul(device: GPUDevice, arena: ParamArena, m: GpuMatrix, b: MatmulBinding): () => Dispatch[] {
  const nb = m.cols / QK;
  const slots = m.parts.map((p) => arena.add(packParams([p.rows, nb, m.cols / 4, b.outStride, (b.outCol0 ?? 0) + p.outCol0, b.accumulate ? 1 : 0, 0, 0])));
  return () => {
    const dk = deviceKernels(device);
    return m.parts.map((p, i) => {
      const bindGroup = device.createBindGroup({
        label: `${m.label}.p${i}`,
        layout: dk.layouts.matmul,
        entries: [
          { binding: 0, resource: arena.binding(slots[i]) },
          { binding: 1, resource: { buffer: b.x } },
          { binding: 2, resource: { buffer: b.y } },
          { binding: 3, resource: { buffer: p.w } },
          { binding: 4, resource: { buffer: p.sc ?? dk.dummy } },
        ],
      });
      return {
        label: `${m.label}.p${i}`,
        pipelines: [matmulPipeline(device, p.dtype, 1, p.rows, m.cols), matmulPipeline(device, p.dtype, 2), matmulPipeline(device, p.dtype, MATMUL_TUNING.smallT + 1)],
        bindGroup,
        workgroups: (T: number) => matmulWorkgroups(p.rows, T, m.cols),
      } satisfies Dispatch;
    });
  };
}
