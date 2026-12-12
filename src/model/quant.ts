/**
 * Numeric formats: f16 / bf16 conversion and GGUF-compatible Q8_0 / Q4_0 block quantization.
 *
 * Byte layouts (identical to GGUF / llama.cpp, little-endian, per row, cols % 32 == 0):
 *  - q8_0: per 32 values: { f16 d; int8 qs[32] }            = 34 bytes;  x = d * qs[j]
 *  - q4_0: per 32 values: { f16 d; uint8 qs[16] }           = 18 bytes;  x[j] = d * ((qs[j] & 15) - 8),
 *                                                                       x[j+16] = d * ((qs[j] >> 4) - 8)
 *  - f16 / bf16: 2 bytes per value; f32: 4 bytes per value.
 */
import type { WeightDType } from './config.js';

export const QK = 32;
export const Q8_0_BLOCK_BYTES = 34;
export const Q4_0_BLOCK_BYTES = 18;

const f32buf = new Float32Array(1);
const u32buf = new Uint32Array(f32buf.buffer);

/** f16 bits -> f32 lookup table (exact). */
export const F16_TABLE: Float32Array = (() => {
  const t = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) t[h] = f16BitsToF32Slow(h);
  return t;
})();

function f16BitsToF32Slow(h: number): number {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x3ff;
  if (e === 0) return s * f * 2 ** -24;
  if (e === 31) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * 2 ** (e - 15);
}

export function f16ToF32(h: number): number {
  return F16_TABLE[h & 0xffff];
}

/** f32 -> f16 bits, round-to-nearest-even (same as numpy / llama.cpp GGML_FP32_TO_FP16). */
export function f32ToF16(v: number): number {
  f32buf[0] = v;
  const x = u32buf[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = (x >>> 23) & 0xff;
  let mant = x & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0);
  let e = exp - 127 + 15;
  if (e >= 31) return sign | 0x7c00;
  if (e <= 0) {
    if (e < -10) return sign;
    mant |= 0x800000;
    const shift = 14 - e;
    const half = 1 << (shift - 1);
    const rest = mant & ((1 << shift) - 1);
    let r = mant >>> shift;
    if (rest > half || (rest === half && (r & 1))) r++;
    return sign | r;
  }
  const rest = mant & 0x1fff;
  let r = (e << 10) | (mant >>> 13);
  if (rest > 0x1000 || (rest === 0x1000 && (r & 1))) r++;
  return sign | r;
}

export function bf16ToF32(b: number): number {
  u32buf[0] = (b & 0xffff) << 16;
  return f32buf[0];
}

/** f32 -> bf16 bits, round-to-nearest-even (torch semantics). */
export function f32ToBf16(v: number): number {
  f32buf[0] = v;
  const x = u32buf[0];
  if ((x & 0x7f800000) === 0x7f800000 && x & 0x7fffff) return ((x >>> 16) | 0x40) & 0xffff;
  const lsb = (x >>> 16) & 1;
  return ((x + 0x7fff + lsb) >>> 16) & 0xffff;
}

/** Bytes one row of `cols` values takes in `dtype`. */
export function rowBytes(dtype: WeightDType, cols: number): number {
  switch (dtype) {
    case 'f32':
      return cols * 4;
    case 'f16':
    case 'bf16':
      return cols * 2;
    case 'q8_0':
      return (cols / QK) * Q8_0_BLOCK_BYTES;
    case 'q4_0':
      return (cols / QK) * Q4_0_BLOCK_BYTES;
  }
}

export function tensorBytes(dtype: WeightDType, shape: number[]): number {
  const cols = shape[shape.length - 1];
  const rows = shape.length === 1 ? 1 : shape.slice(0, -1).reduce((a, b) => a * b, 1);
  if ((dtype === 'q8_0' || dtype === 'q4_0') && cols % QK !== 0) throw new Error(`cols ${cols} not a multiple of ${QK}`);
  return rows * rowBytes(dtype, cols);
}

/** Quantize/encode f32 values (row-major, rows x cols) into `dtype` bytes. */
export function encodeTensor(src: Float32Array, rows: number, cols: number, dtype: WeightDType): Uint8Array {
  if (src.length !== rows * cols) throw new Error('encodeTensor: size mismatch');
  const out = new Uint8Array(rows * rowBytes(dtype, cols));
  const dv = new DataView(out.buffer);
  switch (dtype) {
    case 'f32':
      new Float32Array(out.buffer).set(src);
      return out;
    case 'f16':
      for (let i = 0; i < src.length; i++) dv.setUint16(i * 2, f32ToF16(src[i]), true);
      return out;
    case 'bf16':
      for (let i = 0; i < src.length; i++) dv.setUint16(i * 2, f32ToBf16(src[i]), true);
      return out;
    case 'q8_0':
      quantizeQ8_0(src, out);
      return out;
    case 'q4_0':
      quantizeQ4_0(src, out);
      return out;
  }
}

/** llama.cpp quantize_row_q8_0_ref: d = amax/127, q = round(x/d). */
export function quantizeQ8_0(src: Float32Array, out: Uint8Array): void {
  const nb = src.length / QK;
  const dv = new DataView(out.buffer, out.byteOffset, out.byteLength);
  for (let b = 0; b < nb; b++) {
    let amax = 0;
    for (let j = 0; j < QK; j++) amax = Math.max(amax, Math.abs(src[b * QK + j]));
    const d = amax / 127;
    const id = d ? 1 / d : 0;
    const o = b * Q8_0_BLOCK_BYTES;
    dv.setUint16(o, f32ToF16(d), true);
    for (let j = 0; j < QK; j++) dv.setInt8(o + 2 + j, roundHalfAway(src[b * QK + j] * id));
  }
}

/** C roundf(): halfway cases away from zero. */
export function roundHalfAway(x: number): number {
  return x < 0 ? -Math.round(-x) : Math.round(x);
}

/** llama.cpp quantize_row_q4_0_ref: d = max/-8 (signed max by magnitude), q = clamp(trunc(x/d + 8.5), 0, 15). */
export function quantizeQ4_0(src: Float32Array, out: Uint8Array): void {
  const nb = src.length / QK;
  for (let b = 0; b < nb; b++) {
    let amax = 0;
    let max = 0;
    for (let j = 0; j < QK; j++) {
      const v = src[b * QK + j];
      if (Math.abs(v) > amax) {
        amax = Math.abs(v);
        max = v;
      }
    }
    const d = max / -8;
    const id = d ? 1 / d : 0;
    const o = b * Q4_0_BLOCK_BYTES;
    const h = f32ToF16(d);
    out[o] = h & 0xff;
    out[o + 1] = h >> 8;
    for (let j = 0; j < QK / 2; j++) {
      const x0 = src[b * QK + j] * id;
      const x1 = src[b * QK + QK / 2 + j] * id;
      const q0 = Math.min(15, Math.trunc(x0 + 8.5));
      const q1 = Math.min(15, Math.trunc(x1 + 8.5));
      out[o + 2 + j] = q0 | (q1 << 4);
    }
  }
}

/** Decode `rows` rows starting at `row0` of an encoded [*, cols] tensor into f32. */
export function decodeRows(data: Uint8Array, dtype: WeightDType, cols: number, row0: number, rows: number, dst?: Float32Array): Float32Array {
  const out = dst ?? new Float32Array(rows * cols);
  const rb = rowBytes(dtype, cols);
  for (let r = 0; r < rows; r++) decodeRowInto(data, dtype, cols, (row0 + r) * rb, out, r * cols);
  return out;
}

export function decodeTensor(data: Uint8Array, dtype: WeightDType, shape: number[]): Float32Array {
  const cols = shape[shape.length - 1];
  const rows = shape.length === 1 ? 1 : shape.slice(0, -1).reduce((a, b) => a * b, 1);
  return decodeRows(data, dtype, cols, 0, rows);
}

/** Decode one row whose encoding starts at byte `off` into dst[dOff .. dOff+cols). */
export function decodeRowInto(data: Uint8Array, dtype: WeightDType, cols: number, off: number, dst: Float32Array, dOff: number): void {
  switch (dtype) {
    case 'f32': {
      const dv = new DataView(data.buffer, data.byteOffset + off, cols * 4);
      for (let j = 0; j < cols; j++) dst[dOff + j] = dv.getFloat32(j * 4, true);
      return;
    }
    case 'f16':
      for (let j = 0; j < cols; j++) dst[dOff + j] = F16_TABLE[data[off + 2 * j] | (data[off + 2 * j + 1] << 8)];
      return;
    case 'bf16':
      for (let j = 0; j < cols; j++) dst[dOff + j] = bf16ToF32(data[off + 2 * j] | (data[off + 2 * j + 1] << 8));
      return;
    case 'q8_0': {
      for (let b = 0; b < cols / QK; b++) {
        const o = off + b * Q8_0_BLOCK_BYTES;
        const d = F16_TABLE[data[o] | (data[o + 1] << 8)];
        for (let j = 0; j < QK; j++) {
          const q = data[o + 2 + j];
          dst[dOff + b * QK + j] = d * (q > 127 ? q - 256 : q);
        }
      }
      return;
    }
    case 'q4_0': {
      for (let b = 0; b < cols / QK; b++) {
        const o = off + b * Q4_0_BLOCK_BYTES;
        const d = F16_TABLE[data[o] | (data[o + 1] << 8)];
        for (let j = 0; j < QK / 2; j++) {
          const q = data[o + 2 + j];
          dst[dOff + b * QK + j] = d * ((q & 15) - 8);
          dst[dOff + b * QK + j + QK / 2] = d * ((q >> 4) - 8);
        }
      }
      return;
    }
  }
}
