/**
 * safetensors reader / writer (HF checkpoint format).
 *
 * File layout (all little-endian):
 *   u64      N            = byte length of the JSON header
 *   u8[N]    JSON header  = { "__metadata__"?: {str: str}, "<name>": {"dtype", "shape", "data_offsets": [begin, end]} }
 *   u8[...]  data         ; tensor bytes live at  8 + N + begin .. 8 + N + end  (row-major, C order)
 *
 * Supported dtypes: F32, F16, BF16. Other dtypes (I64, F8_E4M3, ...) are kept in the parsed header so
 * a file that merely *contains* them still opens, but reading such a tensor throws a clear error.
 *
 * Reading is lazy: `SafetensorsReader` only fetches the header up front and then reads individual
 * tensors (or row ranges of a tensor) at their offsets, so a 1.5 GB checkpoint is never loaded whole.
 * Sources are abstracted as `RandomAccessReader` (in-memory bytes or a Node FileHandle). The Node
 * file reader is created through a dynamic `import('node:fs')` so this module stays browser-loadable.
 */
import { decodeRows, f32ToBf16, f32ToF16 } from './quant.js';

/** Random access byte source (in-memory buffer, Node file, ...). */
export interface RandomAccessReader {
  /** Total size in bytes. */
  readonly size: number;
  /** Read exactly `length` bytes at `offset` (throws on short read). Result has byteOffset 0 when it is a fresh copy. */
  read(offset: number, length: number): Promise<Uint8Array>;
  close(): Promise<void>;
}

/** Reader over an in-memory buffer. `read` returns zero-copy subarrays. */
export function bytesReader(bytes: Uint8Array): RandomAccessReader {
  return {
    size: bytes.byteLength,
    async read(offset: number, length: number): Promise<Uint8Array> {
      if (offset < 0 || length < 0 || offset + length > bytes.byteLength)
        throw new Error(`read [${offset}, ${offset + length}) out of bounds (size ${bytes.byteLength})`);
      return bytes.subarray(offset, offset + length);
    },
    async close(): Promise<void> {},
  };
}

/** Node-only: random access reader over a file (FileHandle.read at offsets, never reads the whole file). */
export async function openFileReader(path: string): Promise<RandomAccessReader> {
  const fs = await import('node:fs');
  const fh = await fs.promises.open(path, 'r');
  const size = (await fh.stat()).size;
  return {
    size,
    async read(offset: number, length: number): Promise<Uint8Array> {
      if (offset < 0 || length < 0 || offset + length > size)
        throw new Error(`${path}: read [${offset}, ${offset + length}) out of bounds (size ${size})`);
      const out = new Uint8Array(length);
      let done = 0;
      while (done < length) {
        const { bytesRead } = await fh.read(out, done, length - done, offset + done);
        if (bytesRead === 0) throw new Error(`${path}: unexpected EOF at ${offset + done}`);
        done += bytesRead;
      }
      return out;
    },
    async close(): Promise<void> {
      await fh.close();
    },
  };
}

export type SafetensorsDType = 'F32' | 'F16' | 'BF16';
const SUPPORTED: readonly string[] = ['F32', 'F16', 'BF16'];
const DTYPE_BYTES: Record<string, number> = {
  F64: 8, F32: 4, F16: 2, BF16: 2, I64: 8, I32: 4, I16: 2, I8: 1, U64: 8, U32: 4, U16: 2, U8: 1, BOOL: 1,
  F8_E4M3: 1, F8_E5M2: 1,
};

export interface SafetensorsTensorInfo {
  name: string;
  /** dtype string exactly as in the header (may be unsupported; see `isSupportedSafetensorsDType`). */
  dtype: string;
  shape: number[];
  /** Absolute byte offsets in the file: [begin, end). */
  begin: number;
  end: number;
}

export interface SafetensorsHeader {
  /** Length of the JSON header (N). */
  headerLength: number;
  /** Absolute offset of the data section (8 + N). */
  dataOffset: number;
  metadata: Record<string, string>;
  tensors: Map<string, SafetensorsTensorInfo>;
}

export function isSupportedSafetensorsDType(d: string): d is SafetensorsDType {
  return SUPPORTED.includes(d);
}

function unsupported(name: string, dtype: string): Error {
  return new Error(`safetensors: tensor "${name}" has unsupported dtype ${dtype} (supported: ${SUPPORTED.join(', ')})`);
}

/**
 * Parse the JSON header. `json` is the N header bytes, `fileSize` (optional) is used to bounds-check offsets.
 */
export function parseSafetensorsHeader(json: Uint8Array, fileSize?: number): SafetensorsHeader {
  const headerLength = json.byteLength;
  const dataOffset = 8 + headerLength;
  let obj: unknown;
  try {
    obj = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(json));
  } catch (e) {
    throw new Error(`safetensors: header is not valid UTF-8 JSON (${(e as Error).message})`);
  }
  if (!obj || typeof obj !== 'object' || Array.isArray(obj)) throw new Error('safetensors: header is not a JSON object');
  const tensors = new Map<string, SafetensorsTensorInfo>();
  let metadata: Record<string, string> = {};
  for (const [name, v] of Object.entries(obj as Record<string, unknown>)) {
    if (name === '__metadata__') {
      metadata = { ...(v as Record<string, string>) };
      continue;
    }
    const e = v as { dtype?: unknown; shape?: unknown; data_offsets?: unknown };
    if (typeof e?.dtype !== 'string' || !Array.isArray(e.shape) || !Array.isArray(e.data_offsets) || e.data_offsets.length !== 2)
      throw new Error(`safetensors: malformed entry for "${name}"`);
    const shape = e.shape.map(Number);
    const [b, en] = e.data_offsets.map(Number);
    if (shape.some((d) => !Number.isSafeInteger(d) || d < 0)) throw new Error(`safetensors: bad shape for "${name}"`);
    if (!Number.isSafeInteger(b) || !Number.isSafeInteger(en) || b < 0 || en < b)
      throw new Error(`safetensors: bad data_offsets for "${name}"`);
    const elemBytes = DTYPE_BYTES[e.dtype];
    const n = shape.reduce((a, c) => a * c, 1);
    if (elemBytes !== undefined && en - b !== n * elemBytes)
      throw new Error(`safetensors: "${name}" spans ${en - b} bytes, expected ${n * elemBytes} for ${e.dtype}[${shape}]`);
    const info: SafetensorsTensorInfo = { name, dtype: e.dtype, shape, begin: dataOffset + b, end: dataOffset + en };
    if (fileSize !== undefined && info.end > fileSize)
      throw new Error(`safetensors: "${name}" ends at ${info.end}, beyond file size ${fileSize}`);
    tensors.set(name, info);
  }
  return { headerLength, dataOffset, metadata, tensors };
}

/** Lazy safetensors reader over a RandomAccessReader. */
export class SafetensorsReader {
  private constructor(
    readonly source: RandomAccessReader,
    readonly header: SafetensorsHeader,
  ) {}

  static async fromReader(source: RandomAccessReader): Promise<SafetensorsReader> {
    if (source.size < 8) throw new Error('safetensors: file shorter than 8 bytes');
    const lenBytes = await source.read(0, 8);
    const n = new DataView(lenBytes.buffer, lenBytes.byteOffset, 8).getBigUint64(0, true);
    if (n > BigInt(source.size - 8) || n > 100_000_000n) throw new Error(`safetensors: header length ${n} is invalid`);
    const json = await source.read(8, Number(n));
    return new SafetensorsReader(source, parseSafetensorsHeader(json, source.size));
  }

  static fromBytes(bytes: Uint8Array): Promise<SafetensorsReader> {
    return SafetensorsReader.fromReader(bytesReader(bytes));
  }

  /** Node-only. */
  static async open(path: string): Promise<SafetensorsReader> {
    const r = await openFileReader(path);
    try {
      return await SafetensorsReader.fromReader(r);
    } catch (e) {
      await r.close();
      throw new Error(`${path}: ${(e as Error).message}`);
    }
  }

  names(): string[] {
    return [...this.header.tensors.keys()];
  }

  has(name: string): boolean {
    return this.header.tensors.has(name);
  }

  info(name: string): SafetensorsTensorInfo {
    const t = this.header.tensors.get(name);
    if (!t) throw new Error(`safetensors: no tensor "${name}"`);
    return t;
  }

  private supported(name: string): SafetensorsTensorInfo & { dtype: SafetensorsDType } {
    const t = this.info(name);
    if (!isSupportedSafetensorsDType(t.dtype)) throw unsupported(name, t.dtype);
    return t as SafetensorsTensorInfo & { dtype: SafetensorsDType };
  }

  /** Values of a small I64 tensor (buffers such as index tables). */
  async readI64(name: string): Promise<bigint[]> {
    const t = this.info(name);
    if (t.dtype !== 'I64') throw new Error(`safetensors: "${name}" is ${t.dtype}, not I64`);
    if (t.end - t.begin > 1 << 20) throw new Error(`safetensors: "${name}" is too large for readI64`);
    const b = await this.source.read(t.begin, t.end - t.begin);
    const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
    return Array.from({ length: b.byteLength / 8 }, (_, i) => dv.getBigInt64(i * 8, true));
  }

  /** Raw stored bytes of a tensor. */
  async readRaw(name: string): Promise<Uint8Array> {
    const t = this.supported(name);
    return this.source.read(t.begin, t.end - t.begin);
  }

  /**
   * Raw bytes of rows [row0, row0+nRows) of a tensor viewed as [rows, cols] (cols = last dim).
   * Used to stream huge matrices in chunks.
   */
  async readRows(name: string, row0: number, nRows: number): Promise<Uint8Array> {
    const t = this.supported(name);
    const cols = t.shape.length ? t.shape[t.shape.length - 1] : 1;
    const rows = t.shape.length > 1 ? t.shape.slice(0, -1).reduce((a, b) => a * b, 1) : 1;
    if (row0 < 0 || nRows < 0 || row0 + nRows > rows) throw new Error(`safetensors: rows [${row0}, ${row0 + nRows}) out of range for "${name}"`);
    const rb = cols * DTYPE_BYTES[t.dtype];
    return this.source.read(t.begin + row0 * rb, nRows * rb);
  }

  /** Tensor values decoded to f32 (exact for F32/F16/BF16). */
  async readF32(name: string): Promise<Float32Array> {
    const t = this.supported(name);
    return safetensorsBytesToF32(await this.readRaw(name), t.dtype);
  }

  close(): Promise<void> {
    return this.source.close();
  }
}

/** Decode raw F32/F16/BF16 little-endian bytes to f32 (exact). */
export function safetensorsBytesToF32(raw: Uint8Array, dtype: SafetensorsDType): Float32Array {
  if (dtype === 'F32') {
    const out = new Float32Array(raw.byteLength / 4);
    new Uint8Array(out.buffer).set(raw);
    return out;
  }
  const n = raw.byteLength / 2;
  return decodeRows(raw, dtype === 'F16' ? 'f16' : 'bf16', n, 0, 1);
}

export interface SafetensorsWriteTensor {
  name: string;
  dtype: SafetensorsDType;
  shape: number[];
  /** Raw little-endian bytes in `dtype`, or f32 values that are encoded (RNE) to `dtype`. */
  data: Uint8Array | Float32Array;
}

function encodeValues(v: Float32Array, dtype: SafetensorsDType): Uint8Array {
  if (dtype === 'F32') return new Uint8Array(v.buffer.slice(v.byteOffset, v.byteOffset + v.byteLength));
  const out = new Uint8Array(v.length * 2);
  const dv = new DataView(out.buffer);
  const enc = dtype === 'F16' ? f32ToF16 : f32ToBf16;
  for (let i = 0; i < v.length; i++) dv.setUint16(i * 2, enc(v[i]), true);
  return out;
}

/**
 * Serialize tensors into a safetensors file image. Tensor data is laid out in the given order;
 * the header is space-padded to a multiple of 8 bytes (as the reference implementation does).
 */
export function writeSafetensors(tensors: SafetensorsWriteTensor[], metadata?: Record<string, string>): Uint8Array {
  const header: Record<string, unknown> = {};
  if (metadata) header.__metadata__ = metadata;
  const blobs: Uint8Array[] = [];
  let off = 0;
  for (const t of tensors) {
    if (!isSupportedSafetensorsDType(t.dtype)) throw unsupported(t.name, t.dtype);
    if (t.name === '__metadata__' || t.name in header) throw new Error(`safetensors: duplicate/invalid tensor name "${t.name}"`);
    const bytes = t.data instanceof Float32Array ? encodeValues(t.data, t.dtype) : t.data;
    const n = t.shape.reduce((a, c) => a * c, 1);
    if (bytes.byteLength !== n * DTYPE_BYTES[t.dtype])
      throw new Error(`safetensors: "${t.name}" has ${bytes.byteLength} bytes, expected ${n * DTYPE_BYTES[t.dtype]}`);
    header[t.name] = { dtype: t.dtype, shape: t.shape, data_offsets: [off, off + bytes.byteLength] };
    blobs.push(bytes);
    off += bytes.byteLength;
  }
  let json = new TextEncoder().encode(JSON.stringify(header));
  const pad = (8 - (json.byteLength % 8)) % 8;
  if (pad) json = new TextEncoder().encode(JSON.stringify(header) + ' '.repeat(pad));
  const out = new Uint8Array(8 + json.byteLength + off);
  new DataView(out.buffer).setBigUint64(0, BigInt(json.byteLength), true);
  out.set(json, 8);
  let p = 8 + json.byteLength;
  for (const b of blobs) {
    out.set(b, p);
    p += b.byteLength;
  }
  return out;
}
