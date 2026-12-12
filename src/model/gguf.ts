/**
 * GGUF (llama.cpp) v2 / v3 reader + writer, and the mapping GGUF -> NeuroMesh canonical model.
 *
 * File layout (little-endian; v2 and v3 are identical on disk, v1 used u32 counts and is rejected):
 *   u32 magic "GGUF" | u32 version | u64 tensor_count | u64 kv_count
 *   kv_count × { string key, u32 value_type, value }
 *   tensor_count × { string name, u32 n_dims, u64 ne[n_dims], u32 ggml_type, u64 offset }
 *   padding to `general.alignment` (default 32)
 *   tensor data; each tensor starts at data_start + offset (offset is a multiple of the alignment)
 *   string = u64 length + UTF-8 bytes; array = u32 elem_type + u64 count + elements
 *
 * Dimensions: GGUF `ne` lists the fastest-varying dimension first, so a [out, in] row-major matrix
 * has ne = [in, out]. `GgufTensorInfo.dims` keeps the raw ne order, `.shape` is the reversed,
 * row-major (canonical) order. The writer takes row-major `shape` and reverses it.
 *
 * Tensor types handled: F32=0, F16=1, Q4_0=2, Q8_0=8, BF16=30. Q8_0 / Q4_0 blocks are stored in
 * exactly NeuroMesh's byte layout (see quant.ts), so they are copied without requantization.
 * Other ggml types (K-quants, IQ*, ...) parse fine in the header but reading them throws.
 *
 * Metadata values keep their GGUF type (`GgufValue`) so that a file round-trips exactly; u64/i64
 * are bigints. Arrays are `{ elemType, values }` (nested arrays allowed).
 */
import { expectedShape, headTensorNames, isMoeLayer, layerKind, layerTensorNames, numPhysicalLayers, TensorNames, validateConfig, type LayerKind, type ModelConfig, type RopeStyle, type WeightDType } from './config.js';
import { bytesReader, openFileReader, type RandomAccessReader } from './safetensors.js';
import { decodeTensor, encodeTensor, rowBytes, tensorBytes } from './quant.js';
import type { ModelWeights, WeightTensor } from './weights.js';

export const GGUF_MAGIC = 0x46554747; // "GGUF" little-endian
export const GGUF_DEFAULT_ALIGNMENT = 32;

/** GGUF metadata value type ids. */
export const GgufValueType = {
  u8: 0, i8: 1, u16: 2, i16: 3, u32: 4, i32: 5, f32: 6, bool: 7, string: 8, array: 9, u64: 10, i64: 11, f64: 12,
} as const;
export type GgufTypeName = keyof typeof GgufValueType;
const TYPE_NAMES: GgufTypeName[] = Object.keys(GgufValueType) as GgufTypeName[];

export interface GgufArray {
  elemType: GgufTypeName;
  values: GgufPlain[];
}
export type GgufPlain = number | bigint | boolean | string | GgufArray;
export interface GgufValue {
  type: GgufTypeName;
  /** number for u8..i32/f32/f64, bigint for u64/i64, boolean, string, or GgufArray for 'array'. */
  value: GgufPlain;
}

/** ggml tensor type ids NeuroMesh reads/writes. */
export const GgmlType = { F32: 0, F16: 1, Q4_0: 2, Q8_0: 8, BF16: 30 } as const;
export type GgmlTypeId = (typeof GgmlType)[keyof typeof GgmlType];

/** Names of all ggml types (for error messages). */
const GGML_TYPE_NAMES: Record<number, string> = {
  0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 9: 'Q8_1', 10: 'Q2_K', 11: 'Q3_K',
  12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 15: 'Q8_K', 16: 'IQ2_XXS', 17: 'IQ2_XS', 18: 'IQ3_XXS', 19: 'IQ1_S',
  20: 'IQ4_NL', 21: 'IQ3_S', 22: 'IQ2_S', 23: 'IQ4_XS', 24: 'I8', 25: 'I16', 26: 'I32', 27: 'I64', 28: 'F64',
  29: 'IQ1_M', 30: 'BF16', 34: 'TQ1_0', 35: 'TQ2_0', 39: 'MXFP4',
};

const GGML_TO_DTYPE: Record<number, WeightDType> = { 0: 'f32', 1: 'f16', 2: 'q4_0', 8: 'q8_0', 30: 'bf16' };
const DTYPE_TO_GGML: Record<WeightDType, GgmlTypeId> = { f32: 0, f16: 1, q4_0: 2, q8_0: 8, bf16: 30 };

export function ggmlTypeName(t: number): string {
  return GGML_TYPE_NAMES[t] ?? `type#${t}`;
}

/** WeightDType of a ggml type, or throws a clear error for unsupported types. */
export function ggmlTypeToDType(t: number, tensorName = '?'): WeightDType {
  const d = GGML_TO_DTYPE[t];
  if (!d)
    throw new Error(`GGUF: tensor "${tensorName}" has unsupported type ${ggmlTypeName(t)} (${t}); supported: F32, F16, BF16, Q8_0, Q4_0`);
  return d;
}

export function dtypeToGgmlType(d: WeightDType): GgmlTypeId {
  return DTYPE_TO_GGML[d];
}

export interface GgufTensorInfo {
  name: string;
  type: number;
  typeName: string;
  /** raw GGUF ne order (fastest first): [in, out] for a matrix */
  dims: number[];
  /** row-major order (reversed dims): [out, in] for a matrix */
  shape: number[];
  /** offset relative to the data section, as stored */
  relOffset: number;
  /** absolute file offset */
  offset: number;
  /** stored byte size, undefined for unsupported types */
  bytes?: number;
}

export interface GgufHeader {
  version: number;
  alignment: number;
  metadata: Map<string, GgufValue>;
  tensors: GgufTensorInfo[];
  /** absolute offset of the tensor data section */
  dataOffset: number;
}

// ---------------------------------------------------------------- parsing

class OutOfData extends Error {}

/** largest metadata + tensor-info header read (real ones: a few MB of vocabulary arrays) */
const MAX_HEADER_BYTES = 256 << 20;

class Cursor {
  pos = 0;
  private readonly dv: DataView;
  private readonly td = new TextDecoder('utf-8');
  /** `fileSize`: the whole file's size; a field claiming more than that is corrupt, not a short prefix */
  constructor(
    private readonly b: Uint8Array,
    readonly fileSize = b.byteLength,
  ) {
    this.dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  }
  /** bytes left in the file after the cursor */
  get remaining(): number {
    return this.fileSize - this.pos;
  }
  private need(n: number): number {
    if (this.pos + n > this.fileSize) throw new Error('GGUF: truncated or corrupt header (a field runs past the end of the file)');
    if (this.pos + n > this.b.byteLength) throw new OutOfData();
    const p = this.pos;
    this.pos += n;
    return p;
  }
  u8 = () => this.dv.getUint8(this.need(1));
  i8 = () => this.dv.getInt8(this.need(1));
  u16 = () => this.dv.getUint16(this.need(2), true);
  i16 = () => this.dv.getInt16(this.need(2), true);
  u32 = () => this.dv.getUint32(this.need(4), true);
  i32 = () => this.dv.getInt32(this.need(4), true);
  f32 = () => this.dv.getFloat32(this.need(4), true);
  f64 = () => this.dv.getFloat64(this.need(8), true);
  u64 = () => this.dv.getBigUint64(this.need(8), true);
  i64 = () => this.dv.getBigInt64(this.need(8), true);
  /** u64 that must fit a JS safe integer */
  count(what: string): number {
    const v = this.u64();
    if (v > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error(`GGUF: ${what} ${v} too large`);
    return Number(v);
  }
  str(): string {
    const n = this.count('string length');
    if (n > 1 << 30) throw new Error(`GGUF: string length ${n} too large`);
    const p = this.need(n);
    return this.td.decode(this.b.subarray(p, p + n));
  }
}

function typeName(id: number): GgufTypeName {
  const n = TYPE_NAMES[id];
  if (n === undefined) throw new Error(`GGUF: unknown metadata value type ${id}`);
  return n;
}

function readPlain(c: Cursor, t: GgufTypeName): GgufPlain {
  switch (t) {
    case 'u8': return c.u8();
    case 'i8': return c.i8();
    case 'u16': return c.u16();
    case 'i16': return c.i16();
    case 'u32': return c.u32();
    case 'i32': return c.i32();
    case 'f32': return c.f32();
    case 'f64': return c.f64();
    case 'u64': return c.u64();
    case 'i64': return c.i64();
    case 'bool': {
      const b = c.u8();
      if (b > 1) throw new Error(`GGUF: invalid bool ${b}`);
      return b === 1;
    }
    case 'string': return c.str();
    case 'array': {
      const elemType = typeName(c.u32());
      const n = c.count('array length');
      // every element takes at least one byte: a larger count is corrupt (and must not allocate)
      if (n > c.remaining) throw new Error(`GGUF: truncated or corrupt header (array of ${n} elements, ${c.remaining} bytes left)`);
      const values: GgufPlain[] = [];
      for (let i = 0; i < n; i++) values.push(readPlain(c, elemType));
      return { elemType, values };
    }
  }
}

function elemCount(dims: number[]): number {
  return dims.reduce((a, b) => a * b, 1);
}

function storedBytes(type: number, dims: number[]): number | undefined {
  const d = GGML_TO_DTYPE[type];
  if (!d) return undefined;
  const shape = [...dims].reverse();
  return tensorBytes(d, shape.length ? shape : [1]);
}

/**
 * Parse a GGUF header from its first bytes. Throws `OutOfData` (internal) when `b` is too short;
 * use `GgufReader` which grows the prefix automatically.
 */
function parseHeader(b: Uint8Array, fileSize = b.byteLength): GgufHeader {
  const c = new Cursor(b, fileSize);
  const magic = c.u32();
  if (magic !== GGUF_MAGIC) throw new Error(`GGUF: bad magic 0x${magic.toString(16)} (not a GGUF file)`);
  const version = c.u32();
  if (version === 1) throw new Error('GGUF: version 1 is not supported (re-convert with a current llama.cpp)');
  if (version !== 2 && version !== 3) {
    if ((version & 0xffff) === 0 && version !== 0) throw new Error('GGUF: big-endian GGUF files are not supported');
    throw new Error(`GGUF: unsupported version ${version}`);
  }
  const nTensors = c.count('tensor count');
  const nKv = c.count('kv count');
  const metadata = new Map<string, GgufValue>();
  for (let i = 0; i < nKv; i++) {
    const key = c.str();
    const type = typeName(c.u32());
    metadata.set(key, { type, value: readPlain(c, type) });
  }
  let alignment = GGUF_DEFAULT_ALIGNMENT;
  const al = metadata.get('general.alignment');
  if (al) {
    const a = Number(al.value);
    if (!Number.isInteger(a) || a <= 0 || a % 8 !== 0) throw new Error(`GGUF: invalid general.alignment ${String(al.value)}`);
    alignment = a;
  }
  const raw: Omit<GgufTensorInfo, 'offset'>[] = [];
  for (let i = 0; i < nTensors; i++) {
    const name = c.str();
    const nd = c.u32();
    if (nd < 1 || nd > 4) throw new Error(`GGUF: tensor "${name}" has ${nd} dims`);
    const dims: number[] = [];
    for (let d = 0; d < nd; d++) dims.push(c.count('dim'));
    const type = c.u32();
    const relOffset = c.count('tensor offset');
    if (relOffset % alignment !== 0) throw new Error(`GGUF: tensor "${name}" offset ${relOffset} not aligned to ${alignment}`);
    raw.push({ name, type, typeName: ggmlTypeName(type), dims, shape: [...dims].reverse(), relOffset, bytes: storedBytes(type, dims) });
  }
  const dataOffset = Math.ceil(c.pos / alignment) * alignment;
  const tensors = raw.map((t) => ({ ...t, offset: dataOffset + t.relOffset }));
  return { version, alignment, metadata, tensors, dataOffset };
}

/** Lazy GGUF reader: parses the header, reads tensor data on demand. */
export class GgufReader {
  private readonly byName: Map<string, GgufTensorInfo>;
  private constructor(
    readonly source: RandomAccessReader,
    readonly header: GgufHeader,
  ) {
    this.byName = new Map(header.tensors.map((t) => [t.name, t]));
    if (this.byName.size !== header.tensors.length) throw new Error('GGUF: duplicate tensor names');
    for (const t of header.tensors)
      if (t.bytes !== undefined && t.offset + t.bytes > source.size)
        throw new Error(`GGUF: tensor "${t.name}" ends at ${t.offset + t.bytes}, beyond file size ${source.size}`);
  }

  static async fromReader(source: RandomAccessReader): Promise<GgufReader> {
    // The header (vocab arrays etc.) can be tens of MB: parse a growing prefix.
    let n = Math.min(source.size, 1 << 20);
    for (;;) {
      const prefix = await source.read(0, n);
      try {
        return new GgufReader(source, parseHeader(prefix, source.size));
      } catch (e) {
        if (!(e instanceof OutOfData)) throw e;
        if (n >= source.size) throw new Error('GGUF: truncated header');
        if (n >= MAX_HEADER_BYTES) throw new Error(`GGUF: header larger than ${MAX_HEADER_BYTES >> 20} MiB`);
        n = Math.min(source.size, MAX_HEADER_BYTES, n * 4);
      }
    }
  }

  static fromBytes(bytes: Uint8Array): Promise<GgufReader> {
    return GgufReader.fromReader(bytesReader(bytes));
  }

  /** Node-only. */
  static async open(path: string): Promise<GgufReader> {
    const r = await openFileReader(path);
    try {
      return await GgufReader.fromReader(r);
    } catch (e) {
      await r.close();
      throw new Error(`${path}: ${(e as Error).message}`);
    }
  }

  get metadata(): Map<string, GgufValue> {
    return this.header.metadata;
  }

  get tensors(): GgufTensorInfo[] {
    return this.header.tensors;
  }

  has(name: string): boolean {
    return this.byName.has(name);
  }

  tensor(name: string): GgufTensorInfo {
    const t = this.byName.get(name);
    if (!t) throw new Error(`GGUF: no tensor "${name}"`);
    return t;
  }

  /** Raw stored bytes (supported types only). */
  async readRaw(name: string): Promise<Uint8Array> {
    const t = this.tensor(name);
    ggmlTypeToDType(t.type, name);
    return this.source.read(t.offset, t.bytes!);
  }

  /** Values decoded to f32. */
  async readF32(name: string): Promise<Float32Array> {
    const t = this.tensor(name);
    return decodeTensor(await this.readRaw(name), ggmlTypeToDType(t.type, name), t.shape);
  }

  /** Metadata value as a JS number/string/boolean (bigints converted when safe); undefined if absent. */
  get(key: string): number | string | boolean | GgufArray | undefined {
    const v = this.header.metadata.get(key);
    if (!v) return undefined;
    if (typeof v.value === 'bigint') {
      if (v.value > BigInt(Number.MAX_SAFE_INTEGER) || v.value < -BigInt(Number.MAX_SAFE_INTEGER))
        throw new Error(`GGUF: ${key}=${v.value} exceeds JS safe integer range`);
      return Number(v.value);
    }
    return v.value;
  }

  close(): Promise<void> {
    return this.source.close();
  }
}

// ---------------------------------------------------------------- writing

export interface GgufWriteTensor {
  name: string;
  type: GgmlTypeId;
  /** row-major shape ([out, in] for a matrix); written reversed as GGUF ne */
  shape: number[];
  data: Uint8Array;
}

export interface GgufWriteOptions {
  version?: 2 | 3;
  /** metadata in insertion order */
  metadata?: Map<string, GgufValue> | Iterable<[string, GgufValue]>;
  tensors: GgufWriteTensor[];
  /** overrides/sets general.alignment (default: metadata value or 32) */
  alignment?: number;
}

class Writer {
  private buf = new Uint8Array(1 << 16);
  private dv = new DataView(this.buf.buffer);
  pos = 0;
  private readonly te = new TextEncoder();
  private grow(n: number): number {
    if (this.pos + n > this.buf.byteLength) {
      let cap = this.buf.byteLength * 2;
      while (cap < this.pos + n) cap *= 2;
      const nb = new Uint8Array(cap);
      nb.set(this.buf.subarray(0, this.pos));
      this.buf = nb;
      this.dv = new DataView(nb.buffer);
    }
    const p = this.pos;
    this.pos += n;
    return p;
  }
  /** Reserve n bytes, then return the (possibly re-allocated) DataView; the reserved slot is at pos - n. */
  private at(n: number): DataView {
    this.grow(n);
    return this.dv;
  }
  u8 = (v: number) => this.at(1).setUint8(this.pos - 1, v);
  i8 = (v: number) => this.at(1).setInt8(this.pos - 1, v);
  u16 = (v: number) => this.at(2).setUint16(this.pos - 2, v, true);
  i16 = (v: number) => this.at(2).setInt16(this.pos - 2, v, true);
  u32 = (v: number) => this.at(4).setUint32(this.pos - 4, v, true);
  i32 = (v: number) => this.at(4).setInt32(this.pos - 4, v, true);
  f32 = (v: number) => this.at(4).setFloat32(this.pos - 4, v, true);
  f64 = (v: number) => this.at(8).setFloat64(this.pos - 8, v, true);
  u64 = (v: bigint | number) => this.at(8).setBigUint64(this.pos - 8, BigInt(v), true);
  i64 = (v: bigint | number) => this.at(8).setBigInt64(this.pos - 8, BigInt(v), true);
  bytes = (b: Uint8Array) => {
    const p = this.grow(b.byteLength);
    this.buf.set(b, p);
  };
  str(s: string) {
    const b = this.te.encode(s);
    this.u64(b.byteLength);
    this.bytes(b);
  }
  result(): Uint8Array {
    return this.buf.subarray(0, this.pos);
  }
}

function num(v: GgufPlain, t: GgufTypeName): number {
  if (typeof v !== 'number') throw new Error(`GGUF: ${t} value must be a number, got ${typeof v}`);
  return v;
}

function writePlain(w: Writer, t: GgufTypeName, v: GgufPlain): void {
  switch (t) {
    case 'u8': return w.u8(num(v, t));
    case 'i8': return w.i8(num(v, t));
    case 'u16': return w.u16(num(v, t));
    case 'i16': return w.i16(num(v, t));
    case 'u32': return w.u32(num(v, t));
    case 'i32': return w.i32(num(v, t));
    case 'f32': return w.f32(num(v, t));
    case 'f64': return w.f64(num(v, t));
    case 'u64':
    case 'i64':
      if (typeof v !== 'bigint' && typeof v !== 'number') throw new Error(`GGUF: ${t} value must be a bigint`);
      return t === 'u64' ? w.u64(v) : w.i64(v);
    case 'bool':
      if (typeof v !== 'boolean') throw new Error('GGUF: bool value must be a boolean');
      return w.u8(v ? 1 : 0);
    case 'string':
      if (typeof v !== 'string') throw new Error('GGUF: string value must be a string');
      return w.str(v);
    case 'array': {
      const a = v as GgufArray;
      if (!a || !Array.isArray(a.values)) throw new Error('GGUF: array value must be {elemType, values}');
      w.u32(GgufValueType[a.elemType]);
      w.u64(a.values.length);
      for (const x of a.values) writePlain(w, a.elemType, x);
      return;
    }
  }
}

interface GgufLayout {
  head: Uint8Array;
  dataStart: number;
  offsets: number[];
  total: number;
}

/** Header bytes + tensor offsets of a file (shared by the in-memory and the streaming writer). */
function layoutGguf(opts: GgufWriteOptions): GgufLayout {
  const meta = new Map<string, GgufValue>(opts.metadata ?? []);
  if (opts.alignment !== undefined) meta.set('general.alignment', { type: 'u32', value: opts.alignment });
  const alignment = meta.has('general.alignment') ? Number(meta.get('general.alignment')!.value) : GGUF_DEFAULT_ALIGNMENT;
  if (!Number.isInteger(alignment) || alignment <= 0 || alignment % 8 !== 0) throw new Error(`GGUF: invalid alignment ${alignment}`);
  const w = new Writer();
  w.u32(GGUF_MAGIC);
  w.u32(opts.version ?? 3);
  w.u64(opts.tensors.length);
  w.u64(meta.size);
  for (const [k, v] of meta) {
    w.str(k);
    w.u32(GgufValueType[v.type]);
    writePlain(w, v.type, v.value);
  }
  let rel = 0;
  const offsets: number[] = [];
  for (const t of opts.tensors) {
    const d = ggmlTypeToDType(t.type, t.name);
    const nb = tensorBytes(d, t.shape);
    if (t.data.byteLength !== nb) throw new Error(`GGUF: tensor "${t.name}" has ${t.data.byteLength} bytes, expected ${nb}`);
    w.str(t.name);
    const dims = [...t.shape].reverse();
    w.u32(dims.length);
    for (const x of dims) w.u64(x);
    w.u32(t.type);
    w.u64(rel);
    offsets.push(rel);
    rel = Math.ceil((rel + nb) / alignment) * alignment;
  }
  const dataStart = Math.ceil(w.pos / alignment) * alignment;
  const lastEnd = opts.tensors.length ? offsets[offsets.length - 1] + opts.tensors[opts.tensors.length - 1].data.byteLength : 0;
  return { head: w.result(), dataStart, offsets, total: dataStart + lastEnd };
}

/** Serialize a GGUF file image (v3 by default). */
export function writeGguf(opts: GgufWriteOptions): Uint8Array {
  const l = layoutGguf(opts);
  const out = new Uint8Array(l.total);
  out.set(l.head);
  opts.tensors.forEach((t, i) => out.set(t.data, l.dataStart + l.offsets[i]));
  return out;
}

/** Node-only: write a GGUF file without building the whole image in memory (tensor by tensor). */
export async function writeGgufFile(file: string, opts: GgufWriteOptions): Promise<void> {
  const fs = await import('node:fs/promises');
  const l = layoutGguf(opts);
  const fh = await fs.open(file, 'w');
  try {
    const put = async (b: Uint8Array, pos: number) => {
      let done = 0;
      while (done < b.byteLength) done += (await fh.write(b, done, b.byteLength - done, pos + done)).bytesWritten;
    };
    await put(l.head, 0);
    for (let i = 0; i < opts.tensors.length; i++) await put(opts.tensors[i].data, l.dataStart + l.offsets[i]);
    if (l.total > 0) await fh.truncate(l.total); // trailing alignment padding is never part of the last tensor
  } finally {
    await fh.close();
  }
}

// ---------------------------------------------------------------- model mapping
/*
 * ARCHITECTURE MAPPING TABLE (GGUF <-> NeuroMesh canonical names, src/model/config.ts)
 *
 * Verified against llama.cpp master, read on 2026-12-11 (https://github.com/ggml-org/llama.cpp, raw files):
 *   gguf-py/gguf/constants.py     MODEL_ARCH_NAMES, TENSOR_NAMES, MODEL_TENSORS[arch] (which tensors an arch may carry)
 *   src/llama-arch.cpp            LLM_KV_NAMES (metadata keys), LLM_TENSOR_NAMES (tensor names)
 *   src/llama-model.cpp           create_tensor_qkv (fused attn_qkv), create_tensor_gate_up_exps (fused ffn_gate_up_exps),
 *                                 llama_model_rope_type (NORM for llama, NEOX for the qwen and gemma families)
 *   src/llama-graph.cpp           build_qkv (fused row order q|k|v), build_moe_ffn (softmax router, norm_w, gate|up split of gate_up)
 *   src/models/{llama,qwen2,qwen2moe,qwen3,qwen3moe,qwen3next,gemma,gemma2,gemma3}.cpp  (tensor shapes, graphs, hparams)
 *   conversion/qwen.py            Qwen3NextModel (in_proj_qkvz -> attn_qkv + attn_gate, A_log -> -exp, dt_bias -> ssm_dt.bias,
 *                                 conv1d squeeze, RMSNorm weight + 1, MTP -> nextn tensors), Qwen2MoeModel (experts stacked 3-D)
 *   conversion/gemma.py           Gemma3Model (norm weight + 1, sliding_window, final_logit_softcapping)
 * (convert_hf_to_gguf.py is only a wrapper around the conversion/ package now.)
 *
 * Tensor names ("blk.N." prefix omitted) and what they become (canonical = layers.N.<role>):
 *   token_embd.weight -> embed            output_norm.weight -> final_norm      output.weight -> lm_head (absent = tied)
 *   attn_norm.weight  -> attn_norm        ffn_norm.weight / post_attention_norm.weight (qwen3next) -> ffn_norm
 *   attn_q|attn_k|attn_v|attn_output .weight -> q|k|v|o      attn_q_norm|attn_k_norm.weight -> q_norm|k_norm
 *   attn_qkv.weight (fused, full attention)  rows q|k|v      -> split by rows
 *   qwen3next attn_q.weight has 2*nH*hd rows, per head h: [q_h (hd) | gate_h (hd)] -> q rows + q_gate rows (attnOutputGate)
 *   ffn_gate|ffn_up|ffn_down .weight -> gate|up|down         (dense FFN)
 *   ffn_gate_inp.weight [E,H] -> router
 *   ffn_gate_exps|ffn_up_exps .weight ggml ne [H,Ie,E] = row-major [E,Ie,H] -> experts.gate|up  [E*Ie, H]  (flattened rows, expert e = rows e*Ie..)
 *   ffn_down_exps.weight ne [Ie,H,E] = [E,H,Ie] -> experts.down [E*H, Ie]
 *   ffn_gate_up_exps.weight ne [H,2Ie,E] (fused): per expert e rows e*2Ie.. = gate (Ie rows) then up (Ie rows) -> experts.gate / experts.up
 *   ffn_gate_shexp|ffn_up_shexp|ffn_down_shexp.weight -> shared.gate|up|down      ffn_gate_inp_shexp.weight [H] (or [1,H]) -> shared_gate
 *   --- Gated DeltaNet (qwen3next, recurrent layers; every tensor below is a "blk.N.<name>") ---
 *   attn_qkv.weight [convDim,H] rows q(nK*dK)|k(nK*dK)|v(nV*dV), v heads in natural order -> dn.qkv      attn_gate.weight [nV*dV,H] -> dn.z
 *   ssm_in.weight (legacy GGUFs) [2*nK*dK+2*nV*dV, H]: per k-head group g (G = 2dK + 2*(nV/nK)*dV rows): q_g|k_g|v_g|z_g -> dn.qkv + dn.z
 *   ssm_ba.weight [2nV,H]: per k-head group g (2r rows, r = nV/nK): b_g (r rows) | a_g (r rows) -> dn.b + dn.a
 *   ssm_conv1d.weight ne [K,convDim] = [convDim,K] f32 -> dn.conv (same tap order: tap j multiplies input t-(K-1)+j)
 *   ssm_a (NO ".weight" suffix) = -exp(A_log) [nV] -> dn.a_log = ln(-A)       ssm_dt.bias [nV] -> dn.dt_bias
 *   ssm_norm.weight [dV] -> dn.norm            ssm_out.weight [H, nV*dV] -> dn.out
 *   --- MTP (qwen3next): blocks blk.<numLayers>.. = full trunk-shaped block + nextn.eh_proj|enorm|hnorm|embed_tokens|shared_head_head|shared_head_norm
 *       (block_count counts them, nextn_predict_layers = their number). Skipped, reported in GgufInspection.mtp.
 *
 * Metadata keys ("<arch>." prefix): context_length, embedding_length, block_count, feed_forward_length, attention.head_count,
 *   attention.head_count_kv, attention.key_length, attention.value_length, attention.layer_norm_rms_epsilon, rope.freq_base,
 *   rope.dimension_count (must equal head dim: no partial rotary), expert_count, expert_used_count, expert_feed_forward_length
 *   (absent: feed_forward_length / expert_used_count, like llama.cpp), expert_shared_feed_forward_length, ssm.conv_kernel,
 *   ssm.state_size (= dK = dV), ssm.group_count (nK), ssm.time_step_rank (nV), ssm.inner_size (= nV*dV),
 *   attention.recurrent_layers (bool[]) or full_attention_interval (default 4; layer i is recurrent iff (i+1) % interval != 0),
 *   nextn_predict_layers. qwen3moe / qwen3next route with softmax and renormalize the top-k weights (norm_w = true hard-coded);
 *   qwen2moe does not renormalize (norm_w = false).
 *
 * Whatever is not in this table is NOT guessed: it becomes a blocker and the conversion fails with the full list.
 */

export const GGUF_SUPPORTED_ARCHS = ['llama', 'qwen2', 'qwen3', 'qwen2moe', 'qwen3moe', 'qwen3next'] as const;
export type GgufArch = (typeof GGUF_SUPPORTED_ARCHS)[number];
/** Recognised but not runnable: converting reports exactly which engine features are missing. */
export const GGUF_GEMMA_ARCHS = ['gemma', 'gemma2', 'gemma3'] as const;
type GemmaArch = (typeof GGUF_GEMMA_ARCHS)[number];

interface ArchSpec {
  rope: RopeStyle;
  /** 'detect': QK-norm iff blk.0.attn_q_norm.weight exists */
  qkNorm: 'detect' | 'required' | 'none';
  moe?: { normTopk: boolean; shared: boolean };
  /** Gated DeltaNet + full attention hybrid with output-gated attention (qwen3next) */
  hybrid?: boolean;
  ffnNorm: 'ffn_norm' | 'post_attention_norm';
  outputRequired?: boolean;
  mtp?: boolean;
}

export const GGUF_ARCH_TABLE: Record<GgufArch, ArchSpec> = {
  llama: { rope: 'normal', qkNorm: 'detect', ffnNorm: 'ffn_norm' },
  qwen2: { rope: 'neox', qkNorm: 'detect', ffnNorm: 'ffn_norm' },
  qwen3: { rope: 'neox', qkNorm: 'detect', ffnNorm: 'ffn_norm' },
  qwen2moe: { rope: 'neox', qkNorm: 'none', moe: { normTopk: false, shared: true }, ffnNorm: 'ffn_norm', outputRequired: true },
  qwen3moe: { rope: 'neox', qkNorm: 'required', moe: { normTopk: true, shared: false }, ffnNorm: 'ffn_norm' },
  qwen3next: { rope: 'neox', qkNorm: 'required', moe: { normTopk: true, shared: true }, hybrid: true, ffnNorm: 'post_attention_norm', mtp: true },
};

const GEMMA_SPECS: Record<GemmaArch, { qkNorm: 'detect' | 'required' | 'none'; sandwich: boolean; alwaysSwa: boolean; tiedOnly: boolean }> = {
  gemma: { qkNorm: 'none', sandwich: false, alwaysSwa: false, tiedOnly: true },
  gemma2: { qkNorm: 'none', sandwich: true, alwaysSwa: true, tiedOnly: true },
  gemma3: { qkNorm: 'required', sandwich: true, alwaysSwa: false, tiedOnly: false },
};

/** Tensors that map 1:1 (name suffix after "blk.N.") without any row operation. Context free. */
const DIRECT_LAYER: Record<string, string> = {
  'attn_norm.weight': 'attn_norm', 'attn_q.weight': 'q', 'attn_k.weight': 'k', 'attn_v.weight': 'v', 'attn_output.weight': 'o',
  'attn_q_norm.weight': 'q_norm', 'attn_k_norm.weight': 'k_norm', 'ffn_norm.weight': 'ffn_norm', 'post_attention_norm.weight': 'ffn_norm',
  'ffn_gate.weight': 'gate', 'ffn_up.weight': 'up', 'ffn_down.weight': 'down',
  'ffn_gate_inp.weight': 'router', 'ffn_gate_exps.weight': 'experts.gate', 'ffn_up_exps.weight': 'experts.up', 'ffn_down_exps.weight': 'experts.down',
  'ffn_gate_shexp.weight': 'shared.gate', 'ffn_up_shexp.weight': 'shared.up', 'ffn_down_shexp.weight': 'shared.down', 'ffn_gate_inp_shexp.weight': 'shared_gate',
  'ssm_conv1d.weight': 'dn.conv', 'ssm_dt.bias': 'dn.dt_bias', 'ssm_norm.weight': 'dn.norm', 'ssm_out.weight': 'dn.out',
};
const DIRECT_LAYER_REV: Record<string, string> = Object.fromEntries(
  Object.entries(DIRECT_LAYER).filter(([g]) => g !== 'post_attention_norm.weight').map(([g, c]) => [c, g]),
);

/** GGUF tensor name -> canonical name for tensors that map 1:1; throws for fused / transformed / unsupported tensors. */
export function canonicalNameFromGguf(name: string): string {
  if (name === 'token_embd.weight') return TensorNames.embed;
  if (name === 'output_norm.weight') return TensorNames.finalNorm;
  if (name === 'output.weight') return TensorNames.lmHead;
  if (name === 'rope_freqs.weight') throw new Error('GGUF: rope_freqs.weight (rope scaling) is unsupported');
  const m = /^blk\.(\d+)\.([\w.]+)$/.exec(name);
  if (m) {
    if (m[2].endsWith('.bias') && m[2] !== 'ssm_dt.bias') throw new Error(`GGUF: bias tensor "${name}" (e.g. Qwen2 q/k/v bias) is unsupported`);
    const s = DIRECT_LAYER[m[2]];
    if (s) return `layers.${Number(m[1])}.${s}`;
    if (/^(attn_qkv|attn_gate|ssm_in|ssm_ba|ffn_gate_up_exps)\.weight$|^ssm_a$/.test(m[2]))
      throw new Error(`GGUF: tensor "${name}" is fused / transformed on conversion (use inspectGguf / convertGguf)`);
  }
  throw new Error(`GGUF: unsupported tensor "${name}"`);
}

/** Canonical name -> GGUF tensor name (1:1 tensors). `arch` selects post_attention_norm for qwen3next. */
export function ggufNameFromCanonical(name: string, arch?: string): string {
  if (name === TensorNames.embed) return 'token_embd.weight';
  if (name === TensorNames.finalNorm) return 'output_norm.weight';
  if (name === TensorNames.lmHead) return 'output.weight';
  const m = /^layers\.(\d+)\.([\w.]+)$/.exec(name);
  const s = m && DIRECT_LAYER_REV[m[2]];
  if (!m || !s) throw new Error(`unknown canonical tensor ${name}`);
  if (m[2] === 'ffn_norm' && arch === 'qwen3next') return `blk.${m[1]}.post_attention_norm.weight`;
  return `blk.${m[1]}.${s}`;
}

// ---------------------------------------------------------------- inspection

/** One canonical tensor and how it is produced from a GGUF tensor (always whole rows: quantized blocks stay intact). */
export interface GgufRecipe {
  canonical: string;
  /** GGUF tensor name */
  source: string;
  /** row ranges of the source viewed as [prod(shape[:-1]), shape[-1]], concatenated in this order */
  segments: { row0: number; rows: number }[];
  /** canonical shape */
  shape: number[];
  /** element-wise transform of the (decoded f32) values */
  transform?: 'a_log_from_neg_exp';
  /** description of a non-trivial layout transform (undefined = plain copy) */
  note?: string;
}

export interface GgufMtpInfo {
  /** number of NextN/MTP blocks (nextn_predict_layers) */
  layers: number;
  firstLayer: number;
  tensors: { name: string; dtype: string; shape: number[]; bytes: number }[];
  bytes: number;
}

export interface GgufInspection {
  arch: string;
  /** engine config; undefined when the metadata is too incomplete to derive one */
  config?: ModelConfig;
  /** everything that makes the conversion impossible (empty = convertible) */
  blockers: string[];
  warnings: string[];
  /** canonical tensors in canonicalOrder (empty when blocked before planning) */
  recipes: GgufRecipe[];
  mtp?: GgufMtpInfo;
  layersByKind: Record<LayerKind, number>;
  moeLayerCount: number;
  /** source dtype histogram of the converted tensors */
  sourceDtypes: Record<string, { tensors: number; bytes: number }>;
  sourceBytes: number;
  fileBytes: number;
}

/** Thrown by convertGguf: carries the complete list of missing / unsupported items. */
export class GgufUnsupportedError extends Error {
  constructor(
    readonly arch: string,
    readonly blockers: string[],
  ) {
    super(`GGUF ${arch}: cannot convert, ${blockers.length} unsupported item(s):\n${blockers.map((b) => `  - ${b}`).join('\n')}`);
    this.name = 'GgufUnsupportedError';
  }
}

class Problems {
  readonly blockers: string[] = [];
  readonly warnings: string[] = [];
  fail(m: string): void {
    if (!this.blockers.includes(m)) this.blockers.push(m);
  }
  warn(m: string): void {
    this.warnings.push(m);
  }
}

function flat(shape: number[]): { rows: number; cols: number } {
  return { rows: shape.length === 1 ? 1 : shape.slice(0, -1).reduce((a, b) => a * b, 1), cols: shape[shape.length - 1] };
}

/** Metadata number; arrays count when all entries are equal (per-layer arrays of a uniform model). */
function metaNumber(g: GgufReader, key: string, P: Problems): number | undefined {
  const v = g.get(key);
  if (typeof v === 'number') return v;
  if (v && typeof v === 'object') {
    const vals = v.values;
    if (vals.length && vals.every((x) => typeof x === 'number' && x === vals[0])) return vals[0] as number;
    P.fail(`${key} varies per layer (${vals.slice(0, 6).join(',')}...): per-layer sizes are unsupported`);
  }
  return undefined;
}

interface ConfigBuild {
  cfg: ModelConfig;
  numLayers: number;
  blockCount: number;
  nextn: number;
}

/** Features no NeuroMesh backend implements, detected from metadata that llama.cpp reads for this arch. */
function checkCommonFeatures(g: GgufReader, arch: string, cfg: ModelConfig, P: Problems): void {
  const k = (s: string) => `${arch}.${s}`;
  const scaling = g.get(k('rope.scaling.type'));
  if (scaling !== undefined && scaling !== 'none') P.fail(`GGUF: rope scaling "${String(scaling)}" is unsupported`);
  const sf = g.get(k('rope.scaling.factor'));
  if (typeof sf === 'number' && sf !== 0 && sf !== 1) P.fail(`GGUF: rope scaling factor ${sf} is unsupported`);
  if (g.has('rope_freqs.weight')) P.fail('GGUF: rope_freqs.weight (rope scaling) is unsupported');
  const rd = g.get(k('rope.dimension_count'));
  if (typeof rd === 'number' && rd !== cfg.headDim)
    P.fail(`partial rotary embedding: ${k('rope.dimension_count')}=${rd} of head dim ${cfg.headDim} (engine rotates the whole head)`);
  if (g.metadata.has(k('rope.dimension_sections'))) P.fail(`multi-section rotary (M-RoPE): ${k('rope.dimension_sections')} present`);
  if (g.get(k('attention.causal')) === false) P.fail(`non-causal attention (${k('attention.causal')}=false)`);
  const nz = (key: string, what: string) => {
    const v = g.get(key);
    if (typeof v === 'number' && v !== 0) P.fail(`${what}: ${key}=${v}`);
  };
  nz(k('attention.clamp_kqv'), 'QKV clamping');
  nz(k('attn_logit_softcapping'), 'attention logit soft-capping');
  nz(k('final_logit_softcapping'), 'final logit soft-capping');
  nz(k('logit_scale'), 'logit scaling');
  nz(k('embedding_scale'), 'embedding scaling');
  nz(k('swiglu_clamp_exp'), 'clamped expert SwiGLU');
  nz(k('swiglu_clamp_shexp'), 'clamped shared-expert SwiGLU');
  nz(k('swiglu_clamp'), 'clamped SwiGLU');
  const as = g.get(k('attention.scale'));
  if (typeof as === 'number' && as !== 0 && Math.abs(as * Math.sqrt(cfg.headDim) - 1) > 1e-6)
    P.fail(`non-standard attention scale ${k('attention.scale')}=${as} (engine uses 1/sqrt(head dim))`);
  const sw = g.get(k('attention.sliding_window'));
  if (typeof sw === 'number' && sw > 0 && !(GGUF_GEMMA_ARCHS as readonly string[]).includes(arch))
    P.warn(`${k('attention.sliding_window')}=${sw} is ignored (llama.cpp ${arch} does not read it): full attention`);
  const gf = g.get(k('expert_gating_func'));
  if (typeof gf === 'number' && gf !== 1) P.fail(`expert gating function ${gf} (only softmax=1 is implemented)`);
  const gc = g.get(k('expert_group_count'));
  if (typeof gc === 'number' && gc > 1) P.fail(`grouped expert routing (${k('expert_group_count')}=${gc})`);
  const es = g.get(k('expert_weights_scale'));
  if (typeof es === 'number' && es !== 0 && es !== 1) P.fail(`routed expert weight scale ${k('expert_weights_scale')}=${es}`);
}

/** Gemma family: engine features that are missing (GeGLU, embedding scaling, sandwich norms, sliding window, soft-capping...). */
function checkGemmaFeatures(g: GgufReader, arch: GemmaArch, cfg: ModelConfig, P: Problems): void {
  const k = (s: string) => `${arch}.${s}`;
  const sp = GEMMA_SPECS[arch];
  P.fail(`GeGLU feed-forward: ${arch} uses GELU(tanh)-gated MLP (LLM_FFN_GELU), the engine only implements SwiGLU`);
  P.fail(`embedding scaling: ${arch} multiplies the token embedding by sqrt(n_embd)=${Math.sqrt(cfg.hiddenSize).toFixed(4)}`);
  if (sp.sandwich && (g.has('blk.0.post_attention_norm.weight') || g.has('blk.0.post_ffw_norm.weight')))
    P.fail('post-attention / post-FFN RMSNorm (sandwich norms: post_attention_norm.weight, post_ffw_norm.weight)');
  const sw = g.get(k('attention.sliding_window'));
  if (sp.alwaysSwa || (typeof sw === 'number' && sw > 0)) {
    const swb = g.get(k('rope.freq_base_swa'));
    P.fail(
      `sliding-window attention: window ${typeof sw === 'number' ? sw : 'default 4096'}, local/global layer pattern` +
        (typeof swb === 'number' ? `, local rope base ${swb} != global ${cfg.ropeTheta}` : ''),
    );
  }
  if (arch === 'gemma2') {
    const a = g.get(k('attn_logit_softcapping'));
    P.fail(`attention logit soft-capping (tanh cap${typeof a === 'number' ? ` ${a}` : ''}) is always on in gemma2`);
  }
  const big = (arch === 'gemma3' && cfg.numLayers === 62) || (arch === 'gemma2' && cfg.numLayers === 46);
  if (big && cfg.hiddenSize / cfg.numHeads !== cfg.headDim)
    P.fail(`query scaling 1/sqrt(n_embd/n_head)=1/sqrt(${cfg.hiddenSize / cfg.numHeads}) for the 27B variant, engine uses 1/sqrt(${cfg.headDim})`);
  if (sp.tiedOnly && g.has('output.weight')) P.warn(`${arch}: output.weight present although llama.cpp ties the head to token_embd`);
}

function buildConfig(g: GgufReader, arch: string, P: Problems): ConfigBuild | undefined {
  const isGemma = (GGUF_GEMMA_ARCHS as readonly string[]).includes(arch);
  const spec: ArchSpec | undefined = isGemma ? undefined : GGUF_ARCH_TABLE[arch as GgufArch];
  const gspec = isGemma ? GEMMA_SPECS[arch as GemmaArch] : undefined;
  const k = (s: string) => `${arch}.${s}`;
  let missing = false;
  const req = (key: string): number => {
    const v = metaNumber(g, key, P);
    if (v === undefined) {
      P.fail(`GGUF: missing numeric metadata ${key}`);
      missing = true;
      return 0;
    }
    return v;
  };
  const opt = (key: string, d: number): number => metaNumber(g, key, P) ?? d;

  for (const t of g.tensors)
    if (t.name.endsWith('.bias') && !(spec?.hybrid && /^blk\.\d+\.ssm_dt\.bias$/.test(t.name)))
      P.fail(`GGUF: bias tensor "${t.name}" (e.g. Qwen2 q/k/v bias) is unsupported`);

  if (!g.has('token_embd.weight')) {
    P.fail('GGUF: missing tensor token_embd.weight');
    return undefined;
  }
  const hidden = req(k('embedding_length'));
  const heads = req(k('attention.head_count'));
  const blockCount = req(k('block_count'));
  if (missing) return undefined;
  const headDim = opt(k('attention.key_length'), hidden / heads);
  const vLen = metaNumber(g, k('attention.value_length'), P);
  if (vLen !== undefined && vLen !== headDim) P.fail(`GGUF: key_length ${headDim} != value_length ${vLen} is unsupported`);
  const nextn = metaNumber(g, k('nextn_predict_layers'), P) ?? 0;
  if (nextn > 0 && !spec?.mtp) P.fail(`${k('nextn_predict_layers')}=${nextn}: NextN/MTP tensors are not in the verified ${arch} table`);
  const numLayers = blockCount - (spec?.mtp ? nextn : 0);
  if (numLayers <= 0) P.fail(`${k('block_count')}=${blockCount} leaves no trunk layer (nextn_predict_layers=${nextn}): MTP-only files are unsupported`);
  const emb = g.tensor('token_embd.weight');
  if (emb.shape.length !== 2 || emb.shape[1] !== hidden) {
    P.fail(`GGUF: token_embd width ${emb.shape[emb.shape.length - 1]} != embedding_length ${hidden}`);
    return undefined;
  }
  const eos: number[] = [];
  for (const key of ['tokenizer.ggml.eos_token_id', 'tokenizer.ggml.eot_token_id']) {
    const v = g.get(key);
    if (typeof v === 'number' && !eos.includes(v)) eos.push(v);
  }
  const bos = g.get('tokenizer.ggml.bos_token_id');
  const qkNormMode = spec?.qkNorm ?? gspec!.qkNorm;
  const cfg: ModelConfig = {
    arch,
    vocabSize: emb.shape[0],
    hiddenSize: hidden,
    intermediateSize: opt(k('feed_forward_length'), 0),
    numLayers,
    numHeads: heads,
    numKvHeads: opt(k('attention.head_count_kv'), heads),
    headDim,
    rmsNormEps: req(k('attention.layer_norm_rms_epsilon')),
    ropeTheta: opt(k('rope.freq_base'), 10000),
    ropeStyle: spec?.rope ?? 'neox',
    qkNorm: qkNormMode === 'required' ? true : qkNormMode === 'none' ? false : g.has('blk.0.attn_q_norm.weight'),
    tieWordEmbeddings: !g.has('output.weight'),
    maxPositionEmbeddings: opt(k('context_length'), 4096),
    bosTokenId: typeof bos === 'number' ? bos : undefined,
    eosTokenIds: eos,
  };
  if (missing) return undefined;

  if (spec?.hybrid) {
    // layer kinds: attention.recurrent_layers (bool[]) wins, else full_attention_interval (default 4)
    const arr = g.get(k('attention.recurrent_layers'));
    let recurrent: boolean[];
    if (arr && typeof arr === 'object') {
      const vals = arr.values;
      if (vals.length < numLayers || vals.some((x) => typeof x !== 'boolean')) {
        P.fail(`${k('attention.recurrent_layers')}: expected ${numLayers}+ booleans, got ${vals.length}`);
        return undefined;
      }
      recurrent = vals.slice(0, numLayers) as boolean[];
    } else {
      const iv = metaNumber(g, k('full_attention_interval'), P) ?? 4;
      recurrent = Array.from({ length: numLayers }, (_, i) => (i + 1) % iv !== 0);
    }
    cfg.layerTypes = recurrent.map((r): LayerKind => (r ? 'gated_delta_net' : 'full_attention'));
    if (recurrent.includes(true)) {
      const nK = req(k('ssm.group_count'));
      const nV = req(k('ssm.time_step_rank'));
      const dK = req(k('ssm.state_size'));
      const K = req(k('ssm.conv_kernel'));
      const inner = req(k('ssm.inner_size'));
      if (missing) return undefined;
      // llama.cpp loads every ssm tensor with head_v_dim = ssm_d_state
      if (inner !== nV * dK) P.fail(`${k('ssm.inner_size')}=${inner} != time_step_rank*state_size=${nV * dK} (llama.cpp assumes head_v_dim = state_size)`);
      cfg.deltaNet = { numKHeads: nK, numVHeads: nV, headKDim: dK, headVDim: dK, convKernel: K };
      if (Math.abs(cfg.rmsNormEps - 1e-6) > 1e-9)
        P.fail(`Gated DeltaNet q/k L2-norm epsilon follows ${k('attention.layer_norm_rms_epsilon')}=${cfg.rmsNormEps} in llama.cpp, the engine fixes it to 1e-6`);
    }
    if (recurrent.includes(false)) cfg.attnOutputGate = true;
  }
  if (spec?.moe) {
    const E = req(k('expert_count'));
    const used = req(k('expert_used_count'));
    if (missing) return undefined;
    let Ie = metaNumber(g, k('expert_feed_forward_length'), P) ?? 0;
    if (!Ie) Ie = Math.floor(cfg.intermediateSize / used); // llama.cpp: n_ff / n_expert_used
    let Is = 0;
    if (spec.moe.shared) {
      Is = metaNumber(g, k('expert_shared_feed_forward_length'), P) ?? 0;
      if (!Is) Is = cfg.intermediateSize; // llama.cpp: n_ff
    }
    cfg.moe = { numExperts: E, numExpertsPerTok: used, expertIntermediateSize: Ie, sharedExpertIntermediateSize: Is, sharedExpertGate: spec.moe.shared, normTopkProb: spec.moe.normTopk };
    if (!cfg.intermediateSize) cfg.intermediateSize = Ie; // unused by an all-MoE model, must be a valid width
  }
  if (!cfg.intermediateSize) {
    P.fail(`GGUF: missing numeric metadata ${k('feed_forward_length')}`);
    return undefined;
  }
  checkCommonFeatures(g, arch, cfg, P);
  if (isGemma) checkGemmaFeatures(g, arch as GemmaArch, cfg, P);
  try {
    validateConfig(cfg);
  } catch (e) {
    P.fail((e as Error).message);
    return undefined;
  }
  return { cfg, numLayers, blockCount, nextn };
}

const GEMMA_LAYER_TENSORS = new Set([
  'attn_norm.weight', 'attn_q.weight', 'attn_k.weight', 'attn_v.weight', 'attn_qkv.weight', 'attn_output.weight', 'attn_q_norm.weight',
  'attn_k_norm.weight', 'post_attention_norm.weight', 'ffn_norm.weight', 'ffn_gate.weight', 'ffn_up.weight', 'ffn_down.weight', 'post_ffw_norm.weight',
]);

/** Metadata + config + the full tensor plan of a GGUF file. Never throws for unsupported models: see `blockers`. */
export function inspectGguf(g: GgufReader): GgufInspection {
  const P = new Problems();
  const arch0 = g.get('general.architecture');
  const arch = typeof arch0 === 'string' ? arch0 : String(arch0);
  const out: GgufInspection = {
    arch,
    blockers: P.blockers,
    warnings: P.warnings,
    recipes: [],
    layersByKind: { full_attention: 0, gated_delta_net: 0 },
    moeLayerCount: 0,
    sourceDtypes: {},
    sourceBytes: 0,
    fileBytes: g.source.size,
  };
  const isGemma = (GGUF_GEMMA_ARCHS as readonly string[]).includes(arch);
  if (typeof arch0 !== 'string' || (!isGemma && !(GGUF_SUPPORTED_ARCHS as readonly string[]).includes(arch))) {
    P.fail(`unsupported architecture ${String(arch0)} (supported: ${GGUF_SUPPORTED_ARCHS.join(', ')}; recognised but not runnable: ${GGUF_GEMMA_ARCHS.join(', ')})`);
    return out;
  }
  const built = buildConfig(g, arch, P);
  if (!built) return out;
  const { cfg, numLayers, blockCount } = built;
  out.config = cfg;
  for (let i = 0; i < numLayers; i++) {
    out.layersByKind[layerKind(cfg, i)]++;
    if (isMoeLayer(cfg, i)) out.moeLayerCount++;
  }

  if (isGemma) {
    // recognised tensors only (their layout is the llama one); there is nothing to convert
    const used = new Set<string>(['token_embd.weight', 'output_norm.weight', 'output.weight']);
    for (const t of g.tensors) {
      const m = /^blk\.(\d+)\.(.+)$/.exec(t.name);
      if (m && Number(m[1]) < numLayers && GEMMA_LAYER_TENSORS.has(m[2])) used.add(t.name);
      else if (!used.has(t.name)) P.fail(`unsupported tensor "${t.name}"`);
    }
    return out;
  }

  const spec = GGUF_ARCH_TABLE[arch as GgufArch];
  const used = new Set<string>();
  const recipes = new Map<string, GgufRecipe>();
  const take = (name: string, forWhat: string): GgufTensorInfo | undefined => {
    if (!g.has(name)) {
      P.fail(`missing tensor "${name}" (${forWhat})`);
      return undefined;
    }
    used.add(name);
    return g.tensor(name);
  };
  /** register canonical `canon` built from `segments` of `info`; verifies against the canonical shape */
  const add = (canon: string, info: GgufTensorInfo, segments: { row0: number; rows: number }[], extra: Pick<GgufRecipe, 'transform' | 'note'> = {}) => {
    const shape = expectedShape(cfg, canon);
    const { rows: srcRows, cols: srcCols } = flat(info.shape);
    const want = flat(shape);
    const rows = segments.reduce((a, s) => a + s.rows, 0);
    if (rows !== want.rows || srcCols !== want.cols || segments.some((s) => s.row0 < 0 || s.row0 + s.rows > srcRows)) {
      P.fail(
        `tensor "${info.name}" ne [${info.dims.join(', ')}] does not fit ${canon} [${shape.join(', ')}]` +
          (rows !== want.rows ? ` (selects ${rows} rows, needs ${want.rows})` : ` (width ${srcCols}, needs ${want.cols})`),
      );
      return;
    }
    recipes.set(canon, { canonical: canon, source: info.name, segments, shape, ...extra });
  };
  const whole = (canon: string, info: GgufTensorInfo | undefined, extra: Pick<GgufRecipe, 'transform' | 'note'> = {}) => {
    if (!info) return;
    const { rows } = flat(info.shape);
    add(canon, info, [{ row0: 0, rows }], extra);
  };

  whole(TensorNames.embed, take('token_embd.weight', 'embedding'));
  whole(TensorNames.finalNorm, take('output_norm.weight', 'final norm'));
  if (!cfg.tieWordEmbeddings) whole(TensorNames.lmHead, take('output.weight', 'LM head'));
  else if (spec.outputRequired) P.fail(`missing tensor "output.weight" (${arch} always has an untied LM head)`);

  const nH = cfg.numHeads;
  const hd = cfg.headDim;
  const qDim = nH * hd;
  const kvDim = cfg.numKvHeads * hd;
  const n = TensorNames;
  for (let il = 0; il < numLayers; il++) {
    const b = (s: string) => `blk.${il}.${s}`;
    const where = `layer ${il}`;
    whole(n.attnNorm(il), take(b('attn_norm.weight'), where));
    if (layerKind(cfg, il) === 'gated_delta_net') {
      const d = cfg.deltaNet!;
      const nK = d.numKHeads;
      const nV = d.numVHeads;
      const dK = d.headKDim;
      const dV = d.headVDim;
      const r = nV / nK;
      const split = g.has(b('attn_qkv.weight'));
      if (split) {
        whole(n.dnQkv(il), take(b('attn_qkv.weight'), `${where} DeltaNet q|k|v`));
        whole(n.dnZ(il), take(b('attn_gate.weight'), `${where} DeltaNet output gate z`));
      } else if (g.has(b('ssm_in.weight'))) {
        // legacy fused projection: per k-head group g: q_g(dK) | k_g(dK) | v_g(r*dV) | z_g(r*dV)
        const info = take(b('ssm_in.weight'), where)!;
        const G = 2 * dK + 2 * r * dV;
        const seg = (off: number, len: number) => Array.from({ length: nK }, (_, gi) => ({ row0: gi * G + off, rows: len }));
        add(n.dnQkv(il), info, [...seg(0, dK), ...seg(dK, dK), ...seg(2 * dK, r * dV)], { note: 'de-interleave ssm_in per k-head group (q|k|v)' });
        add(n.dnZ(il), info, seg(2 * dK + r * dV, r * dV), { note: 'de-interleave ssm_in per k-head group (z)' });
      } else P.fail(`missing tensor "${b('attn_qkv.weight')}" (or legacy "${b('ssm_in.weight')}") (${where} DeltaNet projection)`);
      // beta/alpha: per k-head group g: b_g(r) | a_g(r)
      const ba = take(b('ssm_ba.weight'), `${where} DeltaNet beta|alpha`);
      if (ba) {
        const seg = (off: number) => Array.from({ length: nK }, (_, gi) => ({ row0: gi * 2 * r + off, rows: r }));
        add(n.dnB(il), ba, seg(0), { note: 'de-interleave ssm_ba per k-head group (beta)' });
        add(n.dnA(il), ba, seg(r), { note: 'de-interleave ssm_ba per k-head group (alpha)' });
      }
      whole(n.dnConv(il), take(b('ssm_conv1d.weight'), where));
      whole(n.dnALog(il), take(b('ssm_a'), `${where} A = -exp(A_log)`), { transform: 'a_log_from_neg_exp', note: 'ssm_a = -exp(A_log): a_log = ln(-A)' });
      whole(n.dnDtBias(il), take(b('ssm_dt.bias'), where));
      whole(n.dnNorm(il), take(b('ssm_norm.weight'), where));
      whole(n.dnOut(il), take(b('ssm_out.weight'), where));
    } else {
      const gate = !!cfg.attnOutputGate;
      const qRows = gate ? 2 * qDim : qDim;
      let qInfo: GgufTensorInfo | undefined;
      let q0 = 0;
      if (g.has(b('attn_q.weight'))) {
        qInfo = take(b('attn_q.weight'), where);
        whole(n.k(il), take(b('attn_k.weight'), where));
        whole(n.v(il), take(b('attn_v.weight'), where));
      } else if (g.has(b('attn_qkv.weight'))) {
        const info = take(b('attn_qkv.weight'), where)!;
        qInfo = info;
        add(n.k(il), info, [{ row0: qRows, rows: kvDim }], { note: 'split fused attn_qkv (k rows)' });
        add(n.v(il), info, [{ row0: qRows + kvDim, rows: kvDim }], { note: 'split fused attn_qkv (v rows)' });
      } else P.fail(`missing tensor "${b('attn_q.weight')}" (or fused "${b('attn_qkv.weight')}") (${where})`);
      if (qInfo) {
        if (gate) {
          // per head h: [q_h (hd) | gate_h (hd)]
          const seg = (off: number) => Array.from({ length: nH }, (_, h) => ({ row0: q0 + h * 2 * hd + off, rows: hd }));
          add(n.q(il), qInfo, seg(0), { note: 'de-interleave per-head q|gate (q rows)' });
          add(n.qGate(il), qInfo, seg(hd), { note: 'de-interleave per-head q|gate (gate rows)' });
        } else add(n.q(il), qInfo, [{ row0: q0, rows: qDim }], g.has(b('attn_q.weight')) ? {} : { note: 'split fused attn_qkv (q rows)' });
      }
      whole(n.o(il), take(b('attn_output.weight'), where));
      if (cfg.qkNorm) {
        whole(n.qNorm(il), take(b('attn_q_norm.weight'), where));
        whole(n.kNorm(il), take(b('attn_k_norm.weight'), where));
      }
    }
    whole(n.ffnNorm(il), take(b(spec.ffnNorm + '.weight'), where));
    if (isMoeLayer(cfg, il)) {
      const m = cfg.moe!;
      const Ie = m.expertIntermediateSize;
      whole(n.router(il), take(b('ffn_gate_inp.weight'), `${where} router`));
      whole(n.expDown(il), take(b('ffn_down_exps.weight'), `${where} experts`));
      if (g.has(b('ffn_gate_up_exps.weight'))) {
        const info = take(b('ffn_gate_up_exps.weight'), where)!;
        const seg = (off: number) => Array.from({ length: m.numExperts }, (_, e) => ({ row0: e * 2 * Ie + off, rows: Ie }));
        add(n.expGate(il), info, seg(0), { note: 'split fused ffn_gate_up_exps (gate rows of every expert)' });
        add(n.expUp(il), info, seg(Ie), { note: 'split fused ffn_gate_up_exps (up rows of every expert)' });
      } else {
        whole(n.expGate(il), take(b('ffn_gate_exps.weight'), `${where} experts`));
        whole(n.expUp(il), take(b('ffn_up_exps.weight'), `${where} experts`));
      }
      if (m.sharedExpertIntermediateSize > 0) {
        whole(n.shGate(il), take(b('ffn_gate_shexp.weight'), `${where} shared expert`));
        whole(n.shUp(il), take(b('ffn_up_shexp.weight'), `${where} shared expert`));
        whole(n.shDown(il), take(b('ffn_down_shexp.weight'), `${where} shared expert`));
        if (m.sharedExpertGate) whole(n.shScale(il), take(b('ffn_gate_inp_shexp.weight'), `${where} shared expert gate`));
      }
    } else {
      whole(n.gate(il), take(b('ffn_gate.weight'), where));
      whole(n.up(il), take(b('ffn_up.weight'), where));
      whole(n.down(il), take(b('ffn_down.weight'), where));
    }
  }

  // leftovers: MTP blocks (qwen3next) are recorded, everything else is unknown
  const mtpTensors: GgufMtpInfo['tensors'] = [];
  for (const t of g.tensors) {
    if (used.has(t.name)) continue;
    const m = /^blk\.(\d+)\./.exec(t.name);
    const idx = m ? Number(m[1]) : -1;
    if (spec.mtp && idx >= numLayers && idx < blockCount) {
      mtpTensors.push({ name: t.name, dtype: t.typeName, shape: t.shape, bytes: t.bytes ?? 0 });
    } else if (t.name === 'rope_freqs.weight') {
      // already reported as rope scaling
    } else P.fail(`unsupported tensor "${t.name}" (not in the verified ${arch} tensor table)`);
  }
  if (mtpTensors.length) {
    const bytes = mtpTensors.reduce((a, t) => a + t.bytes, 0);
    out.mtp = { layers: blockCount - numLayers, firstLayer: numLayers, tensors: mtpTensors, bytes };
    P.warn(
      `MTP/NextN: ${blockCount - numLayers} draft block(s) blk.${numLayers}.. with ${mtpTensors.length} tensors (${(bytes / 1048576).toFixed(1)} MiB) are skipped; ` +
        'they are optional draft heads and are recorded in the result for a future MTP drafter',
    );
  } else if (spec.mtp && blockCount > numLayers) P.fail(`${arch}.nextn_predict_layers=${blockCount - numLayers} but no blk.${numLayers}.* tensors`);

  // dtypes of the tensors we will read
  const unsupported = new Map<string, string[]>();
  const seen = new Set<string>();
  for (const r of recipes.values()) {
    const info = g.tensor(r.source);
    if (!GGML_TO_DTYPE[info.type]) {
      const l = unsupported.get(info.typeName) ?? [];
      if (!l.includes(info.name)) l.push(info.name);
      unsupported.set(info.typeName, l);
      continue;
    }
    if (seen.has(`${r.canonical}`)) continue;
    seen.add(r.canonical);
    const dt = GGML_TO_DTYPE[info.type];
    const { cols } = flat(info.shape);
    const bytes = r.segments.reduce((a, s) => a + s.rows, 0) * rowBytes(dt, cols);
    const e = (out.sourceDtypes[dt] ??= { tensors: 0, bytes: 0 });
    e.tensors++;
    e.bytes += bytes;
    out.sourceBytes += bytes;
  }
  for (const [tn, names] of unsupported)
    P.fail(`GGUF: ${names.length} tensor(s) have unsupported type ${tn} (e.g. "${names[0]}"); supported: F32, F16, BF16, Q8_0, Q4_0`);

  // canonical order
  for (const name of canonicalOrder(cfg)) {
    const r = recipes.get(name);
    if (r) out.recipes.push(r);
    else if (!P.blockers.length) P.fail(`internal: no recipe for ${name}`);
  }
  return out;
}

/** Canonical tensor order of a full model (embed, layers, head). */
export function canonicalOrder(cfg: ModelConfig): string[] {
  const names: string[] = [TensorNames.embed];
  for (let i = 0; i < numPhysicalLayers(cfg); i++) names.push(...layerTensorNames(cfg, i));
  names.push(...headTensorNames(cfg));
  return names;
}

/** ModelConfig from GGUF metadata (config-level checks only); throws GgufUnsupportedError listing every problem. */
export function ggufToModelConfig(g: GgufReader): ModelConfig {
  const arch0 = g.get('general.architecture');
  const arch = String(arch0);
  const P = new Problems();
  const isKnown = typeof arch0 === 'string' && ((GGUF_SUPPORTED_ARCHS as readonly string[]).includes(arch) || (GGUF_GEMMA_ARCHS as readonly string[]).includes(arch));
  if (!isKnown) {
    throw new GgufUnsupportedError(arch, [
      `unsupported architecture ${arch} (supported: ${GGUF_SUPPORTED_ARCHS.join(', ')}; recognised but not runnable: ${GGUF_GEMMA_ARCHS.join(', ')})`,
    ]);
  }
  const b = buildConfig(g, arch, P);
  if (P.blockers.length || !b) throw new GgufUnsupportedError(arch, P.blockers.length ? P.blockers : ['incomplete metadata']);
  return b.cfg;
}

// ---------------------------------------------------------------- writing models (tests, small models)

export interface WeightsToGgufOptions {
  arch: GgufArch;
  name?: string;
  version?: 2 | 3;
  alignment?: number;
  /** storage type of norm vectors (default f32) */
  normDtype?: 'f32' | 'f16' | 'bf16';
  /** extra metadata appended after the model keys */
  extraMetadata?: Iterable<[string, GgufValue]>;
  /** alternative upstream layouts llama.cpp also reads (all default false) */
  layout?: {
    /** full-attention layers as one fused attn_qkv.weight (rows q|k|v) */
    fusedQkv?: boolean;
    /** experts as one ffn_gate_up_exps.weight (per expert: gate rows then up rows) */
    fusedGateUpExps?: boolean;
    /** qwen3next: legacy ssm_in.weight (q|k|v|z interleaved per k-head group) instead of attn_qkv + attn_gate */
    legacySsmIn?: boolean;
    /** qwen3next: shared-expert gate as a 1-D [H] tensor (default: [1, H] like the HF Linear(H, 1) weight) */
    sharedGate1d?: boolean;
    /** qwen3next: no attention.recurrent_layers key, layers follow full_attention_interval (needs the pattern DDD..F) */
    recurrentFromInterval?: boolean;
  };
  /** qwen3next: append this many NextN/MTP blocks (deterministic pseudo-random fixture data, skipped on conversion) */
  mtpLayers?: number;
}

interface Part {
  t: WeightTensor;
  row0: number;
  rows: number;
}

/** Concatenate row ranges of canonical matrices (same dtype and width) into one tensor. */
function gather(parts: Part[], what: string): { data: Uint8Array; rows: number; cols: number; dtype: WeightDType } {
  const dtype = parts[0].t.dtype;
  const cols = parts[0].t.shape[parts[0].t.shape.length - 1];
  const rb = rowBytes(dtype, cols);
  let rows = 0;
  for (const p of parts) {
    if (p.t.dtype !== dtype || p.t.shape[p.t.shape.length - 1] !== cols) throw new Error(`weightsToGguf: ${what}: parts differ in dtype or width`);
    rows += p.rows;
  }
  const data = new Uint8Array(rows * rb);
  let o = 0;
  for (const p of parts) {
    data.set(p.t.data.subarray(p.row0 * rb, (p.row0 + p.rows) * rb), o);
    o += p.rows * rb;
  }
  return { data, rows, cols, dtype };
}

const allRows = (t: WeightTensor): Part => ({ t, row0: 0, rows: t.shape.length === 1 ? 1 : t.shape[0] });

function checkExportable(c: ModelConfig, a: GgufArch): void {
  const bad = (why: string): never => {
    throw new Error(`weightsToGguf: this model is not representable as llama.cpp arch "${a}": ${why}`);
  };
  const spec = GGUF_ARCH_TABLE[a];
  const hasDn = c.layerTypes?.includes('gated_delta_net');
  if (!spec.hybrid && (hasDn || c.attnOutputGate)) bad('Gated DeltaNet / output-gated attention exist upstream only in qwen3next');
  if (!spec.moe && c.moe) bad('MoE layers need qwen2moe, qwen3moe or qwen3next');
  if (spec.moe) {
    if (!c.moe) bad('arch is MoE but the model has no moe config');
    if (c.moeLayers?.some((x) => !x)) bad('llama.cpp loads every layer as MoE (no dense layers)');
    if (c.moe!.normTopkProb !== spec.moe.normTopk) bad(`llama.cpp hard-codes normalized top-k = ${spec.moe.normTopk}`);
    const sh = c.moe!.sharedExpertIntermediateSize > 0;
    if (sh !== spec.moe.shared) bad(spec.moe.shared ? 'a gated shared expert is required' : 'there is no shared expert tensor');
    if (sh && !c.moe!.sharedExpertGate) bad('the shared expert always has a sigmoid gate (ffn_gate_inp_shexp)');
  }
  if (spec.qkNorm === 'required' && !c.qkNorm) bad('QK-norm tensors are required');
  if (spec.qkNorm === 'none' && c.qkNorm) bad('there are no QK-norm tensors');
  if (spec.hybrid) {
    if (!c.layerTypes) bad('layerTypes must be set');
    if (c.layerTypes!.includes('full_attention') !== !!c.attnOutputGate) bad('full-attention layers always carry the output gate (q has 2*nH*hd rows)');
    if (hasDn && Math.abs(c.rmsNormEps - 1e-6) > 1e-9) bad('DeltaNet L2-norm epsilon is fixed to 1e-6 by the engine');
    if (hasDn && c.deltaNet!.headKDim !== c.deltaNet!.headVDim) bad('ssm.state_size gives both head_k_dim and head_v_dim');
  }
  if (spec.outputRequired && c.tieWordEmbeddings) bad('an untied LM head (output.weight) is required');
}

function ggufMetadata(w: ModelWeights, o: WeightsToGgufOptions, blockCount: number): [string, GgufValue][] {
  const c = w.config;
  const a = o.arch;
  const spec = GGUF_ARCH_TABLE[a];
  const u32 = (v: number): GgufValue => ({ type: 'u32', value: v });
  const meta: [string, GgufValue][] = [
    ['general.architecture', { type: 'string', value: a }],
    ['general.name', { type: 'string', value: o.name ?? c.arch }],
    [`${a}.context_length`, u32(c.maxPositionEmbeddings)],
    [`${a}.embedding_length`, u32(c.hiddenSize)],
    [`${a}.block_count`, u32(blockCount)],
    [`${a}.feed_forward_length`, u32(c.intermediateSize)],
    [`${a}.attention.head_count`, u32(c.numHeads)],
    [`${a}.attention.head_count_kv`, u32(c.numKvHeads)],
    [`${a}.attention.key_length`, u32(c.headDim)],
    [`${a}.attention.value_length`, u32(c.headDim)],
    [`${a}.attention.layer_norm_rms_epsilon`, { type: 'f32', value: c.rmsNormEps }],
    [`${a}.rope.freq_base`, { type: 'f32', value: c.ropeTheta }],
    [`${a}.rope.dimension_count`, u32(c.headDim)],
  ];
  if (c.moe) {
    meta.push([`${a}.expert_count`, u32(c.moe.numExperts)], [`${a}.expert_used_count`, u32(c.moe.numExpertsPerTok)]);
    meta.push([`${a}.expert_feed_forward_length`, u32(c.moe.expertIntermediateSize)]);
    if (spec.moe!.shared) meta.push([`${a}.expert_shared_feed_forward_length`, u32(c.moe.sharedExpertIntermediateSize)]);
  }
  if (spec.hybrid) {
    const d = c.deltaNet;
    if (d) {
      meta.push([`${a}.ssm.conv_kernel`, u32(d.convKernel)], [`${a}.ssm.state_size`, u32(d.headKDim)], [`${a}.ssm.group_count`, u32(d.numKHeads)]);
      meta.push([`${a}.ssm.time_step_rank`, u32(d.numVHeads)], [`${a}.ssm.inner_size`, u32(d.numVHeads * d.headVDim)]);
    }
    const mtp = o.mtpLayers ?? 0;
    if (!o.layout?.recurrentFromInterval) {
      const rec = [...c.layerTypes!.map((t) => t === 'gated_delta_net'), ...Array<boolean>(mtp).fill(false)];
      meta.push([`${a}.attention.recurrent_layers`, { type: 'array', value: { elemType: 'bool', values: rec } }]);
    }
    meta.push([`${a}.full_attention_interval`, u32(4)]);
    if (mtp) meta.push([`${a}.nextn_predict_layers`, u32(mtp)]);
  }
  if (c.eosTokenIds.length) meta.push(['tokenizer.ggml.eos_token_id', u32(c.eosTokenIds[0])]);
  if (c.eosTokenIds.length > 1) meta.push(['tokenizer.ggml.eot_token_id', u32(c.eosTokenIds[1])]);
  if (c.bosTokenId !== undefined) meta.push(['tokenizer.ggml.bos_token_id', u32(c.bosTokenId)]);
  return meta;
}

/** The pieces `writeGguf` needs for in-memory weights (upstream names and layouts, see the mapping table above). */
export function weightsToGgufParts(w: ModelWeights, opts: WeightsToGgufOptions): GgufWriteOptions {
  const c = w.config;
  const a = opts.arch;
  const spec = GGUF_ARCH_TABLE[a];
  const lay = opts.layout ?? {};
  if (c.ropeStyle !== spec.rope) throw new Error(`weightsToGguf: arch ${a} needs ropeStyle ${spec.rope}, model has ${c.ropeStyle}`);
  checkExportable(c, a);
  if (opts.mtpLayers && !spec.mtp) throw new Error(`weightsToGguf: mtpLayers needs arch qwen3next`);
  const normD = opts.normDtype ?? 'f32';
  const get = (n: string): WeightTensor => {
    const t = w.tensors.get(n);
    if (!t) throw new Error(`weightsToGguf: missing tensor ${n}`);
    return t;
  };
  const out: GgufWriteTensor[] = [];
  const put = (name: string, dtype: WeightDType, shape: number[], data: Uint8Array) => out.push({ name, type: dtypeToGgmlType(dtype), shape, data });
  const putT = (name: string, t: WeightTensor, shape = t.shape) => {
    let data = t.data;
    let dtype = t.dtype;
    if (t.shape.length === 1 && normD !== 'f32' && /norm$/.test(t.name)) {
      data = encodeTensor(decodeTensor(t.data, t.dtype, t.shape), 1, t.shape[0], normD);
      dtype = normD;
    }
    put(name, dtype, shape, data);
  };
  const T = TensorNames;
  putT('token_embd.weight', get(T.embed));
  putT('output_norm.weight', get(T.finalNorm));
  if (!c.tieWordEmbeddings) putT('output.weight', get(T.lmHead));

  const nH = c.numHeads;
  const hd = c.headDim;
  const layerBlocks: Map<number, GgufWriteTensor[]> = new Map();
  for (let il = 0; il < c.numLayers; il++) {
    const start = out.length;
    const b = (s: string) => `blk.${il}.${s}`;
    putT(b('attn_norm.weight'), get(T.attnNorm(il)));
    if (layerKind(c, il) === 'gated_delta_net') {
      const d = c.deltaNet!;
      const nK = d.numKHeads;
      const nV = d.numVHeads;
      const dK = d.headKDim;
      const dV = d.headVDim;
      const r = nV / nK;
      const qkv = get(T.dnQkv(il));
      const z = get(T.dnZ(il));
      if (lay.legacySsmIn) {
        const parts: Part[] = [];
        for (let gi = 0; gi < nK; gi++) {
          parts.push({ t: qkv, row0: gi * dK, rows: dK });
          parts.push({ t: qkv, row0: nK * dK + gi * dK, rows: dK });
          parts.push({ t: qkv, row0: 2 * nK * dK + gi * r * dV, rows: r * dV });
          parts.push({ t: z, row0: gi * r * dV, rows: r * dV });
        }
        const x = gather(parts, 'ssm_in');
        put(b('ssm_in.weight'), x.dtype, [x.rows, x.cols], x.data);
      } else {
        putT(b('attn_qkv.weight'), qkv);
        putT(b('attn_gate.weight'), z);
      }
      const bt = get(T.dnB(il));
      const at = get(T.dnA(il));
      const ba: Part[] = [];
      for (let gi = 0; gi < nK; gi++) ba.push({ t: bt, row0: gi * r, rows: r }, { t: at, row0: gi * r, rows: r });
      const x = gather(ba, 'ssm_ba');
      put(b('ssm_ba.weight'), x.dtype, [x.rows, x.cols], x.data);
      putT(b('ssm_conv1d.weight'), get(T.dnConv(il)));
      const aLog = get(T.dnALog(il));
      const aNeg = new Float32Array(nV);
      const src = new Float32Array(aLog.data.buffer.slice(aLog.data.byteOffset, aLog.data.byteOffset + aLog.data.byteLength));
      for (let j = 0; j < nV; j++) aNeg[j] = -Math.exp(src[j]);
      put(b('ssm_a'), 'f32', [nV], new Uint8Array(aNeg.buffer));
      putT(b('ssm_dt.bias'), get(T.dnDtBias(il)));
      putT(b('ssm_norm.weight'), get(T.dnNorm(il)));
      putT(b('ssm_out.weight'), get(T.dnOut(il)));
    } else {
      const q = get(T.q(il));
      const k = get(T.k(il));
      const v = get(T.v(il));
      let qFull: { data: Uint8Array; rows: number; cols: number; dtype: WeightDType } = { data: q.data, rows: q.shape[0], cols: q.shape[1], dtype: q.dtype };
      if (c.attnOutputGate) {
        const gt = get(T.qGate(il));
        const parts: Part[] = [];
        for (let h = 0; h < nH; h++) parts.push({ t: q, row0: h * hd, rows: hd }, { t: gt, row0: h * hd, rows: hd });
        qFull = gather(parts, 'attn_q');
      }
      if (lay.fusedQkv) {
        const f = gather([{ t: { ...q, data: qFull.data, shape: [qFull.rows, qFull.cols] }, row0: 0, rows: qFull.rows }, allRows(k), allRows(v)], 'attn_qkv');
        put(b('attn_qkv.weight'), f.dtype, [f.rows, f.cols], f.data);
      } else {
        put(b('attn_q.weight'), qFull.dtype, [qFull.rows, qFull.cols], qFull.data);
        putT(b('attn_k.weight'), k);
        putT(b('attn_v.weight'), v);
      }
      putT(b('attn_output.weight'), get(T.o(il)));
      if (c.qkNorm) {
        putT(b('attn_q_norm.weight'), get(T.qNorm(il)));
        putT(b('attn_k_norm.weight'), get(T.kNorm(il)));
      }
    }
    putT(b(spec.ffnNorm + '.weight'), get(T.ffnNorm(il)));
    if (isMoeLayer(c, il)) {
      const m = c.moe!;
      const E = m.numExperts;
      const Ie = m.expertIntermediateSize;
      const H = c.hiddenSize;
      putT(b('ffn_gate_inp.weight'), get(T.router(il)));
      const eg = get(T.expGate(il));
      const eu = get(T.expUp(il));
      if (lay.fusedGateUpExps) {
        const parts: Part[] = [];
        for (let e = 0; e < E; e++) parts.push({ t: eg, row0: e * Ie, rows: Ie }, { t: eu, row0: e * Ie, rows: Ie });
        const x = gather(parts, 'ffn_gate_up_exps');
        put(b('ffn_gate_up_exps.weight'), x.dtype, [E, 2 * Ie, H], x.data);
      } else {
        putT(b('ffn_gate_exps.weight'), eg, [E, Ie, H]);
        putT(b('ffn_up_exps.weight'), eu, [E, Ie, H]);
      }
      putT(b('ffn_down_exps.weight'), get(T.expDown(il)), [E, H, Ie]);
      if (m.sharedExpertIntermediateSize > 0) {
        putT(b('ffn_gate_shexp.weight'), get(T.shGate(il)));
        putT(b('ffn_up_shexp.weight'), get(T.shUp(il)));
        putT(b('ffn_down_shexp.weight'), get(T.shDown(il)));
        putT(b('ffn_gate_inp_shexp.weight'), get(T.shScale(il)), lay.sharedGate1d ? [H] : [1, H]);
      }
    } else {
      putT(b('ffn_gate.weight'), get(T.gate(il)));
      putT(b('ffn_up.weight'), get(T.up(il)));
      putT(b('ffn_down.weight'), get(T.down(il)));
    }
    layerBlocks.set(il, out.slice(start));
  }

  const mtp = opts.mtpLayers ?? 0;
  if (mtp > 0) {
    // fixture: MTP blocks are trunk-shaped (full attention + MoE); copy the tensors of the first full-attention layer
    const src = c.layerTypes!.indexOf('full_attention');
    if (src < 0) throw new Error('weightsToGguf: mtpLayers needs a full-attention layer to copy the block shape from');
    let seed = 0x9e3779b9;
    const rnd = (n: number): Uint8Array => {
      const f = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        seed = (Math.imul(seed ^ (seed >>> 15), 0x2c1b3c6d) + 0x297a2d39) | 0;
        f[i] = (seed / 2 ** 31) * 0.05;
      }
      return new Uint8Array(f.buffer);
    };
    const H = c.hiddenSize;
    for (let m = 0; m < mtp; m++) {
      const il = c.numLayers + m;
      for (const t of layerBlocks.get(src)!) out.push({ ...t, name: t.name.replace(`blk.${src}.`, `blk.${il}.`) });
      put(`blk.${il}.nextn.eh_proj.weight`, 'f32', [H, 2 * H], rnd(H * 2 * H));
      put(`blk.${il}.nextn.enorm.weight`, 'f32', [H], rnd(H));
      put(`blk.${il}.nextn.hnorm.weight`, 'f32', [H], rnd(H));
    }
  }

  const metadata = ggufMetadata(w, opts, c.numLayers + mtp);
  for (const kv of opts.extraMetadata ?? []) metadata.push(kv);
  return { version: opts.version, metadata, tensors: out, alignment: opts.alignment };
}

/**
 * Export in-memory weights as a GGUF file image (tests, small models) using the upstream names / layouts of `arch`.
 * The weights must use the rope style llama.cpp expects for `arch` ('normal' for llama, 'neox' otherwise).
 * Throws when the model cannot be expressed in that arch (e.g. a shared expert in qwen3moe).
 */
export function weightsToGguf(w: ModelWeights, opts: WeightsToGgufOptions): Uint8Array {
  return writeGguf(weightsToGgufParts(w, opts));
}
