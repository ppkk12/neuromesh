import { expectedShape, isF32Tensor, layerTensorNames, physicalLayersOf, TensorNames, type ModelConfig, type WeightDType } from './config.js';
import { tensorBytes } from './quant.js';
import type { NgramTable } from './ngram.js';

/** One stored tensor in canonical layout (see quant.ts for byte layouts). */
export interface WeightTensor {
  name: string;
  dtype: WeightDType;
  /** [out, in] for matrices, [n] for vectors. */
  shape: number[];
  data: Uint8Array;
}

/** A (possibly partial) set of model tensors: a node only holds the shards it was assigned. */
export interface ModelWeights {
  config: ModelConfig;
  tensors: Map<string, WeightTensor>;
  /** n-gram embedding table of the PLE layer (config.ple), read on demand; present when that layer was loaded */
  ngram?: NgramTable;
}

export function getTensor(w: ModelWeights, name: string): WeightTensor {
  const t = w.tensors.get(name);
  if (!t) throw new Error(`missing tensor ${name}`);
  return t;
}

/** Tensor used as the LM head (embedding when tied). */
export function lmHeadTensor(w: ModelWeights): WeightTensor {
  return getTensor(w, w.config.tieWordEmbeddings ? TensorNames.embed : TensorNames.lmHead);
}

export function checkTensor(cfg: ModelConfig, t: WeightTensor): void {
  const exp = expectedShape(cfg, t.name);
  if (exp.length !== t.shape.length || exp.some((v, i) => v !== t.shape[i]))
    throw new Error(`tensor ${t.name}: shape [${t.shape}] != expected [${exp}]`);
  if ((exp.length === 1 || isF32Tensor(t.name)) && t.dtype !== 'f32') throw new Error(`tensor ${t.name}: vectors and f32-only tensors must be f32`);
  const nb = tensorBytes(t.dtype, t.shape);
  if (t.data.byteLength !== nb) throw new Error(`tensor ${t.name}: ${t.data.byteLength} bytes != ${nb}`);
}

/** Validate that `w` holds every tensor needed for (logical) layers [start, end). */
export function checkLayers(w: ModelWeights, start: number, end: number): void {
  for (const i of physicalLayersOf(w.config, start, end)) for (const n of layerTensorNames(w.config, i)) checkTensor(w.config, getTensor(w, n));
}

/** Total stored bytes of the given tensor names. */
export function bytesOf(w: ModelWeights, names: string[]): number {
  return names.reduce((s, n) => s + getTensor(w, n).data.byteLength, 0);
}

/** Read an f32 vector tensor as Float32Array (copy, alignment-safe). */
export function f32Vector(t: WeightTensor): Float32Array {
  if (t.dtype !== 'f32') throw new Error(`${t.name} is not f32`);
  const out = new Float32Array(t.data.byteLength / 4);
  new Uint8Array(out.buffer).set(t.data);
  return out;
}
