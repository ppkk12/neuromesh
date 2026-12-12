/**
 * Shared helpers for the model-io tests: temp dirs, HF-style checkpoint directories built from a
 * synthetic model (real safetensors files written by our writer), and a CPU reference forward pass.
 */
import { mkdtemp, mkdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { CpuHeadExecutor, CpuLayerExecutor } from '../../src/cpu/executor.js';
import { embedTokens } from '../../src/core/embed.js';
import { decodeTensor } from '../../src/model/quant.js';
import { hfNameFromCanonical, canonicalOrder } from '../../src/model/convert.js';
import { writeSafetensors, type SafetensorsDType, type SafetensorsWriteTensor } from '../../src/model/safetensors.js';
import type { ModelWeights } from '../../src/model/weights.js';

export async function makeTmp(prefix: string): Promise<{ dir: string; cleanup: () => Promise<void> }> {
  const dir = await mkdtemp(join(tmpdir(), `nm-${prefix}-`));
  return { dir, cleanup: () => rm(dir, { recursive: true, force: true }) };
}

/** HF config.json (Qwen3 keys) describing a synthetic model. */
export function hfConfigFor(w: ModelWeights, extra: Record<string, unknown> = {}): Record<string, unknown> {
  const c = w.config;
  return {
    architectures: ['Qwen3ForCausalLM'],
    model_type: 'qwen3',
    attention_bias: false,
    hidden_act: 'silu',
    vocab_size: c.vocabSize,
    hidden_size: c.hiddenSize,
    intermediate_size: c.intermediateSize,
    num_hidden_layers: c.numLayers,
    num_attention_heads: c.numHeads,
    num_key_value_heads: c.numKvHeads,
    head_dim: c.headDim,
    rms_norm_eps: c.rmsNormEps,
    rope_theta: c.ropeTheta,
    rope_scaling: null,
    max_position_embeddings: c.maxPositionEmbeddings,
    tie_word_embeddings: c.tieWordEmbeddings,
    bos_token_id: null,
    eos_token_id: c.eosTokenIds[0],
    torch_dtype: 'float32',
    ...extra,
  };
}

export interface HfDirOptions {
  /** safetensors dtype of every tensor (default F32) */
  dtype?: SafetensorsDType;
  /** split into two files + model.safetensors.index.json */
  sharded?: boolean;
  /** also write lm_head.weight for a tied model (Qwen3-0.6B ships it) */
  redundantLmHead?: boolean;
  extraConfig?: Record<string, unknown>;
  tokenizer?: object;
}

/** Write an HF-style checkpoint directory whose tensors are the synthetic model's (decoded) values. */
export async function writeHfDir(w: ModelWeights, dir: string, o: HfDirOptions = {}): Promise<void> {
  await mkdir(dir, { recursive: true });
  const dtype = o.dtype ?? 'F32';
  const tensors: SafetensorsWriteTensor[] = [];
  for (const name of canonicalOrder(w.config)) {
    const t = w.tensors.get(name)!;
    tensors.push({ name: hfNameFromCanonical(name), dtype, shape: t.shape, data: decodeTensor(t.data, t.dtype, t.shape) });
  }
  if (o.redundantLmHead && w.config.tieWordEmbeddings) {
    const e = w.tensors.get('embed')!;
    tensors.push({ name: 'lm_head.weight', dtype, shape: e.shape, data: decodeTensor(e.data, e.dtype, e.shape) });
  }
  // HF files list tensors alphabetically; mimic that so the converter cannot rely on order.
  tensors.sort((a, b) => (a.name < b.name ? -1 : 1));
  if (o.sharded) {
    const half = Math.ceil(tensors.length / 2);
    const parts = [tensors.slice(0, half), tensors.slice(half)];
    const weightMap: Record<string, string> = {};
    for (let i = 0; i < 2; i++) {
      const f = `model-0000${i + 1}-of-00002.safetensors`;
      await writeFile(join(dir, f), writeSafetensors(parts[i], { format: 'pt' }));
      for (const t of parts[i]) weightMap[t.name] = f;
    }
    await writeFile(join(dir, 'model.safetensors.index.json'), JSON.stringify({ metadata: {}, weight_map: weightMap }));
  } else {
    await writeFile(join(dir, 'model.safetensors'), writeSafetensors(tensors, { format: 'pt' }));
  }
  await writeFile(join(dir, 'config.json'), JSON.stringify(hfConfigFor(w, o.extraConfig)));
  if (o.tokenizer) await writeFile(join(dir, 'tokenizer.json'), JSON.stringify(o.tokenizer));
}

/** CPU reference: embed -> all layers (optionally split into stages) -> head; logits of every position. */
export async function cpuLogits(w: ModelWeights, toks: number[], stages?: { w: ModelWeights; start: number; end: number }[]): Promise<Float32Array> {
  const L = w.config.numLayers;
  let x = embedTokens(w, toks);
  for (const s of stages ?? [{ w, start: 0, end: L }]) x = await new CpuLayerExecutor(s.w, { start: s.start, end: s.end }, 64).forward(x, toks.length, 0);
  return new CpuHeadExecutor(w).logits(x, toks.length);
}

export const TOKS = [5, 17, 300, 42, 9, 128, 77, 1];
