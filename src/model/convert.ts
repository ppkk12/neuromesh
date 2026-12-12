/**
 * Converters: HF checkpoint (config.json + *.safetensors) or GGUF file -> NeuroMesh model package.
 * Node-only (file system); node: modules are loaded via dynamic import.
 *
 * HF mapping (model_type qwen3 / llama / qwen2-without-bias):
 *   model.embed_tokens.weight                        -> embed
 *   model.layers.N.input_layernorm.weight            -> layers.N.attn_norm
 *   model.layers.N.self_attn.{q,k,v,o}_proj.weight   -> layers.N.{q,k,v,o}
 *   model.layers.N.self_attn.{q,k}_norm.weight       -> layers.N.{q,k}_norm      (Qwen3)
 *   model.layers.N.post_attention_layernorm.weight   -> layers.N.ffn_norm
 *   model.layers.N.mlp.{gate,up,down}_proj.weight    -> layers.N.{gate,up,down}
 *   model.norm.weight                                -> final_norm
 *   lm_head.weight                                   -> lm_head   (skipped when tied)
 * HF checkpoints use the 'neox' (rotate_half) RoPE pairing. Bias tensors and rope_scaling are rejected.
 *
 * HF mapping (model_type qwen3_5 = Qwen3.5 / Qwen3.8 hybrid, e.g. Huihui-Qwen3.8-27B; text_config nested; see
 * transformers models/qwen3_5/modeling_qwen3_5.py). Prefix P = model.language_model.
 *   P.embed_tokens -> embed      lm_head -> lm_head     P.norm (+1) -> final_norm
 *   P.layers.N.input_layernorm (+1) -> attn_norm            P.layers.N.post_attention_layernorm (+1) -> ffn_norm
 *   full attention: self_attn.q_proj [nH*2hd, H] viewed per head as [q_h (hd) | gate_h (hd)] -> q + q_gate rows
 *     (attn_output_gate: out *= sigmoid(gate)), k_proj/v_proj/o_proj -> k/v/o, q_norm/k_norm (+1) -> q_norm/k_norm
 *   Gated DeltaNet: linear_attn.in_proj_qkv [2nK·dK + nV·dV, H] rows q|k|v -> dn.qkv; in_proj_z -> dn.z;
 *     in_proj_b -> dn.b; in_proj_a -> dn.a; conv1d.weight [C,1,K] -> dn.conv [C,K]; A_log -> dn.a_log;
 *     dt_bias -> dn.dt_bias; norm (gated RMSNorm, plain weight, NO +1) -> dn.norm; out_proj -> dn.out
 *   mlp.{gate,up,down}_proj -> gate/up/down
 *   "(+1)": Qwen3_5RMSNorm computes x̂·(1 + w): the canonical weight is 1 + w (as llama.cpp stores it).
 *   RoPE: partial_rotary_factor -> ropeDim = head_dim·factor (neox inside the rotated dims). Interleaved M-RoPE
 *     sections only differ for image/video position ids; for text the 3 sections share the token position,
 *     which is exactly 1-D RoPE (text-only conversion).
 *   Skipped and reported: model.visual.* (vision tower), mtp.* (multi-token-prediction head). Any other tensor
 *     is an error (nothing is dropped silently).
 *
 * HF mapping (model_type nanbeige = Nanbeige4.3-3B, a LOOPED Llama-style decoder; see planNanbeige). The 22 stored blocks run
 * num_loops (2) times and the final norm is applied after every loop (skip_loop_final_norm false): config.loop is set, numLayers
 * becomes the logical count (44) and tensors keep their PHYSICAL layer index.
 *   model.embed_tokens -> embed   lm_head -> lm_head   model.norm -> final_norm  and (copy) -> layers.{P-1}.loop_norm
 *   model.layers.N.{input_layernorm, self_attn.{q,k,v,o}_proj, post_attention_layernorm, mlp.{gate,up,down}_proj}: as Qwen3 without QK-norm
 *
 * GGUF mapping (llama / qwen2 / qwen3 / qwen2moe / qwen3moe / qwen3next): see the table at the top of gguf.ts. Fused or
 * interleaved tensors are rebuilt row-range by row-range (whole rows only, so Q8_0 / Q4_0 blocks are still copied verbatim);
 * Gemma and other architectures the engine cannot run are rejected with the list of missing features.
 *
 * Streaming: matrices are converted in row chunks (≈16 MB of f32 per chunk) read directly at their
 * file offsets, quantized with `encodeTensor` (row-wise, so chunking gives identical bytes) and
 * streamed into the PackageWriter. Peak memory is a few chunks, independent of model size.
 * When source and target dtypes match (bf16->bf16, f16->f16, f32->f32, GGUF q8_0->q8_0 ...)
 * bytes are copied verbatim. Norm vectors are always converted to f32.
 */
import { expectedShape, hasLoopNorm, isF32Tensor, prefersQ8, TensorNames, validateConfig, type ModelConfig, type WeightDType } from './config.js';
import { decodeRows, encodeTensor, rowBytes, tensorBytes } from './quant.js';
import { SafetensorsReader, type SafetensorsDType } from './safetensors.js';
import { canonicalOrder, ggmlTypeToDType, GgufReader, GgufUnsupportedError, inspectGguf, type GgufInspection, type GgufMtpInfo, type GgufRecipe } from './gguf.js';
import { PackageWriter, type ModelManifest, type PackageTensorInput } from './package.js';
import { isQwen4Moe, planQwen4Moe } from './convert-qwen4.js';

export interface ConvertOptions {
  /** dtype of every weight matrix (default: keep source dtype; for HF F32/F16/BF16 sources it is required) */
  dtype?: WeightDType;
  /** dtype of embed (and untied lm_head); default `dtype` */
  embedDtype?: WeightDType;
  /** dtype of the n-gram embedding table (qwen4_moe; default `dtype`) */
  ngramDtype?: WeightDType;
  /** default: basename of outDir */
  modelId?: string;
  /** progress callback per written tensor */
  onTensor?: (name: string, dtype: WeightDType, bytes: number) => void;
}

export interface ConvertGgufOptions extends ConvertOptions {
  /** path of a tokenizer.json to bundle (GGUF embeds its vocab in metadata, not as tokenizer.json) */
  tokenizerFile?: string;
}

export interface ConvertResult {
  manifest: ModelManifest;
  outDir: string;
  totalBytes: number;
  ms: number;
  /** GGUF only: non-fatal notes (e.g. skipped MTP blocks) */
  warnings?: string[];
  /** GGUF only: NextN/MTP draft blocks found in the file and skipped (optional draft heads for a future MTP drafter) */
  mtp?: GgufMtpInfo;
  /** GGUF only: what was read and how (arch, mapping notes, dtypes) */
  inspection?: GgufInspection;
}

/** Rows per streamed chunk so one f32 chunk is ≈16 MB. */
const CHUNK_ELEMS = 4 << 20;

const ST_TO_DTYPE: Record<SafetensorsDType, WeightDType> = { F32: 'f32', F16: 'f16', BF16: 'bf16' };

interface HfConfigJson {
  model_type?: string;
  vocab_size?: number;
  hidden_size?: number;
  intermediate_size?: number;
  num_hidden_layers?: number;
  num_attention_heads?: number;
  num_key_value_heads?: number;
  head_dim?: number;
  rms_norm_eps?: number;
  rope_theta?: number;
  rope_scaling?: unknown;
  tie_word_embeddings?: boolean;
  max_position_embeddings?: number;
  bos_token_id?: number | null;
  eos_token_id?: number | number[] | null;
  hidden_act?: string;
  attention_bias?: boolean;
  mlp_bias?: boolean;
}

export const HF_SUPPORTED_MODEL_TYPES = ['qwen3', 'llama', 'qwen2', 'qwen3_5', 'qwen4_moe', 'nanbeige'] as const;

/** qwen3_5 text config (config.json text_config, or the root for model_type qwen3_5_text). */
interface Qwen35TextConfig extends HfConfigJson {
  layer_types?: string[];
  full_attention_interval?: number;
  attn_output_gate?: boolean;
  output_gate_type?: string;
  linear_conv_kernel_dim?: number;
  linear_key_head_dim?: number;
  linear_num_key_heads?: number;
  linear_num_value_heads?: number;
  linear_value_head_dim?: number;
  partial_rotary_factor?: number;
  rope_parameters?: { rope_type?: string; rope_theta?: number; partial_rotary_factor?: number; mrope_section?: number[]; mrope_interleaved?: boolean };
  num_experts?: number;
}

/** One canonical tensor built from whole rows of an HF tensor viewed as [prod(shape[:-1]), shape[-1]]. */
export interface HfRecipe {
  canonical: string;
  source: string;
  segments: { row0: number; rows: number }[];
  shape: number[];
  /** element-wise transform of the decoded f32 values: '(1+w)' RMSNorm weights */
  transform?: 'plus_one';
}

export interface HfPlan {
  config: ModelConfig;
  recipes: HfRecipe[];
  /** checkpoint tensors not converted (vision tower, MTP head), by group */
  skipped: Record<string, { tensors: number; bytes: number }>;
  notes: string[];
}

const QWEN35_PREFIX = 'model.language_model.';

/** Nanbeige (looped Llama) config.json fields that change the math. */
interface NanbeigeJson extends HfConfigJson {
  num_loops?: number;
  loop_loss_weights?: number[] | null;
  skip_loop_final_norm?: boolean;
  partial_rotary_factor?: number;
  use_sliding_window?: boolean;
  sliding_window?: number | null;
}

export function isNanbeige(hf: HfConfigJson): boolean {
  return hf.model_type === 'nanbeige';
}

/**
 * Plan a nanbeige (looped Llama) conversion. HF NanbeigeModel.forward (non-vLLM path): for each loop, run the physical
 * decoder blocks, then (unless skip_loop_final_norm) apply `model.norm`; the next loop starts from the normed state and the
 * last loop's output feeds lm_head. Every loop needs its own KV cache (handled at runtime by logical layers). Rejected with
 * a reason: rope_scaling, attention / mlp bias, hidden_act != silu, partial rotary, sliding window, num_loops < 1.
 * `loop_loss_weights` (training loss weights) only matter through num_loops = len + 1 when non-empty, like HF `_get_num_loops`.
 */
export function planNanbeige(
  hf: NanbeigeJson,
  tensors: Map<string, { shape: number[]; bytes: number }>,
  generation?: { eos_token_id?: number | number[] | null; bos_token_id?: number | null },
): HfPlan {
  const problems: string[] = [];
  const fail = (m: string) => problems.push(m);
  const num = (k: keyof NanbeigeJson): number => {
    const v = hf[k];
    if (typeof v !== 'number') {
      fail(`config.${String(k)} is missing`);
      return 0;
    }
    return v;
  };
  if (hf.hidden_act && hf.hidden_act !== 'silu') fail(`hidden_act "${hf.hidden_act}" is unsupported (only silu)`);
  if (hf.attention_bias) fail('attention_bias=true is unsupported (the engine has no q/k/v/o bias)');
  if (hf.mlp_bias) fail('mlp_bias=true is unsupported');
  if (hf.rope_scaling != null) fail(`rope_scaling ${JSON.stringify(hf.rope_scaling)} is unsupported (linear/dynamic RoPE scaling is not implemented)`);
  if (hf.partial_rotary_factor !== undefined && hf.partial_rotary_factor !== 1) fail(`partial_rotary_factor ${hf.partial_rotary_factor} is unsupported (the Nanbeige modeling file rotates the whole head)`);
  if (hf.use_sliding_window || (hf.sliding_window != null && hf.use_sliding_window !== false)) fail('sliding-window attention is unsupported');
  const lw = hf.loop_loss_weights;
  if (lw != null && !Array.isArray(lw)) fail('loop_loss_weights must be a list');
  const numLoops = Array.isArray(lw) && lw.length > 0 ? lw.length + 1 : (hf.num_loops ?? 1);
  if (!Number.isInteger(numLoops) || numLoops < 1) fail(`num_loops=${String(hf.num_loops)} must be an integer >= 1`);
  if (hf.skip_loop_final_norm !== undefined && typeof hf.skip_loop_final_norm !== 'boolean') fail('skip_loop_final_norm must be a boolean');
  const skipNorm = hf.skip_loop_final_norm === true;
  const P = num('num_hidden_layers');
  const H = num('hidden_size');
  const nH = num('num_attention_heads');
  const nKv = hf.num_key_value_heads ?? nH;
  const hd = hf.head_dim ?? (nH ? H / nH : 0);
  const embed = tensors.get('model.embed_tokens.weight');
  if (!embed) fail('model.embed_tokens.weight not found');
  const vocab = embed?.shape[0] ?? 0;
  if (hf.vocab_size !== undefined && embed && hf.vocab_size !== vocab) fail(`vocab_size ${hf.vocab_size} != embed rows ${vocab}`);
  const tied = hf.tie_word_embeddings ?? !tensors.has('lm_head.weight');
  if (!tied && !tensors.has('lm_head.weight')) fail('tie_word_embeddings=false but lm_head.weight is missing');
  const eos: number[] = [];
  for (const src of [hf.eos_token_id, generation?.eos_token_id]) for (const e of src == null ? [] : Array.isArray(src) ? src : [src]) if (!eos.includes(e)) eos.push(e);
  if (problems.length) throw new Error(`HF nanbeige: cannot convert:\n${problems.map((x) => `  - ${x}`).join('\n')}`);

  const cfg: ModelConfig = {
    arch: 'nanbeige',
    vocabSize: vocab,
    hiddenSize: H,
    intermediateSize: num('intermediate_size'),
    numLayers: P * numLoops,
    numHeads: nH,
    numKvHeads: nKv,
    headDim: hd,
    rmsNormEps: num('rms_norm_eps'),
    ropeTheta: hf.rope_theta ?? 10000,
    ropeStyle: 'neox',
    qkNorm: false,
    tieWordEmbeddings: tied,
    maxPositionEmbeddings: hf.max_position_embeddings ?? 4096,
    bosTokenId: hf.bos_token_id ?? generation?.bos_token_id ?? undefined,
    eosTokenIds: eos,
    loop: { numLoops, physicalLayers: P, normBetweenLoops: !skipNorm },
  };
  if (problems.length) throw new Error(`HF nanbeige: cannot convert:\n${problems.map((x) => `  - ${x}`).join('\n')}`);
  validateConfig(cfg);

  const n = TensorNames;
  const recipes: HfRecipe[] = [];
  const used = new Set<string>();
  const whole = (canonical: string, source: string) => {
    const info = tensors.get(source);
    if (!info) {
      fail(`tensor ${source} not found`);
      return;
    }
    const shape = expectedShape(cfg, canonical);
    const rows = shape.length === 1 ? 1 : shape[0];
    const got = info.shape.reduce((a, b) => a * b, 1);
    const want = shape.reduce((a, b) => a * b, 1);
    const cols = info.shape[info.shape.length - 1];
    if (got !== want || (shape.length > 1 && cols !== shape[shape.length - 1])) fail(`${source}: shape [${info.shape}] does not match ${canonical} [${shape}]`);
    used.add(source);
    recipes.push({ canonical, source, segments: [{ row0: 0, rows }], shape });
  };
  whole(n.embed, 'model.embed_tokens.weight');
  for (let i = 0; i < P; i++) {
    const p = `model.layers.${i}.`;
    whole(n.attnNorm(i), `${p}input_layernorm.weight`);
    whole(n.q(i), `${p}self_attn.q_proj.weight`);
    whole(n.k(i), `${p}self_attn.k_proj.weight`);
    whole(n.v(i), `${p}self_attn.v_proj.weight`);
    whole(n.o(i), `${p}self_attn.o_proj.weight`);
    whole(n.ffnNorm(i), `${p}post_attention_layernorm.weight`);
    whole(n.gate(i), `${p}mlp.gate_proj.weight`);
    whole(n.up(i), `${p}mlp.up_proj.weight`);
    whole(n.down(i), `${p}mlp.down_proj.weight`);
    if (i === P - 1 && hasLoopNorm(cfg)) whole(n.loopNorm(i), 'model.norm.weight'); // the same norm, stored again for the loop boundary
  }
  whole(n.finalNorm, 'model.norm.weight');
  if (!tied) whole(n.lmHead, 'lm_head.weight');
  else if (tensors.has('lm_head.weight')) used.add('lm_head.weight');
  const order = canonicalOrder(cfg);
  const pos = new Map(order.map((x, i) => [x, i]));
  recipes.sort((a, b) => pos.get(a.canonical)! - pos.get(b.canonical)!);
  if (recipes.length !== order.length) fail(`planned ${recipes.length} tensors, the package needs ${order.length}`);
  for (const [name, info] of tensors) if (!used.has(name)) fail(`unexpected tensor ${name} [${info.shape}] (not mapped; nothing is dropped silently)`);
  if (problems.length) throw new Error(`HF nanbeige: cannot convert:\n${problems.map((x) => `  - ${x}`).join('\n')}`);
  const notes = [
    `looped: ${P} stored blocks x ${numLoops} loops = ${P * numLoops} logical layers; ${skipNorm ? 'no norm between loops (skip_loop_final_norm)' : 'model.norm applied after every loop (stored once more as loop_norm)'}`,
    'q/k/v/o without bias, no QK-norm, whole-head neox RoPE',
  ];
  return { config: cfg, recipes, skipped: {}, notes };
}

function isQwen35(hf: HfConfigJson & { text_config?: unknown }): boolean {
  return hf.model_type === 'qwen3_5' || hf.model_type === 'qwen3_5_text';
}

/**
 * Plan a qwen3_5 conversion: config + one recipe per canonical tensor. `tensors` = every checkpoint tensor
 * (name -> shape / byte size). Throws with the complete list of problems.
 */
export function planQwen35(
  hf: HfConfigJson & { text_config?: Qwen35TextConfig; tie_word_embeddings?: boolean },
  tensors: Map<string, { shape: number[]; bytes: number }>,
  generation?: { eos_token_id?: number | number[] | null; bos_token_id?: number | null },
): HfPlan {
  const t: Qwen35TextConfig = (hf.model_type === 'qwen3_5' ? hf.text_config : hf) ?? {};
  const problems: string[] = [];
  const fail = (m: string) => problems.push(m);
  const num = (k: keyof Qwen35TextConfig): number => {
    const v = t[k];
    if (typeof v !== 'number') {
      fail(`text_config.${String(k)} is missing`);
      return 0;
    }
    return v;
  };
  if (t.hidden_act && t.hidden_act !== 'silu') fail(`hidden_act "${t.hidden_act}" is unsupported (only silu)`);
  if (t.attention_bias) fail('attention_bias is unsupported');
  if (t.num_experts) fail('MoE qwen3_5 checkpoints (num_experts) are not mapped by this converter yet');
  const rp = t.rope_parameters ?? {};
  const ropeType = rp.rope_type ?? 'default';
  if (ropeType !== 'default') fail(`rope_type "${ropeType}" is unsupported`);
  if (t.output_gate_type !== undefined && t.output_gate_type !== 'swish') fail(`output_gate_type "${t.output_gate_type}" is unknown`);
  const H = num('hidden_size');
  const L = num('num_hidden_layers');
  const nH = num('num_attention_heads');
  const nKv = num('num_key_value_heads');
  const hd = t.head_dim ?? (nH ? H / nH : 0);
  const factor = rp.partial_rotary_factor ?? t.partial_rotary_factor ?? 1;
  const ropeDim = Math.round(hd * factor);
  if (!(ropeDim > 0 && ropeDim % 2 === 0 && Math.abs(ropeDim - hd * factor) < 1e-9)) fail(`partial_rotary_factor ${factor} x head_dim ${hd} is not an even integer`);
  if (rp.mrope_section && rp.mrope_section.reduce((a, b) => a + b, 0) !== ropeDim / 2)
    fail(`mrope_section ${JSON.stringify(rp.mrope_section)} does not cover the ${ropeDim / 2} rotary frequencies`);
  const gated = t.attn_output_gate ?? true;
  const types = t.layer_types ?? Array.from({ length: L }, (_, i) => ((i + 1) % (t.full_attention_interval ?? 4) === 0 ? 'full_attention' : 'linear_attention'));
  if (types.length !== L) fail(`layer_types has ${types.length} entries for ${L} layers`);
  const layerTypes = types.map((x) => {
    if (x === 'full_attention') return 'full_attention' as const;
    if (x === 'linear_attention') return 'gated_delta_net' as const;
    fail(`unknown layer type "${x}"`);
    return 'full_attention' as const;
  });
  const embed = tensors.get(`${QWEN35_PREFIX}embed_tokens.weight`);
  if (!embed) fail(`${QWEN35_PREFIX}embed_tokens.weight not found`);
  const vocab = embed?.shape[0] ?? 0;
  if (t.vocab_size !== undefined && embed && t.vocab_size !== vocab) fail(`vocab_size ${t.vocab_size} != embed rows ${vocab}`);
  const tied = t.tie_word_embeddings ?? hf.tie_word_embeddings ?? !tensors.has('lm_head.weight');
  if (!tied && !tensors.has('lm_head.weight')) fail('tie_word_embeddings=false but lm_head.weight is missing');
  const eos: number[] = [];
  for (const src of [t.eos_token_id, generation?.eos_token_id]) for (const e of src == null ? [] : Array.isArray(src) ? src : [src]) if (!eos.includes(e)) eos.push(e);
  if (problems.length) throw new Error(`HF qwen3_5: cannot convert:\n${problems.map((p) => `  - ${p}`).join('\n')}`);

  const cfg: ModelConfig = {
    arch: 'qwen3_5',
    vocabSize: vocab,
    hiddenSize: H,
    intermediateSize: num('intermediate_size'),
    numLayers: L,
    numHeads: nH,
    numKvHeads: nKv,
    headDim: hd,
    rmsNormEps: num('rms_norm_eps'),
    ropeTheta: rp.rope_theta ?? t.rope_theta ?? 10000,
    ropeStyle: 'neox',
    qkNorm: true,
    tieWordEmbeddings: tied,
    maxPositionEmbeddings: t.max_position_embeddings ?? 4096,
    bosTokenId: t.bos_token_id ?? generation?.bos_token_id ?? undefined,
    eosTokenIds: eos,
    layerTypes,
    attnOutputGate: gated,
    ...(ropeDim !== hd ? { ropeDim } : {}),
  };
  if (layerTypes.includes('gated_delta_net')) {
    cfg.deltaNet = {
      numKHeads: num('linear_num_key_heads'),
      numVHeads: num('linear_num_value_heads'),
      headKDim: num('linear_key_head_dim'),
      headVDim: num('linear_value_head_dim'),
      convKernel: num('linear_conv_kernel_dim'),
    };
  }
  if (problems.length) throw new Error(`HF qwen3_5: cannot convert:\n${problems.map((p) => `  - ${p}`).join('\n')}`);
  validateConfig(cfg);

  const n = TensorNames;
  const recipes: HfRecipe[] = [];
  const used = new Set<string>();
  const whole = (canonical: string, source: string, transform?: 'plus_one') => {
    const info = tensors.get(source);
    if (!info) {
      fail(`tensor ${source} not found`);
      return;
    }
    const shape = expectedShape(cfg, canonical);
    const rows = shape.length === 1 ? 1 : shape[0];
    const got = info.shape.reduce((a, b) => a * b, 1);
    const want = shape.reduce((a, b) => a * b, 1);
    const cols = info.shape[info.shape.length - 1];
    if (got !== want || (shape.length > 1 && cols !== shape[shape.length - 1])) fail(`${source}: shape [${info.shape}] does not match ${canonical} [${shape}]`);
    used.add(source);
    recipes.push({ canonical, source, segments: [{ row0: 0, rows }], shape, ...(transform ? { transform } : {}) });
  };
  const P = QWEN35_PREFIX;
  whole(n.embed, `${P}embed_tokens.weight`);
  for (let i = 0; i < L; i++) {
    const p = `${P}layers.${i}.`;
    whole(n.attnNorm(i), `${p}input_layernorm.weight`, 'plus_one');
    if (layerTypes[i] === 'gated_delta_net') {
      const a = `${p}linear_attn.`;
      whole(n.dnQkv(i), `${a}in_proj_qkv.weight`);
      whole(n.dnZ(i), `${a}in_proj_z.weight`);
      whole(n.dnB(i), `${a}in_proj_b.weight`);
      whole(n.dnA(i), `${a}in_proj_a.weight`);
      whole(n.dnConv(i), `${a}conv1d.weight`);
      whole(n.dnALog(i), `${a}A_log`);
      whole(n.dnDtBias(i), `${a}dt_bias`);
      whole(n.dnNorm(i), `${a}norm.weight`);
      whole(n.dnOut(i), `${a}out_proj.weight`);
    } else {
      const a = `${p}self_attn.`;
      const qn = `${a}q_proj.weight`;
      const qi = tensors.get(qn);
      if (!qi) fail(`tensor ${qn} not found`);
      else if (gated) {
        if (qi.shape[0] !== 2 * nH * hd || qi.shape[1] !== H) fail(`${qn}: shape [${qi.shape}] is not [2·${nH}·${hd}, ${H}] (q + gate per head)`);
        used.add(qn);
        const seg = (off: number) => Array.from({ length: nH }, (_, h) => ({ row0: h * 2 * hd + off, rows: hd }));
        recipes.push({ canonical: n.q(i), source: qn, segments: seg(0), shape: expectedShape(cfg, n.q(i)) });
        recipes.push({ canonical: n.qGate(i), source: qn, segments: seg(hd), shape: expectedShape(cfg, n.qGate(i)) });
      } else whole(n.q(i), qn);
      whole(n.k(i), `${a}k_proj.weight`);
      whole(n.v(i), `${a}v_proj.weight`);
      whole(n.o(i), `${a}o_proj.weight`);
      whole(n.qNorm(i), `${a}q_norm.weight`, 'plus_one');
      whole(n.kNorm(i), `${a}k_norm.weight`, 'plus_one');
    }
    whole(n.ffnNorm(i), `${p}post_attention_layernorm.weight`, 'plus_one');
    whole(n.gate(i), `${p}mlp.gate_proj.weight`);
    whole(n.up(i), `${p}mlp.up_proj.weight`);
    whole(n.down(i), `${p}mlp.down_proj.weight`);
  }
  whole(n.finalNorm, `${P}norm.weight`, 'plus_one');
  if (!tied) whole(n.lmHead, 'lm_head.weight');
  else if (tensors.has('lm_head.weight')) used.add('lm_head.weight');
  // reorder to the canonical order of the package (q_gate position etc.)
  const order = canonicalOrder(cfg);
  const pos = new Map(order.map((x, i) => [x, i]));
  recipes.sort((a, b) => pos.get(a.canonical)! - pos.get(b.canonical)!);
  if (recipes.length !== order.length) fail(`planned ${recipes.length} tensors, the package needs ${order.length}`);

  const skipped: Record<string, { tensors: number; bytes: number }> = {};
  for (const [name, info] of tensors) {
    if (used.has(name)) continue;
    const group = name.startsWith('model.visual.') ? 'vision tower (model.visual.*)' : name.startsWith('mtp.') ? 'MTP head (mtp.*)' : null;
    if (!group) {
      fail(`unexpected tensor ${name} [${info.shape}] (not mapped, not a known skippable group)`);
      continue;
    }
    const s = (skipped[group] ??= { tensors: 0, bytes: 0 });
    s.tensors++;
    s.bytes += info.bytes;
  }
  if (problems.length) throw new Error(`HF qwen3_5: cannot convert:\n${problems.map((p) => `  - ${p}`).join('\n')}`);
  const notes = [
    `rotary: ${ropeDim}/${hd} dims (partial_rotary_factor ${factor}); M-RoPE sections ${JSON.stringify(rp.mrope_section ?? null)} reduce to 1-D RoPE for text`,
    '(1 + w) RMSNorm weights stored as 1 + w; DeltaNet gated norm kept as is',
    gated ? 'q_proj split per head into q and output gate (sigmoid)' : 'no attention output gate',
  ];
  return { config: cfg, recipes, skipped, notes };
}

/**
 * Map an HF config.json (+ optional generation_config.json) to a ModelConfig.
 * `facts` come from the checkpoint tensors: vocab size, QK-norm and lm_head presence.
 */
export function hfConfigToModelConfig(
  hf: HfConfigJson,
  facts: { vocabSize: number; hasQkNorm: boolean; hasLmHead: boolean },
  generation?: { eos_token_id?: number | number[] | null; bos_token_id?: number | null },
): ModelConfig {
  const mt = hf.model_type ?? '';
  if (!(HF_SUPPORTED_MODEL_TYPES as readonly string[]).includes(mt))
    throw new Error(`HF: unsupported model_type "${mt}" (supported: ${HF_SUPPORTED_MODEL_TYPES.join(', ')})`);
  if (hf.rope_scaling != null) {
    const rs = hf.rope_scaling as { rope_type?: string; type?: string };
    const t = rs.rope_type ?? rs.type;
    if (t !== 'default') throw new Error(`HF: rope_scaling ${JSON.stringify(hf.rope_scaling)} is unsupported`);
  }
  if (hf.hidden_act && hf.hidden_act !== 'silu') throw new Error(`HF: hidden_act "${hf.hidden_act}" is unsupported (only silu)`);
  if (hf.attention_bias || hf.mlp_bias) throw new Error('HF: attention/mlp bias is unsupported');
  const req = (k: keyof HfConfigJson): number => {
    const v = hf[k];
    if (typeof v !== 'number') throw new Error(`HF: config.json is missing ${k}`);
    return v;
  };
  const heads = req('num_attention_heads');
  const hidden = req('hidden_size');
  if (hf.vocab_size !== undefined && hf.vocab_size !== facts.vocabSize)
    throw new Error(`HF: vocab_size ${hf.vocab_size} != embed rows ${facts.vocabSize}`);
  const eos: number[] = [];
  for (const src of [hf.eos_token_id, generation?.eos_token_id])
    for (const e of src == null ? [] : Array.isArray(src) ? src : [src]) if (!eos.includes(e)) eos.push(e);
  const bos = hf.bos_token_id ?? generation?.bos_token_id;
  // HF default for tie_word_embeddings differs per class; fall back to "no lm_head tensor => tied".
  const tied = hf.tie_word_embeddings ?? !facts.hasLmHead;
  if (!tied && !facts.hasLmHead) throw new Error('HF: tie_word_embeddings=false but lm_head.weight is missing');
  const cfg: ModelConfig = {
    arch: mt,
    vocabSize: facts.vocabSize,
    hiddenSize: hidden,
    intermediateSize: req('intermediate_size'),
    numLayers: req('num_hidden_layers'),
    numHeads: heads,
    numKvHeads: hf.num_key_value_heads ?? heads,
    headDim: hf.head_dim ?? hidden / heads,
    rmsNormEps: req('rms_norm_eps'),
    ropeTheta: hf.rope_theta ?? 10000,
    ropeStyle: 'neox',
    qkNorm: facts.hasQkNorm,
    tieWordEmbeddings: tied,
    maxPositionEmbeddings: hf.max_position_embeddings ?? 4096,
    bosTokenId: bos ?? undefined,
    eosTokenIds: eos,
  };
  validateConfig(cfg);
  return cfg;
}

/** HF tensor name of a canonical tensor. */
export function hfNameFromCanonical(name: string): string {
  if (name === TensorNames.embed) return 'model.embed_tokens.weight';
  if (name === TensorNames.finalNorm) return 'model.norm.weight';
  if (name === TensorNames.lmHead) return 'lm_head.weight';
  const m = /^layers\.(\d+)\.(\w+)$/.exec(name);
  if (!m) throw new Error(`unknown canonical tensor ${name}`);
  const p = `model.layers.${m[1]}.`;
  const map: Record<string, string> = {
    attn_norm: 'input_layernorm', ffn_norm: 'post_attention_layernorm', q: 'self_attn.q_proj', k: 'self_attn.k_proj',
    v: 'self_attn.v_proj', o: 'self_attn.o_proj', q_norm: 'self_attn.q_norm', k_norm: 'self_attn.k_norm',
    gate: 'mlp.gate_proj', up: 'mlp.up_proj', down: 'mlp.down_proj',
  };
  if (!map[m[2]]) throw new Error(`unknown canonical tensor ${name}`);
  return `${p}${map[m[2]]}.weight`;
}

export { canonicalOrder };

function targetDtype(name: string, srcDtype: WeightDType, isVector: boolean, opts: ConvertOptions): WeightDType {
  if (isVector || isF32Tensor(name)) return 'f32';
  const isEmbed = name === TensorNames.embed || name === TensorNames.lmHead;
  const d = (isEmbed ? (opts.embedDtype ?? opts.dtype) : opts.dtype) ?? srcDtype;
  // routing / mixing matrices are small and their errors are amplified (expert choice, residual-copy mixing):
  // from a float source they get q8_0 instead of q4_0. Already-quantized sources (GGUF blocks) are not re-encoded.
  const floatSrc = srcDtype === 'f32' || srcDtype === 'f16' || srcDtype === 'bf16';
  return d === 'q4_0' && floatSrc && prefersQ8(name) ? 'q8_0' : d;
}

/**
 * Stream a [rows, cols] tensor from `readRows` (raw bytes of a row range in `src` dtype) as chunks
 * encoded in `dst`. Identity copy when dtypes match.
 */
async function* streamConvert(
  readRows: (row0: number, n: number) => Promise<Uint8Array>,
  rows: number,
  cols: number,
  src: WeightDType,
  dst: WeightDType,
): AsyncGenerator<Uint8Array> {
  const step = Math.max(1, Math.floor(CHUNK_ELEMS / cols));
  for (let r = 0; r < rows; r += step) {
    const n = Math.min(step, rows - r);
    const raw = await readRows(r, n);
    if (src === dst) {
      yield raw;
      continue;
    }
    const f = decodeRows(raw, src, cols, 0, n);
    yield encodeTensor(f, n, cols, dst);
  }
}

async function nodeMods() {
  const [fs, path] = await Promise.all([import('node:fs/promises'), import('node:path')]);
  return { fs, path };
}

async function readJson<T>(file: string): Promise<T> {
  const { fs } = await nodeMods();
  return JSON.parse(await fs.readFile(file, 'utf8')) as T;
}

async function exists(file: string): Promise<boolean> {
  const { fs } = await nodeMods();
  return fs.stat(file).then(
    () => true,
    () => false,
  );
}

/** Convert an HF checkpoint directory into a NeuroMesh package. */
export async function convertHf(hfDir: string, outDir: string, opts: ConvertOptions = {}): Promise<ConvertResult> {
  const t0 = performance.now();
  const { path } = await nodeMods();
  const hf = await readJson<HfConfigJson>(path.join(hfDir, 'config.json'));
  const genFile = path.join(hfDir, 'generation_config.json');
  const gen = (await exists(genFile)) ? await readJson<{ eos_token_id?: number | number[]; bos_token_id?: number }>(genFile) : undefined;

  // open safetensors (single file or sharded via index)
  const readers: SafetensorsReader[] = [];
  const where = new Map<string, SafetensorsReader>();
  const indexFile = path.join(hfDir, 'model.safetensors.index.json');
  let files: string[];
  if (await exists(indexFile)) {
    const idx = await readJson<{ weight_map: Record<string, string> }>(indexFile);
    files = [...new Set(Object.values(idx.weight_map))];
  } else if (await exists(path.join(hfDir, 'model.safetensors'))) {
    files = ['model.safetensors'];
  } else {
    throw new Error(`HF: no model.safetensors or model.safetensors.index.json in ${hfDir}`);
  }
  try {
    for (const f of files) {
      const r = await SafetensorsReader.open(path.join(hfDir, f));
      readers.push(r);
      for (const n of r.names()) where.set(n, r);
    }
    const extraFiles = {
      tokenizerFile: (await exists(path.join(hfDir, 'tokenizer.json'))) ? path.join(hfDir, 'tokenizer.json') : undefined,
      tokenizerConfigFile: (await exists(path.join(hfDir, 'tokenizer_config.json'))) ? path.join(hfDir, 'tokenizer_config.json') : undefined,
    };
    if (isQwen4Moe(hf)) {
      const all = new Map<string, { shape: number[]; bytes: number; dtype: string }>();
      const i64 = new Map<string, bigint[]>();
      for (const [name, r] of where) {
        const i = r.info(name);
        all.set(name, { shape: i.shape, bytes: i.end - i.begin, dtype: i.dtype });
        if (i.dtype === 'I64') i64.set(name, await r.readI64(name));
      }
      const plan = planQwen4Moe(hf as Parameters<typeof planQwen4Moe>[0], all, gen, i64);
      const w = await PackageWriter.create(outDir, plan.config, { modelId: opts.modelId ?? path.basename(path.resolve(outDir)), ...extraFiles });
      try {
        for (const rc of plan.recipes) {
          const r = where.get(rc.source)!;
          const info = r.info(rc.source);
          const src = ST_TO_DTYPE[info.dtype as SafetensorsDType];
          if (!src) throw new Error(`HF: tensor ${rc.source} has unsupported dtype ${info.dtype}`);
          const dst = targetDtype(rc.canonical, src, rc.shape.length === 1, opts);
          await w.add({ name: rc.canonical, dtype: dst, shape: rc.shape, data: streamHfRecipe(r, rc, src, dst) });
          opts.onTensor?.(rc.canonical, dst, tensorBytes(dst, rc.shape));
        }
        if (plan.config.ple) {
          const first = where.get(plan.ngramParts[0])!.info(plan.ngramParts[0]);
          const src = ST_TO_DTYPE[first.dtype as SafetensorsDType];
          if (!src) throw new Error(`HF: n-gram table has unsupported dtype ${first.dtype}`);
          const dst = opts.ngramDtype ?? opts.dtype ?? src;
          const dim = first.shape[1];
          const parts = plan.ngramParts;
          await w.addNgramTable(
            dst,
            (async function* () {
              for (const name of parts) {
                const r = where.get(name)!;
                const info = r.info(name);
                if (info.dtype !== first.dtype) throw new Error(`HF: ${name} is ${info.dtype}, other parts are ${first.dtype}`);
                yield* streamConvert((r0, n) => r.readRows(name, r0, n), info.shape[0], dim, src, dst);
              }
            })(),
          );
          opts.onTensor?.('ngram', dst, tensorBytes(dst, [plan.config.ple.tableRows, dim]));
        }
        const manifest = await w.finish();
        const warnings = [
          ...plan.notes,
          ...Object.entries(plan.skipped).map(([g, s]) => `skipped ${g}: ${s.tensors} tensors, ${(s.bytes / 1048576).toFixed(1)} MiB`),
        ];
        return { manifest, outDir, totalBytes: manifest.totalBytes, ms: performance.now() - t0, warnings };
      } finally {
        await w.close();
      }
    }
    if (isQwen35(hf) || isNanbeige(hf)) {
      const all = new Map<string, { shape: number[]; bytes: number }>();
      for (const [name, r] of where) {
        const i = r.info(name);
        all.set(name, { shape: i.shape, bytes: i.end - i.begin });
      }
      const plan = isNanbeige(hf) ? planNanbeige(hf, all, gen) : planQwen35(hf, all, gen);
      const tensors = async function* (): AsyncGenerator<PackageTensorInput> {
        for (const rc of plan.recipes) {
          const r = where.get(rc.source)!;
          const info = r.info(rc.source);
          const src = ST_TO_DTYPE[info.dtype as SafetensorsDType];
          if (!src) throw new Error(`HF: tensor ${rc.source} has unsupported dtype ${info.dtype}`);
          const isVec = rc.shape.length === 1;
          const dst = targetDtype(rc.canonical, src, isVec, opts);
          yield { name: rc.canonical, dtype: dst, shape: rc.shape, data: streamHfRecipe(r, rc, src, dst) };
          opts.onTensor?.(rc.canonical, dst, tensorBytes(dst, rc.shape));
        }
      };
      const res = await writeStreamed(outDir, plan.config, tensors(), opts, t0, extraFiles);
      const warnings = [
        ...plan.notes,
        ...Object.entries(plan.skipped).map(([g, s]) => `skipped ${g}: ${s.tensors} tensors, ${(s.bytes / 1048576).toFixed(1)} MiB`),
      ];
      return { ...res, warnings };
    }
    for (const n of where.keys())
      if (/\.bias$/.test(n)) throw new Error(`HF: bias tensor "${n}" (e.g. Qwen2 q/k/v bias) is unsupported`);

    const embInfo = where.get('model.embed_tokens.weight')?.info('model.embed_tokens.weight');
    if (!embInfo) throw new Error('HF: model.embed_tokens.weight not found');
    const cfg = hfConfigToModelConfig(
      hf,
      {
        vocabSize: embInfo.shape[0],
        hasQkNorm: where.has('model.layers.0.self_attn.q_norm.weight'),
        hasLmHead: where.has('lm_head.weight'),
      },
      gen,
    );

    const tensors = async function* (): AsyncGenerator<PackageTensorInput> {
      for (const name of canonicalOrder(cfg)) {
        const hn = hfNameFromCanonical(name);
        const r = where.get(hn);
        if (!r) throw new Error(`HF: tensor ${hn} not found`);
        const info = r.info(hn);
        const st = info.dtype as SafetensorsDType;
        const src = ST_TO_DTYPE[st];
        if (!src) throw new Error(`HF: tensor ${hn} has unsupported dtype ${info.dtype}`);
        const isVec = info.shape.length === 1;
        const dst = targetDtype(name, src, isVec, opts);
        const rows = isVec ? 1 : info.shape[0];
        const cols = info.shape[info.shape.length - 1];
        if (info.shape.length > 2) throw new Error(`HF: ${hn} has ${info.shape.length} dims`);
        yield {
          name,
          dtype: dst,
          shape: info.shape,
          data: streamConvert((r0, n) => (isVec ? r.readRaw(hn) : r.readRows(hn, r0, n)), rows, cols, src, dst),
        };
        opts.onTensor?.(name, dst, rows * rowBytes(dst, cols));
      }
    };
    return await writeStreamed(outDir, cfg, tensors(), opts, t0, extraFiles);
  } finally {
    for (const r of readers) await r.close();
  }
}

/** Stream an HF recipe (row segments of one safetensors tensor, optional (1+w) shift), encoded in `dst`. */
async function* streamHfRecipe(r: SafetensorsReader, rc: HfRecipe, src: WeightDType, dst: WeightDType): AsyncGenerator<Uint8Array> {
  const info = r.info(rc.source);
  const cols = info.shape[info.shape.length - 1];
  const step = Math.max(1, Math.floor(CHUNK_ELEMS / cols));
  for (const seg of rc.segments) {
    for (let r0 = 0; r0 < seg.rows; r0 += step) {
      const n = Math.min(step, seg.rows - r0);
      const raw = await r.readRows(rc.source, seg.row0 + r0, n);
      if (rc.transform === 'plus_one') {
        const f = decodeRows(raw, src, cols, 0, n);
        for (let i = 0; i < f.length; i++) f[i] = f[i] + 1;
        yield encodeTensor(f, n, cols, dst);
      } else if (src === dst) yield raw;
      else yield encodeTensor(decodeRows(raw, src, cols, 0, n), n, cols, dst);
    }
  }
}

async function writeStreamed(
  outDir: string,
  cfg: ModelConfig,
  tensors: AsyncIterable<PackageTensorInput>,
  opts: ConvertOptions,
  t0: number,
  files: { tokenizerFile?: string; tokenizerConfigFile?: string },
): Promise<ConvertResult> {
  const { path } = await nodeMods();
  const modelId = opts.modelId ?? path.basename(path.resolve(outDir));
  const w = await PackageWriter.create(outDir, cfg, { modelId, ...files });
  try {
    for await (const t of tensors) await w.add(t);
    const manifest = await w.finish();
    return { manifest, outDir, totalBytes: manifest.totalBytes, ms: performance.now() - t0 };
  } finally {
    await w.close();
  }
}

/** Rows per chunk of a streamed GGUF read. */
function chunkRows(cols: number): number {
  return Math.max(1, Math.floor(CHUNK_ELEMS / cols));
}

/** Stream one canonical tensor built from row segments of a GGUF tensor, encoded in `dst`. */
async function* streamRecipe(g: GgufReader, r: GgufRecipe, dst: WeightDType): AsyncGenerator<Uint8Array> {
  const info = g.tensor(r.source);
  const src = ggmlTypeToDType(info.type, r.source);
  const cols = info.shape[info.shape.length - 1];
  const rb = rowBytes(src, cols);
  const step = chunkRows(cols);
  for (const seg of r.segments) {
    for (let r0 = 0; r0 < seg.rows; r0 += step) {
      const n = Math.min(step, seg.rows - r0);
      const raw = await g.source.read(info.offset + (seg.row0 + r0) * rb, n * rb);
      if (r.transform === 'a_log_from_neg_exp') {
        // llama.cpp stores A = -exp(A_log) (conversion/qwen.py); the canonical tensor is A_log = ln(-A)
        const a = decodeRows(raw, src, cols, 0, n);
        for (let i = 0; i < a.length; i++) {
          if (!(a[i] < 0)) throw new Error(`GGUF: ${r.source}[${i}] = ${a[i]} is not negative (expected -exp(A_log))`);
          a[i] = Math.log(-a[i]);
        }
        yield encodeTensor(a, n, cols, dst);
      } else if (src === dst) yield raw;
      else yield encodeTensor(decodeRows(raw, src, cols, 0, n), n, cols, dst);
    }
  }
}

/** Open a GGUF file and describe what converting it would do (no output is written). */
export async function inspectGgufFile(file: string): Promise<GgufInspection> {
  const g = await GgufReader.open(file);
  try {
    return inspectGguf(g);
  } finally {
    await g.close();
  }
}

/** Text summary of an inspection (arch, layers by kind, experts, dtypes, sizes, mapping notes, blockers). */
export function describeGguf(i: GgufInspection, opts: ConvertOptions = {}): string[] {
  const mib = (n: number) => `${(n / 1048576).toFixed(1)} MiB`;
  const L: string[] = [];
  L.push(`architecture   ${i.arch}${i.config ? `  (rope ${i.config.ropeStyle}, ${i.config.tieWordEmbeddings ? 'tied' : 'untied'} head)` : ''}`);
  const c = i.config;
  if (c) {
    L.push(`dimensions     hidden ${c.hiddenSize}, vocab ${c.vocabSize}, ${c.numLayers} layers, heads ${c.numHeads}/${c.numKvHeads} x ${c.headDim}, dense FFN ${c.intermediateSize}`);
    const kinds = Object.entries(i.layersByKind).filter(([, n]) => n > 0).map(([k, n]) => `${n} ${k}`);
    L.push(`layers         ${kinds.join(' + ')}${c.attnOutputGate ? ' (output-gated attention)' : ''}${c.qkNorm ? ', QK-norm' : ''}`);
    if (c.deltaNet) {
      const d = c.deltaNet;
      L.push(`deltanet       nK ${d.numKHeads}, nV ${d.numVHeads}, dK ${d.headKDim}, dV ${d.headVDim}, conv kernel ${d.convKernel}`);
    }
    if (c.moe) {
      const m = c.moe;
      L.push(
        `experts        ${i.moeLayerCount}/${c.numLayers} MoE layers: ${m.numExperts} experts, top-${m.numExpertsPerTok}, width ${m.expertIntermediateSize}` +
          `${m.sharedExpertIntermediateSize ? `, shared expert ${m.sharedExpertIntermediateSize}${m.sharedExpertGate ? ' (sigmoid-gated)' : ''}` : ', no shared expert'}` +
          `, top-k renormalized ${m.normTopkProb}`,
      );
    }
  }
  const dt = Object.entries(i.sourceDtypes).map(([k, v]) => `${k} ${v.tensors} tensors ${mib(v.bytes)}`);
  if (dt.length) L.push(`source dtypes  ${dt.join('; ')}`);
  L.push(`sizes          file ${mib(i.fileBytes)}, converted tensors (source dtype) ${mib(i.sourceBytes)}${opts.dtype ? `, target dtype ${opts.dtype}` : ', target dtype = source'}`);
  const notes = new Map<string, number>();
  for (const r of i.recipes) if (r.note) notes.set(r.note, (notes.get(r.note) ?? 0) + 1);
  for (const [k, v] of notes) L.push(`transform      ${k}  x${v}`);
  if (i.mtp) L.push(`mtp            ${i.mtp.layers} draft block(s) from blk.${i.mtp.firstLayer}, ${i.mtp.tensors.length} tensors ${mib(i.mtp.bytes)} (skipped)`);
  for (const w of i.warnings) L.push(`warning        ${w}`);
  if (i.blockers.length) {
    L.push(`NOT CONVERTIBLE: ${i.blockers.length} unsupported item(s)`);
    for (const b of i.blockers) L.push(`  - ${b}`);
  } else L.push('convertible    yes');
  return L;
}

/**
 * Convert a GGUF file (llama / qwen2 / qwen3 / qwen2moe / qwen3moe / qwen3next) into a NeuroMesh package.
 * Unsupported architectures or features throw GgufUnsupportedError listing everything that is missing.
 */
export async function convertGguf(file: string, outDir: string, opts: ConvertGgufOptions = {}): Promise<ConvertResult> {
  const t0 = performance.now();
  const g = await GgufReader.open(file);
  try {
    const insp = inspectGguf(g);
    if (insp.blockers.length || !insp.config) throw new GgufUnsupportedError(insp.arch, insp.blockers.length ? insp.blockers : ['incomplete metadata']);
    const cfg = insp.config;
    const tensors = async function* (): AsyncGenerator<PackageTensorInput> {
      for (const r of insp.recipes) {
        const info = g.tensor(r.source);
        const src = ggmlTypeToDType(info.type, r.source);
        const isVec = r.shape.length === 1;
        const dst = targetDtype(r.canonical, src, isVec, opts);
        yield { name: r.canonical, dtype: dst, shape: r.shape, data: streamRecipe(g, r, dst) };
        opts.onTensor?.(r.canonical, dst, tensorBytes(dst, r.shape));
      }
    };
    const res = await writeStreamed(outDir, cfg, tensors(), opts, t0, { tokenizerFile: opts.tokenizerFile });
    return { ...res, warnings: insp.warnings, mtp: insp.mtp, inspection: insp };
  } finally {
    await g.close();
  }
}
