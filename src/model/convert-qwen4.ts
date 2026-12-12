/**
 * HF qwen4_moe (Qwen4-MoE, e.g. Qwen/Qwen4-35B-A3B) -> canonical tensors. Text layers only.
 *
 * Mapping (prefix model.language_model.; "(1+w)" = Qwen4MoeTextRMSNorm, stored as 1 + w):
 *   embed_tokens -> embed; lm_head -> lm_head
 *   hyper_connection_mixer.{hc_norm (1+w), input_mix_weight_down, input_mix_weight_up} -> hc_mix.{norm, down, up}
 *   layers.i.{attn,mlp}_hyper_connection.{hc_norm (1+w), input_mix_weight_down, input_mix_weight_up, block_inject_weight}
 *       -> layers.i.hc_{attn,ffn}.{norm, down, up, inject}
 *   layers.i.ple.{key_proj, value_proj, norm_key/norm_query/norm_conv (1+w), conv1d} -> layers.i.ple.*;
 *       ple.ple_embedding.ngram_embedding.shard_0..N-1 (row-concatenated) -> the package n-gram table
 *   linear_attn.* -> dn.* (as qwen3_5; the gated norm's activation is config output_gate_type)
 *   self_attn.q_proj [nH·2·hd, H] per head [q_h | gate_h] -> q, q_gate; k/v/o; q_norm/k_norm (1+w)
 *   mlp.gate -> router; mlp.experts.gate_up_proj [E, 2I, H] -> experts.gate (rows e·2I + [0, I)), experts.up
 *       (rows e·2I + [I, 2I)); mlp.experts.down_proj [E, H, I] -> experts.down; shared_expert.* -> shared.*;
 *       shared_expert_gate [1, H] -> shared_gate
 * Not converted (counted in `skipped`): model.visual.*, mtp.*, and the QSA indexer of every attention layer
 * (self_attn.indexer.*): the indexer keeps the top `indexer_budget` tokens per query in groups of
 * `indexer_compress_ratio` plus the unfinished group, i.e. every causal token while the context has at most
 * indexer_budget tokens — so the package caps maxPositionEmbeddings at indexer_budget and runs dense attention,
 * which is then exactly the model's attention.
 */
import { expectedShape, pleRowDim, TensorNames, validateConfig, type ModelConfig, type PleConfig } from './config.js';
import type { HfPlan, HfRecipe } from './convert.js';
import { canonicalOrder } from './gguf.js';

const P = 'model.language_model.';

/** qwen4_moe text_config (the fields the converter reads). */
export interface Qwen4TextConfig {
  hidden_size?: number;
  num_hidden_layers?: number;
  num_attention_heads?: number;
  num_key_value_heads?: number;
  head_dim?: number;
  rms_norm_eps?: number;
  vocab_size?: number;
  hidden_act?: string;
  attention_bias?: boolean;
  max_position_embeddings?: number;
  tie_word_embeddings?: boolean;
  bos_token_id?: number | null;
  eos_token_id?: number | number[] | null;
  layer_types?: string[];
  linear_conv_kernel_dim?: number;
  linear_key_head_dim?: number;
  linear_num_key_heads?: number;
  linear_num_value_heads?: number;
  linear_value_head_dim?: number;
  output_gate_type?: string | null;
  partial_rotary_factor?: number;
  rope_parameters?: { rope_type?: string; rope_theta?: number; partial_rotary_factor?: number; mrope_section?: number[] };
  num_experts?: number;
  num_experts_per_tok?: number;
  moe_intermediate_size?: number;
  shared_expert_intermediate_size?: number;
  norm_topk_prob?: boolean;
  hc_count?: number;
  hc_lowrank?: number;
  ple_layer_ids?: number[];
  ple_embed_dim?: number | null;
  ple_conv_kernel_size?: number;
  ngram_size?: number;
  heads_per_ngram?: number;
  ngram_vocab_size_base?: number;
  make_ngram_vocab_size_divisible_by?: number;
  split_ngram_parts?: number;
  seed?: number;
  indexer_budget?: number;
  indexer_compress_ratio?: number;
}

export interface Qwen4Plan extends HfPlan {
  /** source tensors of the n-gram table, in row order (each [rowsPerPart, dim]) */
  ngramParts: string[];
}

// ---------------------------------------------------------------- n-gram hashing constants (HF Qwen4MoeTextNGramEmbedding)

const MASK64 = (1n << 64n) - 1n;
const GAMMA = 0x9e3779b97f4a7c15n;

function splitmix64(v: bigint): bigint {
  v = (v + GAMMA) & MASK64;
  v = ((v ^ (v >> 30n)) * 0xbf58476d1ce4e5b9n) & MASK64;
  v = ((v ^ (v >> 27n)) * 0x94d049bb133111ebn) & MASK64;
  return (v ^ (v >> 31n)) & MASK64;
}

function isPrime(v: number): boolean {
  if (v < 2) return false;
  if (v % 2 === 0) return v === 2;
  for (let d = 3; d * d <= v; d += 2) if (v % d === 0) return false;
  return true;
}

/**
 * Head vocab sizes, offsets, multipliers and padded row count of the n-gram table of PLE layer number
 * `pleIndex` (its position in ple_layer_ids), exactly as HF computes them.
 */
export function qwen4NgramLayout(t: Required<Pick<Qwen4TextConfig, 'ngram_size' | 'heads_per_ngram' | 'ngram_vocab_size_base' | 'make_ngram_vocab_size_divisible_by' | 'seed' | 'vocab_size'>>, pleIndex: number) {
  const heads = (t.ngram_size - 1) * t.heads_per_ngram;
  const sizes: number[] = [];
  const offsets: number[] = [];
  let total = 0;
  // _find_nth_prime_after(base - 1, global_head + 1) for global_head = pleIndex·heads + h
  let prime = t.ngram_vocab_size_base - 1;
  let found = 0;
  for (let h = 0; h < heads; h++) {
    const want = pleIndex * heads + h + 1;
    while (found < want) {
      prime++;
      while (!isPrime(prime)) prime++;
      found++;
    }
    sizes.push(prime);
    offsets.push(total);
    total += prime;
  }
  const maxLong = (1n << 63n) - 1n;
  const multMax = maxLong / BigInt(Math.max(t.vocab_size, 1));
  const half = multMax / 2n > 0n ? multMax / 2n : 1n;
  const base = BigInt(t.seed) + 10007n * BigInt(pleIndex);
  const multipliers: string[] = [];
  for (let i = 0; i < t.ngram_size; i++) multipliers.push(String(2n * (splitmix64((base + GAMMA * BigInt(i + 1)) & MASK64) % half) + 1n));
  const d = t.make_ngram_vocab_size_divisible_by;
  return { sizes, offsets, multipliers, total, padded: Math.ceil(total / d) * d };
}

export function isQwen4Moe(hf: { model_type?: string }): boolean {
  return hf.model_type === 'qwen4_moe' || hf.model_type === 'qwen4_moe_text';
}

/**
 * Plan a qwen4_moe checkpoint. `tensors`: name -> shape/bytes (and dtype); `i64` reads a small I64 buffer
 * (ngram_heads_vocab_sizes etc.) to cross-check the computed n-gram layout, when the checkpoint has it.
 */
export function planQwen4Moe(
  hf: { model_type?: string; text_config?: Qwen4TextConfig; tie_word_embeddings?: boolean },
  tensors: Map<string, { shape: number[]; bytes: number; dtype?: string }>,
  generation?: { eos_token_id?: number | number[] | null; bos_token_id?: number | null },
  i64?: Map<string, bigint[]>,
): Qwen4Plan {
  const t: Qwen4TextConfig = (hf.model_type === 'qwen4_moe' ? hf.text_config : (hf as Qwen4TextConfig)) ?? {};
  const problems: string[] = [];
  const fail = (m: string) => problems.push(m);
  const bail = () => {
    if (problems.length) throw new Error(`HF qwen4_moe: cannot convert:\n${problems.map((p) => `  - ${p}`).join('\n')}`);
  };
  const num = (k: keyof Qwen4TextConfig): number => {
    const v = t[k];
    if (typeof v !== 'number') {
      fail(`text_config.${String(k)} is missing`);
      return 0;
    }
    return v;
  };
  if (t.hidden_act && t.hidden_act !== 'silu') fail(`hidden_act "${t.hidden_act}" is unsupported (only silu)`);
  if (t.attention_bias) fail('attention_bias is unsupported');
  const rp = t.rope_parameters ?? {};
  if ((rp.rope_type ?? 'default') !== 'default') fail(`rope_type "${rp.rope_type}" is unsupported`);
  const gateAct = t.output_gate_type ?? t.hidden_act ?? 'silu';
  if (gateAct !== 'sigmoid' && gateAct !== 'silu') fail(`output_gate_type "${gateAct}" is unsupported`);
  const H = num('hidden_size');
  const L = num('num_hidden_layers');
  const nH = num('num_attention_heads');
  const nKv = num('num_key_value_heads');
  const hd = t.head_dim ?? (nH ? H / nH : 0);
  const factor = rp.partial_rotary_factor ?? t.partial_rotary_factor ?? 1;
  const ropeDim = Math.round(hd * factor);
  if (!(ropeDim > 0 && ropeDim % 2 === 0 && Math.abs(ropeDim - hd * factor) < 1e-9)) fail(`partial_rotary_factor ${factor} x head_dim ${hd} is not an even integer`);
  if (rp.mrope_section && rp.mrope_section.reduce((a, b) => a + b, 0) !== ropeDim / 2) fail(`mrope_section does not cover the ${ropeDim / 2} rotary frequencies`);
  const types = t.layer_types ?? [];
  if (types.length !== L) fail(`layer_types has ${types.length} entries for ${L} layers`);
  const layerTypes = types.map((x) => {
    if (x === 'full_attention' || x === 'indexed_attention') return 'full_attention' as const;
    if (x === 'linear_attention') return 'gated_delta_net' as const;
    fail(`unknown layer type "${x}"`);
    return 'full_attention' as const;
  });
  const hcCount = num('hc_count');
  const hcRank = num('hc_lowrank');
  const pleIds = t.ple_layer_ids ?? [];
  if (pleIds.length > 1) fail(`${pleIds.length} PLE layers: only one is supported`);
  const budget = t.indexer_budget ?? 2048;
  const embed = tensors.get(`${P}embed_tokens.weight`);
  if (!embed) fail(`${P}embed_tokens.weight not found`);
  const vocab = embed?.shape[0] ?? 0;
  if (t.vocab_size !== undefined && embed && t.vocab_size !== vocab) fail(`vocab_size ${t.vocab_size} != embed rows ${vocab}`);
  const tied = t.tie_word_embeddings ?? hf.tie_word_embeddings ?? !tensors.has('lm_head.weight');
  if (!tied && !tensors.has('lm_head.weight')) fail('lm_head.weight is missing');
  const eos: number[] = [];
  for (const src of [t.eos_token_id, generation?.eos_token_id]) for (const e of src == null ? [] : Array.isArray(src) ? src : [src]) if (!eos.includes(e)) eos.push(e);
  const textEos = Array.isArray(t.eos_token_id) ? t.eos_token_id[0] : t.eos_token_id;
  bail();

  let ple: PleConfig | undefined;
  let ngramParts: string[] = [];
  if (pleIds.length === 1) {
    const layer = pleIds[0] - 1; // HF: decoder layer i hosts PLE when i + 1 is in ple_layer_ids
    const lay = qwen4NgramLayout(
      {
        ngram_size: num('ngram_size'),
        heads_per_ngram: num('heads_per_ngram'),
        ngram_vocab_size_base: num('ngram_vocab_size_base'),
        make_ngram_vocab_size_divisible_by: t.make_ngram_vocab_size_divisible_by ?? 1,
        seed: t.seed ?? 1234,
        vocab_size: vocab,
      },
      0,
    );
    const pp = `${P}layers.${layer}.ple.ple_embedding.`;
    // the checkpoint's own buffers, when present, must agree with the layout computed from the config
    const check = (name: string, want: (string | number)[]) => {
      const got = i64?.get(pp + name);
      if (got && (got.length !== want.length || got.some((v, k) => String(v) !== String(want[k])))) fail(`${pp}${name} = [${got}] differs from the computed [${want}]`);
    };
    check('ngram_heads_vocab_sizes', lay.sizes);
    check('ngram_heads_offsets', lay.offsets);
    check('layer_multipliers', lay.multipliers);
    const parts = t.split_ngram_parts ?? 1;
    ngramParts = Array.from({ length: parts }, (_, k) => `${pp}ngram_embedding.shard_${k}.weight`);
    let rows = 0;
    let dim = -1;
    for (const n of ngramParts) {
      const info = tensors.get(n);
      if (!info) {
        fail(`${n} not found`);
        continue;
      }
      rows += info.shape[0];
      if (dim >= 0 && info.shape[1] !== dim) fail(`${n}: ${info.shape[1]} columns, other parts have ${dim}`);
      dim = info.shape[1];
    }
    if (rows !== lay.padded) fail(`n-gram table has ${rows} rows, the layout needs ${lay.padded}`);
    ple = {
      layer,
      embedDim: t.ple_embed_dim ?? H,
      ngramSize: num('ngram_size'),
      headsPerNgram: num('heads_per_ngram'),
      convKernel: num('ple_conv_kernel_size'),
      eosTokenId: textEos ?? eos[0],
      headVocabSizes: lay.sizes,
      headOffsets: lay.offsets,
      multipliers: lay.multipliers,
      tableRows: rows,
    };
    if (dim !== pleRowDim(ple)) fail(`n-gram rows have ${dim} columns, ple_embed_dim / heads = ${pleRowDim(ple)}`);
  }
  bail();

  const I = num('moe_intermediate_size');
  const cfg: ModelConfig = {
    arch: 'qwen4_moe',
    vocabSize: vocab,
    hiddenSize: H,
    intermediateSize: I, // unused: every layer is MoE
    numLayers: L,
    numHeads: nH,
    numKvHeads: nKv,
    headDim: hd,
    rmsNormEps: num('rms_norm_eps'),
    ropeTheta: rp.rope_theta ?? 10000,
    ropeStyle: 'neox',
    qkNorm: true,
    tieWordEmbeddings: tied,
    maxPositionEmbeddings: Math.min(t.max_position_embeddings ?? budget, budget),
    bosTokenId: t.bos_token_id ?? generation?.bos_token_id ?? undefined,
    eosTokenIds: eos,
    layerTypes,
    attnOutputGate: true,
    ...(ropeDim !== hd ? { ropeDim } : {}),
    moe: {
      numExperts: num('num_experts'),
      numExpertsPerTok: num('num_experts_per_tok'),
      expertIntermediateSize: I,
      sharedExpertIntermediateSize: t.shared_expert_intermediate_size ?? 0,
      sharedExpertGate: true,
      normTopkProb: t.norm_topk_prob ?? true,
    },
    hyper: { count: hcCount, lowRank: hcRank },
    ...(ple ? { ple } : {}),
  };
  if (layerTypes.includes('gated_delta_net')) {
    cfg.deltaNet = {
      numKHeads: num('linear_num_key_heads'),
      numVHeads: num('linear_num_value_heads'),
      headKDim: num('linear_key_head_dim'),
      headVDim: num('linear_value_head_dim'),
      convKernel: num('linear_conv_kernel_dim'),
      gateAct: gateAct as 'silu' | 'sigmoid',
    };
  }
  bail();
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
    recipes.push({ canonical, source, segments: [{ row0: 0, rows: shape.length === 1 ? got / cols : rows }], shape, ...(transform ? { transform } : {}) });
  };
  const split = (canonical: string, source: string, segs: { row0: number; rows: number }[], wantShape: number[]) => {
    const info = tensors.get(source);
    if (!info) {
      fail(`tensor ${source} not found`);
      return;
    }
    if (info.shape.length !== wantShape.length || info.shape.some((v, k) => v !== wantShape[k])) fail(`${source}: shape [${info.shape}] is not [${wantShape}]`);
    used.add(source);
    recipes.push({ canonical, source, segments: segs, shape: expectedShape(cfg, canonical) });
  };
  const hyper = (prefix: string, names: { norm: string; down: string; up: string; inject?: string }) => {
    whole(names.norm, `${prefix}hc_norm.weight`, 'plus_one');
    whole(names.down, `${prefix}input_mix_weight_down.weight`);
    whole(names.up, `${prefix}input_mix_weight_up.weight`);
    if (names.inject) whole(names.inject, `${prefix}block_inject_weight.weight`);
  };
  const skippedNames = new Map<string, string>();
  whole(n.embed, `${P}embed_tokens.weight`);
  const E = cfg.moe!.numExperts;
  for (let i = 0; i < L; i++) {
    const p = `${P}layers.${i}.`;
    for (const b of ['attn', 'ffn'] as const)
      hyper(`${p}${b === 'attn' ? 'attn' : 'mlp'}_hyper_connection.`, { norm: n.hcNorm(i, b), down: n.hcDown(i, b), up: n.hcUp(i, b), inject: n.hcInject(i, b) });
    if (ple && ple.layer === i) {
      const q = `${p}ple.`;
      whole(n.pleKey(i), `${q}key_proj.weight`);
      whole(n.pleValue(i), `${q}value_proj.weight`);
      whole(n.pleNormKey(i), `${q}norm_key.weight`, 'plus_one');
      whole(n.pleNormQuery(i), `${q}norm_query.weight`, 'plus_one');
      whole(n.pleNormConv(i), `${q}norm_conv.weight`, 'plus_one');
      whole(n.pleConv(i), `${q}conv1d.weight`);
      for (const k of ngramParts) used.add(k);
      for (const k of ['layer_multipliers', 'ngram_heads_offsets', 'ngram_heads_vocab_sizes']) skippedNames.set(`${q}ple_embedding.${k}`, 'n-gram layout buffers (recomputed, cross-checked)');
    }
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
      const seg = (off: number) => Array.from({ length: nH }, (_, h) => ({ row0: h * 2 * hd + off, rows: hd }));
      split(n.q(i), `${a}q_proj.weight`, seg(0), [2 * nH * hd, H]);
      recipes.push({ canonical: n.qGate(i), source: `${a}q_proj.weight`, segments: seg(hd), shape: expectedShape(cfg, n.qGate(i)) });
      whole(n.k(i), `${a}k_proj.weight`);
      whole(n.v(i), `${a}v_proj.weight`);
      whole(n.o(i), `${a}o_proj.weight`);
      whole(n.qNorm(i), `${a}q_norm.weight`, 'plus_one');
      whole(n.kNorm(i), `${a}k_norm.weight`, 'plus_one');
      for (const k of ['index_qk_proj.weight', 'q_layernorm.weight', 'k_layernorm.weight']) skippedNames.set(`${a}indexer.${k}`, `QSA indexer (selects every token up to ${budget}: dense attention)`);
    }
    const m = `${p}mlp.`;
    whole(n.router(i), `${m}gate.weight`);
    split(n.expGate(i), `${m}experts.gate_up_proj`, Array.from({ length: E }, (_, e) => ({ row0: e * 2 * I, rows: I })), [E, 2 * I, H]);
    recipes.push({ canonical: n.expUp(i), source: `${m}experts.gate_up_proj`, segments: Array.from({ length: E }, (_, e) => ({ row0: e * 2 * I + I, rows: I })), shape: expectedShape(cfg, n.expUp(i)) });
    split(n.expDown(i), `${m}experts.down_proj`, [{ row0: 0, rows: E * H }], [E, H, I]);
    if (cfg.moe!.sharedExpertIntermediateSize > 0) {
      whole(n.shGate(i), `${m}shared_expert.gate_proj.weight`);
      whole(n.shUp(i), `${m}shared_expert.up_proj.weight`);
      whole(n.shDown(i), `${m}shared_expert.down_proj.weight`);
      whole(n.shScale(i), `${m}shared_expert_gate.weight`);
    }
  }
  hyper(`${P}hyper_connection_mixer.`, { norm: n.hcMixNorm, down: n.hcMixDown, up: n.hcMixUp });
  if (!tied) whole(n.lmHead, 'lm_head.weight');
  else if (tensors.has('lm_head.weight')) used.add('lm_head.weight');
  const order = canonicalOrder(cfg);
  const pos = new Map(order.map((x, k) => [x, k]));
  recipes.sort((a, b) => (pos.get(a.canonical) ?? -1) - (pos.get(b.canonical) ?? -1));
  if (recipes.length !== order.length || recipes.some((r) => !pos.has(r.canonical))) fail(`planned ${recipes.length} tensors, the package needs ${order.length}`);

  const skipped: Record<string, { tensors: number; bytes: number }> = {};
  for (const [name, info] of tensors) {
    if (used.has(name)) continue;
    const group =
      skippedNames.get(name) ?? (name.startsWith('model.visual.') ? 'vision tower (model.visual.*)' : name.startsWith('mtp.') ? 'MTP head (mtp.*)' : null);
    if (!group) {
      fail(`unexpected tensor ${name} [${info.shape}] (not mapped, not a known skippable group)`);
      continue;
    }
    const s = (skipped[group] ??= { tensors: 0, bytes: 0 });
    s.tensors++;
    s.bytes += info.bytes;
  }
  bail();
  const notes = [
    `rotary: ${ropeDim}/${hd} dims; M-RoPE sections reduce to 1-D RoPE for text`,
    `hyper-connections: ${hcCount} residual copies (activations between stages are ${hcCount}·${H} wide)`,
    `attention: dense causal, context capped at ${cfg.maxPositionEmbeddings} tokens (QSA indexer budget ${budget} keeps every token up to there)`,
    `DeltaNet output gate: ${gateAct}`,
    ple ? `n-gram embedding before layer ${ple.layer}: ${ple.tableRows} rows x ${pleRowDim(ple)} (${(ple.ngramSize - 1) * ple.headsPerNgram} heads), read on demand by the asking device` : 'no n-gram embedding',
    '(1 + w) RMSNorm weights stored as 1 + w; DeltaNet gated norm kept as is',
  ];
  return { config: cfg, recipes, skipped, notes, ngramParts };
}
