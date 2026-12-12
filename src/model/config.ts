/**
 * Model architecture description shared by every backend (CPU reference, WebGPU, native).
 * Covers the Qwen3 / Qwen2 / Llama decoder family: GQA, RoPE, SwiGLU, RMSNorm, optional QK-Norm,
 * and per-layer token mixers (full attention or Gated DeltaNet), sparse MoE feed-forward blocks
 * with an optional shared expert, and an optional sigmoid output gate on full attention.
 *
 * Layer i (both mixers keep the pre-norm residual structure):
 *   x += Mixer_i(rmsnorm(x, attn_norm))      Mixer = full attention (KV cache) | Gated DeltaNet (fixed state)
 *   x += FFN_i(rmsnorm(x, ffn_norm))         FFN   = dense SwiGLU | MoE (top-k routed SwiGLU experts [+ shared])
 *
 * Qwen4-MoE adds two optional features:
 *  - hyper-connections (`hyper`): the residual stream is `count` copies of the hidden state ([T, count·H]);
 *    attn_norm / ffn_norm are replaced by a gated mix of the copies and the block output is injected back into
 *    every copy with a learned weight; the head first mixes the copies (no final_norm).
 *  - per-layer n-gram embeddings (`ple`): before layer `ple.layer`, hashed 2..ngramSize-gram embeddings of the
 *    token ids (a huge table read row by row, never uploaded) gate a value injected into every copy.
 *    It needs the token ids, so that layer always runs on the asking device (Split-Privacy).
 *
 * Looped transformers (Nanbeige4.3): `loop` re-runs the same `physicalLayers` decoder blocks `numLoops` times. The model is
 * addressed by LOGICAL layers (numLayers = physicalLayers·numLoops; planner ranges, KV caches, stage state, ASSIGN ranges, KV
 * export/import and speculative rollback all work on logical layers), while tensors and shards are named by PHYSICAL layer
 * (`physicalLayer(cfg, l) = l % physicalLayers`). Every logical layer has its own KV cache. When `normBetweenLoops`, the final
 * norm is applied to the residual stream after every loop but the last (the head applies it after the last): the weights are
 * stored once more as `layers.{P-1}.loop_norm` (a copy of final_norm, applied after the logical layers where `endsLoop`).
 *
 * Exact formulas: src/cpu/executor.ts (CPU reference, the ground truth).
 */

/**
 * Looped transformer: the `physicalLayers` stored decoder blocks run `numLoops` times (logical layer l uses the weights of
 * l % physicalLayers and its own KV cache). cfg.numLayers = physicalLayers·numLoops. Cannot be combined with
 * layerTypes / moe / hyper / ple (the HF looped architecture is a plain Llama block stack).
 */
export interface LoopConfig {
  numLoops: number;
  physicalLayers: number;
  /** apply the final norm (`loop_norm` tensor) to the residual stream between loops (HF skip_loop_final_norm = false) */
  normBetweenLoops: boolean;
}

/** Storage formats a weight matrix can have. Norm vectors are always f32. */
export type WeightDType = 'f32' | 'f16' | 'bf16' | 'q8_0' | 'q4_0';

/**
 * RoPE pairing.
 *  - 'neox'  : pairs (i, i + headDim/2)  — HF rotate_half; Qwen2/Qwen3 GGUF; every HF checkpoint.
 *  - 'normal': pairs (2i, 2i + 1)        — llama.cpp's permuted Llama GGUF weights.
 */
export type RopeStyle = 'neox' | 'normal';

/** Token mixer of a layer. */
export type LayerKind = 'full_attention' | 'gated_delta_net';

/** Sparse mixture-of-experts feed-forward (Qwen3-MoE / Qwen3-Next / Mixtral family). */
export interface MoeConfig {
  numExperts: number;
  /** experts per token (top-k) */
  numExpertsPerTok: number;
  /** SwiGLU width of one routed expert */
  expertIntermediateSize: number;
  /** SwiGLU width of the shared (always active) expert; 0 = no shared expert */
  sharedExpertIntermediateSize: number;
  /** shared expert output scaled by sigmoid(h · shared_gate) (Qwen2-MoE / Qwen3-Next) */
  sharedExpertGate: boolean;
  /** renormalize the selected top-k router probabilities to sum to 1 */
  normTopkProb: boolean;
}

/** Gated DeltaNet linear-attention mixer (Qwen3-Next style). State per layer: numVHeads × headKDim × headVDim (f32). */
export interface DeltaNetConfig {
  /** query / key heads */
  numKHeads: number;
  /** value heads (a multiple of numKHeads; v head j uses q/k head floor(j * numKHeads / numVHeads)) */
  numVHeads: number;
  headKDim: number;
  headVDim: number;
  /** causal depthwise conv width over the q,k,v channels (state keeps the last convKernel-1 inputs) */
  convKernel: number;
  /** activation of the output gate z in rmsnorm(o)·act(z) (Qwen3-Next / Qwen3.5: silu, Qwen4: sigmoid); default silu */
  gateAct?: 'silu' | 'sigmoid';
}

/**
 * Hyper-connections (Qwen4): the residual stream holds `count` copies of the hidden state, x = [T, count·H]
 * (copy s = columns [s·H, (s+1)·H)). Before a block (mixer or FFN):
 *   n   = rmsnorm of every copy (weights hc.norm [count·H], stored as 1 + w)
 *   m   = sigmoid(up · silu(down · n / count))           down [lowRank, count·H], up [count·H, lowRank]
 *   in  = mean over copies of m ⊙ n                       -> the block input [T, H]
 *   inj = 2·sigmoid(inject · n / count)                    inject [count, count·H]
 *   x   = x + block(in) ⊗ inj                              (copy s gets block output · inj_s)
 * The head mixes the copies the same way (no inject) and applies the LM head directly (no final_norm).
 */
export interface HyperConnConfig {
  count: number;
  lowRank: number;
}

/**
 * Per-layer n-gram embedding (Qwen4 "PLE"), applied to the residual stream right before layer `layer`.
 * For token position p and every n in 2..ngramSize, with prev(j) = token p-j (or eosTokenId when p-j < 0 or an
 * eos token occurs among positions p-j .. p-1):
 *   id_h = ((prev(0)·mult0) xor (prev(1)·mult1) xor ... xor (prev(n-1)·mult(n-1))) mod headVocabSizes[h] + headOffsets[h]
 * for the headsPerNgram heads of that n (64-bit integer arithmetic). The embedding e [embedDim] is the concatenation
 * of the table rows id_h (embedDim / heads columns each). Then (norms are per copy, stored as 1 + w):
 *   key  = rmsnorm(key · e) [count·H],  val = value · e [H],  q = rmsnorm(x)
 *   g_s  = <key_s, q_s> / sqrt(H);  g_s = sign(g_s)·sqrt(max(|g_s|, 1e-6))
 *   v    = [sigmoid(g_s)·val]_s [count·H];  c = rmsnorm(v)
 *   x   += v + silu(causal depthwise conv of c, kernel convKernel, dilation ngramSize)
 */
export interface PleConfig {
  layer: number;
  embedDim: number;
  ngramSize: number;
  headsPerNgram: number;
  convKernel: number;
  eosTokenId: number;
  /** per head (length (ngramSize-1)·headsPerNgram) */
  headVocabSizes: number[];
  headOffsets: number[];
  /** int64 multipliers (length ngramSize), decimal strings (exceed 2^53) */
  multipliers: string[];
  /** rows of the n-gram table (>= sum of headVocabSizes; padded) */
  tableRows: number;
}

export interface ModelConfig {
  /** Informational architecture tag ('qwen3', 'qwen2', 'llama', 'synthetic'). */
  arch: string;
  vocabSize: number;
  hiddenSize: number;
  intermediateSize: number;
  numLayers: number;
  numHeads: number;
  numKvHeads: number;
  headDim: number;
  rmsNormEps: number;
  ropeTheta: number;
  ropeStyle: RopeStyle;
  /** Per-head RMSNorm on q and k before RoPE (Qwen3). */
  qkNorm: boolean;
  /** LM head shares the embedding matrix. */
  tieWordEmbeddings: boolean;
  maxPositionEmbeddings: number;
  bosTokenId?: number;
  eosTokenIds: number[];
  /** token mixer per layer (length numLayers); absent = every layer is full attention */
  layerTypes?: LayerKind[];
  /** sparse MoE feed-forward; absent = every layer is dense SwiGLU of intermediateSize */
  moe?: MoeConfig;
  /** which layers use the MoE FFN when `moe` is set (length numLayers); absent = all of them */
  moeLayers?: boolean[];
  /** required when some layer is gated_delta_net */
  deltaNet?: DeltaNetConfig;
  /** full attention output scaled by sigmoid(h Wq_gate^T) before Wo (Qwen3-Next) */
  attnOutputGate?: boolean;
  /**
   * Partial rotary embedding: only the first `ropeDim` dims of every q/k head are rotated ('neox' pairs
   * (i, i + ropeDim/2), inv_freq over ropeDim), the rest pass through (HF partial_rotary_factor, Qwen3-Next /
   * Qwen3.5). Absent = headDim (whole head).
   */
  ropeDim?: number;
  /** hyper-connections (Qwen4); absent = plain residual */
  hyper?: HyperConnConfig;
  /** per-layer n-gram embedding (Qwen4); needs `hyper` */
  ple?: PleConfig;
  /** looped transformer (Nanbeige4.3); numLayers is then the LOGICAL layer count */
  loop?: LoopConfig;
}

/** Stored (physical) decoder blocks: numLayers unless the model is looped. */
export function numPhysicalLayers(cfg: ModelConfig): number {
  return cfg.loop?.physicalLayers ?? cfg.numLayers;
}

/** Physical layer (tensor / shard index) whose weights logical layer `l` uses. Identity without `loop`. */
export function physicalLayer(cfg: ModelConfig, l: number): number {
  return cfg.loop ? l % cfg.loop.physicalLayers : l;
}

/** True when the loop norm is applied to the residual stream right after logical layer `l` (last block of a loop, not the last loop). */
export function endsLoop(cfg: ModelConfig, l: number): boolean {
  const lp = cfg.loop;
  return !!lp && lp.normBetweenLoops && (l + 1) % lp.physicalLayers === 0 && l + 1 < cfg.numLayers;
}

/** Whether the package stores a `loop_norm` tensor (on the last physical layer). */
export function hasLoopNorm(cfg: ModelConfig): boolean {
  return !!cfg.loop && cfg.loop.normBetweenLoops && cfg.loop.numLoops > 1;
}

/** Distinct physical layers (ascending by first use) that logical layers [start, end) need. */
export function physicalLayersOf(cfg: ModelConfig, start: number, end: number): number[] {
  const out: number[] = [];
  const seen = new Set<number>();
  for (let l = start; l < end; l++) {
    const p = physicalLayer(cfg, l);
    if (!seen.has(p)) {
      seen.add(p);
      out.push(p);
    }
  }
  return out;
}

/** Width of the residual stream (= the activations that pass between pipeline stages): count·H with hyper-connections. */
export function residualWidth(cfg: ModelConfig): number {
  return cfg.hiddenSize * (cfg.hyper?.count ?? 1);
}

/** Columns of one n-gram table row (embedDim / number of n-gram heads). */
export function pleRowDim(p: PleConfig): number {
  return p.embedDim / ((p.ngramSize - 1) * p.headsPerNgram);
}

/** Rotated dims of a q/k head (partial rotary). */
export function ropeDimOf(cfg: ModelConfig): number {
  return cfg.ropeDim ?? cfg.headDim;
}

/** Mixer of layer i. */
export function layerKind(cfg: ModelConfig, i: number): LayerKind {
  return cfg.layerTypes?.[i] ?? 'full_attention';
}

/** Whether layer i's FFN is the MoE block. */
export function isMoeLayer(cfg: ModelConfig, i: number): boolean {
  return !!cfg.moe && (cfg.moeLayers?.[i] ?? true);
}

/** Channels of the DeltaNet q,k,v projection (and of its causal conv): 2·nK·dK + nV·dV. */
export function deltaNetConvDim(d: DeltaNetConfig): number {
  return 2 * d.numKHeads * d.headKDim + d.numVHeads * d.headVDim;
}

/**
 * Canonical tensors that are always stored as f32 vectors (never quantized), besides norms:
 * DeltaNet conv weights / A_log / dt_bias / output norm and the shared-expert gate.
 */
export function isF32Tensor(name: string): boolean {
  return (
    /(_norm|\.dn\.(conv|a_log|dt_bias|norm)|\.shared_gate|^final_norm)$/.test(name) ||
    name === 'final_norm' ||
    /(\.hc_(attn|ffn)\.(norm|inject)|\.ple\.(norm_key|norm_query|norm_conv|conv)|^hc_mix\.norm)$/.test(name)
  );
}

/**
 * Small matrices that steer routing or mixing (MoE router, hyper-connection mixes, PLE projections): a 4-bit
 * package stores them as q8_0 (they are a few MiB per layer but every token passes through a sigmoid / top-k of them).
 */
export function prefersQ8(name: string): boolean {
  return /(\.router|\.hc_(attn|ffn)\.(down|up)|^hc_mix\.(down|up)|\.ple\.(key|value))$/.test(name);
}

/** Canonical tensor names (independent of the source format). Matrices are [out, in] row-major. */
export const TensorNames = {
  embed: 'embed',
  finalNorm: 'final_norm',
  lmHead: 'lm_head',
  attnNorm: (i: number) => `layers.${i}.attn_norm`,
  q: (i: number) => `layers.${i}.q`,
  k: (i: number) => `layers.${i}.k`,
  v: (i: number) => `layers.${i}.v`,
  o: (i: number) => `layers.${i}.o`,
  qNorm: (i: number) => `layers.${i}.q_norm`,
  kNorm: (i: number) => `layers.${i}.k_norm`,
  ffnNorm: (i: number) => `layers.${i}.ffn_norm`,
  gate: (i: number) => `layers.${i}.gate`,
  up: (i: number) => `layers.${i}.up`,
  down: (i: number) => `layers.${i}.down`,
  /** looped models: final-norm copy applied after every loop but the last (stored on the last physical layer) [H] f32 */
  loopNorm: (i: number) => `layers.${i}.loop_norm`,
  /** full attention output gate [numHeads·headDim, H] (attnOutputGate) */
  qGate: (i: number) => `layers.${i}.q_gate`,
  // ---- MoE (routed experts are stacked row-wise: expert e owns rows [e·I, (e+1)·I) of gate/up, [e·H, (e+1)·H) of down)
  /** router [numExperts, H] */
  router: (i: number) => `layers.${i}.router`,
  expGate: (i: number) => `layers.${i}.experts.gate`, // [E·Ie, H]
  expUp: (i: number) => `layers.${i}.experts.up`, // [E·Ie, H]
  expDown: (i: number) => `layers.${i}.experts.down`, // [E·H, Ie]
  shGate: (i: number) => `layers.${i}.shared.gate`, // [Is, H]
  shUp: (i: number) => `layers.${i}.shared.up`, // [Is, H]
  shDown: (i: number) => `layers.${i}.shared.down`, // [H, Is]
  /** shared expert scalar gate vector [H] (f32) */
  shScale: (i: number) => `layers.${i}.shared_gate`,
  // ---- Gated DeltaNet
  dnQkv: (i: number) => `layers.${i}.dn.qkv`, // [convDim, H]  rows: q (nK·dK) | k (nK·dK) | v (nV·dV)
  dnZ: (i: number) => `layers.${i}.dn.z`, // [nV·dV, H]  output gate
  dnB: (i: number) => `layers.${i}.dn.b`, // [nV, H]     beta = sigmoid(h Wb^T)
  dnA: (i: number) => `layers.${i}.dn.a`, // [nV, H]     decay input
  dnConv: (i: number) => `layers.${i}.dn.conv`, // [convDim, convKernel] f32 (tap j multiplies input t-(K-1)+j)
  dnALog: (i: number) => `layers.${i}.dn.a_log`, // [nV] f32
  dnDtBias: (i: number) => `layers.${i}.dn.dt_bias`, // [nV] f32
  dnNorm: (i: number) => `layers.${i}.dn.norm`, // [dV] f32 (per-head RMSNorm of the output)
  dnOut: (i: number) => `layers.${i}.dn.out`, // [H, nV·dV]
  // ---- hyper-connections (cH = count·H)
  hcNorm: (i: number, b: 'attn' | 'ffn') => `layers.${i}.hc_${b}.norm`, // [cH] f32 (1 + w)
  hcDown: (i: number, b: 'attn' | 'ffn') => `layers.${i}.hc_${b}.down`, // [lowRank, cH]
  hcUp: (i: number, b: 'attn' | 'ffn') => `layers.${i}.hc_${b}.up`, // [cH, lowRank]
  hcInject: (i: number, b: 'attn' | 'ffn') => `layers.${i}.hc_${b}.inject`, // [count, cH] f32
  hcMixNorm: 'hc_mix.norm', // [cH] f32 (head shard)
  hcMixDown: 'hc_mix.down', // [lowRank, cH]
  hcMixUp: 'hc_mix.up', // [cH, lowRank]
  // ---- per-layer n-gram embedding (layer ple.layer; the n-gram table itself is not a tensor, see package.ts)
  pleKey: (i: number) => `layers.${i}.ple.key`, // [cH, embedDim]
  pleValue: (i: number) => `layers.${i}.ple.value`, // [H, embedDim]
  pleNormKey: (i: number) => `layers.${i}.ple.norm_key`, // [cH] f32
  pleNormQuery: (i: number) => `layers.${i}.ple.norm_query`, // [cH] f32
  pleNormConv: (i: number) => `layers.${i}.ple.norm_conv`, // [cH] f32
  pleConv: (i: number) => `layers.${i}.ple.conv`, // [cH, convKernel] f32 (tap j multiplies input t-(K-1-j)·ngramSize)
} as const;

/** Tensors of the head shard: final_norm or the hyper-connection mix, plus the LM head when untied. */
export function headTensorNames(cfg: ModelConfig): string[] {
  const n = TensorNames;
  const names: string[] = cfg.hyper ? [n.hcMixNorm, n.hcMixDown, n.hcMixUp] : [n.finalNorm];
  if (!cfg.tieWordEmbeddings) names.push(n.lmHead);
  return names;
}

/** Names of every tensor physical layer `i` needs (the layer index of a non-looped model). */
export function layerTensorNames(cfg: ModelConfig, i: number): string[] {
  const n = TensorNames;
  const names = cfg.hyper
    ? (['attn', 'ffn'] as const).flatMap((b) => [n.hcNorm(i, b), n.hcDown(i, b), n.hcUp(i, b), n.hcInject(i, b)])
    : [n.attnNorm(i), n.ffnNorm(i)];
  if (cfg.ple && cfg.ple.layer === i) names.push(n.pleKey(i), n.pleValue(i), n.pleNormKey(i), n.pleNormQuery(i), n.pleNormConv(i), n.pleConv(i));
  if (layerKind(cfg, i) === 'gated_delta_net') {
    names.push(n.dnQkv(i), n.dnZ(i), n.dnB(i), n.dnA(i), n.dnConv(i), n.dnALog(i), n.dnDtBias(i), n.dnNorm(i), n.dnOut(i));
  } else {
    names.push(n.q(i), n.k(i), n.v(i), n.o(i));
    if (cfg.qkNorm) names.push(n.qNorm(i), n.kNorm(i));
    if (cfg.attnOutputGate) names.push(n.qGate(i));
  }
  if (isMoeLayer(cfg, i)) {
    names.push(n.router(i), n.expGate(i), n.expUp(i), n.expDown(i));
    if (cfg.moe!.sharedExpertIntermediateSize > 0) {
      names.push(n.shGate(i), n.shUp(i), n.shDown(i));
      if (cfg.moe!.sharedExpertGate) names.push(n.shScale(i));
    }
  } else names.push(n.gate(i), n.up(i), n.down(i));
  if (hasLoopNorm(cfg) && i === cfg.loop!.physicalLayers - 1) names.push(n.loopNorm(i));
  return names;
}

/** Expected [out, in] (or [n]) shape of a canonical tensor. */
export function expectedShape(cfg: ModelConfig, name: string): number[] {
  const H = cfg.hiddenSize;
  const qDim = cfg.numHeads * cfg.headDim;
  const kvDim = cfg.numKvHeads * cfg.headDim;
  const cH = residualWidth(cfg);
  const needHyper = () => {
    if (!cfg.hyper) throw new Error(`tensor ${name} needs a hyper-connection config`);
    return cfg.hyper;
  };
  if (name === 'embed' || name === 'lm_head') return [cfg.vocabSize, H];
  if (name === 'final_norm') return [H];
  if (name === 'hc_mix.norm') return [(needHyper(), cH)];
  if (name === 'hc_mix.down') return [needHyper().lowRank, cH];
  if (name === 'hc_mix.up') return [cH, needHyper().lowRank];
  const m = /^layers\.(\d+)\.([\w.]+)$/.exec(name);
  if (!m) throw new Error(`unknown tensor ${name}`);
  const moe = cfg.moe;
  const dn = cfg.deltaNet;
  const needMoe = () => {
    if (!moe) throw new Error(`tensor ${name} needs a MoE config`);
    return moe;
  };
  const needDn = () => {
    if (!dn) throw new Error(`tensor ${name} needs a DeltaNet config`);
    return dn;
  };
  const needPle = () => {
    if (!cfg.ple || cfg.ple.layer !== Number(m[1])) throw new Error(`tensor ${name}: layer ${m[1]} has no n-gram embedding`);
    return cfg.ple;
  };
  switch (m[2]) {
    case 'hc_attn.norm':
    case 'hc_ffn.norm':
      return [(needHyper(), cH)];
    case 'hc_attn.down':
    case 'hc_ffn.down':
      return [needHyper().lowRank, cH];
    case 'hc_attn.up':
    case 'hc_ffn.up':
      return [cH, needHyper().lowRank];
    case 'hc_attn.inject':
    case 'hc_ffn.inject':
      return [needHyper().count, cH];
    case 'ple.key':
      return [cH, needPle().embedDim];
    case 'ple.value':
      return [H, needPle().embedDim];
    case 'ple.norm_key':
    case 'ple.norm_query':
    case 'ple.norm_conv':
      return [(needPle(), cH)];
    case 'ple.conv':
      return [cH, needPle().convKernel];
    case 'q_gate':
      return [qDim, H];
    case 'router':
      return [needMoe().numExperts, H];
    case 'experts.gate':
    case 'experts.up':
      return [needMoe().numExperts * needMoe().expertIntermediateSize, H];
    case 'experts.down':
      return [needMoe().numExperts * H, needMoe().expertIntermediateSize];
    case 'shared.gate':
    case 'shared.up':
      return [needMoe().sharedExpertIntermediateSize, H];
    case 'shared.down':
      return [H, needMoe().sharedExpertIntermediateSize];
    case 'shared_gate':
      return [H];
    case 'dn.qkv':
      return [deltaNetConvDim(needDn()), H];
    case 'dn.z':
      return [needDn().numVHeads * needDn().headVDim, H];
    case 'dn.b':
    case 'dn.a':
      return [needDn().numVHeads, H];
    case 'dn.conv':
      return [deltaNetConvDim(needDn()), needDn().convKernel];
    case 'dn.a_log':
    case 'dn.dt_bias':
      return [needDn().numVHeads];
    case 'dn.norm':
      return [needDn().headVDim];
    case 'dn.out':
      return [H, needDn().numVHeads * needDn().headVDim];
    case 'attn_norm':
    case 'ffn_norm':
      return [H];
    case 'loop_norm':
      if (!hasLoopNorm(cfg) || Number(m[1]) !== cfg.loop!.physicalLayers - 1) throw new Error(`tensor ${name}: model has no loop norm there`);
      return [H];
    case 'q':
      return [qDim, H];
    case 'k':
    case 'v':
      return [kvDim, H];
    case 'o':
      return [H, qDim];
    case 'q_norm':
    case 'k_norm':
      return [cfg.headDim];
    case 'gate':
    case 'up':
      return [cfg.intermediateSize, H];
    case 'down':
      return [H, cfg.intermediateSize];
    default:
      throw new Error(`unknown tensor ${name}`);
  }
}

export function validateConfig(cfg: ModelConfig): void {
  const fail = (m: string) => {
    throw new Error(`invalid model config: ${m}`);
  };
  for (const k of ['vocabSize', 'hiddenSize', 'intermediateSize', 'numLayers', 'numHeads', 'numKvHeads', 'headDim'] as const) {
    if (!Number.isInteger(cfg[k]) || cfg[k] <= 0) fail(`${k}=${cfg[k]}`);
  }
  if (cfg.numLayers > 1024) fail('numLayers > 1024 is not supported');
  if (!Number.isInteger(cfg.maxPositionEmbeddings) || cfg.maxPositionEmbeddings <= 0) fail(`maxPositionEmbeddings=${cfg.maxPositionEmbeddings}`);
  if (!Number.isFinite(cfg.rmsNormEps) || cfg.rmsNormEps <= 0) fail(`rmsNormEps=${cfg.rmsNormEps}`);
  if (!Number.isFinite(cfg.ropeTheta) || cfg.ropeTheta <= 0) fail(`ropeTheta=${cfg.ropeTheta}`);
  if (!Array.isArray(cfg.eosTokenIds) || cfg.eosTokenIds.some((t) => !Number.isInteger(t) || t < 0 || t >= cfg.vocabSize)) fail('eosTokenIds must be token ids');
  if (cfg.bosTokenId !== undefined && cfg.bosTokenId !== null && (!Number.isInteger(cfg.bosTokenId) || cfg.bosTokenId < 0)) fail(`bosTokenId=${cfg.bosTokenId}`);
  if (cfg.numHeads % cfg.numKvHeads !== 0) fail('numHeads must be a multiple of numKvHeads');
  if (cfg.headDim % 2 !== 0) fail('headDim must be even');
  if (cfg.hiddenSize % 32 !== 0 || cfg.intermediateSize % 32 !== 0 || (cfg.numHeads * cfg.headDim) % 32 !== 0)
    fail('hidden, intermediate and q dims must be multiples of 32 (quant block)');
  if (cfg.headDim > 256) fail('headDim > 256 is not supported');
  if (cfg.attnOutputGate !== undefined && typeof cfg.attnOutputGate !== 'boolean') fail('attnOutputGate must be a boolean');
  if (cfg.ropeDim !== undefined) {
    if (!Number.isInteger(cfg.ropeDim) || cfg.ropeDim <= 0 || cfg.ropeDim % 2 !== 0 || cfg.ropeDim > cfg.headDim)
      fail(`ropeDim=${cfg.ropeDim} must be an even integer in (0, headDim]`);
    if (cfg.ropeDim !== cfg.headDim && cfg.ropeStyle !== 'neox') fail('partial rotary (ropeDim < headDim) needs ropeStyle neox');
  }
  if (cfg.layerTypes !== undefined && !Array.isArray(cfg.layerTypes)) fail('layerTypes must be an array');
  if (cfg.layerTypes) {
    if (cfg.layerTypes.length !== cfg.numLayers) fail('layerTypes must have numLayers entries');
    for (const t of cfg.layerTypes) if (t !== 'full_attention' && t !== 'gated_delta_net') fail(`unknown layer type ${String(t)}`);
    if (cfg.layerTypes.includes('gated_delta_net')) {
      const d = cfg.deltaNet;
      if (!d) fail('gated_delta_net layers need a deltaNet config');
      for (const k of ['numKHeads', 'numVHeads', 'headKDim', 'headVDim', 'convKernel'] as const) {
        if (!Number.isInteger(d![k]) || d![k] <= 0) fail(`deltaNet.${k}=${d![k]}`);
      }
      if (d!.numVHeads % d!.numKHeads !== 0) fail('deltaNet.numVHeads must be a multiple of numKHeads');
      if ((d!.numVHeads * d!.headVDim) % 32 !== 0) fail('deltaNet value dim (numVHeads·headVDim) must be a multiple of 32');
      if (d!.headKDim > 256 || d!.headVDim > 256) fail('deltaNet head dims > 256 are not supported');
      if (d!.numKHeads > 1024 || d!.numVHeads > 1024 || d!.convKernel > 64) fail('deltaNet head counts > 1024 or convKernel > 64 are not supported');
      if (d!.gateAct !== undefined && d!.gateAct !== 'silu' && d!.gateAct !== 'sigmoid') fail(`deltaNet.gateAct=${String(d!.gateAct)}`);
    }
  }
  if (cfg.hyper !== undefined) {
    const h = cfg.hyper;
    if (!h || !Number.isInteger(h.count) || h.count < 2 || h.count > 16) fail('hyper.count must be an integer in [2, 16]');
    if (!Number.isInteger(h.lowRank) || h.lowRank <= 0 || h.lowRank % 32 !== 0 || h.lowRank > 4096) fail('hyper.lowRank must be a positive multiple of 32 (<= 4096)');
  }
  if (cfg.ple !== undefined) {
    const p = cfg.ple;
    if (!cfg.hyper) fail('ple needs hyper-connections');
    if (!p || !Number.isInteger(p.layer) || p.layer < 0 || p.layer >= cfg.numLayers) fail('ple.layer must be a layer index');
    for (const k of ['embedDim', 'ngramSize', 'headsPerNgram', 'convKernel', 'tableRows'] as const) {
      if (!Number.isSafeInteger(p[k]) || p[k] <= 0) fail(`ple.${k}=${p[k]}`);
    }
    if (p.ngramSize < 2 || p.ngramSize > 8 || p.convKernel > 16) fail('ple.ngramSize must be in [2, 8], convKernel <= 16');
    const heads = (p.ngramSize - 1) * p.headsPerNgram;
    if (p.embedDim % heads !== 0 || pleRowDim(p) % 32 !== 0 || p.embedDim % 32 !== 0) fail('ple.embedDim must split into n-gram heads of a multiple of 32 columns');
    if (!Number.isInteger(p.eosTokenId) || p.eosTokenId < 0 || p.eosTokenId >= cfg.vocabSize) fail('ple.eosTokenId must be a token id');
    if (!Array.isArray(p.headVocabSizes) || !Array.isArray(p.headOffsets) || p.headVocabSizes.length !== heads || p.headOffsets.length !== heads)
      fail(`ple.headVocabSizes / headOffsets must have ${heads} entries`);
    for (let h = 0; h < heads; h++) {
      const v = p.headVocabSizes[h];
      const o = p.headOffsets[h];
      if (!Number.isSafeInteger(v) || v <= 0 || !Number.isSafeInteger(o) || o < 0 || o + v > p.tableRows) fail(`ple head ${h}: rows [${o}, ${o}+${v}) outside the table`);
    }
    if (!Array.isArray(p.multipliers) || p.multipliers.length !== p.ngramSize || p.multipliers.some((m) => typeof m !== 'string' || !/^[0-9]{1,19}$/.test(m) || BigInt(m) >= 1n << 63n))
      fail('ple.multipliers must be ngramSize non-negative int64 decimal strings');
  }
  if (cfg.loop !== undefined) {
    const l = cfg.loop;
    if (!l || !Number.isInteger(l.numLoops) || l.numLoops < 1 || l.numLoops > 16) fail('loop.numLoops must be an integer in [1, 16]');
    if (!Number.isInteger(l.physicalLayers) || l.physicalLayers < 1) fail('loop.physicalLayers must be a positive integer');
    if (typeof l.normBetweenLoops !== 'boolean') fail('loop.normBetweenLoops must be a boolean');
    if (l.physicalLayers * l.numLoops !== cfg.numLayers) fail(`loop: physicalLayers ${l.physicalLayers} x numLoops ${l.numLoops} != numLayers ${cfg.numLayers} (numLayers is the logical layer count)`);
    if (cfg.layerTypes || cfg.moe || cfg.hyper || cfg.ple || cfg.attnOutputGate) fail('loop cannot be combined with layerTypes / moe / hyper / ple / attnOutputGate');
  }
  if (cfg.moe) {
    const e = cfg.moe;
    for (const k of ['numExperts', 'numExpertsPerTok', 'expertIntermediateSize'] as const) {
      if (!Number.isInteger(e[k]) || e[k] <= 0) fail(`moe.${k}=${e[k]}`);
    }
    if (e.numExperts > 4096) fail('moe.numExperts > 4096 is not supported');
    if (e.numExpertsPerTok > e.numExperts) fail('moe.numExpertsPerTok > numExperts');
    if (typeof e.sharedExpertGate !== 'boolean' || typeof e.normTopkProb !== 'boolean') fail('moe.sharedExpertGate / normTopkProb must be booleans');
    if (e.expertIntermediateSize % 32 !== 0) fail('moe.expertIntermediateSize must be a multiple of 32');
    if (!Number.isInteger(e.sharedExpertIntermediateSize) || e.sharedExpertIntermediateSize < 0 || e.sharedExpertIntermediateSize % 32 !== 0)
      fail('moe.sharedExpertIntermediateSize must be 0 or a multiple of 32');
    if (cfg.moeLayers) {
      if (!Array.isArray(cfg.moeLayers) || cfg.moeLayers.length !== cfg.numLayers) fail('moeLayers must have numLayers entries');
      for (const b of cfg.moeLayers) if (typeof b !== 'boolean') fail('moeLayers entries must be booleans');
    }
  }
}
