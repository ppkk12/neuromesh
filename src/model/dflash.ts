/**
 * DFlash2 draft-model package: config, canonical tensor names, package format (writer / reader) and the converter from the
 * Hugging Face checkpoint (Nanbeige/Nanbeige4.3-3B-Dflash2, model.safetensors + config.json). The drafting algorithm itself
 * (spec in the header of src/engine/dflash.ts) lives in src/cpu/dflash.ts (reference), src/gpu/dflash.ts (WebGPU) and
 * src/engine/dflash.ts (DraftProposer).
 *
 * Package layout (same conventions as src/model/package.ts: raw tensor bytes in canonical layouts, 64-byte aligned, one SHA-256
 * per shard file, manifest.json first):
 *   <dir>/manifest.json   { format: "neuromesh-dflash", version: 1, modelId, config: DflashConfig, totalBytes, shards }
 *   <dir>/layer-00N.nmw   layers.N.*         (shard "layer.N")
 *   <dir>/aux.nmw         fc, hidden_norm, norm, selector.proj
 *   <dir>/codebook.nmw    selector.pred, selector.succ   (shard "codebook", the two [vocab, rank] tables)
 * The drafter has NO embedding and NO lm_head of its own: the checkpoint has none (its 872M parameters are exactly the five
 * layers + fc + convs + selector); it embeds with, and projects through, the TARGET's embed / lm_head.
 */
import type { WeightDType } from './config.js';
import { encodeTensor, tensorBytes } from './quant.js';
import type { WeightTensor } from './weights.js';
import { SHARD_ALIGN, checkPackagePath, sha256Hex, type PackageSource } from './package.js';
import { SafetensorsReader } from './safetensors.js';

export const DFLASH_FORMAT = 'neuromesh-dflash';
export const DFLASH_VERSION = 1;
export const DFLASH_MANIFEST = 'manifest.json';

export interface DflashConfig {
  hiddenSize: number;
  intermediateSize: number;
  numLayers: number;
  numHeads: number;
  numKvHeads: number;
  headDim: number;
  rmsNormEps: number;
  ropeTheta: number;
  /** draft vocabulary (= the target's: embeddings and lm_head are shared) */
  vocabSize: number;
  /** query rows per draft pass: 1 anchor (last committed token) + (blockSize - 1) mask rows -> blockSize - 1 drafts */
  blockSize: number;
  /** logical (unrolled) target layers whose OUTPUT residual stream feeds the drafter, in fc input order */
  targetLayerIds: number[];
  numTargetLayers: number;
  maskTokenId: number;
  /** taps of the dynamic depthwise convolution (current position + (taps-1) predecessors inside the block) */
  convKernelSize: number;
  /** channels sharing one content-dependent coefficient */
  convGroupSize: number;
  selectorRank: number;
  selectorTopK: number;
  /** multiplier on the embeddings of the query rows (config.dflash_config.input_embedding_scale, default 1) */
  inputEmbeddingScale: number;
}

export function validateDflashConfig(c: DflashConfig): DflashConfig {
  const pos = (n: string, v: number) => {
    if (!Number.isInteger(v) || v < 1) throw new Error(`dflash config: ${n} = ${v}`);
  };
  for (const [n, v] of Object.entries({
    hiddenSize: c.hiddenSize, intermediateSize: c.intermediateSize, numLayers: c.numLayers, numHeads: c.numHeads, numKvHeads: c.numKvHeads,
    headDim: c.headDim, vocabSize: c.vocabSize, blockSize: c.blockSize, numTargetLayers: c.numTargetLayers, convKernelSize: c.convKernelSize,
    convGroupSize: c.convGroupSize, selectorRank: c.selectorRank, selectorTopK: c.selectorTopK,
  })) pos(n, v);
  if (c.numHeads % c.numKvHeads !== 0) throw new Error('dflash config: numHeads must be a multiple of numKvHeads');
  if (c.headDim % 2 !== 0) throw new Error('dflash config: headDim must be even');
  if (c.hiddenSize % c.convGroupSize !== 0) throw new Error('dflash config: convGroupSize must divide hiddenSize');
  if (c.blockSize < 2) throw new Error('dflash config: blockSize must be >= 2 (anchor + at least one draft)');
  if (c.convKernelSize > c.blockSize) throw new Error('dflash config: convKernelSize > blockSize');
  if (c.targetLayerIds.length === 0) throw new Error('dflash config: no targetLayerIds');
  for (const l of c.targetLayerIds) if (!Number.isInteger(l) || l < 0 || l >= c.numTargetLayers) throw new Error(`dflash config: target layer ${l} out of range`);
  if (c.maskTokenId < 0 || c.maskTokenId >= c.vocabSize) throw new Error('dflash config: maskTokenId out of range');
  if (c.selectorTopK > c.vocabSize) throw new Error('dflash config: selectorTopK > vocabSize');
  for (const k of [c.hiddenSize, c.numHeads * c.headDim, c.intermediateSize, c.selectorRank, c.targetLayerIds.length * c.hiddenSize])
    if (k % 32 !== 0) throw new Error(`dflash config: matrix width ${k} is not a multiple of 32`);
  return c;
}

/** Canonical tensor names. */
export const DflashNames = {
  fc: 'fc',
  hiddenNorm: 'hidden_norm',
  norm: 'norm',
  selProj: 'selector.proj',
  selPred: 'selector.pred',
  selSucc: 'selector.succ',
  attnNorm: (l: number) => `layers.${l}.attn_norm`,
  ffnNorm: (l: number) => `layers.${l}.ffn_norm`,
  q: (l: number) => `layers.${l}.q`,
  k: (l: number) => `layers.${l}.k`,
  v: (l: number) => `layers.${l}.v`,
  o: (l: number) => `layers.${l}.o`,
  qNorm: (l: number) => `layers.${l}.q_norm`,
  kNorm: (l: number) => `layers.${l}.k_norm`,
  gate: (l: number) => `layers.${l}.gate`,
  up: (l: number) => `layers.${l}.up`,
  down: (l: number) => `layers.${l}.down`,
  /** f32 [2 * taps, H]: row side * taps + tap (side 0 = before attention/MLP, 1 = after) */
  attnConvBase: (l: number) => `layers.${l}.attn_conv_base`,
  /** [2 * taps * H / group, H]: coefficient row (side * taps + tap) * groups + g */
  attnConvProj: (l: number) => `layers.${l}.attn_conv_proj`,
  mlpConvBase: (l: number) => `layers.${l}.mlp_conv_base`,
  mlpConvProj: (l: number) => `layers.${l}.mlp_conv_proj`,
};

/** Expected shape of a canonical tensor. */
export function dflashShape(c: DflashConfig, name: string): number[] {
  const H = c.hiddenSize;
  const qd = c.numHeads * c.headDim;
  const kvd = c.numKvHeads * c.headDim;
  const groups = H / c.convGroupSize;
  if (name === DflashNames.fc) return [H, c.targetLayerIds.length * H];
  if (name === DflashNames.hiddenNorm || name === DflashNames.norm) return [H];
  if (name === DflashNames.selProj) return [c.selectorRank, H];
  if (name === DflashNames.selPred || name === DflashNames.selSucc) return [c.vocabSize, c.selectorRank];
  const m = /^layers\.(\d+)\.(.+)$/.exec(name);
  if (m && Number(m[1]) < c.numLayers) {
    switch (m[2]) {
      case 'attn_norm': case 'ffn_norm': return [H];
      case 'q': return [qd, H];
      case 'k': case 'v': return [kvd, H];
      case 'o': return [H, qd];
      case 'q_norm': case 'k_norm': return [c.headDim];
      case 'gate': case 'up': return [c.intermediateSize, H];
      case 'down': return [H, c.intermediateSize];
      case 'attn_conv_base': case 'mlp_conv_base': return [2 * c.convKernelSize, H];
      case 'attn_conv_proj': case 'mlp_conv_proj': return [2 * c.convKernelSize * groups, H];
    }
  }
  throw new Error(`dflash: unknown tensor ${name}`);
}

/** f32-only tensors (vectors and the conv base kernels). */
export function dflashIsF32(name: string): boolean {
  return name === DflashNames.hiddenNorm || name === DflashNames.norm || /_norm$/.test(name) || /_conv_base$/.test(name);
}

export function dflashLayerTensorNames(l: number): string[] {
  return [
    DflashNames.attnNorm(l), DflashNames.ffnNorm(l), DflashNames.q(l), DflashNames.k(l), DflashNames.v(l), DflashNames.o(l), DflashNames.qNorm(l),
    DflashNames.kNorm(l), DflashNames.gate(l), DflashNames.up(l), DflashNames.down(l), DflashNames.attnConvBase(l), DflashNames.attnConvProj(l),
    DflashNames.mlpConvBase(l), DflashNames.mlpConvProj(l),
  ];
}

export function dflashShardOf(name: string): { id: string; file: string } {
  const m = /^layers\.(\d+)\./.exec(name);
  if (m) return { id: `layer.${m[1]}`, file: `layer-${String(Number(m[1])).padStart(3, '0')}.nmw` };
  if (name === DflashNames.selPred || name === DflashNames.selSucc) return { id: 'codebook', file: 'codebook.nmw' };
  return { id: 'aux', file: 'aux.nmw' };
}

export interface DflashManifestTensor {
  name: string;
  dtype: WeightDType;
  shape: number[];
  offset: number;
  bytes: number;
}
export interface DflashManifestShard {
  id: string;
  file: string;
  bytes: number;
  sha256: string;
  tensors: DflashManifestTensor[];
}
export interface DflashManifest {
  format: typeof DFLASH_FORMAT;
  version: typeof DFLASH_VERSION;
  modelId: string;
  /** model id of the target this drafter was trained for (informational) */
  targetModelId?: string;
  config: DflashConfig;
  totalBytes: number;
  shards: DflashManifestShard[];
}

export interface DflashWeights {
  config: DflashConfig;
  tensors: Map<string, WeightTensor>;
}

export function dflashTensor(w: DflashWeights, name: string): WeightTensor {
  const t = w.tensors.get(name);
  if (!t) throw new Error(`dflash: missing tensor ${name}`);
  return t;
}

export function checkDflashTensor(c: DflashConfig, t: WeightTensor): void {
  const exp = dflashShape(c, t.name);
  if (exp.length !== t.shape.length || exp.some((v, i) => v !== t.shape[i])) throw new Error(`dflash tensor ${t.name}: shape [${t.shape}] != expected [${exp}]`);
  if (dflashIsF32(t.name) && t.dtype !== 'f32') throw new Error(`dflash tensor ${t.name}: must be f32`);
  if (t.data.byteLength !== tensorBytes(t.dtype, t.shape)) throw new Error(`dflash tensor ${t.name}: ${t.data.byteLength} bytes != ${tensorBytes(t.dtype, t.shape)}`);
}

export function validateDflashManifest(m: DflashManifest): DflashManifest {
  if (m.format !== DFLASH_FORMAT || m.version !== DFLASH_VERSION) throw new Error(`dflash package: format ${m.format} v${m.version} is not ${DFLASH_FORMAT} v${DFLASH_VERSION}`);
  validateDflashConfig(m.config);
  for (const s of m.shards) {
    checkPackagePath(s.file);
    if (!/^[0-9a-f]{64}$/.test(s.sha256)) throw new Error(`dflash package: shard ${s.id} has no valid SHA-256`);
    for (const t of s.tensors) {
      if (t.offset % SHARD_ALIGN !== 0 || t.offset + t.bytes > s.bytes) throw new Error(`dflash package: tensor ${t.name} lies outside shard ${s.id}`);
      if (dflashShardOf(t.name).id !== s.id) throw new Error(`dflash package: tensor ${t.name} is in the wrong shard ${s.id}`);
    }
  }
  const have = new Set(m.shards.flatMap((s) => s.tensors.map((t) => t.name)));
  const need = [DflashNames.fc, DflashNames.hiddenNorm, DflashNames.norm, DflashNames.selProj, DflashNames.selPred, DflashNames.selSucc, ...Array.from({ length: m.config.numLayers }, (_, l) => dflashLayerTensorNames(l)).flat()];
  for (const n of need) if (!have.has(n)) throw new Error(`dflash package: missing tensor ${n}`);
  return m;
}

export async function readDflashManifest(source: PackageSource): Promise<DflashManifest> {
  const raw = await source.readFile(DFLASH_MANIFEST);
  return validateDflashManifest(JSON.parse(new TextDecoder().decode(raw)) as DflashManifest);
}

export interface LoadDflashOptions {
  verify?: boolean;
  /** only these shards (default all); e.g. skip 'codebook' to avoid loading the selector tables */
  shards?: string[];
}

/** Load a drafter package (all shards, SHA-256 verified). Tensor data are zero-copy views into the shard buffers. */
export async function loadDflash(source: PackageSource, manifest?: DflashManifest, opts: LoadDflashOptions = {}): Promise<DflashWeights> {
  const m = manifest ?? (await readDflashManifest(source));
  const tensors = new Map<string, WeightTensor>();
  for (const s of m.shards) {
    if (opts.shards && !opts.shards.includes(s.id)) continue;
    const data = await source.readFile(s.file);
    if (data.byteLength !== s.bytes) throw new Error(`dflash package: shard ${s.id} has ${data.byteLength} bytes, manifest says ${s.bytes}`);
    if (opts.verify ?? true) {
      const h = await sha256Hex(data);
      if (h !== s.sha256) throw new Error(`dflash package: shard ${s.id} SHA-256 mismatch`);
    }
    for (const t of s.tensors) {
      const wt: WeightTensor = { name: t.name, dtype: t.dtype, shape: [...t.shape], data: data.subarray(t.offset, t.offset + t.bytes) };
      checkDflashTensor(m.config, wt);
      tensors.set(t.name, wt);
    }
  }
  return { config: m.config, tensors };
}

export function dflashShardIds(c: DflashConfig): string[] {
  return [...Array.from({ length: c.numLayers }, (_, l) => `layer.${l}`), 'aux', 'codebook'];
}

/**
 * Write a drafter package (Node only), one shard at a time: `produce(id)` returns the tensors of that shard (so a converter holds
 * only one shard's tensors in memory); data are streamed to the file with an incremental SHA-256.
 */
export async function writeDflashShards(
  dir: string,
  config: DflashConfig,
  produce: (shardId: string) => Promise<WeightTensor[]> | WeightTensor[],
  opts: { modelId: string; targetModelId?: string },
): Promise<DflashManifest> {
  validateDflashConfig(config);
  const [fs, path, crypto] = await Promise.all([import('node:fs/promises'), import('node:path'), import('node:crypto')]);
  await fs.mkdir(dir, { recursive: true });
  const shards: DflashManifestShard[] = [];
  for (const id of dflashShardIds(config)) {
    const list = await produce(id);
    const seen = new Set<string>();
    for (const t of list) {
      checkDflashTensor(config, t);
      if (dflashShardOf(t.name).id !== id) throw new Error(`dflash package: tensor ${t.name} does not belong to shard ${id}`);
      if (seen.has(t.name)) throw new Error(`dflash package: duplicate tensor ${t.name}`);
      seen.add(t.name);
    }
    if (list.length === 0) throw new Error(`dflash package: no tensors for shard ${id}`);
    const file = dflashShardOf(list[0].name).file;
    const fh = await fs.open(path.join(dir, file), 'w');
    const hash = crypto.createHash('sha256');
    const entries: DflashManifestTensor[] = [];
    let pos = 0;
    const put = async (b: Uint8Array) => {
      let done = 0;
      while (done < b.byteLength) done += (await fh.write(b, done, b.byteLength - done, pos + done)).bytesWritten;
      hash.update(b);
      pos += b.byteLength;
    };
    try {
      for (const t of list) {
        const off = Math.ceil(pos / SHARD_ALIGN) * SHARD_ALIGN;
        if (off > pos) await put(new Uint8Array(off - pos));
        entries.push({ name: t.name, dtype: t.dtype, shape: [...t.shape], offset: off, bytes: t.data.byteLength });
        await put(t.data);
      }
    } finally {
      await fh.close();
    }
    shards.push({ id, file, bytes: pos, sha256: hash.digest('hex'), tensors: entries });
  }
  const manifest: DflashManifest = {
    format: DFLASH_FORMAT,
    version: DFLASH_VERSION,
    modelId: opts.modelId,
    ...(opts.targetModelId ? { targetModelId: opts.targetModelId } : {}),
    config,
    totalBytes: shards.reduce((a, s) => a + s.bytes, 0),
    shards,
  };
  validateDflashManifest(manifest);
  await fs.writeFile(path.join(dir, DFLASH_MANIFEST), JSON.stringify(manifest, null, 1));
  return manifest;
}

/** Write a drafter package from in-memory tensors (tests, small models). */
export async function writeDflashPackage(dir: string, config: DflashConfig, tensors: Iterable<WeightTensor>, opts: { modelId: string; targetModelId?: string }): Promise<DflashManifest> {
  const all = [...tensors];
  return writeDflashShards(dir, config, (id) => all.filter((t) => dflashShardOf(t.name).id === id), opts);
}

// ------------------------------------------------------------------ HF checkpoint conversion

interface HfDflashConfig {
  hidden_size: number;
  intermediate_size: number;
  num_hidden_layers: number;
  num_attention_heads: number;
  num_key_value_heads: number;
  head_dim?: number;
  rms_norm_eps: number;
  rope_theta?: number;
  rope_parameters?: { rope_theta?: number; rope_type?: string };
  draft_vocab_size?: number;
  vocab_size: number;
  block_size: number;
  num_target_layers: number;
  attention_bias?: boolean;
  tie_word_embeddings?: boolean;
  layer_types?: string[];
  dflash_config: {
    attention_mode?: string;
    conv_group_size: number;
    conv_kernel_size: number;
    mask_token_id: number;
    selector_rank: number;
    selector_top_k: number;
    target_layer_ids: number[];
    input_embedding_scale?: number;
    final_logit_softcapping?: number;
    output_multiplier?: number;
    attention_value_scale?: number;
    causal?: boolean;
    use_swa?: boolean;
    sample_from_anchor?: boolean;
    attention_sink_bias?: boolean;
    use_aux_hidden_state?: boolean;
  };
}

/** Map a Nanbeige/Qwen3-style DFlash2 HF config.json to DflashConfig, rejecting variants this implementation does not run. */
export function hfDflashConfig(hf: HfDflashConfig): DflashConfig {
  const d = hf.dflash_config;
  if (!d) throw new Error('not a DFlash checkpoint: config.json has no dflash_config');
  const why: string[] = [];
  if (d.attention_mode && d.attention_mode !== 'gqa') why.push(`attention_mode ${d.attention_mode}`);
  if (hf.attention_bias) why.push('attention_bias');
  if (hf.layer_types?.some((t) => t !== 'full_attention')) why.push('sliding-window layers');
  if (d.use_swa || d.causal) why.push('causal / sliding-window attention');
  if (d.sample_from_anchor) why.push('sample_from_anchor layout');
  if (d.attention_sink_bias) why.push('attention sink bias');
  if (d.attention_value_scale !== undefined && d.attention_value_scale !== null) why.push('attention_value_scale');
  if (d.final_logit_softcapping) why.push('final_logit_softcapping');
  if (d.output_multiplier !== undefined && d.output_multiplier !== 1) why.push('output_multiplier');
  if (d.use_aux_hidden_state === false) why.push('no aux hidden states');
  if (hf.rope_parameters?.rope_type && hf.rope_parameters.rope_type !== 'default') why.push(`rope_type ${hf.rope_parameters.rope_type}`);
  if (why.length) throw new Error(`DFlash variant not supported: ${why.join(', ')}`);
  const dv = hf.draft_vocab_size ?? hf.vocab_size;
  if (dv !== hf.vocab_size) throw new Error(`draft_vocab_size ${dv} != vocab_size ${hf.vocab_size} (draft-to-target id mapping not supported)`);
  return validateDflashConfig({
    hiddenSize: hf.hidden_size,
    intermediateSize: hf.intermediate_size,
    numLayers: hf.num_hidden_layers,
    numHeads: hf.num_attention_heads,
    numKvHeads: hf.num_key_value_heads,
    headDim: hf.head_dim ?? hf.hidden_size / hf.num_attention_heads,
    rmsNormEps: hf.rms_norm_eps,
    ropeTheta: hf.rope_parameters?.rope_theta ?? hf.rope_theta ?? 1000000,
    vocabSize: hf.vocab_size,
    blockSize: hf.block_size,
    targetLayerIds: [...d.target_layer_ids],
    numTargetLayers: hf.num_target_layers,
    maskTokenId: d.mask_token_id,
    convKernelSize: d.conv_kernel_size,
    convGroupSize: d.conv_group_size,
    selectorRank: d.selector_rank,
    selectorTopK: d.selector_top_k,
    inputEmbeddingScale: d.input_embedding_scale ?? 1,
  });
}

export interface ConvertDflashOptions {
  /** dtype of the big matrices q/k/v/o/gate/up/down/fc (default q8_0) */
  dtype?: WeightDType;
  /** dtype of the selector codebooks (default f16) */
  codebookDtype?: WeightDType;
  modelId?: string;
  targetModelId?: string;
  log?: (s: string) => void;
}

/** HF checkpoint name of a canonical tensor. */
function hfNameOf(name: string): string {
  const m = /^layers\.(\d+)\.(.+)$/.exec(name);
  if (!m) {
    if (name === DflashNames.fc) return 'fc.weight';
    if (name === DflashNames.hiddenNorm) return 'hidden_norm.weight';
    if (name === DflashNames.norm) return 'norm.weight';
    if (name === DflashNames.selProj) return 'candidate_selector.hidden_projection.weight';
    if (name === DflashNames.selPred) return 'candidate_selector.predecessor_codebook';
    if (name === DflashNames.selSucc) return 'candidate_selector.successor_codebook';
    throw new Error(`no HF name for ${name}`);
  }
  const l = m[1];
  const map: Record<string, string> = {
    attn_norm: 'input_layernorm.weight', ffn_norm: 'post_attention_layernorm.weight', q: 'self_attn.q_proj.weight', k: 'self_attn.k_proj.weight',
    v: 'self_attn.v_proj.weight', o: 'self_attn.o_proj.weight', q_norm: 'self_attn.q_norm.weight', k_norm: 'self_attn.k_norm.weight',
    gate: 'mlp.gate_proj.weight', up: 'mlp.up_proj.weight', down: 'mlp.down_proj.weight', attn_conv_base: 'attention_conv.base_kernel',
    attn_conv_proj: 'attention_conv.kernel_projection.weight', mlp_conv_base: 'mlp_conv.base_kernel', mlp_conv_proj: 'mlp_conv.kernel_projection.weight',
  };
  const h = map[m[2]];
  if (!h) throw new Error(`no HF name for ${name}`);
  return `layers.${l}.${h}`;
}

/**
 * Convert an HF DFlash2 checkpoint directory (config.json + model.safetensors) into a package. Tensors are streamed one at a time
 * (the bf16 file is 1.6 GiB), quantized with the same encoders as the target packages.
 */
export async function convertDflashHf(hfDir: string, outDir: string, opts: ConvertDflashOptions = {}): Promise<DflashManifest> {
  const [fs, path] = await Promise.all([import('node:fs/promises'), import('node:path')]);
  const hf = JSON.parse(await fs.readFile(path.join(hfDir, 'config.json'), 'utf8')) as HfDflashConfig;
  const config = hfDflashConfig(hf);
  const dtype = opts.dtype ?? 'q8_0';
  const cbDtype = opts.codebookDtype ?? 'f16';
  const log = opts.log ?? (() => {});
  const st = await SafetensorsReader.open(path.join(hfDir, 'model.safetensors'));
  try {
    const names = [DflashNames.fc, DflashNames.hiddenNorm, DflashNames.norm, DflashNames.selProj, DflashNames.selPred, DflashNames.selSucc, ...Array.from({ length: config.numLayers }, (_, l) => dflashLayerTensorNames(l)).flat()];
    const known = new Set(names.map(hfNameOf));
    const extra = st.names().filter((n) => !known.has(n));
    if (extra.length) throw new Error(`checkpoint has tensors this converter does not know: ${extra.slice(0, 8).join(', ')}`);
    const load = async (name: string): Promise<WeightTensor> => {
      const shape = dflashShape(config, name);
      const info = st.info(hfNameOf(name));
      const nel = shape.reduce((a, b) => a * b, 1);
      if (info.shape.reduce((a, b) => a * b, 1) !== nel) throw new Error(`${hfNameOf(name)}: shape [${info.shape}] does not match [${shape}]`);
      const f = await st.readF32(hfNameOf(name));
      let dt: WeightDType;
      if (dflashIsF32(name)) dt = 'f32';
      else if (name === DflashNames.selPred || name === DflashNames.selSucc) dt = cbDtype;
      else if (/_conv_proj$/.test(name) || name === DflashNames.selProj) dt = dtype === 'f32' || dtype === 'bf16' ? dtype : 'f16'; // tiny and precision-critical: never below f16
      else dt = dtype;
      const rows = shape.length === 1 ? 1 : shape[0];
      const cols = shape[shape.length - 1];
      const data = dt === 'f32' ? new Uint8Array(f.buffer, f.byteOffset, f.byteLength).slice() : encodeTensor(f, rows, cols, dt);
      log(`${name} [${shape}] -> ${dt}`);
      return { name, dtype: dt, shape, data };
    };
    return await writeDflashShards(
      outDir,
      config,
      async (id) => {
        const ns = names.filter((n) => dflashShardOf(n).id === id);
        const out: WeightTensor[] = [];
        for (const n of ns) out.push(await load(n));
        return out;
      },
      { modelId: opts.modelId ?? `nanbeige4.3-3b-dflash2-${dtype}`, targetModelId: opts.targetModelId },
    );
  } finally {
    await st.close();
  }
}

/**
 * Node-only, memory-lean loading: tensors are read from the shard files on first access (synchronously, SHA-256 not re-checked)
 * and the previously loaded LAYER shard is released when the next one is touched, so a consumer that walks the layers in order
 * (the GPU uploader) never holds more than one layer on the host. The aux and codebook shards stay once loaded.
 */
export function loadDflashLazy(dir: string, manifest: DflashManifest): DflashWeights {
  const fs = (process as unknown as { getBuiltinModule(n: string): typeof import('node:fs') }).getBuiltinModule('node:fs');
  const nodePath = (process as unknown as { getBuiltinModule(n: string): typeof import('node:path') }).getBuiltinModule('node:path');
  const owner = new Map<string, DflashManifestShard>();
  for (const s of manifest.shards) for (const t of s.tensors) owner.set(t.name, s);
  let layerShard: string | null = null;
  const loaded = new Set<string>();
  class Lazy extends Map<string, WeightTensor> {
    override get(name: string): WeightTensor | undefined {
      const have = super.get(name);
      if (have) return have;
      const s = owner.get(name);
      if (!s) return undefined;
      if (s.id.startsWith('layer.') && layerShard !== s.id) {
        if (layerShard) {
          for (const t of manifest.shards.find((x) => x.id === layerShard)!.tensors) this.delete(t.name);
          loaded.delete(layerShard);
        }
        layerShard = s.id;
      }
      if (!loaded.has(s.id)) {
        loaded.add(s.id);
        const data = new Uint8Array(fs.readFileSync(nodePath.join(dir, s.file)));
        for (const t of s.tensors) this.set(t.name, { name: t.name, dtype: t.dtype, shape: [...t.shape], data: data.subarray(t.offset, t.offset + t.bytes) });
      }
      return super.get(name);
    }
  }
  return { config: manifest.config, tensors: new Lazy() };
}
