/**
 * DFlash2 drafter (Nanbeige/Nanbeige4.3-3B-Dflash2, "DFlash 2: Keep drafting parallel", inco.ai, Aug 2026) as a DraftProposer.
 *
 * SPEC (derived from the checkpoint's config.json / tensor list and the reference implementations in vLLM
 * vllm/model_executor/models/qwen3_dflash{,2}.py + v1/worker/gpu/spec_decode/dflash{,2}/ and the HF DFlash recipe; the HF repo
 * itself ships no modeling code, only config.json + model.safetensors):
 *
 *  - Block diffusion drafter: ONE forward drafts a block. blockSize = 8 query rows = 1 anchor + 7 draft rows. The anchor row is
 *    embed(last committed token, the one the target has not consumed yet) at position p (= number of tokens the target has fed);
 *    rows 1..7 are embed(mask_token_id = 166143) at positions p+1..p+7. Row j (1..7) predicts the token at position p+j directly
 *    (no shift, no autoregression inside the block).
 *  - Embeddings and lm_head are the TARGET's (the checkpoint has neither; draft vocab == target vocab == 166144). The drafter's
 *    final `norm` is applied to the block output, then the target lm_head gives the unary logits (no target final norm).
 *  - Target features: the residual-stream OUTPUT of logical (unrolled, 44 for the 22x2 looped model) layers target_layer_ids =
 *    [1, 10, 22, 32, 40] (vLLM captures the input of layer id+1 = the output of layer id; layer ids never coincide with a loop
 *    end, so no loop norm is involved), concatenated per position -> 5*3072 = 15360 features. Every committed position that the
 *    target has consumed contributes one context row: ctx = hidden_norm(fc(features)), fc is [3072, 15360].
 *  - 5 Qwen3-style decoder layers (hidden 3072, 48 heads / 8 kv heads x 128, I = 10752, q_norm/k_norm per head, neox RoPE
 *    theta 1.2e8), pre-norm residual stream. Attention is NON-causal over [context rows ; the 8 block rows]: context K/V are
 *    projected from ctx (the same ctx for every layer, no per-layer input norm) with k_norm + RoPE at absolute positions; block
 *    K/V come from the layer's own (conv'd) input. Mask rows and the anchor all see the whole block.
 *  - DFlash2 additions per layer: a two-tap dynamic depthwise convolution before and after both the attention and the MLP
 *    sublayer. conv(x)[r] = k0 * x[r] + k1 * x[r-1] (the tap only exists for block positions >= 1; position 0 = anchor has no
 *    predecessor), k_tap = base_kernel[side][tap] + delta[r][side][tap][channel / 16] where delta = kernel_projection(h) with h =
 *    the post-input_layernorm (resp. post_attention_layernorm) activations: the pre-sublayer conv uses side 0 on h and the
 *    post-sublayer conv uses side 1 on the sublayer output, both with the SAME delta computed once from h.
 *    layer: x += convPost(attn(convPre(norm1(x)))); x += convPost(mlp(convPre(norm2(x)))); out = norm(x).
 *  - Candidate selector (low-rank bilinear path scorer, 2M params + two [166144, 256] codebooks): per draft row j take the top-16
 *    candidates of lm_head(out_j) with their logits U_j. hid_j = hidden_projection(out_j) [256]. Edge score between candidate a
 *    of row j-1 (the anchor token for j = 1) and candidate b of row j: S_j(a,b) = U_j(b) + sum_r pred[a,r] * hid_j[r] * succ[b,r].
 *    Greedy walk: start at the anchor, at each row take argmax_b S_j(prev, b). The 7 chosen tokens are the drafts.
 *  - Decoding loop (vLLM speculator): verify [cur, d1..d7] with the target in one batched forward (greedy: accept the longest
 *    matching prefix, then the target's own next token); the accepted rows' features become context rows; the rejected rows are
 *    dropped; the new anchor is the target's emitted token. Lossless (the target decides every token).
 *
 * Here: DflashDrafter.observe() receives the captured features of every target forward, propose() flushes them into the
 * backbone's per-layer K/V cache (src/cpu/dflash.ts reference, src/gpu/dflash.ts WebGPU), runs the block, scores candidates
 * on the host and walks greedily. Split-Privacy: the five captured layers must be run by the asking device (they are deep
 * activations of the whole sequence); with the layers on remote stages drafting is simply unavailable (see
 * Pipeline.generate), nothing extra is sent anywhere.
 */
import { embedTokens } from '../core/embed.js';
import type { HeadExecutor } from '../core/executor.js';
import { TensorNames } from '../model/config.js';
import { DflashNames, dflashTensor, type DflashConfig, type DflashWeights } from '../model/dflash.js';
import { decodeRowInto, decodeTensor, rowBytes } from '../model/quant.js';
import { lmHeadTensor, type ModelWeights, type WeightTensor } from '../model/weights.js';
import { rmsnorm } from '../cpu/kernels.js';
import type { DflashBackbone } from '../cpu/dflash.js';
import { createHeadExecutor, type ComputeBackend } from './backend.js';
import type { DraftContext, DraftProposer } from './draft.js';

/** Top-k indices of row[0..n) by value, descending (ties: lower index first). */
export function topKDesc(row: Float32Array, k: number): { ids: Int32Array; vals: Float32Array } {
  const ids = new Int32Array(k).fill(-1);
  const vals = new Float32Array(k).fill(-Infinity);
  let n = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    if (n === k && v <= vals[k - 1]) continue;
    let j = n < k ? n : k - 1;
    while (j > 0 && v > vals[j - 1]) {
      vals[j] = vals[j - 1];
      ids[j] = ids[j - 1];
      j--;
    }
    vals[j] = v;
    ids[j] = i;
    if (n < k) n++;
  }
  return { ids, vals };
}

/** Greedy walk of the candidate selector over `steps` rows (see the spec above). */
export class DflashSelector {
  private readonly proj: Float32Array;
  private readonly pred: WeightTensor;
  private readonly succ: WeightTensor;
  private readonly normW: Float32Array;
  private readonly rank: number;

  constructor(private readonly c: DflashConfig, w: DflashWeights) {
    this.rank = c.selectorRank;
    const p = dflashTensor(w, DflashNames.selProj);
    this.proj = decodeTensor(p.data, p.dtype, p.shape);
    this.pred = dflashTensor(w, DflashNames.selPred);
    this.succ = dflashTensor(w, DflashNames.selSucc);
    const n = dflashTensor(w, DflashNames.norm);
    this.normW = decodeTensor(n.data, n.dtype, n.shape);
  }

  /** drafter final norm weights (also the head's final_norm) */
  get finalNorm(): Float32Array {
    return this.normW;
  }

  private row(t: WeightTensor, id: number, dst: Float32Array): void {
    decodeRowInto(t.data, t.dtype, this.rank, id * rowBytes(t.dtype, this.rank), dst, 0);
  }

  /**
   * @param hidden block output rows 1..steps BEFORE the final norm [steps, H]
   * @param logits lm_head(norm(hidden)) [steps, V]
   * @param anchor token id of the anchor row
   */
  walk(hidden: Float32Array, logits: Float32Array, steps: number, anchor: number): number[] {
    const c = this.c;
    const H = c.hiddenSize;
    const V = c.vocabSize;
    const K = c.selectorTopK;
    const R = this.rank;
    const normed = rmsnorm(hidden, steps, H, this.normW, c.rmsNormEps);
    const out: number[] = [];
    const pr = new Float32Array(R);
    const sc = new Float32Array(R);
    const hid = new Float32Array(R);
    let prevTok = anchor;
    for (let j = 0; j < steps; j++) {
      const { ids, vals } = topKDesc(logits.subarray(j * V, (j + 1) * V), K);
      for (let r = 0; r < R; r++) {
        let s = 0;
        for (let i = 0; i < H; i++) s += this.proj[r * H + i] * normed[j * H + i];
        hid[r] = s;
      }
      this.row(this.pred, prevTok, pr);
      for (let r = 0; r < R; r++) pr[r] *= hid[r];
      let best = -1;
      let bestScore = -Infinity;
      for (let b = 0; b < K; b++) {
        if (ids[b] < 0) continue;
        this.row(this.succ, ids[b], sc);
        let e = 0;
        for (let r = 0; r < R; r++) e += pr[r] * sc[r];
        const score = vals[b] + e;
        if (score > bestScore) {
          bestScore = score;
          best = b;
        }
      }
      prevTok = ids[best];
      out.push(prevTok);
    }
    return out;
  }
}

export interface DflashDrafterOptions {
  drafter: DflashWeights;
  /** target weights held by this device: embed and lm_head are shared with the drafter */
  target: ModelWeights;
  backbone: DflashBackbone;
  /** HeadExecutor over (drafter norm, target lm_head), see createDflashHead */
  head: HeadExecutor;
}

/** Head executor computing lm_head(rmsnorm(x) * drafterNorm): the target's lm_head under the drafter's final norm. */
export async function createDflashHead(backend: ComputeBackend, target: ModelWeights, drafter: DflashWeights): Promise<HeadExecutor> {
  const nt = dflashTensor(drafter, DflashNames.norm);
  const norm: WeightTensor = { name: TensorNames.finalNorm, dtype: 'f32', shape: nt.shape, data: nt.data };
  const lm = lmHeadTensor(target);
  const tensors = new Map<string, WeightTensor>([
    [TensorNames.finalNorm, norm],
    [TensorNames.lmHead, { ...lm, name: TensorNames.lmHead }],
  ]);
  return createHeadExecutor(backend, { config: { ...target.config, tieWordEmbeddings: false }, tensors });
}

export class DflashDrafter implements DraftProposer {
  readonly name = 'dflash2';
  /** logical target layers whose outputs observe() expects (in this order) */
  readonly captureLayers: readonly number[];
  private readonly c: DflashConfig;
  private readonly selector: DflashSelector;
  private readonly backbone: DflashBackbone;
  private readonly head: HeadExecutor;
  private readonly target: ModelWeights;
  private pending: { pos0: number; n: number; feats: Float32Array }[] = [];
  /** diagnostics */
  draftCalls = 0;
  draftMs = 0;

  constructor(o: DflashDrafterOptions) {
    this.c = o.drafter.config;
    this.captureLayers = this.c.targetLayerIds;
    this.selector = new DflashSelector(this.c, o.drafter);
    this.backbone = o.backbone;
    this.head = o.head;
    this.target = o.target;
    if (o.target.config.vocabSize !== this.c.vocabSize) throw new Error(`dflash: drafter vocab ${this.c.vocabSize} != target vocab ${o.target.config.vocabSize}`);
    if (o.target.config.hiddenSize !== this.c.hiddenSize) throw new Error('dflash: drafter / target hidden size differ');
    if (o.target.config.numLayers !== this.c.numTargetLayers) throw new Error(`dflash: drafter expects ${this.c.numTargetLayers} target layers, model has ${o.target.config.numLayers}`);
  }

  get maxDrafts(): number {
    return this.c.blockSize - 1;
  }

  /** Features of target positions pos0 .. pos0+n-1 ([n, nLayers*H], layer order = captureLayers). Positions >= pos0 are replaced. */
  observe(pos0: number, n: number, feats: Float32Array): void {
    // a later observation of the same positions supersedes earlier pending ones
    this.pending = this.pending.filter((p) => p.pos0 + p.n <= pos0).concat([{ pos0, n, feats }]);
  }

  private async flush(): Promise<void> {
    const q = this.pending;
    this.pending = [];
    for (const p of q) await this.backbone.appendContext(p.feats, p.n, p.pos0);
  }

  async propose(ctx: DraftContext, k: number): Promise<number[]> {
    if (k <= 0) return [];
    const t0 = performance.now();
    const c = this.c;
    const p = ctx.tokens.length - 1; // anchor position = rows the target has consumed
    await this.flush();
    if (this.backbone.length < p) return []; // features missing (e.g. just after a recovery): nothing to draft from
    if (this.backbone.length > p) await this.backbone.appendContext(new Float32Array(0), 0, p);
    if (p + c.blockSize > this.backbone.maxSeq) return [];
    const B = c.blockSize;
    const H = c.hiddenSize;
    const ids = new Array<number>(B).fill(c.maskTokenId);
    ids[0] = ctx.tokens[p];
    const emb = embedTokens(this.target, ids);
    if (c.inputEmbeddingScale !== 1) for (let i = 0; i < emb.length; i++) emb[i] *= c.inputEmbeddingScale;
    const x = await this.backbone.block(emb);
    const steps = B - 1;
    const rows = x.subarray(H);
    const logits = await this.head.logits(rows, steps);
    const drafts = this.selector.walk(rows, logits, steps, ids[0]);
    this.draftCalls++;
    this.draftMs += performance.now() - t0;
    return drafts.slice(0, k);
  }

  reset(): void {
    this.pending = [];
    // appendContext with pos0 = 0 empties the cache
    void this.backbone.appendContext(new Float32Array(0), 0, 0);
  }

  dispose(): void {
    this.backbone.dispose();
    this.head.dispose();
  }
}

/** Build a drafter on the CPU reference or WebGPU. */
export async function createDflashDrafter(backend: ComputeBackend, drafter: DflashWeights, target: ModelWeights, maxSeq: number): Promise<DflashDrafter> {
  let backbone: DflashBackbone;
  if (backend === 'cpu') {
    const { CpuDflashBackbone } = await import('../cpu/dflash.js');
    backbone = new CpuDflashBackbone(drafter, maxSeq);
  } else {
    const { getGpuContext } = await import('../gpu/device.js');
    const { GpuDflashBackbone } = await import('../gpu/dflash.js');
    backbone = await GpuDflashBackbone.create(await getGpuContext(), drafter, maxSeq);
  }
  const head = await createDflashHead(backend, target, drafter);
  return new DflashDrafter({ drafter, target, backbone, head });
}
