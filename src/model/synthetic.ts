/**
 * Deterministic synthetic Qwen3-architecture models (real weights, real math — just random values).
 * Used to test every backend and the distributed pipeline without a downloaded checkpoint.
 *
 * Weight scales are chosen so the forward pass behaves like a trained model in the ways that
 * matter for testing: logits are peaked (greedy decoding is stable, no near-ties by construction
 * of random init), and the residual stream carries a few large "outlier" channels like real LLMs,
 * which exercises the activation codec's outlier path.
 */
import { deltaNetConvDim, hasLoopNorm, isMoeLayer, layerKind, layerTensorNames, numPhysicalLayers, TensorNames, validateConfig, type ModelConfig, type WeightDType } from './config.js';
import { encodeTensor } from './quant.js';
import type { ModelWeights, WeightTensor } from './weights.js';

/** xorshift128+ -> uniform [0,1); Box-Muller normals. Deterministic across platforms. */
export class Rng {
  private s0: bigint;
  private s1: bigint;
  private spare: number | null = null;
  constructor(seed: number) {
    let z = BigInt(seed >>> 0) * 0x9e3779b97f4a7c15n + 0x632be59bd9b4e019n;
    const mix = () => {
      z = (z + 0x9e3779b97f4a7c15n) & 0xffffffffffffffffn;
      let x = z;
      x = ((x ^ (x >> 30n)) * 0xbf58476d1ce4e5b9n) & 0xffffffffffffffffn;
      x = ((x ^ (x >> 27n)) * 0x94d049bb133111ebn) & 0xffffffffffffffffn;
      return x ^ (x >> 31n);
    };
    this.s0 = mix();
    this.s1 = mix();
  }
  /** 53-bit uniform in [0, 1). */
  next(): number {
    let s1 = this.s0;
    const s0 = this.s1;
    this.s0 = s0;
    s1 = (s1 ^ (s1 << 23n)) & 0xffffffffffffffffn;
    this.s1 = s1 ^ s0 ^ (s1 >> 17n) ^ (s0 >> 26n);
    return Number(((this.s1 + s0) & 0xffffffffffffffffn) >> 11n) / 2 ** 53;
  }
  normal(): number {
    if (this.spare !== null) {
      const s = this.spare;
      this.spare = null;
      return s;
    }
    let u = 0;
    while (u === 0) u = this.next();
    const v = this.next();
    const r = Math.sqrt(-2 * Math.log(u));
    this.spare = r * Math.sin(2 * Math.PI * v);
    return r * Math.cos(2 * Math.PI * v);
  }
}

/**
 * Config overrides of the synthetic architectures (pass as `preset`, or spread into `config`). They use an untied LM head:
 * with the tied embedding of the default model the residual stream (dominated by the current token's embedding) makes greedy
 * decoding repeat the last token forever.
 */
export const SYNTHETIC_PRESETS = {
  /** 6 layers, every FFN a 8-expert top-2 MoE with a gated shared expert, normalized top-k probabilities */
  moe: {
    tieWordEmbeddings: false,
    moe: { numExperts: 8, numExpertsPerTok: 2, expertIntermediateSize: 128, sharedExpertIntermediateSize: 128, sharedExpertGate: true, normTopkProb: true },
  },
  /** 4 layers: Gated DeltaNet x3 + full attention (dense FFN), nK=2 nV=4 dK=32 dV=64 conv 4 */
  hybrid: {
    tieWordEmbeddings: false,
    numLayers: 4,
    layerTypes: ['gated_delta_net', 'gated_delta_net', 'gated_delta_net', 'full_attention'],
    deltaNet: { numKHeads: 2, numVHeads: 4, headKDim: 32, headVDim: 64, convKernel: 4 },
  },
  /** hybrid + MoE FFN on every layer, full attention with the sigmoid output gate */
  hybridMoe: {
    tieWordEmbeddings: false,
    numLayers: 4,
    layerTypes: ['gated_delta_net', 'gated_delta_net', 'gated_delta_net', 'full_attention'],
    deltaNet: { numKHeads: 2, numVHeads: 4, headKDim: 32, headVDim: 64, convKernel: 4 },
    moe: { numExperts: 8, numExpertsPerTok: 2, expertIntermediateSize: 128, sharedExpertIntermediateSize: 128, sharedExpertGate: true, normTopkProb: true },
    attnOutputGate: true,
  },
  /**
   * Looped transformer (Nanbeige4.3 shape): 3 physical layers run twice = 6 logical layers, untied head, no QK-norm,
   * final norm applied between the loops (loop_norm tensor). Hidden 128 / 4 heads / 2 kv heads / head 32 keep it tiny.
   */
  looped: {
    tieWordEmbeddings: false,
    qkNorm: false,
    numLayers: 6,
    hiddenSize: 128,
    intermediateSize: 320,
    numHeads: 4,
    numKvHeads: 2,
    headDim: 32,
    loop: { numLoops: 2, physicalLayers: 3, normBetweenLoops: true },
  },
} as const satisfies Record<string, Partial<ModelConfig>>;

export interface SyntheticOptions {
  /** start from one of SYNTHETIC_PRESETS (explicit `config` fields still win) */
  preset?: keyof typeof SYNTHETIC_PRESETS;
  seed?: number;
  /** dtype of every matrix (embedding / lm_head included). */
  dtype?: WeightDType;
  /** dtype of the embedding (and tied LM head); defaults to `dtype`. */
  embedDtype?: WeightDType;
  config?: Partial<ModelConfig>;
}

export const SYNTHETIC_DEFAULT: ModelConfig = {
  arch: 'synthetic',
  vocabSize: 512,
  hiddenSize: 256,
  intermediateSize: 640,
  numLayers: 6,
  numHeads: 4,
  numKvHeads: 2,
  headDim: 64,
  rmsNormEps: 1e-6,
  ropeTheta: 1_000_000,
  ropeStyle: 'neox',
  qkNorm: true,
  tieWordEmbeddings: true,
  maxPositionEmbeddings: 4096,
  bosTokenId: undefined,
  eosTokenIds: [1],
};

/** logit scale knob (see the final norm below) */
export const FINAL_NORM_SCALE = 0.15;

function randn(rng: Rng, n: number, std: number): Float32Array {
  const a = new Float32Array(n);
  for (let i = 0; i < n; i++) a[i] = rng.normal() * std;
  return a;
}

function tensor(name: string, values: Float32Array, shape: number[], dtype: WeightDType): WeightTensor {
  const rows = shape.length === 1 ? 1 : shape[0];
  const cols = shape[shape.length - 1];
  return { name, dtype, shape, data: encodeTensor(values, rows, cols, dtype) };
}

export function syntheticModel(opts: SyntheticOptions = {}): ModelWeights {
  const preset: Partial<ModelConfig> = opts.preset ? (structuredClone(SYNTHETIC_PRESETS[opts.preset]) as Partial<ModelConfig>) : {};
  const cfg: ModelConfig = { ...SYNTHETIC_DEFAULT, ...preset, ...opts.config };
  validateConfig(cfg);
  const dtype = opts.dtype ?? 'f32';
  const embedDtype = opts.embedDtype ?? dtype;
  const rng = new Rng(opts.seed ?? 1234);
  const H = cfg.hiddenSize;
  const I = cfg.intermediateSize;
  const qd = cfg.numHeads * cfg.headDim;
  const kvd = cfg.numKvHeads * cfg.headDim;
  const tensors = new Map<string, WeightTensor>();
  const add = (t: WeightTensor) => tensors.set(t.name, t);

  // Embedding with a few outlier channels (like the massive activations of real LLMs).
  const emb = randn(rng, cfg.vocabSize * H, 1.0);
  const outlierCh = [3 % H, 77 % H, (H - 5 + H) % H];
  for (let v = 0; v < cfg.vocabSize; v++) for (const c of outlierCh) emb[v * H + c] = 40 + 10 * rng.normal();
  add(tensor(TensorNames.embed, emb, [cfg.vocabSize, H], embedDtype));

  const norm = (n: number, base: number, jitter: number) => {
    const a = new Float32Array(n);
    for (let i = 0; i < n; i++) a[i] = base + jitter * rng.normal();
    return a;
  };

  for (let i = 0; i < numPhysicalLayers(cfg); i++) {
    add(tensor(TensorNames.attnNorm(i), norm(H, 1, 0.1), [H], 'f32'));
    if (layerKind(cfg, i) === 'gated_delta_net') {
      const d = cfg.deltaNet!;
      const cd = deltaNetConvDim(d);
      const vd = d.numVHeads * d.headVDim;
      add(tensor(TensorNames.dnQkv(i), randn(rng, cd * H, 1 / Math.sqrt(H)), [cd, H], dtype));
      add(tensor(TensorNames.dnZ(i), randn(rng, vd * H, 1 / Math.sqrt(H)), [vd, H], dtype));
      add(tensor(TensorNames.dnB(i), randn(rng, d.numVHeads * H, 1 / Math.sqrt(H)), [d.numVHeads, H], dtype));
      add(tensor(TensorNames.dnA(i), randn(rng, d.numVHeads * H, 1 / Math.sqrt(H)), [d.numVHeads, H], dtype));
      add(tensor(TensorNames.dnConv(i), randn(rng, cd * d.convKernel, 0.5), [cd, d.convKernel], 'f32'));
      // decay exp(g) with g = -exp(a_log) * softplus(a + dt_bias): exp(a_log) in [0.05, 0.5] -> memory of ~3-30 tokens
      const aLog = new Float32Array(d.numVHeads).map(() => Math.log(0.05 + 0.45 * rng.next()));
      add(tensor(TensorNames.dnALog(i), aLog, [d.numVHeads], 'f32'));
      add(tensor(TensorNames.dnDtBias(i), randn(rng, d.numVHeads, 0.2), [d.numVHeads], 'f32'));
      add(tensor(TensorNames.dnNorm(i), norm(d.headVDim, 1, 0.1), [d.headVDim], 'f32'));
      add(tensor(TensorNames.dnOut(i), randn(rng, H * vd, 0.5 / Math.sqrt(vd)), [H, vd], dtype));
    } else {
      add(tensor(TensorNames.q(i), randn(rng, qd * H, 1 / Math.sqrt(H)), [qd, H], dtype));
      add(tensor(TensorNames.k(i), randn(rng, kvd * H, 1 / Math.sqrt(H)), [kvd, H], dtype));
      add(tensor(TensorNames.v(i), randn(rng, kvd * H, 1 / Math.sqrt(H)), [kvd, H], dtype));
      add(tensor(TensorNames.o(i), randn(rng, H * qd, 0.5 / Math.sqrt(qd)), [H, qd], dtype));
      if (cfg.qkNorm) {
        add(tensor(TensorNames.qNorm(i), norm(cfg.headDim, 1, 0.2), [cfg.headDim], 'f32'));
        add(tensor(TensorNames.kNorm(i), norm(cfg.headDim, 1, 0.2), [cfg.headDim], 'f32'));
      }
      if (cfg.attnOutputGate) add(tensor(TensorNames.qGate(i), randn(rng, qd * H, 1 / Math.sqrt(H)), [qd, H], dtype));
    }
    add(tensor(TensorNames.ffnNorm(i), norm(H, 1, 0.1), [H], 'f32'));
    if (isMoeLayer(cfg, i)) {
      const m = cfg.moe!;
      const Ie = m.expertIntermediateSize;
      const Is = m.sharedExpertIntermediateSize;
      // router std 2/sqrt(H): logits of std ~2 -> a clearly non-uniform top-k choice
      add(tensor(TensorNames.router(i), randn(rng, m.numExperts * H, 2 / Math.sqrt(H)), [m.numExperts, H], dtype));
      add(tensor(TensorNames.expGate(i), randn(rng, m.numExperts * Ie * H, 1 / Math.sqrt(H)), [m.numExperts * Ie, H], dtype));
      add(tensor(TensorNames.expUp(i), randn(rng, m.numExperts * Ie * H, 1 / Math.sqrt(H)), [m.numExperts * Ie, H], dtype));
      add(tensor(TensorNames.expDown(i), randn(rng, m.numExperts * H * Ie, 0.5 / Math.sqrt(Ie)), [m.numExperts * H, Ie], dtype));
      if (Is > 0) {
        add(tensor(TensorNames.shGate(i), randn(rng, Is * H, 1 / Math.sqrt(H)), [Is, H], dtype));
        add(tensor(TensorNames.shUp(i), randn(rng, Is * H, 1 / Math.sqrt(H)), [Is, H], dtype));
        add(tensor(TensorNames.shDown(i), randn(rng, H * Is, 0.5 / Math.sqrt(Is)), [H, Is], dtype));
        if (m.sharedExpertGate) add(tensor(TensorNames.shScale(i), randn(rng, H, 1 / Math.sqrt(H)), [H], 'f32'));
      }
    } else {
      add(tensor(TensorNames.gate(i), randn(rng, I * H, 1 / Math.sqrt(H)), [I, H], dtype));
      add(tensor(TensorNames.up(i), randn(rng, I * H, 1 / Math.sqrt(H)), [I, H], dtype));
      add(tensor(TensorNames.down(i), randn(rng, H * I, 0.5 / Math.sqrt(I)), [H, I], dtype));
    }
  }
  // Final norm: like trained LLMs it suppresses the massive residual channels before the LM head
  // (otherwise every logit gets the same huge offset and greedy decoding collapses onto one token),
  // and scales the rest so logits have a realistic spread (sd of a few units, small top1-top2 gaps).
  const fn = norm(H, FINAL_NORM_SCALE, FINAL_NORM_SCALE * 0.1);
  for (const c of outlierCh) fn[c] = 0.001;
  add(tensor(TensorNames.finalNorm, fn, [H], 'f32'));
  // looped models: the final norm is applied after every loop; the loop norm is a copy of it (as in the converted checkpoint)
  if (hasLoopNorm(cfg)) add(tensor(TensorNames.loopNorm(cfg.loop!.physicalLayers - 1), fn, [H], 'f32'));
  if (!cfg.tieWordEmbeddings) add(tensor(TensorNames.lmHead, randn(rng, cfg.vocabSize * H, 1.0), [cfg.vocabSize, H], embedDtype));

  // sanity: everything a full model needs is present
  for (let i = 0; i < numPhysicalLayers(cfg); i++) for (const n of layerTensorNames(cfg, i)) if (!tensors.has(n)) throw new Error(n);
  return { config: cfg, tensors };
}
