/**
 * CPU reference executors (ground truth). Layer math (Qwen3 / Llama decoder block):
 *
 *   h  = rmsnorm(x, attn_norm)
 *   q  = h Wq^T, k = h Wk^T, v = h Wv^T
 *   q, k = per-head rmsnorm(q_norm / k_norm)          (if qkNorm)
 *   q, k = rope(pos)
 *   KV[pos] = f16(k), f16(v)                           (round-to-nearest-even, f32ToF16)
 *   a  = softmax(q K^T / sqrt(hd), causal) V           (K, V read back from the f16 cache for every key,
 *                                                       incl. the current token; GQA: head h uses kv head h / (nH/nKv))
 *   x += a Wo^T
 *   h2 = rmsnorm(x, ffn_norm)
 *   x += (silu(h2 Wg^T) * (h2 Wu^T)) Wd^T
 *
 * Head: logits = rmsnorm(x, final_norm) Wlm^T   (Wlm = embed when tied)
 *
 * Additional layer kinds (formulas in src/model/config.ts header and the task contract, code in kernels.ts):
 *   - full attention with cfg.attnOutputGate: a *= sigmoid(h Wq_gate^T) elementwise before Wo.
 *   - Gated DeltaNet mixer (layerKind 'gated_delta_net'): `deltaNetMixer` — sequential per-token recurrence,
 *     state S [nV,dK,dV] + conv history [K-1,convDim] (f32, independent of the context length).
 *   - MoE FFN (isMoeLayer): `moeFfn` — softmax router, top-k (ties -> lower index), SwiGLU experts, shared expert.
 *   Rollback of DeltaNet layers: after a forward() of <= ROLLBACK_WINDOW tokens the state before every token is kept;
 *   truncate(len) is valid for len = 0, len = length and lastPos0 <= len <= length, else NonRestorableError.
 *
 * Looped models (cfg.loop): logical layer l runs the weights of physical layer l % P with its OWN KV cache; the weights
 * (prepared matrices) of a physical layer are built once per executor and shared by every logical layer using it. After a
 * logical layer where endsLoop(), x = rmsnorm(x, loop_norm) (the final norm applied between loops).
 *
 * The KV cache is f16 bits (Uint16Array [maxSeq, nKv, hd] per layer, 2 bytes/element — same semantics
 * as the WebGPU executor, see src/core/executor.ts). exportKV widens to f32 (exact); importKV rounds with
 * f32ToF16 (exact for exportKV output).
 */
import { endsLoop, isMoeLayer, layerKind, physicalLayer, residualWidth, ropeDimOf, TensorNames, type ModelConfig } from '../model/config.js';
import { ngramEmbeddings, type NgramTable } from '../model/ngram.js';
import { hyperInject, hyperMix, pleApply, type CpuHyper, type CpuPle } from './hyper.js';
import { ropeTable, type RopeTable } from '../model/rope.js';
import { checkLayers, f32Vector, getTensor, lmHeadTensor, type ModelWeights, type WeightTensor } from '../model/weights.js';
import { NonRestorableError, ROLLBACK_WINDOW, type CapturedLayers, type HeadExecutor, type KvSnapshot, type LayerExecutor, type LayerRange } from '../core/executor.js';
import {
  addInPlace,
  attention,
  deltaNetMixer,
  deltaNetStateLen,
  fromF16Bits,
  matmul,
  moeFfn,
  prepareMatrix,
  rmsnorm,
  rope,
  sigmoid,
  siluMul,
  sliceRows,
  toF16Bits,
  type CpuDeltaNet,
  type CpuMatrix,
  type CpuMoe,
} from './kernels.js';

interface CpuLayer {
  /** pre-norms (absent with hyper-connections, which mix the residual copies instead) */
  attnNorm?: Float32Array;
  ffnNorm?: Float32Array;
  hcAttn?: CpuHyper;
  hcFfn?: CpuHyper;
  ple?: CpuPle;
  qNorm?: Float32Array;
  kNorm?: Float32Array;
  // full attention (absent on DeltaNet layers)
  q?: CpuMatrix;
  k?: CpuMatrix;
  v?: CpuMatrix;
  o?: CpuMatrix;
  qGate?: CpuMatrix;
  // dense FFN (absent on MoE layers)
  gate?: CpuMatrix;
  up?: CpuMatrix;
  down?: CpuMatrix;
  moe?: CpuMoe;
  dn?: CpuDeltaNet;
  /** looped models: final-norm copy applied to the residual stream after this logical layer (last block of a non-final loop) */
  loopNorm?: Float32Array;
  /** f16 bits [maxSeq, nKv, hd] (empty on DeltaNet layers) */
  kCache: Uint16Array;
  vCache: Uint16Array;
  /** DeltaNet recurrent state (S then conv history) and the per-token snapshots of the rollback window */
  state?: Float32Array;
  snaps?: Float32Array[];
}

function prepareMoe(w: ModelWeights, i: number): CpuMoe {
  const c = w.config;
  const m = c.moe!;
  const n = TensorNames;
  const eg = prepareMatrix(getTensor(w, n.expGate(i)));
  const eu = prepareMatrix(getTensor(w, n.expUp(i)));
  const ed = prepareMatrix(getTensor(w, n.expDown(i)));
  const Ie = m.expertIntermediateSize;
  const H = c.hiddenSize;
  const E = m.numExperts;
  const idx = Array.from({ length: E }, (_, e) => e);
  const out: CpuMoe = {
    router: prepareMatrix(getTensor(w, n.router(i))),
    gate: idx.map((e) => sliceRows(eg, e * Ie, Ie)),
    up: idx.map((e) => sliceRows(eu, e * Ie, Ie)),
    down: idx.map((e) => sliceRows(ed, e * H, H)),
    topK: m.numExpertsPerTok,
    normTopk: m.normTopkProb,
  };
  if (m.sharedExpertIntermediateSize > 0) {
    out.shGate = prepareMatrix(getTensor(w, n.shGate(i)));
    out.shUp = prepareMatrix(getTensor(w, n.shUp(i)));
    out.shDown = prepareMatrix(getTensor(w, n.shDown(i)));
    if (m.sharedExpertGate) out.shScale = f32Vector(getTensor(w, n.shScale(i)));
  }
  return out;
}

function prepareDeltaNet(w: ModelWeights, i: number): CpuDeltaNet {
  const d = w.config.deltaNet!;
  const n = TensorNames;
  return {
    qkv: prepareMatrix(getTensor(w, n.dnQkv(i))),
    z: prepareMatrix(getTensor(w, n.dnZ(i))),
    b: prepareMatrix(getTensor(w, n.dnB(i))),
    a: prepareMatrix(getTensor(w, n.dnA(i))),
    out: prepareMatrix(getTensor(w, n.dnOut(i))),
    conv: f32Vector(getTensor(w, n.dnConv(i))),
    aLog: f32Vector(getTensor(w, n.dnALog(i))),
    dtBias: f32Vector(getTensor(w, n.dnDtBias(i))),
    norm: f32Vector(getTensor(w, n.dnNorm(i))),
    nK: d.numKHeads,
    nV: d.numVHeads,
    dK: d.headKDim,
    dV: d.headVDim,
    K: d.convKernel,
    eps: w.config.rmsNormEps,
    gateAct: d.gateAct,
  };
}

function prepareHyper(w: ModelWeights, i: number, b: 'attn' | 'ffn'): CpuHyper {
  const n = TensorNames;
  return {
    norm: f32Vector(getTensor(w, n.hcNorm(i, b))),
    down: prepareMatrix(getTensor(w, n.hcDown(i, b))),
    up: prepareMatrix(getTensor(w, n.hcUp(i, b))),
    inject: f32Vector(getTensor(w, n.hcInject(i, b))),
  };
}

function preparePle(w: ModelWeights, i: number): CpuPle {
  const n = TensorNames;
  const p = w.config.ple!;
  return {
    key: prepareMatrix(getTensor(w, n.pleKey(i))),
    value: prepareMatrix(getTensor(w, n.pleValue(i))),
    normKey: f32Vector(getTensor(w, n.pleNormKey(i))),
    normQuery: f32Vector(getTensor(w, n.pleNormQuery(i))),
    normConv: f32Vector(getTensor(w, n.pleNormConv(i))),
    conv: f32Vector(getTensor(w, n.pleConv(i))),
    K: p.convKernel,
    dil: p.ngramSize,
  };
}

/** a macrotask boundary (setImmediate in Node, a MessageChannel message in browsers: no 4 ms clamping) */
function yieldToEventLoop(): Promise<void> {
  const g = globalThis as { setImmediate?: (f: () => void) => void };
  if (g.setImmediate) return new Promise((r) => g.setImmediate!(r));
  return new Promise((r) => {
    const ch = new MessageChannel();
    ch.port1.onmessage = () => {
      ch.port1.close();
      r();
    };
    ch.port2.postMessage(0);
  });
}

/**
 * Prepared (scales etc.) matrix of a tensor, built once per tensor object: executors of one stage over the same weights
 * (a CompositeExecutor after a range expansion; looped models whose parts use the same physical layer) share it.
 * The weight bytes themselves are never copied (views of the shard buffer).
 */
const matrixCache = new WeakMap<WeightTensor, ReturnType<typeof prepareMatrix>>();
function sharedMatrix(t: WeightTensor): ReturnType<typeof prepareMatrix> {
  let m = matrixCache.get(t);
  if (!m) matrixCache.set(t, (m = prepareMatrix(t)));
  return m;
}

export class CpuLayerExecutor implements LayerExecutor {
  readonly range: LayerRange;
  readonly maxSeq: number;
  private len = 0;
  private readonly cfg: ModelConfig;
  private readonly layers: CpuLayer[] = [];
  private readonly rope: RopeTable;
  private hasDn = false;
  /** rollback window of the DeltaNet states: snaps[k] holds the state at position snapPos0 + k, k < snapN */
  private snapPos0 = 0;
  private snapN = 0;
  /** n-gram layer: table, token ids per position (valid below idsLen) and the conv input history */
  private ngram?: NgramTable;
  private ids?: Int32Array;
  private idsLen = 0;
  private pleHist?: Float32Array;

  constructor(w: ModelWeights, range: LayerRange, maxSeq: number) {
    this.cfg = w.config;
    this.range = { ...range };
    this.maxSeq = maxSeq;
    checkLayers(w, range.start, range.end);
    const c = this.cfg;
    const kvSize = maxSeq * c.numKvHeads * c.headDim;
    const n = TensorNames;
    // looped models: the prepared weights of a physical layer are shared by all its logical layers (KV caches are not)
    const physical = new Map<number, CpuLayer>();
    for (let li = range.start; li < range.end; li++) {
      const i = physicalLayer(c, li);
      const shared = physical.get(i);
      if (shared) {
        const L: CpuLayer = { ...shared, kCache: new Uint16Array(kvSize), vCache: new Uint16Array(kvSize) };
        if (endsLoop(c, li)) L.loopNorm = f32Vector(getTensor(w, n.loopNorm(i)));
        else delete L.loopNorm;
        this.layers.push(L);
        continue;
      }
      const L: CpuLayer = c.hyper
        ? { hcAttn: prepareHyper(w, i, 'attn'), hcFfn: prepareHyper(w, i, 'ffn'), kCache: new Uint16Array(0), vCache: new Uint16Array(0) }
        : {
            attnNorm: f32Vector(getTensor(w, n.attnNorm(i))),
            ffnNorm: f32Vector(getTensor(w, n.ffnNorm(i))),
            kCache: new Uint16Array(0),
            vCache: new Uint16Array(0),
          };
      if (c.ple && c.ple.layer === i) {
        if (!w.ngram) throw new Error(`layer ${i} needs the n-gram embedding table (package ngram)`);
        L.ple = preparePle(w, i);
        this.ngram = w.ngram;
        this.ids = new Int32Array(maxSeq);
        this.pleHist = new Float32Array(maxSeq * residualWidth(c));
      }
      if (layerKind(c, i) === 'gated_delta_net') {
        L.dn = prepareDeltaNet(w, i);
        L.state = new Float32Array(deltaNetStateLen(L.dn));
        this.hasDn = true;
      } else {
        if (c.qkNorm) {
          L.qNorm = f32Vector(getTensor(w, n.qNorm(i)));
          L.kNorm = f32Vector(getTensor(w, n.kNorm(i)));
        }
        L.q = sharedMatrix(getTensor(w, n.q(i)));
        L.k = sharedMatrix(getTensor(w, n.k(i)));
        L.v = sharedMatrix(getTensor(w, n.v(i)));
        L.o = sharedMatrix(getTensor(w, n.o(i)));
        if (c.attnOutputGate) L.qGate = sharedMatrix(getTensor(w, n.qGate(i)));
        L.kCache = new Uint16Array(kvSize);
        L.vCache = new Uint16Array(kvSize);
      }
      if (isMoeLayer(c, i)) L.moe = prepareMoe(w, i);
      else {
        L.gate = sharedMatrix(getTensor(w, n.gate(i)));
        L.up = sharedMatrix(getTensor(w, n.up(i)));
        L.down = sharedMatrix(getTensor(w, n.down(i)));
      }
      if (endsLoop(c, li)) L.loopNorm = f32Vector(getTensor(w, n.loopNorm(i)));
      if (c.loop) physical.set(i, L);
      this.layers.push(L);
    }
    this.rope = ropeTable(c.ropeTheta, ropeDimOf(c), maxSeq);
  }

  get length(): number {
    return this.len;
  }

  get setTokenIds(): ((ids: ArrayLike<number>, pos0: number) => void) | undefined {
    if (!this.ids) return undefined;
    return (ids, pos0) => {
      if (pos0 > this.idsLen) throw new Error(`setTokenIds: pos0 ${pos0} leaves a gap after ${this.idsLen} known ids`);
      if (pos0 + ids.length > this.maxSeq) throw new Error('setTokenIds: beyond maxSeq');
      for (let i = 0; i < ids.length; i++) this.ids![pos0 + i] = ids[i];
      this.idsLen = pos0 + ids.length;
    };
  }

  private capIds = new Set<number>();
  private lastCapture: CapturedLayers | null = null;

  setCapture(layers: readonly number[]): void {
    const ids = new Set<number>();
    for (const l of layers) {
      if (l < this.range.start || l >= this.range.end) continue;
      if (endsLoop(this.cfg, l)) throw new Error(`setCapture: layer ${l} ends a loop (its output is normed in place)`);
      ids.add(l);
    }
    this.capIds = ids;
    this.lastCapture = null;
  }

  async takeCapture(): Promise<CapturedLayers | null> {
    const r = this.lastCapture;
    this.lastCapture = null;
    return r;
  }

  async forward(xIn: Float32Array, nTok: number, pos0: number): Promise<Float32Array> {
    const c = this.cfg;
    const H = c.hiddenSize;
    const W = residualWidth(c);
    const nc = c.hyper?.count ?? 1;
    if (xIn.length !== nTok * W) throw new Error(`forward: x has ${xIn.length} values, expected ${nTok * W}`);
    if (this.ids && pos0 + nTok > this.idsLen) throw new Error(`forward: the n-gram layer needs the token ids of positions ${pos0}..${pos0 + nTok - 1} (setTokenIds)`);
    if (pos0 > this.len) throw new Error(`forward: pos0 ${pos0} > cached length ${this.len}`);
    if (pos0 + nTok > this.maxSeq) throw new Error(`forward: ${pos0 + nTok} positions exceed maxSeq ${this.maxSeq}`);
    if (pos0 < this.len) this.truncate(pos0);
    const x = Float32Array.from(xIn);
    const hd = c.headDim;
    const kvDim = c.numKvHeads * hd;
    const keepSnaps = this.hasDn && nTok <= ROLLBACK_WINDOW;
    let capLi = this.range.start - 1;
    const captured = this.capIds.size ? new Map<number, Float32Array>() : null;
    for (const L of this.layers) {
      capLi++;
      // give the event loop a turn between layers: a node keeps answering PING during long CPU forwards
      await yieldToEventLoop();
      if (L.ple) {
        const emb = await ngramEmbeddings(c.ple!, this.ngram!, this.ids!, pos0, nTok);
        pleApply(x, nTok, pos0, nc, H, emb, L.ple, this.pleHist!, c.rmsNormEps);
      }
      let inj: Float32Array = new Float32Array(0);
      let h: Float32Array;
      if (L.hcAttn) ({ input: h, inj } = hyperMix(x, nTok, nc, H, L.hcAttn, c.rmsNormEps));
      else h = rmsnorm(x, nTok, H, L.attnNorm!, c.rmsNormEps);
      const add = (y: Float32Array) => (L.hcAttn ? hyperInject(x, y, inj, nTok, nc, H) : addInPlace(x, y));
      if (L.dn) {
        let snaps: Float32Array[] | undefined;
        if (keepSnaps) {
          L.snaps ??= [];
          while (L.snaps.length < nTok) L.snaps.push(new Float32Array(L.state!.length));
          snaps = L.snaps;
        }
        add(deltaNetMixer(h, nTok, L.dn, L.state!, snaps));
      } else {
        const q = matmul(L.q!, h, nTok);
        const k = matmul(L.k!, h, nTok);
        const v = matmul(L.v!, h, nTok);
        if (L.qNorm && L.kNorm) {
          rmsnorm(q, nTok * c.numHeads, hd, L.qNorm, c.rmsNormEps, q);
          rmsnorm(k, nTok * c.numKvHeads, hd, L.kNorm, c.rmsNormEps, k);
        }
        rope(q, nTok, c.numHeads, hd, pos0, this.rope, c.ropeStyle, ropeDimOf(c));
        rope(k, nTok, c.numKvHeads, hd, pos0, this.rope, c.ropeStyle, ropeDimOf(c));
        toF16Bits(k, L.kCache.subarray(pos0 * kvDim, (pos0 + nTok) * kvDim));
        toF16Bits(v, L.vCache.subarray(pos0 * kvDim, (pos0 + nTok) * kvDim));
        const a = attention(q, nTok, c.numHeads, c.numKvHeads, hd, L.kCache, L.vCache, pos0);
        if (L.qGate) {
          const gt = matmul(L.qGate, h, nTok);
          for (let i = 0; i < a.length; i++) a[i] = a[i] * sigmoid(gt[i]);
        }
        add(matmul(L.o!, a, nTok));
      }
      let inj2: Float32Array = new Float32Array(0);
      let h2: Float32Array;
      if (L.hcFfn) ({ input: h2, inj: inj2 } = hyperMix(x, nTok, nc, H, L.hcFfn, c.rmsNormEps));
      else h2 = rmsnorm(x, nTok, H, L.ffnNorm!, c.rmsNormEps);
      const add2 = (y: Float32Array) => (L.hcFfn ? hyperInject(x, y, inj2, nTok, nc, H) : addInPlace(x, y));
      if (L.moe) add2(moeFfn(h2, nTok, H, L.moe));
      else {
        const g = matmul(L.gate!, h2, nTok);
        const u = matmul(L.up!, h2, nTok);
        add2(matmul(L.down!, siluMul(g, u), nTok));
      }
      if (captured && this.capIds.has(capLi)) captured.set(capLi, Float32Array.from(x));
      if (L.loopNorm) rmsnorm(x, nTok, H, L.loopNorm, c.rmsNormEps, x);
    }
    this.lastCapture = captured ? { pos0, nTok, layers: captured } : null;
    if (this.hasDn) {
      this.snapPos0 = pos0;
      this.snapN = keepSnaps ? nTok : 0;
    }
    this.len = pos0 + nTok;
    return x;
  }

  truncate(len: number): void {
    if (len < 0 || len > this.len) throw new Error(`truncate(${len}) with length ${this.len}`);
    if (len === this.len) return;
    if (this.hasDn) {
      // DeltaNet layers: restorable to a fresh state (0) or into the snapshot window of the last forward()
      const inWindow = len >= this.snapPos0 && len < this.snapPos0 + this.snapN;
      if (len !== 0 && !inWindow) {
        throw new NonRestorableError(
          `truncate(${len}): recurrent state only restorable to 0, ${this.len} or [${this.snapPos0}, ${this.snapPos0 + this.snapN}] (last forward had ${this.snapN} tokens)`,
        );
      }
      for (const L of this.layers) {
        if (!L.state) continue;
        if (inWindow) L.state.set(L.snaps![len - this.snapPos0]);
        else L.state.fill(0);
      }
      this.snapPos0 = inWindow ? this.snapPos0 : 0;
      this.snapN = inWindow ? len - this.snapPos0 : 0;
    }
    this.len = len;
  }

  async exportKV(): Promise<KvSnapshot> {
    if (this.pleHist) throw new Error('exportKV: the n-gram layer state (conv history, token ids) is never exported');
    const c = this.cfg;
    const n = this.len * c.numKvHeads * c.headDim;
    const snap: KvSnapshot = {
      range: { ...this.range },
      length: this.len,
      numKvHeads: c.numKvHeads,
      headDim: c.headDim,
      k: this.layers.map((L) => (L.dn ? new Float32Array(0) : fromF16Bits(L.kCache.subarray(0, n)))),
      v: this.layers.map((L) => (L.dn ? new Float32Array(0) : fromF16Bits(L.vCache.subarray(0, n)))),
    };
    if (this.hasDn) snap.states = this.layers.map((L) => (L.state ? Float32Array.from(L.state) : null));
    return snap;
  }

  async importKV(s: KvSnapshot): Promise<void> {
    if (this.pleHist) throw new Error('importKV: a stage with the n-gram layer cannot import state');
    const c = this.cfg;
    if (s.range.start !== this.range.start || s.range.end !== this.range.end) throw new Error('importKV: range mismatch');
    if (s.numKvHeads !== c.numKvHeads || s.headDim !== c.headDim) throw new Error('importKV: shape mismatch');
    if (s.length > this.maxSeq) throw new Error('importKV: too long');
    const n = s.length * c.numKvHeads * c.headDim;
    if (s.k.length !== this.layers.length || s.v.length !== this.layers.length) throw new Error('importKV: layer count mismatch');
    if (s.states && s.states.length !== this.layers.length) throw new Error('importKV: state count mismatch');
    this.layers.forEach((L, i) => {
      if (L.dn) {
        const st = s.states?.[i];
        if (!st || st.length !== L.state!.length) throw new Error(`importKV: layer ${this.range.start + i} needs a recurrent state of ${L.state!.length} values`);
      } else {
        if (s.k[i].length !== n || s.v[i].length !== n) throw new Error('importKV: size mismatch');
        if (s.states?.[i]) throw new Error(`importKV: layer ${this.range.start + i} is full attention but the snapshot has a state`);
      }
    });
    this.layers.forEach((L, i) => {
      if (L.dn) L.state!.set(s.states![i]!);
      else {
        toF16Bits(s.k[i], L.kCache.subarray(0, n));
        toF16Bits(s.v[i], L.vCache.subarray(0, n));
      }
    });
    this.len = s.length;
    this.snapPos0 = s.length;
    this.snapN = 0;
  }

  dispose(): void {
    this.layers.length = 0;
  }
}

export class CpuHeadExecutor implements HeadExecutor {
  private readonly cfg: ModelConfig;
  private readonly norm?: Float32Array;
  private readonly mix?: CpuHyper;
  private readonly head: CpuMatrix;

  constructor(w: ModelWeights) {
    this.cfg = w.config;
    const n = TensorNames;
    if (w.config.hyper) {
      this.mix = { norm: f32Vector(getTensor(w, n.hcMixNorm)), down: prepareMatrix(getTensor(w, n.hcMixDown)), up: prepareMatrix(getTensor(w, n.hcMixUp)) };
    } else this.norm = f32Vector(getTensor(w, n.finalNorm));
    this.head = prepareMatrix(lmHeadTensor(w));
  }

  /** x: [nTok, residualWidth]; hyper-connections are mixed into one hidden state (no final norm), else final RMSNorm */
  async logits(x: Float32Array, nTok: number): Promise<Float32Array> {
    const c = this.cfg;
    const H = c.hiddenSize;
    const h = this.mix
      ? hyperMix(x.subarray(0, nTok * residualWidth(c)), nTok, c.hyper!.count, H, this.mix, c.rmsNormEps).input
      : rmsnorm(x.subarray(0, nTok * H), nTok, H, this.norm!, c.rmsNormEps);
    return matmul(this.head, h, nTok);
  }

  dispose(): void {}
}
