/**
 * CPU reference of the DFlash2 draft backbone (the numerical ground truth for src/gpu/dflash.ts). Spec: header of
 * src/engine/dflash.ts. Straight loops over src/cpu/kernels.ts, f32 K/V cache (no f16 rounding: the drafter's cache is private).
 *
 * Context rows (committed positions) are projected once: ctx = hidden_norm(fc(concat of the captured target layer outputs));
 * every layer stores K = rope(k_norm(Wk ctx)), V = Wv ctx at the row's absolute position. A block of `blockSize` query rows at
 * positions ctxLen .. ctxLen+blockSize-1 then runs through the layers with NON-causal attention over [context ; block];
 * the block's own K/V are written behind the context and simply overwritten by the next call.
 */
import { ropeTable, type RopeTable } from '../model/rope.js';
import { decodeTensor } from '../model/quant.js';
import { DflashNames, dflashTensor, type DflashConfig, type DflashWeights } from '../model/dflash.js';
import { matmul, prepareMatrix, rmsnorm, rope, silu, type CpuMatrix } from './kernels.js';

/** Backend-neutral drafter backbone (CPU reference or WebGPU). */
export interface DflashBackbone {
  readonly config: DflashConfig;
  /** context rows currently held (positions 0 .. length-1) */
  readonly length: number;
  readonly maxSeq: number;
  /**
   * Project n new context rows (target features [n, targetLayerIds.length * H]) of positions pos0 .. pos0+n-1 into every layer's
   * K/V cache. pos0 <= length (rows >= pos0 are dropped first: rollback).
   */
  appendContext(feats: Float32Array, n: number, pos0: number): Promise<void>;
  /** Run the query block ([blockSize, H] input embeddings) at positions length .. length+blockSize-1; returns the stream before the final norm. */
  block(emb: Float32Array): Promise<Float32Array>;
  dispose(): void;
}

/** out[r,c] = sum_tap (base[side*taps+tap, c] + delta[r,side,tap,c/g]) * x[r-tap, c], rows of one block (tap needs r % blockSize >= tap). */
export function dflashConv(x: Float32Array, rows: number, H: number, base: Float32Array, delta: Float32Array, side: number, c: DflashConfig, out = new Float32Array(rows * H)): Float32Array {
  const taps = c.convKernelSize;
  const g = c.convGroupSize;
  const groups = H / g;
  for (let r = 0; r < rows; r++) {
    const pos = r % c.blockSize;
    for (let ch = 0; ch < H; ch++) {
      const gi = Math.floor(ch / g);
      let acc = 0;
      for (let tap = 0; tap < taps; tap++) {
        if (pos < tap) continue;
        const coef = base[(side * taps + tap) * H + ch] + delta[r * 2 * taps * groups + (side * taps + tap) * groups + gi];
        acc += coef * x[(r - tap) * H + ch];
      }
      out[r * H + ch] = acc;
    }
  }
  return out;
}

function f32Of(w: DflashWeights, name: string): Float32Array {
  const t = dflashTensor(w, name);
  return decodeTensor(t.data, t.dtype, t.shape);
}

interface CpuLayer {
  attnNorm: Float32Array;
  ffnNorm: Float32Array;
  qNorm: Float32Array;
  kNorm: Float32Array;
  q: CpuMatrix;
  k: CpuMatrix;
  v: CpuMatrix;
  o: CpuMatrix;
  gate: CpuMatrix;
  up: CpuMatrix;
  down: CpuMatrix;
  aBase: Float32Array;
  aProj: CpuMatrix;
  mBase: Float32Array;
  mProj: CpuMatrix;
  kc: Float32Array;
  vc: Float32Array;
}

export class CpuDflashBackbone implements DflashBackbone {
  readonly config: DflashConfig;
  private len = 0;
  private readonly layers: CpuLayer[];
  private readonly fc: CpuMatrix;
  private readonly hiddenNorm: Float32Array;
  private readonly table: RopeTable;

  constructor(w: DflashWeights, readonly maxSeq: number) {
    const c = (this.config = w.config);
    // the block's K/V live behind the context: blockSize extra slots
    const cap = maxSeq + c.blockSize;
    const kvd = c.numKvHeads * c.headDim;
    this.table = ropeTable(c.ropeTheta, c.headDim, cap);
    this.fc = prepareMatrix(dflashTensor(w, DflashNames.fc));
    this.hiddenNorm = f32Of(w, DflashNames.hiddenNorm);
    this.layers = Array.from({ length: c.numLayers }, (_, l) => ({
      attnNorm: f32Of(w, DflashNames.attnNorm(l)),
      ffnNorm: f32Of(w, DflashNames.ffnNorm(l)),
      qNorm: f32Of(w, DflashNames.qNorm(l)),
      kNorm: f32Of(w, DflashNames.kNorm(l)),
      q: prepareMatrix(dflashTensor(w, DflashNames.q(l))),
      k: prepareMatrix(dflashTensor(w, DflashNames.k(l))),
      v: prepareMatrix(dflashTensor(w, DflashNames.v(l))),
      o: prepareMatrix(dflashTensor(w, DflashNames.o(l))),
      gate: prepareMatrix(dflashTensor(w, DflashNames.gate(l))),
      up: prepareMatrix(dflashTensor(w, DflashNames.up(l))),
      down: prepareMatrix(dflashTensor(w, DflashNames.down(l))),
      aBase: f32Of(w, DflashNames.attnConvBase(l)),
      aProj: prepareMatrix(dflashTensor(w, DflashNames.attnConvProj(l))),
      mBase: f32Of(w, DflashNames.mlpConvBase(l)),
      mProj: prepareMatrix(dflashTensor(w, DflashNames.mlpConvProj(l))),
      kc: new Float32Array(cap * kvd),
      vc: new Float32Array(cap * kvd),
    }));
  }

  get length(): number {
    return this.len;
  }

  async appendContext(feats: Float32Array, n: number, pos0: number): Promise<void> {
    const c = this.config;
    const H = c.hiddenSize;
    if (pos0 > this.len) throw new Error(`dflash: appendContext pos0 ${pos0} > length ${this.len}`);
    if (pos0 + n > this.maxSeq) throw new Error(`dflash: context ${pos0 + n} exceeds maxSeq ${this.maxSeq}`);
    if (feats.length !== n * c.targetLayerIds.length * H) throw new Error('dflash: appendContext size mismatch');
    this.len = pos0;
    if (n === 0) return;
    const kvd = c.numKvHeads * c.headDim;
    const ctx = rmsnorm(matmul(this.fc, feats, n), n, H, this.hiddenNorm, c.rmsNormEps);
    for (const L of this.layers) {
      const k = matmul(L.k, ctx, n);
      const v = matmul(L.v, ctx, n);
      rmsnorm(k, n * c.numKvHeads, c.headDim, L.kNorm, c.rmsNormEps, k);
      rope(k, n, c.numKvHeads, c.headDim, pos0, this.table, 'neox');
      L.kc.set(k, pos0 * kvd);
      L.vc.set(v, pos0 * kvd);
    }
    this.len = pos0 + n;
  }

  async block(emb: Float32Array): Promise<Float32Array> {
    const c = this.config;
    const B = c.blockSize;
    const H = c.hiddenSize;
    const hd = c.headDim;
    const nH = c.numHeads;
    const nKv = c.numKvHeads;
    const kvd = nKv * hd;
    const qd = nH * hd;
    if (emb.length !== B * H) throw new Error(`dflash: block input must be [${B}, ${H}]`);
    const p0 = this.len;
    if (p0 + B > this.maxSeq + B) throw new Error('dflash: context full');
    const nk = p0 + B;
    const x = Float32Array.from(emb);
    const scale = 1 / Math.sqrt(hd);
    const rep = nH / nKv;
    for (const L of this.layers) {
      // ---- attention
      const h = rmsnorm(x, B, H, L.attnNorm, c.rmsNormEps);
      const dA = matmul(L.aProj, h, B);
      const hc = dflashConv(h, B, H, L.aBase, dA, 0, c);
      const q = matmul(L.q, hc, B);
      const k = matmul(L.k, hc, B);
      const v = matmul(L.v, hc, B);
      rmsnorm(q, B * nH, hd, L.qNorm, c.rmsNormEps, q);
      rmsnorm(k, B * nKv, hd, L.kNorm, c.rmsNormEps, k);
      rope(q, B, nH, hd, p0, this.table, 'neox');
      rope(k, B, nKv, hd, p0, this.table, 'neox');
      L.kc.set(k, p0 * kvd);
      L.vc.set(v, p0 * kvd);
      const a = new Float32Array(B * qd);
      const sc = new Float64Array(nk);
      for (let t = 0; t < B; t++) {
        for (let hh = 0; hh < nH; hh++) {
          const kvh = Math.floor(hh / rep);
          const qo = (t * nH + hh) * hd;
          let mx = -Infinity;
          for (let j = 0; j < nk; j++) {
            let s = 0;
            const ko = j * kvd + kvh * hd;
            for (let d = 0; d < hd; d++) s += q[qo + d] * L.kc[ko + d];
            s *= scale;
            sc[j] = s;
            if (s > mx) mx = s;
          }
          let den = 0;
          for (let j = 0; j < nk; j++) {
            sc[j] = Math.exp(sc[j] - mx);
            den += sc[j];
          }
          for (let d = 0; d < hd; d++) {
            let s = 0;
            for (let j = 0; j < nk; j++) s += sc[j] * L.vc[j * kvd + kvh * hd + d];
            a[qo + d] = s / den;
          }
        }
      }
      const o = matmul(L.o, a, B);
      const oc = dflashConv(o, B, H, L.aBase, dA, 1, c);
      for (let i = 0; i < x.length; i++) x[i] += oc[i];
      // ---- MLP
      const h2 = rmsnorm(x, B, H, L.ffnNorm, c.rmsNormEps);
      const dM = matmul(L.mProj, h2, B);
      const h2c = dflashConv(h2, B, H, L.mBase, dM, 0, c);
      const g = matmul(L.gate, h2c, B);
      const u = matmul(L.up, h2c, B);
      for (let i = 0; i < g.length; i++) g[i] = silu(g[i]) * u[i];
      const d = matmul(L.down, g, B);
      const dc = dflashConv(d, B, H, L.mBase, dM, 1, c);
      for (let i = 0; i < x.length; i++) x[i] += dc[i];
    }
    return x;
  }

  dispose(): void {
    this.len = 0;
  }
}
