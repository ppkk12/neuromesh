import { describe, expect, it } from 'vitest';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { SYNTHETIC_PRESETS, syntheticModel } from '../../src/model/synthetic.js';
import { CpuHeadExecutor, CpuLayerExecutor } from '../../src/cpu/executor.js';
import { topkRoute } from '../../src/cpu/kernels.js';
import { embedTokens } from '../../src/core/embed.js';
import { argmax, bitEqual, cosineSimilarity } from '../../src/core/math.js';
import { CompositeExecutor } from '../../src/core/composite.js';
import { deltaNetStateBytes, kvCacheBytes, NonRestorableError, ROLLBACK_WINDOW, stageStateBytes, type LayerExecutor } from '../../src/core/executor.js';
import { decodeKvPayload, encodeKvPayload } from '../../src/protocol/kv.js';
import { deltaNetConvDim, isMoeLayer, layerKind, TensorNames, type ModelConfig } from '../../src/model/config.js';
import { decodeTensor, f16ToF32, f32ToF16 } from '../../src/model/quant.js';
import { fsSource, loadShards, readManifest, shardIdsFor, writePackage } from '../../src/model/package.js';
import type { ModelWeights } from '../../src/model/weights.js';

const PRESETS = ['moe', 'hybrid', 'hybridMoe'] as const;
const TOKS = [5, 17, 300, 42, 9, 128, 77, 211, 3, 450, 66, 12];

function exec(w: ModelWeights, maxSeq = 64): CpuLayerExecutor {
  return new CpuLayerExecutor(w, { start: 0, end: w.config.numLayers }, maxSeq);
}
const cat = (parts: Float32Array[]): Float32Array => {
  const out = new Float32Array(parts.reduce((a, p) => a + p.length, 0));
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.length;
  }
  return out;
};

/** feed `x` rows one token at a time */
async function stepwise(e: LayerExecutor, x: Float32Array, H: number, pos0 = 0): Promise<Float32Array> {
  const parts: Float32Array[] = [];
  for (let t = 0; t < x.length / H; t++) parts.push(await e.forward(x.subarray(t * H, (t + 1) * H), 1, pos0 + t));
  return cat(parts);
}

// ---------------------------------------------------------------- independent f64 reference (plain loops)
type M = { rows: number; cols: number; d: Float64Array };
function mat(w: ModelWeights, name: string): M {
  const t = w.tensors.get(name)!;
  const [rows, cols] = t.shape.length === 1 ? [1, t.shape[0]] : t.shape;
  return { rows, cols, d: Float64Array.from(decodeTensor(t.data, t.dtype, t.shape)) };
}
const vec = (w: ModelWeights, name: string): Float64Array => mat(w, name).d;
function mv(m: M, x: ArrayLike<number>, r0 = 0, nr = m.rows): number[] {
  const out: number[] = [];
  for (let r = r0; r < r0 + nr; r++) {
    let s = 0;
    for (let c = 0; c < m.cols; c++) s += m.d[r * m.cols + c] * x[c];
    out.push(s);
  }
  return out;
}
const rms = (x: ArrayLike<number>, w: ArrayLike<number>, eps: number): number[] => {
  let ss = 0;
  for (let i = 0; i < x.length; i++) ss += x[i] * x[i];
  const inv = 1 / Math.sqrt(ss / x.length + eps);
  return Array.from({ length: x.length }, (_, i) => x[i] * inv * w[i]);
};
const sig = (x: number) => 1 / (1 + Math.exp(-x));
const sil = (x: number) => x * sig(x);

function refModel(w: ModelWeights, toks: number[]): Float64Array {
  const c = w.config;
  const H = c.hiddenSize;
  const emb = mat(w, 'embed');
  let X: number[][] = toks.map((t) => Array.from(emb.d.subarray(t * H, (t + 1) * H)));
  for (let i = 0; i < c.numLayers; i++) {
    const hs = X.map((x) => rms(x, vec(w, TensorNames.attnNorm(i)), c.rmsNormEps));
    let mix: number[][];
    if (layerKind(c, i) === 'gated_delta_net') {
      const d = c.deltaNet!;
      const cd = deltaNetConvDim(d);
      const Wqkv = mat(w, TensorNames.dnQkv(i));
      const Wz = mat(w, TensorNames.dnZ(i));
      const Wb = mat(w, TensorNames.dnB(i));
      const Wa = mat(w, TensorNames.dnA(i));
      const conv = vec(w, TensorNames.dnConv(i));
      const aLog = vec(w, TensorNames.dnALog(i));
      const dt = vec(w, TensorNames.dnDtBias(i));
      const nw = vec(w, TensorNames.dnNorm(i));
      const Wo = mat(w, TensorNames.dnOut(i));
      const K = d.convKernel;
      const cs = hs.map((h) => mv(Wqkv, h));
      const S = Array.from({ length: d.numVHeads }, () => Array.from({ length: d.headKDim }, () => new Array<number>(d.headVDim).fill(0)));
      mix = hs.map((h, t) => {
        const y = new Array<number>(cd).fill(0);
        for (let ch = 0; ch < cd; ch++) {
          let a = 0;
          for (let j = 0; j < K; j++) {
            const p = t - (K - 1) + j;
            if (p >= 0) a += conv[ch * K + j] * cs[p][ch];
          }
          y[ch] = sil(a);
        }
        const nk = d.numKHeads * d.headKDim;
        const q: number[][] = [];
        const k: number[][] = [];
        for (let hh = 0; hh < d.numKHeads; hh++) {
          const qh = y.slice(hh * d.headKDim, (hh + 1) * d.headKDim);
          const kh = y.slice(nk + hh * d.headKDim, nk + (hh + 1) * d.headKDim);
          const nq = Math.sqrt(qh.reduce((s, v) => s + v * v, 0) + 1e-6);
          const nkk = Math.sqrt(kh.reduce((s, v) => s + v * v, 0) + 1e-6);
          q.push(qh.map((v) => v / nq / Math.sqrt(d.headKDim)));
          k.push(kh.map((v) => v / nkk));
        }
        const z = mv(Wz, h);
        const b = mv(Wb, h);
        const a = mv(Wa, h);
        const o: number[] = [];
        for (let j = 0; j < d.numVHeads; j++) {
          const kh = Math.floor((j * d.numKHeads) / d.numVHeads);
          const v = y.slice(2 * nk + j * d.headVDim, 2 * nk + (j + 1) * d.headVDim);
          const beta = sig(b[j]);
          const sp = a[j] + dt[j];
          const g = -Math.exp(aLog[j]) * (sp > 20 ? sp : Math.log1p(Math.exp(sp)));
          for (const row of S[j]) for (let e = 0; e < d.headVDim; e++) row[e] *= Math.exp(g);
          const oj = new Array<number>(d.headVDim).fill(0);
          const kv = new Array<number>(d.headVDim).fill(0);
          for (let i2 = 0; i2 < d.headKDim; i2++) for (let e = 0; e < d.headVDim; e++) kv[e] += S[j][i2][e] * k[kh][i2];
          for (let i2 = 0; i2 < d.headKDim; i2++)
            for (let e = 0; e < d.headVDim; e++) {
              S[j][i2][e] += k[kh][i2] * (v[e] - kv[e]) * beta;
              oj[e] += S[j][i2][e] * q[kh][i2];
            }
          const on = rms(oj, nw, c.rmsNormEps);
          for (let e = 0; e < d.headVDim; e++) o.push(on[e] * sil(z[j * d.headVDim + e]));
        }
        return mv(Wo, o);
      });
    } else {
      const hd = c.headDim;
      const Wq = mat(w, TensorNames.q(i));
      const Wk = mat(w, TensorNames.k(i));
      const Wv = mat(w, TensorNames.v(i));
      const Wo = mat(w, TensorNames.o(i));
      const qn = c.qkNorm ? vec(w, TensorNames.qNorm(i)) : null;
      const kn = c.qkNorm ? vec(w, TensorNames.kNorm(i)) : null;
      const Kc: number[][][] = [];
      const Vc: number[][][] = [];
      const rot = (v: number[], p: number) => {
        const out = v.slice();
        for (let j = 0; j < hd / 2; j++) {
          const ang = p * Math.pow(c.ropeTheta, (-2 * j) / hd);
          const cs = Math.cos(ang);
          const sn = Math.sin(ang);
          out[j] = v[j] * cs - v[j + hd / 2] * sn;
          out[j + hd / 2] = v[j + hd / 2] * cs + v[j] * sn;
        }
        return out;
      };
      const f16 = (v: number[]) => v.map((a) => f16ToF32(f32ToF16(a)));
      mix = hs.map((h, t) => {
        const q = mv(Wq, h);
        const kk = mv(Wk, h);
        const vv = mv(Wv, h);
        const kHeads: number[][] = [];
        const vHeads: number[][] = [];
        for (let g = 0; g < c.numKvHeads; g++) {
          let kh = kk.slice(g * hd, (g + 1) * hd);
          if (kn) kh = rms(kh, kn, c.rmsNormEps);
          kHeads.push(f16(rot(kh, t)));
          vHeads.push(f16(vv.slice(g * hd, (g + 1) * hd)));
        }
        Kc.push(kHeads);
        Vc.push(vHeads);
        const gate = c.attnOutputGate ? mv(mat(w, TensorNames.qGate(i)), h) : null;
        const att: number[] = [];
        for (let hh = 0; hh < c.numHeads; hh++) {
          let qh = q.slice(hh * hd, (hh + 1) * hd);
          if (qn) qh = rms(qh, qn, c.rmsNormEps);
          qh = rot(qh, t);
          const g = Math.floor(hh / (c.numHeads / c.numKvHeads));
          const sc = Kc.map((kp) => qh.reduce((s, v, e) => s + v * kp[g][e], 0) / Math.sqrt(hd));
          const mx = Math.max(...sc);
          const ex = sc.map((s) => Math.exp(s - mx));
          const sm = ex.reduce((a, b) => a + b, 0);
          for (let e = 0; e < hd; e++) {
            let a = 0;
            for (let p = 0; p <= t; p++) a += (ex[p] / sm) * Vc[p][g][e];
            att.push(gate ? a * sig(gate[hh * hd + e]) : a);
          }
        }
        return mv(Wo, att);
      });
    }
    X = X.map((x, t) => x.map((v, e) => v + mix[t][e]));
    X = X.map((x) => {
      const h2 = rms(x, vec(w, TensorNames.ffnNorm(i)), c.rmsNormEps);
      let delta: number[];
      if (isMoeLayer(c, i)) {
        const m = c.moe!;
        const r = mv(mat(w, TensorNames.router(i)), h2);
        const mx = Math.max(...r);
        const pe = r.map((v) => Math.exp(v - mx));
        const ps = pe.reduce((a, b) => a + b, 0);
        const p = pe.map((v) => v / ps);
        const order = p.map((v, e) => e).sort((a, b) => p[b] - p[a] || a - b).slice(0, m.numExpertsPerTok);
        const wsum = order.reduce((s, e) => s + p[e], 0);
        delta = new Array<number>(H).fill(0);
        const eg = mat(w, TensorNames.expGate(i));
        const eu = mat(w, TensorNames.expUp(i));
        const ed = mat(w, TensorNames.expDown(i));
        const Ie = m.expertIntermediateSize;
        for (const e of order) {
          const wj = m.normTopkProb ? p[e] / wsum : p[e];
          const g = mv(eg, h2, e * Ie, Ie);
          const u = mv(eu, h2, e * Ie, Ie);
          // down slice rows [e*H, (e+1)*H)
          const act = g.map((v, j) => sil(v) * u[j]);
          const o = mv(ed, act, e * H, H);
          for (let j = 0; j < H; j++) delta[j] += wj * o[j];
        }
        if (m.sharedExpertIntermediateSize > 0) {
          const g = mv(mat(w, TensorNames.shGate(i)), h2);
          const u = mv(mat(w, TensorNames.shUp(i)), h2);
          const o = mv(mat(w, TensorNames.shDown(i)), g.map((v, j) => sil(v) * u[j]));
          let s = 1;
          if (m.sharedExpertGate) {
            const sg = vec(w, TensorNames.shScale(i));
            s = sig(h2.reduce((a, v, j) => a + v * sg[j], 0));
          }
          for (let j = 0; j < H; j++) delta[j] += s * o[j];
        }
      } else {
        const g = mv(mat(w, TensorNames.gate(i)), h2);
        const u = mv(mat(w, TensorNames.up(i)), h2);
        delta = mv(mat(w, TensorNames.down(i)), g.map((v, j) => sil(v) * u[j]));
      }
      return x.map((v, j) => v + delta[j]);
    });
  }
  return Float64Array.from(X.flat());
}

// ---------------------------------------------------------------- tests
describe.each(PRESETS)('CPU reference: %s synthetic model', (preset) => {
  const w = syntheticModel({ seed: 21, preset });
  const H = w.config.hiddenSize;

  it('model validates and has the requested architecture', () => {
    const c = w.config;
    if (preset !== 'hybrid') expect(c.moe!.numExperts).toBe(8);
    if (preset === 'moe') expect(c.numLayers).toBe(6);
    if (preset !== 'moe') expect(c.layerTypes).toEqual(['gated_delta_net', 'gated_delta_net', 'gated_delta_net', 'full_attention']);
    expect(deltaNetConvDim({ numKHeads: 2, numVHeads: 4, headKDim: 32, headVDim: 64, convKernel: 4 })).toBe(384);
  });

  it('prefill == chunked == token-by-token decode, bit for bit', async () => {
    const x = embedTokens(w, TOKS);
    const full = await exec(w).forward(x, TOKS.length, 0);
    expect(full.every(Number.isFinite)).toBe(true);
    const inc = await stepwise(exec(w), x, H);
    expect(bitEqual(full, inc)).toBe(true);
    const e = exec(w);
    const parts = [await e.forward(x.subarray(0, 5 * H), 5, 0), await e.forward(x.subarray(5 * H, 6 * H), 1, 5), await e.forward(x.subarray(6 * H), TOKS.length - 6, 6)];
    expect(bitEqual(full, cat(parts))).toBe(true);
  });

  it('agrees with an independent f64 plain-loop re-implementation (cos > 0.99999)', async () => {
    const toks = TOKS.slice(0, 9);
    const got = await exec(w).forward(embedTokens(w, toks), toks.length, 0);
    const ref = refModel(w, toks);
    expect(cosineSimilarity(got, ref)).toBeGreaterThan(0.99999);
    // per-token too (the recurrent state must not drift)
    for (let t = 0; t < toks.length; t++) expect(cosineSimilarity(got.subarray(t * H, (t + 1) * H), ref.subarray(t * H, (t + 1) * H))).toBeGreaterThan(0.99999);
  });

  it('greedy decoding is non-degenerate and prefill-argmax equals incremental argmax', async () => {
    const head = new CpuHeadExecutor(w);
    const e = exec(w);
    const toks = TOKS.slice(0, 4);
    let x = await e.forward(embedTokens(w, toks), toks.length, 0);
    const gen: number[] = [];
    let pos = toks.length;
    for (let s = 0; s < 14; s++) {
      const lg = await head.logits(x.subarray(x.length - H), 1);
      const next = argmax(lg);
      gen.push(next);
      x = await e.forward(embedTokens(w, [next]), 1, pos++);
    }
    expect(new Set(gen).size).toBeGreaterThanOrEqual(4);
    // replay the whole sequence in one prefill: same last-row logits
    const all = [...toks, ...gen.slice(0, -1)];
    const y = await exec(w).forward(embedTokens(w, all), all.length, 0);
    expect(argmax(await head.logits(y.subarray(y.length - H), 1))).toBe(gen.at(-1));
  });

  it('rollback: forward K tokens, truncate to every position inside, continue == never fed the rejected tokens', async () => {
    const prefix = TOKS.slice(0, 4);
    const rejected = [100, 200, 300, 400, 500, 111, 222, 333].slice(0, ROLLBACK_WINDOW); // one verify batch
    const cont = [7, 8, 9];
    for (let cut = 0; cut <= rejected.length; cut++) {
      const A = exec(w);
      await A.forward(embedTokens(w, prefix), prefix.length, 0);
      await A.forward(embedTokens(w, rejected), rejected.length, prefix.length);
      A.truncate(prefix.length + cut);
      expect(A.length).toBe(prefix.length + cut);
      const ya = await A.forward(embedTokens(w, cont), cont.length, prefix.length + cut);
      const B = exec(w);
      await B.forward(embedTokens(w, prefix), prefix.length, 0);
      if (cut > 0) await B.forward(embedTokens(w, rejected.slice(0, cut)), cut, prefix.length);
      const yb = await B.forward(embedTokens(w, cont), cont.length, prefix.length + cut);
      expect(bitEqual(ya, yb)).toBe(true);
    }
  });

  it('forward() with pos0 < length rolls back first (speculative re-run)', async () => {
    const A = exec(w);
    await A.forward(embedTokens(w, [1, 2, 3]), 3, 0);
    await A.forward(embedTokens(w, [10, 11, 12, 13]), 4, 3);
    const ya = await A.forward(embedTokens(w, [10, 11, 99]), 3, 3); // pos0 3 < length 7
    const B = exec(w);
    await B.forward(embedTokens(w, [1, 2, 3]), 3, 0);
    const yb = await B.forward(embedTokens(w, [10, 11, 99]), 3, 3);
    expect(bitEqual(ya, yb)).toBe(true);
    expect(A.length).toBe(6);
  });

  it('exportKV -> protocol payload -> importKV is exact and continues bit-identically (f32 and f16 codec)', async () => {
    const A = exec(w);
    const x = embedTokens(w, TOKS.slice(0, 7));
    await A.forward(x, 7, 0);
    const snap = await A.exportKV();
    const hasDn = w.config.layerTypes?.includes('gated_delta_net') ?? false;
    expect(!!snap.states).toBe(hasDn);
    for (const codec of ['f32', 'f16'] as const) {
      const back = decodeKvPayload(encodeKvPayload(snap, codec));
      expect(back.length).toBe(7);
      expect(back.range).toEqual(snap.range);
      back.k.forEach((a, i) => expect(bitEqual(a, snap.k[i])).toBe(true));
      back.v.forEach((a, i) => expect(bitEqual(a, snap.v[i])).toBe(true));
      if (hasDn) back.states!.forEach((st, i) => (snap.states![i] ? expect(bitEqual(st!, snap.states![i]!)).toBe(true) : expect(st).toBeNull()));
      const B = exec(w);
      await B.importKV(back);
      expect(B.length).toBe(7);
      const nx = embedTokens(w, [60, 61, 62]);
      expect(bitEqual(await A.forward(nx, 3, 7), await B.forward(nx, 3, 7))).toBe(true);
      A.truncate(7);
    }
  });
});

describe('DeltaNet rollback window', () => {
  const w = syntheticModel({ seed: 5, preset: 'hybrid' });
  const toks = (n: number, o = 0) => Array.from({ length: n }, (_, i) => (i * 37 + o + 11) % 500);

  it('truncate outside the snapshot window throws NonRestorableError and leaves the executor usable', async () => {
    const e = exec(w, 128);
    await e.forward(embedTokens(w, toks(8)), 8, 0);
    await e.forward(embedTokens(w, toks(3, 50)), 3, 8);
    for (const bad of [1, 5, 7]) expect(() => e.truncate(bad)).toThrow(NonRestorableError);
    expect(e.length).toBe(11);
    expect(() => e.truncate(11)).not.toThrow();
    expect(() => e.truncate(9)).not.toThrow(); // inside [8, 11]
    expect(() => e.truncate(8)).not.toThrow();
    expect(() => e.truncate(4)).toThrow(NonRestorableError);
    expect(() => e.truncate(12)).toThrow(); // beyond length: plain Error
    const err = (() => {
      try {
        e.truncate(2);
      } catch (x) {
        return x;
      }
    })();
    expect((err as NonRestorableError).code).toBe('not_restorable');
  });

  it('a forward of more than ROLLBACK_WINDOW tokens only allows 0 or length; truncate(0) gives a fresh state', async () => {
    const n = ROLLBACK_WINDOW + 4;
    const e = exec(w, 128);
    const x = embedTokens(w, toks(n));
    const y1 = await e.forward(x, n, 0);
    expect(() => e.truncate(n - 2)).toThrow(NonRestorableError);
    expect(() => e.truncate(n)).not.toThrow();
    e.truncate(0);
    expect(e.length).toBe(0);
    expect(bitEqual(await e.forward(x, n, 0), y1)).toBe(true);
    // exactly ROLLBACK_WINDOW tokens is still fully restorable
    const f = exec(w, 128);
    await f.forward(embedTokens(w, toks(4)), 4, 0);
    await f.forward(embedTokens(w, toks(ROLLBACK_WINDOW, 9)), ROLLBACK_WINDOW, 4);
    expect(() => f.truncate(4 + ROLLBACK_WINDOW - 1)).not.toThrow();
  });

  it('full-attention-only models can still truncate anywhere', async () => {
    const d = syntheticModel({ seed: 5 });
    const e = exec(d, 64);
    await e.forward(embedTokens(d, toks(30)), 30, 0);
    expect(() => e.truncate(3)).not.toThrow();
  });

  it('importKV rejects a snapshot without the recurrent state / with a wrong state size', async () => {
    const e = exec(w);
    await e.forward(embedTokens(w, toks(4)), 4, 0);
    const snap = await e.exportKV();
    await expect(exec(w).importKV({ ...snap, states: undefined })).rejects.toThrow(/recurrent state/);
    await expect(exec(w).importKV({ ...snap, states: snap.states!.map((s) => (s ? s.subarray(1) : s)) })).rejects.toThrow(/recurrent state/);
  });
});

describe('MoE routing', () => {
  it('topkRoute: softmax, ties -> lower expert index, optional renormalization', () => {
    const tied = topkRoute([1, 3, 3, 3, 0, 3, 3, 2], 2, true);
    expect(Array.from(tied.idx)).toEqual([1, 2]);
    expect(tied.w[0]).toBeCloseTo(0.5, 15);
    expect(tied.w[1]).toBeCloseTo(0.5, 15);
    const r = [0.5, -1, 2, 1, 2, 0];
    const raw = topkRoute(r, 3, false);
    const norm = topkRoute(r, 3, true);
    expect(Array.from(raw.idx)).toEqual([2, 4, 3]); // 2 and 4 tie on 2.0 -> 2 first
    const sm = r.map((v) => Math.exp(v)).reduce((a, b) => a + b, 0);
    expect(raw.w[0]).toBeCloseTo(Math.exp(2) / sm, 14);
    expect(raw.w[2]).toBeCloseTo(Math.exp(1) / sm, 14);
    expect(norm.w[0] + norm.w[1] + norm.w[2]).toBeCloseTo(1, 14);
    expect(norm.w[2] / norm.w[0]).toBeCloseTo(raw.w[2] / raw.w[0], 12);
    expect(() => topkRoute([1, 2], 3, true)).toThrow();
  });

  it('end to end: an all-zero router selects experts 0 and 1 (the output ignores experts 2..7)', async () => {
    const mk = (zeroOthers: boolean) => {
      const w = syntheticModel({ seed: 9, preset: 'moe', config: { numLayers: 2 } });
      const c = w.config;
      const H = c.hiddenSize;
      const Ie = c.moe!.expertIntermediateSize;
      for (let i = 0; i < c.numLayers; i++) {
        const r = w.tensors.get(TensorNames.router(i))!;
        r.data.fill(0); // f32 zeros
        if (zeroOthers) {
          const d = w.tensors.get(TensorNames.expDown(i))!; // [E*H, Ie] f32
          d.data.fill(0, 2 * H * Ie * 4);
        }
      }
      return w;
    };
    const x = embedTokens(mk(false), TOKS.slice(0, 5));
    const a = await exec(mk(false)).forward(x, 5, 0);
    const b = await exec(mk(true)).forward(x, 5, 0);
    expect(bitEqual(a, b)).toBe(true);
    // sanity: zeroing experts 0/1 instead does change the result
    const w3 = mk(false);
    for (let i = 0; i < 2; i++) w3.tensors.get(TensorNames.expDown(i))!.data.fill(0, 0, 2 * w3.config.hiddenSize * w3.config.moe!.expertIntermediateSize * 4);
    expect(bitEqual(a, await exec(w3).forward(x, 5, 0))).toBe(false);
  });
});

describe('hybrid stage plumbing', () => {
  it('stageStateBytes of a DeltaNet stage does not depend on maxSeq; attention stages scale with it', () => {
    const w = syntheticModel({ seed: 1, preset: 'hybrid' });
    const c = w.config as ModelConfig;
    const dn = { start: 0, end: 3 };
    expect(stageStateBytes(c, dn, 64)).toBe(stageStateBytes(c, dn, 65536));
    expect(stageStateBytes(c, dn, 64)).toBe(3 * deltaNetStateBytes(c));
    const d = c.deltaNet!;
    const one = (d.numVHeads * d.headKDim * d.headVDim + (d.convKernel - 1) * deltaNetConvDim(d)) * 4;
    expect(deltaNetStateBytes(c)).toBe(one * (1 + ROLLBACK_WINDOW));
    const full = { start: 3, end: 4 };
    expect(stageStateBytes(c, full, 4096)).toBe(kvCacheBytes(c, 1, 4096));
    expect(stageStateBytes(c, full, 8192)).toBe(2 * stageStateBytes(c, full, 4096));
  });

  it('CompositeExecutor over [0,2)+[2,4) equals one executor, incl. states export/import', async () => {
    const w = syntheticModel({ seed: 3, preset: 'hybridMoe' });
    const H = w.config.hiddenSize;
    const x = embedTokens(w, TOKS.slice(0, 6));
    const whole = exec(w);
    const comp = new CompositeExecutor([new CpuLayerExecutor(w, { start: 0, end: 2 }, 64), new CpuLayerExecutor(w, { start: 2, end: 4 }, 64)]);
    expect(bitEqual(await whole.forward(x, 6, 0), await comp.forward(x, 6, 0))).toBe(true);
    const sa = await whole.exportKV();
    const sb = await comp.exportKV();
    expect(sb.states!.map((s) => !!s)).toEqual(sa.states!.map((s) => !!s));
    sa.states!.forEach((s, i) => s && expect(bitEqual(s, sb.states![i]!)).toBe(true));
    const comp2 = new CompositeExecutor([new CpuLayerExecutor(w, { start: 0, end: 2 }, 64), new CpuLayerExecutor(w, { start: 2, end: 4 }, 64)]);
    await comp2.importKV(decodeKvPayload(encodeKvPayload(sb, 'f16')));
    const nx = embedTokens(w, [33, 44]);
    expect(bitEqual(await whole.forward(nx, 2, 6), await comp2.forward(nx, 2, 6))).toBe(true);
    expect(H).toBe(256);
  });

  it('CompositeExecutor rollback is all-or-nothing: an attention part never stays truncated when a DeltaNet part cannot restore', async () => {
    // attention first, so it would be truncated before the DeltaNet part refuses
    const w = syntheticModel({ seed: 5, preset: 'hybrid', config: { layerTypes: ['full_attention', 'gated_delta_net', 'gated_delta_net', 'full_attention'] } });
    const comp = new CompositeExecutor([new CpuLayerExecutor(w, { start: 0, end: 1 }, 64), new CpuLayerExecutor(w, { start: 1, end: 4 }, 64)]);
    const n = ROLLBACK_WINDOW + 8; // one long forward: positions before its last ROLLBACK_WINDOW are not restorable
    const toks = Array.from({ length: n }, (_, i) => (i * 37 + 5) % w.config.vocabSize);
    await comp.forward(embedTokens(w, toks), n, 0);
    expect(() => comp.truncate(2)).toThrow(NonRestorableError);
    expect(comp.parts.map((p) => p.length)).toEqual([0, 0]);
    // the same through forward(pos0 < length): parts agree afterwards, and a replay from 0 is exact
    await comp.forward(embedTokens(w, toks), n, 0);
    await expect(comp.forward(embedTokens(w, [7]), 1, 2)).rejects.toThrow(NonRestorableError);
    expect(comp.parts.map((p) => p.length)).toEqual([0, 0]);
    const ref = await exec(w).forward(embedTokens(w, toks), n, 0);
    expect(bitEqual(ref, await comp.forward(embedTokens(w, toks), n, 0))).toBe(true);
  });

  it('hybrid+MoE model survives a package round trip (f32 tensors with 2-D shape) and runs identically; q8_0 runs finite', async () => {
    const w = syntheticModel({ seed: 4, preset: 'hybridMoe', dtype: 'q8_0' });
    const dir = await mkdtemp(join(tmpdir(), 'nm-moe-pkg-'));
    try {
      await writePackage(dir, w, { modelId: 'synthetic-hybrid-moe' });
      const src = fsSource(dir);
      const man = await readManifest(src);
      const conv = man.shards.find((s) => s.id === 'layer.0')!.tensors.find((t) => t.name === TensorNames.dnConv(0))!;
      expect(conv.dtype).toBe('f32');
      expect(conv.shape).toEqual([384, 4]);
      const loaded = await loadShards(src, man, shardIdsFor(man, { embed: true, head: true, layers: { start: 0, end: 4 } }));
      const x = embedTokens(w, TOKS.slice(0, 5));
      const a = await exec(w).forward(x, 5, 0);
      expect(a.every(Number.isFinite)).toBe(true);
      expect(bitEqual(a, await exec(loaded).forward(x, 5, 0))).toBe(true);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });

  it('the default synthetic model is unchanged by the MoE / DeltaNet options', () => {
    const w = syntheticModel({ seed: 11 });
    expect(w.config.layerTypes).toBeUndefined();
    expect(w.config.moe).toBeUndefined();
    expect(Object.keys(SYNTHETIC_PRESETS)).toEqual(['moe', 'hybrid', 'hybridMoe', 'looped']);
  });
});
