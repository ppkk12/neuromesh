/**
 * Gated DeltaNet kernels (CPU ground truth: deltaNetMixer in src/cpu/kernels.ts). All f32 (WGSL has no f64), no
 * atomics, fixed reduction trees, and every output of token t depends only on token t's inputs and the recurrent
 * state before it, so prefill == token-by-token decode bit for bit (the same property the matmul kernel has).
 *
 * State of one layer (one f32 buffer, identical layout to the CPU's): S [nV, dK, dV] then conv history
 * [K-1, convDim] (entry 0 = oldest input). Rollback snapshots: a second buffer of ROLLBACK_WINDOW states; when
 * Step.snapOn != 0 the kernels write the state *before* token t into slot (Step.pos0 - Step.snapBase + t).
 *
 * Projection buffer PROJ [T, PS] row = [qkv (convDim) | z (nV·dV) | b (nV) | a (nV)], PS = convDim + nV·dV + 2nV.
 *
 *  CONV     y[t, ch] = silu(Σ_j conv[ch, j] · in(t - (K-1) + j)) with in(i) = PROJ[i] (i >= 0) or the history
 *           (i < 0); also snapshots the history before token t.        grid (ceil(convDim/64), T)
 *  HIST     history <- last K-1 inputs after this chunk (one thread per channel, in place, ascending).
 *  PREP     per (head, token): q = y/sqrt(Σy²+1e-6)/sqrt(dK) and k = y/sqrt(Σy²+1e-6) (in place in y). grid (2nK, T)
 *  REC      one workgroup per v-head, thread d owns column d of S (kept in the state buffer); tokens run
 *           sequentially:  S *= decay;  u = (v - S^T k) * beta;  S += k ⊗ u;  o = S^T q.   grid (nV)
 *  OUTNORM  on[t, j, :] = rmsnorm(o[t, j, :]) * norm * silu(z[t, j, :]).                   grid (T·nV)
 */
import { STEP_STRUCT } from './common.js';

export const DN_WG = 64;
/** Uniform words: convDim, K, projStride, sLen, stateLen. */
export const DN_CONV_PARAM_WORDS = 5;

const SILU_FN = /* wgsl */ `
fn silu1(v: f32) -> f32 {
  let e = exp(-abs(v));
  return select((v * e) / (1.0 + e), v / (1.0 + e), v >= 0.0);
}
fn sigmoid1(v: f32) -> f32 {
  let e = exp(-abs(v));
  return select(e / (1.0 + e), 1.0 / (1.0 + e), v >= 0.0);
}
`;

export const DN_CONV_WGSL = /* wgsl */ `
struct CP { convDim: u32, K: u32, projStride: u32, sLen: u32, stateLen: u32, _a: u32, _b: u32, _c: u32 };
@group(0) @binding(0) var<uniform> P: CP;
@group(0) @binding(1) var<storage, read> PROJ: array<f32>;
@group(0) @binding(2) var<storage, read> ST: array<f32>;
@group(0) @binding(3) var<storage, read> CW: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
@group(0) @binding(5) var<storage, read_write> SNAP: array<f32>;
${STEP_STRUCT}
${SILU_FN}

@compute @workgroup_size(${DN_WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let ch = wid.x * ${DN_WG}u + lid.x;
  let t = wid.y;
  if (ch >= P.convDim) { return; }
  let slot = S.pos0 - S.snapBase + t;
  var acc = 0.0;
  for (var j = 0u; j < P.K; j = j + 1u) {
    let i = i32(t) + i32(j) - i32(P.K) + 1;
    var v = 0.0;
    if (i >= 0) { v = PROJ[u32(i) * P.projStride + ch]; }
    else { v = ST[P.sLen + u32(i + i32(P.K) - 1) * P.convDim + ch]; }
    acc = acc + CW[ch * P.K + j] * v;
    if (S.snapOn != 0u && j + 1u < P.K) { SNAP[slot * P.stateLen + P.sLen + j * P.convDim + ch] = v; }
  }
  Y[t * P.convDim + ch] = silu1(acc);
}
`;

export const DN_HIST_WGSL = /* wgsl */ `
struct HP { convDim: u32, K: u32, projStride: u32, sLen: u32 };
@group(0) @binding(0) var<uniform> P: HP;
@group(0) @binding(1) var<storage, read> PROJ: array<f32>;
@group(0) @binding(2) var<storage, read_write> ST: array<f32>;
${STEP_STRUCT}

@compute @workgroup_size(${DN_WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ch = gid.x;
  if (ch >= P.convDim) { return; }
  for (var j = 0u; j + 1u < P.K; j = j + 1u) {
    let i = i32(S.T) - i32(P.K) + 1 + i32(j);
    var v = 0.0;
    if (i >= 0) { v = PROJ[u32(i) * P.projStride + ch]; }
    else { v = ST[P.sLen + u32(i + i32(P.K) - 1) * P.convDim + ch]; }
    ST[P.sLen + j * P.convDim + ch] = v;
  }
}
`;

export const DN_PREP_WGSL = /* wgsl */ `
struct PP { nK: u32, dK: u32, convDim: u32, kOff: u32, qScale: f32, _a: u32, _b: u32, _c: u32 };
@group(0) @binding(0) var<uniform> P: PP;
@group(0) @binding(1) var<storage, read_write> Y: array<f32>;
${STEP_STRUCT}
var<workgroup> red: array<f32, ${DN_WG}>;

@compute @workgroup_size(${DN_WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let g = wid.x;
  let t = wid.y;
  let l = lid.x;
  let isK = g >= P.nK;
  let hh = select(g, g - P.nK, isK);
  let base = t * P.convDim + select(0u, P.kOff, isK) + hh * P.dK;
  var ss = 0.0;
  for (var i = l; i < P.dK; i = i + ${DN_WG}u) { let v = Y[base + i]; ss = ss + v * v; }
  red[l] = ss;
  workgroupBarrier();
  for (var st = ${DN_WG / 2}u; st > 0u; st = st >> 1u) {
    if (l < st) { red[l] = red[l] + red[l + st]; }
    workgroupBarrier();
  }
  let den = sqrt(red[0] + 1e-6);
  let extra = select(P.qScale, 1.0, isK);
  for (var i = l; i < P.dK; i = i + ${DN_WG}u) { Y[base + i] = Y[base + i] / den / extra; }
}
`;

/** Uniform words: nK, nV, dK, dV, convDim, projStride, stateLen, bCol, aCol. */
export const DN_REC_PARAM_WORDS = 9;

export function dnRecWGSL(dV: number): string {
  if (dV < 1 || dV > 256) throw new Error(`dnRecWGSL: dV ${dV}`);
  return /* wgsl */ `
struct RP { nK: u32, nV: u32, dK: u32, dV: u32, convDim: u32, projStride: u32, stateLen: u32, bCol: u32, aCol: u32, _a: u32, _b: u32, _c: u32 };
@group(0) @binding(0) var<uniform> P: RP;
@group(0) @binding(1) var<storage, read_write> ST: array<f32>;
@group(0) @binding(2) var<storage, read_write> SNAP: array<f32>;
@group(0) @binding(3) var<storage, read> Y: array<f32>;
@group(0) @binding(4) var<storage, read> PROJ: array<f32>;
@group(0) @binding(5) var<storage, read> DNP: array<f32>;
@group(0) @binding(6) var<storage, read_write> O: array<f32>;
${STEP_STRUCT}
${SILU_FN}

@compute @workgroup_size(${dV})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let j = wid.x;
  let d = lid.x;
  let dK = P.dK;
  let dV = P.dV;
  let kh = (j * P.nK) / P.nV;
  let sj = j * dK * dV;
  let kBase = P.nK * dK + kh * dK;
  let qBase = kh * dK;
  let vBase = 2u * P.nK * dK + j * dV;
  for (var t = 0u; t < S.T; t = t + 1u) {
    let yb = t * P.convDim;
    let pb = t * P.projStride;
    if (S.snapOn != 0u) {
      let slot = S.pos0 - S.snapBase + t;
      for (var i = 0u; i < dK; i = i + 1u) { SNAP[slot * P.stateLen + sj + i * dV + d] = ST[sj + i * dV + d]; }
    }
    let beta = sigmoid1(PROJ[pb + P.bCol + j]);
    let x = PROJ[pb + P.aCol + j] + DNP[P.nV + j];
    let ex = exp(-abs(x));
    // softplus: x > 20 -> x; log1p(e^x) (series for tiny e^x, where 1 + e^x would lose it)
    let ep = exp(min(x, 20.0));
    let sp = select(log(1.0 + ep), ep - 0.5 * ep * ep + ep * ep * ep / 3.0, ep < 0.001);
    let g = -exp(DNP[j]) * select(sp, x, x > 20.0);
    let decay = exp(g);
    var kv = 0.0;
    for (var i = 0u; i < dK; i = i + 1u) {
      let s = ST[sj + i * dV + d] * decay;
      ST[sj + i * dV + d] = s;
      kv = kv + s * Y[yb + kBase + i];
    }
    let u = (Y[yb + vBase + d] - kv) * beta;
    var o = 0.0;
    for (var i = 0u; i < dK; i = i + 1u) {
      let s = ST[sj + i * dV + d] + Y[yb + kBase + i] * u;
      ST[sj + i * dV + d] = s;
      o = o + s * Y[yb + qBase + i];
    }
    O[(t * P.nV + j) * dV + d] = o;
  }
}
`;
}

/** Uniform words: nV, dV, projStride, zCol, eps (f32). */
export const DN_NORM_PARAM_WORDS = 5;

export const DN_OUTNORM_WGSL = /* wgsl */ `
struct NP { nV: u32, dV: u32, projStride: u32, zCol: u32, eps: f32, gateSigmoid: u32, _b: u32, _c: u32 };
@group(0) @binding(0) var<uniform> P: NP;
@group(0) @binding(1) var<storage, read> O: array<f32>;
@group(0) @binding(2) var<storage, read> PROJ: array<f32>;
@group(0) @binding(3) var<storage, read> NW: array<f32>;
@group(0) @binding(4) var<storage, read_write> ON: array<f32>;
${STEP_STRUCT}
${SILU_FN}
var<workgroup> red: array<f32, ${DN_WG}>;

@compute @workgroup_size(${DN_WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x;
  let t = row / P.nV;
  let j = row % P.nV;
  let l = lid.x;
  var ss = 0.0;
  for (var d = l; d < P.dV; d = d + ${DN_WG}u) { let v = O[row * P.dV + d]; ss = ss + v * v; }
  red[l] = ss;
  workgroupBarrier();
  for (var st = ${DN_WG / 2}u; st > 0u; st = st >> 1u) {
    if (l < st) { red[l] = red[l] + red[l + st]; }
    workgroupBarrier();
  }
  let inv = 1.0 / sqrt(red[0] / f32(P.dV) + P.eps);
  for (var d = l; d < P.dV; d = d + ${DN_WG}u) {
    let z = PROJ[t * P.projStride + P.zCol + j * P.dV + d];
    let gz = select(silu1(z), sigmoid1(z), P.gateSigmoid != 0u);
    ON[row * P.dV + d] = (O[row * P.dV + d] * inv * NW[d]) * gz;
  }
}
`;
