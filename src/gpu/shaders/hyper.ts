/**
 * Qwen4 hyper-connection and per-layer n-gram embedding (PLE) kernels — same math as src/cpu/hyper.ts.
 * R is the residual stream [T, c·H] (c copies of the hidden state), 256-thread workgroups, fixed-shape tree
 * reductions (deterministic, batch invariant: token t only reads token t's rows and the PLE history before it).
 *
 * HC_NORM (layout rmsnorm: uniform, ro X, rw Y, ro W): Y[t, s, :] = rmsnorm(X[t, s, :]) * W[s, :], workgroup (s, t).
 *   With P.hist = 1 the output row is S.pos0 + t (the PLE conv history) instead of t.
 * HC_SCALE_SILU (layout silu: uniform, ro (unused), rw D): D = silu(D / c) over T·n values.
 * HC_MIX (layout hcmix: uniform, ro N, ro M, ro INJW, rw Hout, rw INJ, rw Z), workgroup t:
 *   Hout[t, i] = (sum_s sigmoid(M[t, s, i]) · N[t, s, i]) / c;  Z[t, :] = 0 (the block's output accumulator);
 *   if P.inject: INJ[t, s] = 2 · sigmoid((INJW[s, :] · N[t, :]) / c).
 * HC_INJECT (layout hcinj: uniform, ro Y, ro INJ, rw R): R[t, s, i] += Y[t, i] · INJ[t, s].
 * PLE_GATE (layout hcinj-like: uniform, ro KN, ro QN, ro VAL, rw V), workgroup (s, t):
 *   g = <KN[t,s,:], QN[t,s,:]> / sqrt(H); g = sign(g)·sqrt(max(|g|, 1e-6)); V[t, s, :] = sigmoid(g) · VAL[t, :].
 * PLE_CONV (layout pleconv: uniform, ro V, ro HIST, ro CW, rw R), one thread per (t, channel):
 *   R[t, ch] += V[t, ch] + silu(sum_j CW[ch, j] · HIST[pos - (K-1-j)·dil, ch])   (rows before position 0 are 0).
 */
import { STEP_STRUCT } from './common.js';

export const HC_WG = 256;

const ACT = /* wgsl */ `
fn silu1(v: f32) -> f32 {
  let e = exp(-abs(v));
  return select((v * e) / (1.0 + e), v / (1.0 + e), v >= 0.0);
}
fn sigmoid1(v: f32) -> f32 {
  let e = exp(-abs(v));
  return select(e / (1.0 + e), 1.0 / (1.0 + e), v >= 0.0);
}
`;

const REDUCE = /* wgsl */ `
var<workgroup> red: array<f32, ${HC_WG}>;
fn reduce(l: u32, v: f32) -> f32 {
  workgroupBarrier();
  red[l] = v;
  workgroupBarrier();
  for (var st = ${HC_WG / 2}u; st > 0u; st = st >> 1u) {
    if (l < st) { red[l] = red[l] + red[l + st]; }
    workgroupBarrier();
  }
  return red[0];
}
`;

/** Uniform words: n4 (H/4), eps (f32), c, hist. */
export const HC_NORM_WGSL = /* wgsl */ `
struct NP { n4: u32, eps: f32, c: u32, hist: u32 };
@group(0) @binding(0) var<uniform> P: NP;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> Y: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> Wn: array<vec4<f32>>;
${STEP_STRUCT}
${REDUCE}
@compute @workgroup_size(${HC_WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let s = wid.x;
  let t = wid.y;
  let l = lid.x;
  let base = (t * P.c + s) * P.n4;
  var ss = 0.0;
  for (var i = l; i < P.n4; i = i + ${HC_WG}u) { let v = X[base + i]; ss = ss + dot(v, v); }
  let tot = reduce(l, ss);
  let inv = 1.0 / sqrt(tot / f32(P.n4 * 4u) + P.eps);
  var ob = base;
  if (P.hist != 0u) { ob = ((S.pos0 + t) * P.c + s) * P.n4; }
  for (var i = l; i < P.n4; i = i + ${HC_WG}u) { Y[ob + i] = (X[base + i] * inv) * Wn[s * P.n4 + i]; }
}
`;

/** Uniform words: n (values per token), groupsX, invC (f32), _. */
export const HC_SCALE_SILU_WGSL = /* wgsl */ `
struct SP { n: u32, groupsX: u32, invC: f32, _a: u32 };
@group(0) @binding(0) var<uniform> P: SP;
@group(0) @binding(1) var<storage, read> UNUSED: array<f32>;
@group(0) @binding(2) var<storage, read_write> D: array<f32>;
${STEP_STRUCT}
${ACT}
@compute @workgroup_size(${HC_WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let idx = (wid.x + wid.y * P.groupsX) * ${HC_WG}u + lid.x;
  if (idx >= S.T * P.n) { return; }
  D[idx] = silu1(D[idx] * P.invC);
}
`;

/** Uniform words: H, c, inject, _. */
export const HC_MIX_WGSL = /* wgsl */ `
struct MP { H: u32, c: u32, inject: u32, _a: u32 };
@group(0) @binding(0) var<uniform> P: MP;
@group(0) @binding(1) var<storage, read> N: array<f32>;
@group(0) @binding(2) var<storage, read> M: array<f32>;
@group(0) @binding(3) var<storage, read> INJW: array<f32>;
@group(0) @binding(4) var<storage, read_write> HOUT: array<f32>;
@group(0) @binding(5) var<storage, read_write> INJ: array<f32>;
@group(0) @binding(6) var<storage, read_write> Z: array<f32>;
${STEP_STRUCT}
${ACT}
${REDUCE}
@compute @workgroup_size(${HC_WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let t = wid.x;
  let l = lid.x;
  let cH = P.c * P.H;
  let invC = 1.0 / f32(P.c);
  for (var i = l; i < P.H; i = i + ${HC_WG}u) {
    var acc = 0.0;
    for (var s = 0u; s < P.c; s = s + 1u) {
      let k = t * cH + s * P.H + i;
      acc = acc + sigmoid1(M[k]) * N[k];
    }
    HOUT[t * P.H + i] = acc * invC;
    if (P.inject != 0u) { Z[t * P.H + i] = 0.0; }
  }
  if (P.inject != 0u) {
    for (var s = 0u; s < P.c; s = s + 1u) {
      var d = 0.0;
      for (var k = l; k < cH; k = k + ${HC_WG}u) { d = d + INJW[s * cH + k] * N[t * cH + k]; }
      let tot = reduce(l, d);
      if (l == 0u) { INJ[t * P.c + s] = 2.0 * sigmoid1(tot * invC); }
    }
  }
}
`;

/** Uniform words: H, c, groupsX, _. */
export const HC_INJECT_WGSL = /* wgsl */ `
struct IP { H: u32, c: u32, groupsX: u32, _a: u32 };
@group(0) @binding(0) var<uniform> P: IP;
@group(0) @binding(1) var<storage, read> Y: array<f32>;
@group(0) @binding(2) var<storage, read> INJ: array<f32>;
@group(0) @binding(3) var<storage, read_write> R: array<f32>;
${STEP_STRUCT}
@compute @workgroup_size(${HC_WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let idx = (wid.x + wid.y * P.groupsX) * ${HC_WG}u + lid.x;
  let cH = P.c * P.H;
  if (idx >= S.T * cH) { return; }
  let t = idx / cH;
  let r = idx % cH;
  let s = r / P.H;
  let i = r % P.H;
  R[idx] = R[idx] + Y[t * P.H + i] * INJ[t * P.c + s];
}
`;

/** Uniform words: H, c, invSqrtH (f32), _. Layout hcinj+1: uniform, ro KN, ro QN, ro VAL, rw V. */
export const PLE_GATE_WGSL = /* wgsl */ `
struct GP { H: u32, c: u32, invSqrtH: f32, _a: u32 };
@group(0) @binding(0) var<uniform> P: GP;
@group(0) @binding(1) var<storage, read> KN: array<f32>;
@group(0) @binding(2) var<storage, read> QN: array<f32>;
@group(0) @binding(3) var<storage, read> VAL: array<f32>;
@group(0) @binding(4) var<storage, read_write> V: array<f32>;
${STEP_STRUCT}
${ACT}
${REDUCE}
@compute @workgroup_size(${HC_WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let s = wid.x;
  let t = wid.y;
  let l = lid.x;
  let o = (t * P.c + s) * P.H;
  var d = 0.0;
  for (var i = l; i < P.H; i = i + ${HC_WG}u) { d = d + KN[o + i] * QN[o + i]; }
  var g = reduce(l, d) * P.invSqrtH;
  g = sign(g) * sqrt(max(abs(g), 1e-6));
  let sg = sigmoid1(g);
  for (var i = l; i < P.H; i = i + ${HC_WG}u) { V[o + i] = sg * VAL[t * P.H + i]; }
}
`;

/** Uniform words: cH, K, dil, groupsX. */
export const PLE_CONV_WGSL = /* wgsl */ `
struct CP { cH: u32, K: u32, dil: u32, groupsX: u32 };
@group(0) @binding(0) var<uniform> P: CP;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read> HIST: array<f32>;
@group(0) @binding(3) var<storage, read> CW: array<f32>;
@group(0) @binding(4) var<storage, read_write> R: array<f32>;
${STEP_STRUCT}
${ACT}
@compute @workgroup_size(${HC_WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let idx = (wid.x + wid.y * P.groupsX) * ${HC_WG}u + lid.x;
  if (idx >= S.T * P.cH) { return; }
  let t = idx / P.cH;
  let ch = idx % P.cH;
  let pos = i32(S.pos0 + t);
  var acc = 0.0;
  for (var j = 0u; j < P.K; j = j + 1u) {
    let src = pos - i32((P.K - 1u - j) * P.dil);
    if (src >= 0) { acc = acc + CW[ch * P.K + j] * HIST[u32(src) * P.cH + ch]; }
  }
  R[idx] = R[idx] + (V[idx] + silu1(acc));
}
`;
