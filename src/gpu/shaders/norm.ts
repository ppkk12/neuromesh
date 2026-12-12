/**
 * Row RMSNorm:  Y[t, :] = X[t, :] / sqrt(mean(X[t, :]^2) + eps) * Wn
 *
 * One workgroup (256 threads) per row (= token); rows = Step.T. Each thread sums the squares of the
 * vec4s i, i+256, … in order, then a fixed binary tree combines the 256 partials (deterministic).
 * Per-head RMSNorm (QK-Norm) is fused into the qkv-post kernel (shaders/qkv.ts) instead.
 */
import { STEP_STRUCT } from './common.js';

export const NORM_WG = 256;
/** Uniform words: n4 (row length / 4), eps (f32 bits), _, _. */
export const NORM_PARAM_WORDS = 4;

export const RMSNORM_WGSL = /* wgsl */ `
struct NP { n4: u32, eps: f32, _a: u32, _b: u32 };
@group(0) @binding(0) var<uniform> P: NP;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> Y: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> Wn: array<vec4<f32>>;
${STEP_STRUCT}
const WG: u32 = ${NORM_WG}u;
var<workgroup> red: array<f32, ${NORM_WG}>;

@compute @workgroup_size(${NORM_WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x;
  let i0 = lid.x;
  let base = row * P.n4;
  var ss = 0.0;
  for (var i = i0; i < P.n4; i = i + WG) {
    let v = X[base + i];
    ss = ss + dot(v, v);
  }
  red[i0] = ss;
  workgroupBarrier();
  for (var st = WG / 2u; st > 0u; st = st >> 1u) {
    if (i0 < st) { red[i0] = red[i0] + red[i0 + st]; }
    workgroupBarrier();
  }
  let inv = 1.0 / sqrt(red[0] / f32(P.n4 * 4u) + P.eps);
  for (var i = i0; i < P.n4; i = i + WG) {
    Y[base + i] = (X[base + i] * inv) * Wn[i];
  }
}
`;
