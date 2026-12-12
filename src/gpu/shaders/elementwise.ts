/**
 * Elementwise kernels.
 *
 * SILU_MUL: GU is the fused gate|up projection output, one row per token: [gate(I) | up(I)].
 *   ACT[t, c] = silu(GU[t, c]) * GU[t, I + c],  silu(v) = v / (1 + e^-v)
 * For v < 0 the equivalent form v·e^v / (1 + e^v) is used so exp never overflows (no inf in WGSL).
 * Dispatch: 256-thread workgroups over T·rowMul·I/4 vec4s (rowMul = rows per token, 0 = 1; the MoE experts use it
 * for their top-k slots), 2D-folded with P.groupsX.
 *
 * F16_DECODE: test/diagnostic kernel — decodes packed f16 pairs with the same helper the matmul uses,
 * so the tests can verify exact f16 decoding of all 65536 bit patterns on the running GPU.
 */
import { DECODE_FNS, STEP_STRUCT } from './common.js';

export const EW_WG = 256;
/** Uniform words: i4 (I/4), groupsX, rowMul, _. */
export const SILU_PARAM_WORDS = 4;

export const SILU_MUL_WGSL = /* wgsl */ `
struct EP { i4: u32, groupsX: u32, rowMul: u32, _b: u32 };
@group(0) @binding(0) var<uniform> P: EP;
@group(0) @binding(1) var<storage, read> GU: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> ACT: array<vec4<f32>>;
${STEP_STRUCT}

fn silu4(v: vec4<f32>) -> vec4<f32> {
  let e = exp(-abs(v));
  let pos = v / (vec4<f32>(1.0) + e);
  let neg = (v * e) / (vec4<f32>(1.0) + e);
  return select(neg, pos, v >= vec4<f32>(0.0));
}

@compute @workgroup_size(${EW_WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let idx = (wid.x + wid.y * P.groupsX) * ${EW_WG}u + lid.x;
  if (idx >= S.T * max(P.rowMul, 1u) * P.i4) { return; }
  let t = idx / P.i4;
  let c = idx % P.i4;
  let g = GU[t * 2u * P.i4 + c];
  let u = GU[t * 2u * P.i4 + P.i4 + c];
  ACT[idx] = silu4(g) * u;
}
`;

/**
 * GATE_MUL: A[i] *= sigmoid(G[i]) over T·n elements (the full-attention output gate). Bind group layout of 'silu'
 * (uniform, ro, rw): G read-only, A read-write. Uniform words: n, groupsX, _, _.
 */
export const GATE_MUL_WGSL = /* wgsl */ `
struct GP { n: u32, groupsX: u32, _a: u32, _b: u32 };
@group(0) @binding(0) var<uniform> P: GP;
@group(0) @binding(1) var<storage, read> G: array<f32>;
@group(0) @binding(2) var<storage, read_write> A: array<f32>;
${STEP_STRUCT}

@compute @workgroup_size(${EW_WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let idx = (wid.x + wid.y * P.groupsX) * ${EW_WG}u + lid.x;
  if (idx >= S.T * P.n) { return; }
  let v = G[idx];
  let e = exp(-abs(v));
  let sg = select(e / (1.0 + e), 1.0 / (1.0 + e), v >= 0.0);
  A[idx] = A[idx] * sg;
}
`;

/**
 * COPY: Y[i] = X[i] over T·n elements (loop norm: the normalized rows are copied back onto the residual stream, the rmsnorm
 * kernel is not in place). Bind group layout of 'silu' (uniform, ro, rw). Uniform words: n, groupsX, _, _.
 */
export const COPY_WGSL = /* wgsl */ `
struct CP { n: u32, groupsX: u32, _a: u32, _b: u32 };
@group(0) @binding(0) var<uniform> P: CP;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
${STEP_STRUCT}

@compute @workgroup_size(${EW_WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let idx = (wid.x + wid.y * P.groupsX) * ${EW_WG}u + lid.x;
  if (idx >= S.T * P.n) { return; }
  Y[idx] = X[idx];
}
`;

export const F16_DECODE_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> IN: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> OUT: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> MODE: vec4<u32>;
${DECODE_FNS}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * 65535u * 64u;
  if (i >= arrayLength(&IN)) { return; }
  let w = IN[i];
  if (MODE.x == 0u) { OUT[i] = f16x2(w.x, w.y); } else { OUT[i] = bf16x2(w.x, w.y); }
}
`;
