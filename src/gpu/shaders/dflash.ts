/**
 * WGSL kernels of the DFlash2 drafter backbone (src/gpu/dflash.ts). All f32, auto bind-group layouts, group(0) only:
 * binding 0 = static uniform of the dispatch, binding 1 = the per-call dynamic uniform `D { pos0, nk }`, then storage buffers.
 * Matrix products reuse the shared matmul kernel (src/gpu/matrix.ts planMatmul); everything here is the small glue the
 * target executors do not have: row RMSNorm with arbitrary row length, the dynamic two-tap grouped convolution, per-head
 * QK-norm + RoPE writing a plain f32 K/V cache, and non-causal block attention over [context ; block].
 */

export const DF_WG = 256;

const HEAD = /* wgsl */ `
struct DYN { pos0: u32, nk: u32, _a: u32, _b: u32 };
@group(0) @binding(1) var<uniform> D: DYN;
`;

/** one workgroup per row; P: n, eps */
export const DF_RMSNORM_WGSL = /* wgsl */ `
struct P_ { n: u32, eps: f32, _a: u32, _b: u32 };
@group(0) @binding(0) var<uniform> P: P_;
${HEAD}
@group(0) @binding(2) var<storage, read> X: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<storage, read> W: array<f32>;
var<workgroup> red: array<f32, ${DF_WG}>;
@compute @workgroup_size(${DF_WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let _keep = D.pos0;
  let base = wid.x * P.n;
  var ss = 0.0;
  for (var i = lid.x; i < P.n; i = i + ${DF_WG}u) { let v = X[base + i]; ss = ss + v * v; }
  red[lid.x] = ss;
  workgroupBarrier();
  for (var st = ${DF_WG / 2}u; st > 0u; st = st >> 1u) {
    if (lid.x < st) { red[lid.x] = red[lid.x] + red[lid.x + st]; }
    workgroupBarrier();
  }
  let inv = 1.0 / sqrt(red[0] / f32(P.n) + P.eps);
  for (var i = lid.x; i < P.n; i = i + ${DF_WG}u) { Y[base + i] = X[base + i] * inv * W[i]; }
}
`;

/**
 * Dynamic two-(or more-)tap grouped convolution of a block. Thread per (row, channel); rows are consecutive blocks of
 * P.block rows. Delta layout [rows, 2, taps, groups]. acc != 0: Y += result (residual add), else Y = result.
 * P: H, group, taps, side, acc, block, groups, total
 */
export const DF_CONV_WGSL = /* wgsl */ `
struct P_ { H: u32, group: u32, taps: u32, side: u32, acc: u32, block: u32, groups: u32, total: u32 };
@group(0) @binding(0) var<uniform> P: P_;
${HEAD}
@group(0) @binding(2) var<storage, read> X: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<storage, read> Dl: array<f32>;
@group(0) @binding(5) var<storage, read> Base: array<f32>;
@compute @workgroup_size(${DF_WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = gid.x + gid.y * nwg.x * ${DF_WG}u;
  if (idx >= P.total) { return; }
  let _keep = D.pos0;
  let row = idx / P.H;
  let ch = idx % P.H;
  let pos = row % P.block;
  let gi = ch / P.group;
  var acc = 0.0;
  for (var tap = 0u; tap < P.taps; tap = tap + 1u) {
    if (pos < tap) { continue; }
    let coef = Base[(P.side * P.taps + tap) * P.H + ch] + Dl[row * 2u * P.taps * P.groups + (P.side * P.taps + tap) * P.groups + gi];
    acc = acc + coef * X[(row - tap) * P.H + ch];
  }
  if (P.acc != 0u) { Y[idx] = Y[idx] + acc; } else { Y[idx] = acc; }
}
`;

/**
 * Per-head RMSNorm + neox RoPE. Workgroup per (row, head slot): slots [0, nQ) are query heads (normalized+rotated in place in Q,
 * row stride qStride), slots [nQ, nQ+nKv) are key heads (normalized+rotated, written to the K cache row pos0+row) whose value head
 * (KV[row, kvd + h*hd ..]) is copied to the V cache. Position of row r = D.pos0 + r.
 * P: nQ, nKv, hd, qStride, kvStride, kvd(cache row stride), eps, _
 */
export const DF_QKPOST_WGSL = /* wgsl */ `
struct P_ { nQ: u32, nKv: u32, hd: u32, qStride: u32, kvStride: u32, kvd: u32, eps: f32, _a: u32 };
@group(0) @binding(0) var<uniform> P: P_;
${HEAD}
@group(0) @binding(2) var<storage, read_write> Q: array<f32>;
@group(0) @binding(3) var<storage, read> KV: array<f32>;
@group(0) @binding(4) var<storage, read> QN: array<f32>;
@group(0) @binding(5) var<storage, read> KN: array<f32>;
@group(0) @binding(6) var<storage, read> COS: array<f32>;
@group(0) @binding(7) var<storage, read> SIN: array<f32>;
@group(0) @binding(8) var<storage, read_write> KC: array<f32>;
@group(0) @binding(9) var<storage, read_write> VC: array<f32>;
var<workgroup> xs: array<f32, 256>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x;
  let slot = wid.y;
  let t = lid.x;
  let isQ = slot < P.nQ;
  let h = select(slot - P.nQ, slot, isQ);
  var src = 0u;
  if (isQ) { src = row * P.qStride + h * P.hd; } else { src = row * P.kvStride + h * P.hd; }
  var v = 0.0;
  if (t < P.hd) { if (isQ) { v = Q[src + t]; } else { v = KV[src + t]; } }
  red[t] = v * v;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st = st >> 1u) {
    if (t < st) { red[t] = red[t] + red[t + st]; }
    workgroupBarrier();
  }
  let inv = 1.0 / sqrt(red[0] / f32(P.hd) + P.eps);
  if (t < P.hd) {
    var w = 0.0;
    if (isQ) { w = QN[t]; } else { w = KN[t]; }
    xs[t] = v * inv * w;
  }
  workgroupBarrier();
  let half = P.hd / 2u;
  let pos = D.pos0 + row;
  if (t < P.hd) {
    var o = 0.0;
    if (t < half) { o = xs[t] * COS[pos * half + t] - xs[t + half] * SIN[pos * half + t]; }
    else { o = xs[t] * COS[pos * half + t - half] + xs[t - half] * SIN[pos * half + t - half]; }
    if (isQ) { Q[src + t] = o; }
    else {
      let dst = pos * P.kvd + h * P.hd + t;
      KC[dst] = o;
      VC[dst] = KV[row * P.kvStride + P.kvd + h * P.hd + t];
    }
  }
}
`;

/**
 * Non-causal attention of the block rows over keys 0 .. D.nk-1 (context + block, f32 cache). Workgroup (128) per (row, head);
 * online softmax over tiles of 128 keys. GQA: kv head = head / rep.
 * P: nH, nKv, hd, qStride, kvd, outStride, scale, _
 */
export const DF_ATTN_WGSL = /* wgsl */ `
struct P_ { nH: u32, nKv: u32, hd: u32, qStride: u32, kvd: u32, outStride: u32, scale: f32, _a: u32 };
@group(0) @binding(0) var<uniform> P: P_;
${HEAD}
@group(0) @binding(2) var<storage, read> Q: array<f32>;
@group(0) @binding(3) var<storage, read> KC: array<f32>;
@group(0) @binding(4) var<storage, read> VC: array<f32>;
@group(0) @binding(5) var<storage, read_write> O: array<f32>;
var<workgroup> qs: array<f32, 256>;
var<workgroup> sh: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x;
  let head = wid.y;
  let t = lid.x;
  let kvh = head / (P.nH / P.nKv);
  for (var d = t; d < P.hd; d = d + 128u) { qs[d] = Q[row * P.qStride + head * P.hd + d]; }
  workgroupBarrier();
  var m = -3.0e38;
  var l = 0.0;
  var acc0 = 0.0;
  var acc1 = 0.0;
  let nk = D.nk;
  for (var j0 = 0u; j0 < nk; j0 = j0 + 128u) {
    let j = j0 + t;
    var s = -3.0e38;
    if (j < nk) {
      var dt = 0.0;
      let ko = j * P.kvd + kvh * P.hd;
      for (var d = 0u; d < P.hd; d = d + 1u) { dt = dt + qs[d] * KC[ko + d]; }
      s = dt * P.scale;
    }
    sh[t] = s;
    workgroupBarrier();
    var tm = -3.0e38;
    let len = min(128u, nk - j0);
    for (var jj = 0u; jj < len; jj = jj + 1u) { tm = max(tm, sh[jj]); }
    let mn = max(m, tm);
    let f = exp(m - mn);
    l = l * f;
    acc0 = acc0 * f;
    acc1 = acc1 * f;
    m = mn;
    for (var jj = 0u; jj < len; jj = jj + 1u) {
      let p = exp(sh[jj] - m);
      l = l + p;
      let vo = (j0 + jj) * P.kvd + kvh * P.hd;
      acc0 = acc0 + p * VC[vo + t];
      if (t + 128u < P.hd) { acc1 = acc1 + p * VC[vo + t + 128u]; }
    }
    workgroupBarrier();
  }
  let ob = row * P.outStride + head * P.hd;
  if (t < P.hd) { O[ob + t] = acc0 / l; }
  if (t + 128u < P.hd) { O[ob + t + 128u] = acc1 / l; }
}
`;

/** ACT[r, c] = silu(GU[r, c]) * GU[r, I + c]. P: I, total */
export const DF_SILU_WGSL = /* wgsl */ `
struct P_ { I: u32, total: u32, _a: u32, _b: u32 };
@group(0) @binding(0) var<uniform> P: P_;
${HEAD}
@group(0) @binding(2) var<storage, read> GU: array<f32>;
@group(0) @binding(3) var<storage, read_write> ACT: array<f32>;
@compute @workgroup_size(${DF_WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = gid.x + gid.y * nwg.x * ${DF_WG}u;
  if (idx >= P.total) { return; }
  let _keep = D.pos0;
  let r = idx / P.I;
  let c = idx % P.I;
  let g = GU[r * 2u * P.I + c];
  let e = exp(-abs(g));
  var s = 0.0;
  if (g >= 0.0) { s = g / (1.0 + e); } else { s = g * e / (1.0 + e); }
  ACT[idx] = s * GU[r * 2u * P.I + P.I + c];
}
`;
