/**
 * "qkv-post": everything between the fused QKV projection and attention, in one dispatch.
 *
 * Input QKV row layout (one row per token, stride qkvStride floats):
 *   [ q head 0 | … | q head nH-1 | k head 0 | … | k head nKv-1 | v head 0 | … | v head nKv-1 ]
 * so head slot `hIdx` (0 .. nH+2·nKv-1) always starts at hIdx·hd.
 *
 * Workgroup (hIdx, t), 128 threads; thread i < hd/2 owns one RoPE pair:
 *   neox   : (i, i + hd/2)       normal : (2i, 2i + 1)
 *   q heads: [per-head RMSNorm with q_norm] -> RoPE -> Q[t, hIdx]                       (f32)
 *   k heads: [per-head RMSNorm with k_norm] -> RoPE -> Kc[pos0 + t, kvh]   (KV-cache write, f16)
 *   v heads: copy                                    -> Vc[pos0 + t, kvh]   (KV-cache write, f16)
 * RoPE cos/sin come from the CPU table (src/model/rope.ts) uploaded as ROPE = [cos(maxSeq·half) | sin(maxSeq·half)];
 * sin/cos are never evaluated in WGSL. NW = [q_norm(hd) | k_norm(hd)] (dummy when qkNorm is off).
 * Partial rotary (rhalf < half, neox only): the table has rhalf columns; element e < rhalf pairs with e + rhalf,
 * elements >= 2·rhalf pass through. The normalized head is staged in workgroup memory (NRM) first because a pair
 * (e, e + rhalf) then belongs to two different threads. Full rotary keeps the per-thread path (same arithmetic).
 *
 * f16 KV cache: Kc / Vc are [maxSeq, nKv, hd] halves stored as packed u32 pairs (element e in bits
 * 16·(e&1) of word e/2, the pack2x16float / unpack2x16float convention), so no `shader-f16` feature is
 * needed. A K/V head is staged in workgroup memory (for neox RoPE a thread's pair (i, i+hd/2) is not
 * adjacent), then thread i writes word i = (2i, 2i+1). Rounding is f32 -> f16 round-to-nearest-even
 * done with integer ops (F32_TO_F16_WGSL), bit-identical to f32ToF16 in src/model/quant.ts incl.
 * subnormals, overflow to ±inf and NaN. pack2x16float is not used: its rounding is implementation
 * defined (Dawn/D3D12 on Intel Xe truncates: 255k of 654k probe values differed from RNE) and it is
 * indeterminate outside the f16 range.
 */
import { STEP_STRUCT } from './common.js';

export const QKV_WG = 128;
/** Uniform words: nH, nKv, hd, half, qkvStride, maxSeq, qkNorm, neox, eps(f32), rhalf (rotated dims / 2), _, _. */
export const QKV_PARAM_WORDS = 12;

/** f32 -> f16 bits, round-to-nearest-even; same algorithm and results as f32ToF16 (src/model/quant.ts). */
export const F32_TO_F16_WGSL = /* wgsl */ `
fn f32ToF16(v: f32) -> u32 {
  let x = bitcast<u32>(v);
  let sign = (x >> 16u) & 0x8000u;
  let ex = (x >> 23u) & 0xffu;
  let mant = x & 0x7fffffu;
  if (ex == 0xffu) { return sign | 0x7c00u | select(0u, 0x200u, mant != 0u); }
  let e = i32(ex) - 112;
  if (e >= 31) { return sign | 0x7c00u; }
  if (e <= 0) {
    if (e < -10) { return sign; }
    let m = mant | 0x800000u;
    let sh = u32(14 - e);
    let hf = 1u << (sh - 1u);
    let rest = m & ((1u << sh) - 1u);
    let r = m >> sh;
    return sign | (r + select(0u, 1u, rest > hf || (rest == hf && (r & 1u) != 0u)));
  }
  let rest = mant & 0x1fffu;
  let r = (u32(e) << 10u) | (mant >> 13u);
  return sign | (r + select(0u, 1u, rest > 0x1000u || (rest == 0x1000u && (r & 1u) != 0u)));
}
`;

export const QKV_POST_WGSL = /* wgsl */ `
struct QP { nH: u32, nKv: u32, hd: u32, half: u32, qkvStride: u32, maxSeq: u32, qkNorm: u32, neox: u32, eps: f32, rhalf: u32, _b: u32, _c: u32 };
@group(0) @binding(0) var<uniform> P: QP;
@group(0) @binding(1) var<storage, read> QKV: array<f32>;
@group(0) @binding(2) var<storage, read_write> Q: array<f32>;
@group(0) @binding(3) var<storage, read_write> Kc: array<u32>;
@group(0) @binding(4) var<storage, read_write> Vc: array<u32>;
@group(0) @binding(5) var<storage, read> ROPE: array<f32>;
@group(0) @binding(6) var<storage, read> NW: array<f32>;
${STEP_STRUCT}
${F32_TO_F16_WGSL}
const WG: u32 = ${QKV_WG}u;
var<workgroup> red: array<f32, ${QKV_WG}>;
var<workgroup> stage: array<f32, ${2 * QKV_WG}>;
var<workgroup> NRM: array<f32, ${2 * QKV_WG}>;

// partial rotary (neox): rotated value of element e of the staged head at position pos
fn ropePartial(e: u32, pos: u32) -> f32 {
  let rh = P.rhalf;
  if (e < rh) {
    let c = ROPE[pos * rh + e];
    let s = ROPE[P.maxSeq * rh + pos * rh + e];
    return NRM[e] * c - NRM[e + rh] * s;
  }
  if (e < 2u * rh) {
    let j = e - rh;
    let c = ROPE[pos * rh + j];
    let s = ROPE[P.maxSeq * rh + pos * rh + j];
    return NRM[e] * c + NRM[j] * s;
  }
  return NRM[e];
}

@compute @workgroup_size(${QKV_WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let hIdx = wid.x;
  let t = wid.y;
  let i = lid.x;
  let pos = S.pos0 + t;
  let inPair = i < P.half;
  let isQ = hIdx < P.nH;
  let isV = hIdx >= P.nH + P.nKv;
  var ia = i;
  var ib = i + P.half;
  if (P.neox == 0u) { ia = 2u * i; ib = 2u * i + 1u; }
  let src = t * P.qkvStride + hIdx * P.hd;
  var a = 0.0;
  var b = 0.0;
  if (inPair) { a = QKV[src + ia]; b = QKV[src + ib]; }
  if (P.qkNorm != 0u && !isV) {
    red[i] = a * a + b * b;
    workgroupBarrier();
    for (var st = WG / 2u; st > 0u; st = st >> 1u) {
      if (i < st) { red[i] = red[i] + red[i + st]; }
      workgroupBarrier();
    }
    let inv = 1.0 / sqrt(red[0] / f32(P.hd) + P.eps);
    if (inPair) {
      let wo = select(P.hd, 0u, isQ);
      a = (a * inv) * NW[wo + ia];
      b = (b * inv) * NW[wo + ib];
    }
  }
  var ra = a;
  var rb = b;
  if (P.rhalf == P.half) {
    if (!isV && inPair) {
      let c = ROPE[pos * P.half + i];
      let s = ROPE[P.maxSeq * P.half + pos * P.half + i];
      ra = a * c - b * s;
      rb = b * c + a * s;
    }
  } else {
    if (inPair) {
      NRM[ia] = a;
      NRM[ib] = b;
    }
    workgroupBarrier();
    if (!isV && inPair) {
      ra = ropePartial(ia, pos);
      rb = ropePartial(ib, pos);
    }
  }
  if (isQ) {
    if (inPair) {
      let o = (t * P.nH + hIdx) * P.hd;
      Q[o + ia] = ra;
      Q[o + ib] = rb;
    }
    return;
  }
  // K or V head (workgroup-uniform): stage the head, then write packed adjacent halves.
  if (inPair) {
    stage[ia] = ra;
    stage[ib] = rb;
  }
  workgroupBarrier();
  if (!inPair) { return; }
  let word = f32ToF16(stage[2u * i]) | (f32ToF16(stage[2u * i + 1u]) << 16u);
  if (isV) {
    let kvh = hIdx - P.nH - P.nKv;
    Vc[((pos * P.nKv + kvh) * P.hd) / 2u + i] = word;
  } else {
    let kvh = hIdx - P.nH;
    Kc[((pos * P.nKv + kvh) * P.hd) / 2u + i] = word;
  }
}
`;
