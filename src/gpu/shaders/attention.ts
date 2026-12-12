/**
 * Causal GQA attention over the KV cache, any length up to maxSeq — split-K ("flash decoding") in two
 * deterministic passes:
 *
 *   O[t, h, :] = softmax_j( Q[t,h]·K[j,kvh] / sqrt(hd) ) · V[j, kvh],   j = 0 .. pos0+t,  kvh = h / (nH/nKv)
 *
 * Pass 1  attn-part   grid (nH, T, nSeg), 64 threads. Keys are cut into segments of SEG = 256 absolute
 *         positions; a workgroup handles one segment in chunks of KC = 64 keys with an online softmax
 *         and writes the unnormalized partial (m, l, acc[hd]) to PART[t, h, seg]. Segments beyond the
 *         token's causal length exit immediately (workgroup-uniform).
 *           score phase : thread j scores key c0+j (vec4 dot over hd, independent loads)
 *           chunk max / sum : fixed binary trees in workgroup memory
 *           V phase     : threads = (key slice ks, vec4 dim dv); slice ks accumulates keys ks, ks+KS, …
 *                         with a constant trip count (unrollable, loads pipelined), slices are then added
 *                         in fixed order 0, 1, …, KS-1
 * Pass 2  attn-combine grid (nH, T), 64 threads; thread dv merges the segments in order 0..nSeg-1:
 *           M = max m_s,  out = sum_s e^(m_s-M) acc_s / sum_s e^(m_s-M) l_s
 *
 * Determinism / batch invariance: chunk and segment boundaries are absolute positions, all reductions
 * have a fixed order, so a token's output depends only on (q, K, V, its position) — not on T, pos0,
 * chunking or how many tokens share the dispatch. Prefill == incremental decode, bit for bit.
 * Workgroup memory does not grow with the sequence length; PART holds nSeg = ceil(maxSeq/256) partials.
 * Masked keys never produce infinities: they are excluded with `select`s and clamped addresses.
 * hd must be a multiple of 4 and <= 256.
 *
 * KV cache is f16 (written by qkv-post, see shaders/qkv.ts): Kc / Vc are array<vec2<u32>>, one element
 * = 4 packed halves = one vec4 of a row, decoded with unpack2x16float (exact for every f16 incl.
 * subnormals — core WGSL, no `shader-f16`). Indexing is identical to an f32 vec4 cache, every key
 * (including the token's own) is read from the cache, and the decode is a pure function of the stored
 * bits, so the determinism / batch-invariance guarantees above are unchanged.
 */
import { STEP_STRUCT } from './common.js';

export const ATTN_KC = 64;
export const ATTN_SEG = 256;
/** Uniform words: nH, nKv, group (nH/nKv), scale(f32), nSeg, _, _, _. */
export const ATTN_PARAM_WORDS = 8;

const AP_STRUCT = `struct AP { nH: u32, nKv: u32, group: u32, scale: f32, nSeg: u32, _a: u32, _b: u32, _c: u32 };`;

/** vec4 slots per partial record: (m, l, 0, 0) + hd/4 accumulator vec4s. */
export function attnPartStride4(headDim: number): number {
  return headDim / 4 + 1;
}

export function attentionPartWGSL(headDim: number): string {
  if (headDim % 4 !== 0 || headDim > 256) throw new Error(`attention: unsupported headDim ${headDim}`);
  const KC = ATTN_KC;
  const HD4 = headDim / 4;
  const KS = Math.floor(KC / HD4); // key slices in the V phase
  const KPS = Math.ceil(KC / KS); // keys per slice per chunk
  return /* wgsl */ `
${AP_STRUCT}
@group(0) @binding(0) var<uniform> P: AP;
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> Kc: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> Vc: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> PART: array<vec4<f32>>;
${STEP_STRUCT}
const KC: u32 = ${KC}u;
const SEG: u32 = ${ATTN_SEG}u;
const HD4: u32 = ${HD4}u;
const KS: u32 = ${KS}u;
const KPS: u32 = ${KPS}u;
var<workgroup> qs: array<vec4<f32>, ${HD4}>;
var<workgroup> ps: array<f32, ${KC}>;
var<workgroup> red: array<f32, ${KC}>;
var<workgroup> vs: array<vec4<f32>, ${KS * HD4}>;

fn h4(w: vec2<u32>) -> vec4<f32> {
  return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));
}

@compute @workgroup_size(${KC})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let h = wid.x;
  let t = wid.y;
  let seg = wid.z;
  let j = lid.x;
  let n = S.pos0 + t + 1u;
  let k0 = seg * SEG;
  if (k0 >= n) { return; }
  let kEnd = min(n, k0 + SEG);
  let kvh = h / P.group;
  let qo4 = (t * P.nH + h) * HD4;
  for (var k = j; k < HD4; k = k + KC) { qs[k] = Q[qo4 + k]; }
  workgroupBarrier();
  let dv = j % HD4;
  let ks = j / HD4;
  var m = 0.0;
  var l = 0.0;
  var acc = vec4<f32>(0.0);
  for (var c0 = k0; c0 < kEnd; c0 = c0 + KC) {
    // ---- scores
    let key = c0 + j;
    let valid = key < kEnd;
    let ko = (min(key, kEnd - 1u) * P.nKv + kvh) * HD4;
    var d = 0.0;
    for (var k = 0u; k < HD4; k = k + 1u) { d = d + dot(qs[k], h4(Kc[ko + k])); }
    let s = d * P.scale;
    red[j] = select(-3.0e38, s, valid);
    workgroupBarrier();
    for (var st = KC / 2u; st > 0u; st = st >> 1u) {
      if (j < st) { red[j] = max(red[j], red[j + st]); }
      workgroupBarrier();
    }
    let cm = red[0];
    workgroupBarrier();
    let first = c0 == k0;
    let mNew = select(max(m, cm), cm, first);
    let p = select(0.0, exp(s - mNew), valid);
    ps[j] = p;
    red[j] = p;
    workgroupBarrier();
    for (var st = KC / 2u; st > 0u; st = st >> 1u) {
      if (j < st) { red[j] = red[j] + red[j + st]; }
      workgroupBarrier();
    }
    let csum = red[0];
    let alpha = select(exp(m - mNew), 0.0, first);
    l = l * alpha + csum;
    // ---- V: slice ks accumulates keys ks, ks+KS, ... of this chunk
    if (ks < KS) {
      var a = vec4<f32>(0.0);
      for (var i = 0u; i < KPS; i = i + 1u) {
        let jj = min(ks + i * KS, KC - 1u);
        let pj = select(0.0, ps[jj], ks + i * KS < KC);
        let vk = min(c0 + jj, kEnd - 1u);
        a = a + pj * h4(Vc[(vk * P.nKv + kvh) * HD4 + dv]);
      }
      vs[ks * HD4 + dv] = a;
    }
    workgroupBarrier();
    if (j < HD4) {
      var cs = vs[j];
      for (var q = 1u; q < KS; q = q + 1u) { cs = cs + vs[q * HD4 + j]; }
      acc = acc * alpha + cs;
    }
    m = mNew;
    workgroupBarrier();
  }
  let base = ((t * P.nH + h) * P.nSeg + seg) * (HD4 + 1u);
  if (j == 0u) { PART[base] = vec4<f32>(m, l, 0.0, 0.0); }
  if (j < HD4) { PART[base + 1u + j] = acc; }
}
`;
}

export function attentionCombineWGSL(headDim: number): string {
  if (headDim % 4 !== 0 || headDim > 256) throw new Error(`attention: unsupported headDim ${headDim}`);
  const HD4 = headDim / 4;
  return /* wgsl */ `
${AP_STRUCT}
@group(0) @binding(0) var<uniform> P: AP;
@group(0) @binding(1) var<storage, read> PART: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> O: array<vec4<f32>>;
${STEP_STRUCT}
const SEG: u32 = ${ATTN_SEG}u;
const HD4: u32 = ${HD4}u;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let h = wid.x;
  let t = wid.y;
  let j = lid.x;
  if (j >= HD4) { return; }
  let n = S.pos0 + t + 1u;
  let ns = (n + SEG - 1u) / SEG;
  let base = (t * P.nH + h) * P.nSeg * (HD4 + 1u);
  var M = PART[base].x;
  for (var s = 1u; s < ns; s = s + 1u) { M = max(M, PART[base + s * (HD4 + 1u)].x); }
  var L = 0.0;
  var o = vec4<f32>(0.0);
  for (var s = 0u; s < ns; s = s + 1u) {
    let b = base + s * (HD4 + 1u);
    let ml = PART[b];
    let f = exp(ml.x - M);
    L = L + f * ml.y;
    o = o + f * PART[b + 1u + j];
  }
  O[(t * P.nH + h) * HD4 + j] = o / L;
}
`;
}
