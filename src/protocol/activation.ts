/**
 * Activation codecs for FORWARD frames. Activations are f32 row-major [nTok, hidden]; every
 * token row is encoded independently (so a stage can decode rows in any order).
 *
 *  - f32 : raw little-endian f32 (bit exact, NaN/Inf pass through).
 *  - f16 : RNE-rounded f16 (overflow -> Inf, as in IEEE).
 *  - q8  : per row `f16 scale[hidden/32]` then `int8 q[hidden]`; per 32-block d = amax/127
 *          (rounded to f16 first, the decoder uses the same f16 d), q = roundHalfAway(x/d) clamped to
 *          +-127, x' = d*q. A block with amax == 0 gets scale 0 (decodes to exact zeros).
 *          bytes/token = hidden * 1.0625.
 *  - q8o : per row `u16 nOutliers`, `nOutliers x {u16 index, f32 value}` (largest |value| first),
 *          then the q8 body computed on the row with outlier positions zeroed.
 *          outliers = elements with |x| > 6*rms(rest of the row), iterated (see selectOutliers),
 *          at most max(4, hidden/64).
 *          Protects the few huge residual-stream channels from inflating block scales.
 *
 * Non-finite input: for q8/q8o NaN is treated as 0 and +-Inf as 0 as well (a quantized
 * wire format cannot carry them); the row rms ignores non-finite values. f32/f16 pass them through.
 * q8/q8o require hidden % 32 == 0 (hidden <= 65535 for q8o because indices are u16).
 *
 * ActivationPayload (FORWARD payload):
 *   0 u32 pos0 | 4 u32 nTok | 8 u32 hidden | 12 u8 codec (0 f32,1 f16,2 q8,3 q8o) | 13 u8 hop
 *   14 u16 flags (0) | 16 u32 dataLength | 20.. data
 *
 * Bulk data is written through typed arrays, i.e. the host must be little-endian (true for all
 * browsers / Node targets we support); headers use DataView with explicit endianness.
 */
import { f16ToF32, f32ToF16, roundHalfAway } from '../model/quant.js';
import { ProtocolError } from './frame.js';

export type ActCodec = 'f32' | 'f16' | 'q8' | 'q8o';

export const ACT_HEADER_BYTES = 20;
const CODEC_IDS: Record<ActCodec, number> = { f32: 0, f16: 1, q8: 2, q8o: 3 };
const CODEC_NAMES: ActCodec[] = ['f32', 'f16', 'q8', 'q8o'];
const QB = 32;
const OUTLIER_RMS_FACTOR = 6;
const MAX_F16 = 65504;
/** Sanity bound on nTok*hidden accepted from the wire (1 Gi elements would be 4 GiB). */
const MAX_ELEMS = 1 << 28;

export function codecId(c: ActCodec): number {
  return CODEC_IDS[c];
}

export function maxOutliers(hidden: number): number {
  return Math.max(4, Math.floor(hidden / 64));
}

/** Encoded bytes of one token row. For q8o: `nOutliers` outliers (default 0 = lower bound). */
export function bytesPerToken(hidden: number, codec: ActCodec, nOutliers = 0): number {
  switch (codec) {
    case 'f32':
      return hidden * 4;
    case 'f16':
      return hidden * 2;
    case 'q8':
      return hidden + (hidden / QB) * 2;
    case 'q8o':
      return 2 + nOutliers * 6 + hidden + (hidden / QB) * 2;
  }
}

function checkShape(nTok: number, hidden: number, codec: ActCodec): void {
  if (!Number.isInteger(nTok) || nTok < 0 || !Number.isInteger(hidden) || hidden <= 0) {
    throw new ProtocolError('bad_payload', `bad shape nTok=${nTok} hidden=${hidden}`);
  }
  if (nTok * hidden > MAX_ELEMS) throw new ProtocolError('oversize', `nTok*hidden = ${nTok * hidden} too large`);
  if ((codec === 'q8' || codec === 'q8o') && hidden % QB !== 0) {
    throw new ProtocolError('bad_payload', `codec ${codec} needs hidden % 32 == 0 (got ${hidden})`);
  }
  if (codec === 'q8o' && hidden > 0xffff) throw new ProtocolError('bad_payload', 'q8o needs hidden <= 65535');
}

function finiteOrZero(v: number): number {
  return Number.isFinite(v) ? v : 0;
}

/** Quantize one row (already sanitized) into `out` at `o`; returns new offset. */
function quantRowQ8(row: Float32Array, rowOff: number, hidden: number, skip: Set<number> | null, dv: DataView, out: Uint8Array, o: number): number {
  const nb = hidden / QB;
  const qOff = o + nb * 2;
  for (let b = 0; b < nb; b++) {
    const base = rowOff + b * QB;
    let amax = 0;
    for (let j = 0; j < QB; j++) {
      const idx = b * QB + j;
      if (skip !== null && skip.has(idx)) continue;
      const a = Math.abs(finiteOrZero(row[base + j]));
      if (a > amax) amax = a;
    }
    let d16 = f32ToF16(Math.min(amax / 127, MAX_F16));
    let d = f16ToF32(d16);
    if (d === 0) {
      d16 = 0;
      d = 0;
    }
    dv.setUint16(o + b * 2, d16, true);
    if (d === 0) continue; // q bytes stay 0
    const id = 1 / d;
    for (let j = 0; j < QB; j++) {
      const idx = b * QB + j;
      if (skip !== null && skip.has(idx)) continue;
      let q = roundHalfAway(finiteOrZero(row[base + j]) * id);
      if (q > 127) q = 127;
      else if (q < -127) q = -127;
      out[qOff + idx] = q & 0xff;
    }
  }
  return qOff + hidden;
}

function dequantRowQ8(data: Uint8Array, dv: DataView, o: number, hidden: number, x: Float32Array, xOff: number): number {
  const nb = hidden / QB;
  const qOff = o + nb * 2;
  for (let b = 0; b < nb; b++) {
    const d = f16ToF32(dv.getUint16(o + b * 2, true));
    const base = qOff + b * QB;
    for (let j = 0; j < QB; j++) {
      const q = (data[base + j] << 24) >> 24;
      x[xOff + b * QB + j] = d * q;
    }
  }
  return qOff + hidden;
}

/**
 * Robust outlier selection: |x| > 6 * rms of the values NOT yet selected, iterated until no new
 * element qualifies (or the cap is reached). A single-pass rms would include the outliers
 * themselves: on Qwen3's attention-sink token (one channel ~8000, rms ~255) it flags only the
 * largest channel and leaves 800/460/200-sized channels to inflate their block scales.
 * Result: largest |value| first, at most maxOut.
 */
export function selectOutliers(x: Float32Array, base: number, hidden: number, maxOut: number): { idx: number; val: number }[] {
  const picked = new Set<number>();
  for (let iter = 0; iter < 8 && picked.size < maxOut; iter++) {
    let ss = 0;
    let n = 0;
    for (let i = 0; i < hidden; i++) {
      if (picked.has(i)) continue;
      const v = finiteOrZero(x[base + i]);
      ss += v * v;
      n++;
    }
    if (n === 0) break;
    const thr = OUTLIER_RMS_FACTOR * Math.sqrt(ss / n);
    const fresh: number[] = [];
    for (let i = 0; i < hidden; i++) {
      if (picked.has(i)) continue;
      if (Math.abs(finiteOrZero(x[base + i])) > thr) fresh.push(i);
    }
    if (fresh.length === 0) break;
    fresh.sort((a, b) => Math.abs(finiteOrZero(x[base + b])) - Math.abs(finiteOrZero(x[base + a])) || a - b);
    for (const i of fresh) {
      if (picked.size >= maxOut) break;
      picked.add(i);
    }
  }
  const out = [...picked].map((idx) => ({ idx, val: finiteOrZero(x[base + idx]) }));
  out.sort((a, b) => Math.abs(b.val) - Math.abs(a.val) || a.idx - b.idx);
  return out;
}

export function encodeActivations(x: Float32Array, nTok: number, hidden: number, codec: ActCodec): Uint8Array {
  checkShape(nTok, hidden, codec);
  if (x.length !== nTok * hidden) throw new ProtocolError('bad_payload', `x.length ${x.length} != nTok*hidden ${nTok * hidden}`);
  switch (codec) {
    case 'f32': {
      const out = new Uint8Array(x.length * 4);
      out.set(new Uint8Array(x.buffer, x.byteOffset, x.byteLength));
      return out;
    }
    case 'f16': {
      const out = new Uint8Array(x.length * 2);
      const dv = new DataView(out.buffer);
      for (let i = 0; i < x.length; i++) dv.setUint16(i * 2, f32ToF16(x[i]), true);
      return out;
    }
    case 'q8': {
      const out = new Uint8Array(nTok * bytesPerToken(hidden, 'q8'));
      const dv = new DataView(out.buffer);
      let o = 0;
      for (let t = 0; t < nTok; t++) o = quantRowQ8(x, t * hidden, hidden, null, dv, out, o);
      return out;
    }
    case 'q8o': {
      const maxOut = maxOutliers(hidden);
      const rows: { outl: { idx: number; val: number }[] }[] = [];
      let total = 0;
      for (let t = 0; t < nTok; t++) {
        const cand = selectOutliers(x, t * hidden, hidden, maxOut);
        rows.push({ outl: cand });
        total += bytesPerToken(hidden, 'q8o', cand.length);
      }
      const out = new Uint8Array(total);
      const dv = new DataView(out.buffer);
      let o = 0;
      for (let t = 0; t < nTok; t++) {
        const outl = rows[t].outl;
        dv.setUint16(o, outl.length, true);
        o += 2;
        const skip = outl.length ? new Set<number>() : null;
        for (const e of outl) {
          dv.setUint16(o, e.idx, true);
          dv.setFloat32(o + 2, e.val, true);
          o += 6;
          skip!.add(e.idx);
        }
        o = quantRowQ8(x, t * hidden, hidden, skip, dv, out, o);
      }
      return out;
    }
  }
}

export function decodeActivations(data: Uint8Array, nTok: number, hidden: number, codec: ActCodec): Float32Array {
  checkShape(nTok, hidden, codec);
  // Validate the wire size BEFORE allocating the output (a hostile header must not force a huge alloc).
  const minBytes = nTok * bytesPerToken(hidden, codec);
  if (data.length < minBytes) throw new ProtocolError('truncated', `${codec} data ${data.length} B < minimum ${minBytes} B`);
  const x = new Float32Array(nTok * hidden);
  const dv = new DataView(data.buffer, data.byteOffset, data.byteLength);
  switch (codec) {
    case 'f32': {
      if (data.length !== x.length * 4) throw new ProtocolError('length_mismatch', `f32 data ${data.length} B, expected ${x.length * 4} B`);
      new Uint8Array(x.buffer).set(data);
      return x;
    }
    case 'f16': {
      if (data.length !== x.length * 2) throw new ProtocolError('length_mismatch', `f16 data ${data.length} B, expected ${x.length * 2} B`);
      for (let i = 0; i < x.length; i++) x[i] = f16ToF32(dv.getUint16(i * 2, true));
      return x;
    }
    case 'q8': {
      const want = nTok * bytesPerToken(hidden, 'q8');
      if (data.length !== want) throw new ProtocolError('length_mismatch', `q8 data ${data.length} B, expected ${want} B`);
      let o = 0;
      for (let t = 0; t < nTok; t++) o = dequantRowQ8(data, dv, o, hidden, x, t * hidden);
      return x;
    }
    case 'q8o': {
      let o = 0;
      const body = bytesPerToken(hidden, 'q8');
      for (let t = 0; t < nTok; t++) {
        if (o + 2 > data.length) throw new ProtocolError('truncated', 'q8o row header');
        const n = dv.getUint16(o, true);
        o += 2;
        if (n > hidden) throw new ProtocolError('bad_payload', `q8o nOutliers ${n} > hidden`);
        if (o + n * 6 + body > data.length) throw new ProtocolError('truncated', 'q8o row body');
        const oIdx = o;
        o += n * 6;
        o = dequantRowQ8(data, dv, o, hidden, x, t * hidden);
        for (let k = 0; k < n; k++) {
          const idx = dv.getUint16(oIdx + k * 6, true);
          if (idx >= hidden) throw new ProtocolError('bad_payload', `q8o outlier index ${idx} >= hidden`);
          x[t * hidden + idx] = dv.getFloat32(oIdx + k * 6 + 2, true);
        }
      }
      if (o !== data.length) throw new ProtocolError('length_mismatch', `q8o trailing bytes: ${data.length - o}`);
      return x;
    }
  }
}

export interface ActivationPayloadInput {
  pos0: number;
  nTok: number;
  hidden: number;
  codec: ActCodec;
  hop: number;
  data: Float32Array;
}

export interface DecodedActivationPayload {
  pos0: number;
  nTok: number;
  hidden: number;
  codec: ActCodec;
  hop: number;
  x: Float32Array;
  /** size of the encoded data part (bytes on the wire without the 20 B header) */
  dataBytes: number;
}

export function encodeActivationPayload(p: ActivationPayloadInput): Uint8Array {
  if (!Number.isInteger(p.pos0) || p.pos0 < 0 || p.pos0 > 0xffffffff) throw new ProtocolError('bad_payload', `bad pos0 ${p.pos0}`);
  if (!Number.isInteger(p.hop) || p.hop < 0 || p.hop > 255) throw new ProtocolError('bad_payload', `bad hop ${p.hop}`);
  const data = encodeActivations(p.data, p.nTok, p.hidden, p.codec);
  const out = new Uint8Array(ACT_HEADER_BYTES + data.length);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, p.pos0, true);
  dv.setUint32(4, p.nTok, true);
  dv.setUint32(8, p.hidden, true);
  dv.setUint8(12, CODEC_IDS[p.codec]);
  dv.setUint8(13, p.hop);
  dv.setUint16(14, 0, true);
  dv.setUint32(16, data.length, true);
  out.set(data, ACT_HEADER_BYTES);
  return out;
}

export function decodeActivationPayload(bytes: Uint8Array): DecodedActivationPayload {
  if (bytes.length < ACT_HEADER_BYTES) throw new ProtocolError('truncated', 'activation header');
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const pos0 = dv.getUint32(0, true);
  const nTok = dv.getUint32(4, true);
  const hidden = dv.getUint32(8, true);
  const codecIdx = dv.getUint8(12);
  const hop = dv.getUint8(13);
  const flags = dv.getUint16(14, true);
  const dataLength = dv.getUint32(16, true);
  const codec = CODEC_NAMES[codecIdx];
  if (codec === undefined) throw new ProtocolError('bad_payload', `unknown codec ${codecIdx}`);
  if (flags !== 0) throw new ProtocolError('bad_payload', `unsupported flags 0x${flags.toString(16)}`);
  if (dataLength !== bytes.length - ACT_HEADER_BYTES) {
    throw new ProtocolError('length_mismatch', `dataLength ${dataLength} != ${bytes.length - ACT_HEADER_BYTES}`);
  }
  const x = decodeActivations(bytes.subarray(ACT_HEADER_BYTES), nTok, hidden, codec);
  return { pos0, nTok, hidden, codec, hop, x, dataBytes: dataLength };
}
