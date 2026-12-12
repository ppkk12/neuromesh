/**
 * KvPayload codec (KV_DATA / KV_IMPORT), little-endian:
 *   0 u32 rangeStart | 4 u32 rangeEnd | 8 u32 length (tokens) | 12 u16 numKvHeads | 14 u16 headDim
 *   16 u8 codec (0 f32, 1 f16) | 17..19 reserved (0) | 20.. per layer: K[length*nKv*hd] then V[same]
 * f32 is bit exact; f16 is RNE-rounded — lossless for executor snapshots, whose KV caches are f16.
 *
 * Recurrent states (hybrid models, KvSnapshot.states): header byte 17 = flags, bit 0 = "state section". Without the
 * flag the layout above is unchanged (v1 payloads stay readable, byte for byte). With it, 20.. is
 *   u32 stateFloats | u8 kind[nLayers] (0 = full attention, 1 = Gated DeltaNet) | per layer in order:
 *   kind 0: K then V (codec as above); kind 1: the layer's state, stateFloats f32 (always bit exact, any codec)
 * The payload length must match exactly (so a declared size can never exceed the bytes actually received).
 */
import type { KvSnapshot } from '../core/executor.js';
import { f16ToF32, f32ToF16 } from '../model/quant.js';
import { ProtocolError } from './frame.js';

export type KvCodec = 'f32' | 'f16';
export const KV_HEADER_BYTES = 20;
/** sanity bound on the layer count a KV payload may declare (largest open models have ~128 layers) */
export const MAX_KV_LAYERS = 4096;
/** flags byte (header offset 17) */
export const KV_FLAG_STATES = 1;

export function encodeKvPayload(s: KvSnapshot, codec: KvCodec): Uint8Array {
  const nLayers = s.range.end - s.range.start;
  if (nLayers < 0 || s.k.length !== nLayers || s.v.length !== nLayers) {
    throw new ProtocolError('bad_payload', `snapshot has ${s.k.length}/${s.v.length} layers, range says ${nLayers}`);
  }
  if (s.numKvHeads > 0xffff || s.headDim > 0xffff) throw new ProtocolError('bad_payload', 'numKvHeads/headDim exceed u16');
  const per = s.length * s.numKvHeads * s.headDim;
  const esz = codec === 'f32' ? 4 : 2;
  const hasStates = !!s.states && s.states.some((x) => x !== null);
  let stateFloats = 0;
  let nState = 0;
  if (hasStates) {
    if (s.states!.length !== nLayers) throw new ProtocolError('bad_payload', `snapshot has ${s.states!.length} states, range says ${nLayers}`);
    for (const st of s.states!) {
      if (!st) continue;
      if (nState === 0) stateFloats = st.length;
      else if (st.length !== stateFloats) throw new ProtocolError('bad_payload', 'layer states differ in size');
      nState++;
    }
    if (stateFloats > 0xffffffff) throw new ProtocolError('bad_payload', 'state exceeds u32');
  }
  const extra = hasStates ? 4 + nLayers + nState * stateFloats * 4 : 0;
  const out = new Uint8Array(KV_HEADER_BYTES + extra + (nLayers - nState) * 2 * per * esz);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, s.range.start, true);
  dv.setUint32(4, s.range.end, true);
  dv.setUint32(8, s.length, true);
  dv.setUint16(12, s.numKvHeads, true);
  dv.setUint16(14, s.headDim, true);
  dv.setUint8(16, codec === 'f32' ? 0 : 1);
  let o = KV_HEADER_BYTES;
  if (hasStates) {
    dv.setUint8(17, KV_FLAG_STATES);
    dv.setUint32(o, stateFloats, true);
    for (let l = 0; l < nLayers; l++) dv.setUint8(o + 4 + l, s.states![l] ? 1 : 0);
    o += 4 + nLayers;
  }
  const put = (a: Float32Array) => {
    if (a.length < per) throw new ProtocolError('bad_payload', `kv array ${a.length} < ${per}`);
    if (codec === 'f32') {
      out.set(new Uint8Array(a.buffer, a.byteOffset, per * 4), o);
      o += per * 4;
    } else {
      for (let i = 0; i < per; i++) dv.setUint16(o + i * 2, f32ToF16(a[i]), true);
      o += per * 2;
    }
  };
  for (let l = 0; l < nLayers; l++) {
    const st = hasStates ? s.states![l] : null;
    if (st) {
      out.set(new Uint8Array(st.buffer, st.byteOffset, stateFloats * 4), o);
      o += stateFloats * 4;
    } else {
      put(s.k[l]);
      put(s.v[l]);
    }
  }
  return out;
}

export function decodeKvPayload(bytes: Uint8Array): KvSnapshot {
  if (bytes.length < KV_HEADER_BYTES) throw new ProtocolError('truncated', 'kv header');
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const start = dv.getUint32(0, true);
  const end = dv.getUint32(4, true);
  const length = dv.getUint32(8, true);
  const numKvHeads = dv.getUint16(12, true);
  const headDim = dv.getUint16(14, true);
  const c = dv.getUint8(16);
  if (c !== 0 && c !== 1) throw new ProtocolError('bad_payload', `unknown kv codec ${c}`);
  if (end < start) throw new ProtocolError('bad_payload', 'kv range end < start');
  const nLayers = end - start;
  if (nLayers > MAX_KV_LAYERS) throw new ProtocolError('bad_payload', `kv range spans ${nLayers} layers (max ${MAX_KV_LAYERS})`);
  if (nLayers > 0 && (numKvHeads === 0 || headDim === 0)) throw new ProtocolError('bad_payload', 'kv numKvHeads/headDim must be > 0');
  const flags = dv.getUint8(17);
  if ((flags & ~KV_FLAG_STATES) !== 0) throw new ProtocolError('bad_payload', `unknown kv flags 0x${flags.toString(16)}`);
  if (dv.getUint16(18, true) !== 0) throw new ProtocolError('bad_payload', 'kv reserved bytes must be 0');
  const hasStates = (flags & KV_FLAG_STATES) !== 0;
  const esz = c === 0 ? 4 : 2;
  const per = length * numKvHeads * headDim;
  let o = KV_HEADER_BYTES;
  let stateFloats = 0;
  let kinds: Uint8Array | null = null;
  let nState = 0;
  if (hasStates) {
    if (bytes.length < KV_HEADER_BYTES + 4 + nLayers) throw new ProtocolError('truncated', 'kv state header');
    stateFloats = dv.getUint32(o, true);
    kinds = bytes.subarray(o + 4, o + 4 + nLayers);
    for (const kd of kinds) {
      if (kd > 1) throw new ProtocolError('bad_payload', `unknown kv layer kind ${kd}`);
      nState += kd;
    }
    o += 4 + nLayers;
  }
  const want = o + nState * stateFloats * 4 + (nLayers - nState) * 2 * per * esz;
  // compare as doubles: all factors are bounded so the product is exact below 2^53 for sane inputs
  if (!Number.isSafeInteger(want) || want !== bytes.length) {
    throw new ProtocolError('length_mismatch', `kv payload ${bytes.length} B, header implies ${want} B`);
  }
  const k: Float32Array[] = [];
  const v: Float32Array[] = [];
  const states: (Float32Array | null)[] = [];
  const take = (): Float32Array => {
    const a = new Float32Array(per);
    if (c === 0) new Uint8Array(a.buffer).set(bytes.subarray(o, o + per * 4));
    else for (let i = 0; i < per; i++) a[i] = f16ToF32(dv.getUint16(o + i * 2, true));
    o += per * esz;
    return a;
  };
  for (let l = 0; l < nLayers; l++) {
    if (kinds && kinds[l] === 1) {
      const a = new Float32Array(stateFloats);
      new Uint8Array(a.buffer).set(bytes.subarray(o, o + stateFloats * 4));
      o += stateFloats * 4;
      k.push(new Float32Array(0));
      v.push(new Float32Array(0));
      states.push(a);
    } else {
      k.push(take());
      v.push(take());
      states.push(null);
    }
  }
  return { range: { start, end }, length, numKvHeads, headDim, k, v, ...(hasStates ? { states } : {}) };
}
