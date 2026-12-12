/**
 * Link-level fragmentation for transports with a small max message size (WebRTC DataChannel).
 * Applies to whole frames (one frame -> N fragments); orthogonal to frame.ts.
 *
 * Fragment (little-endian), 16 byte header:
 *   0 u8 marker = 0xFA | 1 u8 reserved(0) | 2 u16 index | 4 u16 count | 6 u16 reserved(0)
 *   8 u32 messageId | 12 u32 totalLength | 16.. chunk bytes
 * Every message (even a small one) produces >= 1 fragment so the receiver has one code path.
 * `maxChunk` is the maximum size of a whole fragment including the header.
 * Reliable + ordered-per-message is NOT required: fragments of different messages may interleave and
 * fragments of one message may arrive out of order (index based).
 *
 * Reassembler memory is bounded: per-message `maxTotalBytes`, `maxPartialMessages` concurrent
 * partials, and `maxBufferedBytes` across all partials. When a limit on the number of partials or
 * total buffered bytes would be exceeded the OLDEST partial messages are evicted (self-healing if a
 * sender died mid-message); a single message that declares more than maxTotalBytes is rejected.
 */
import { ProtocolError } from './frame.js';

export const FRAG_MARKER = 0xfa;
export const FRAG_HEADER_BYTES = 16;

export function fragment(frame: Uint8Array, maxChunk: number, messageId: number): Uint8Array[] {
  if (!Number.isInteger(maxChunk) || maxChunk <= FRAG_HEADER_BYTES) {
    throw new ProtocolError('bad_fragment', `maxChunk ${maxChunk} must exceed header ${FRAG_HEADER_BYTES}`);
  }
  if (!Number.isInteger(messageId) || messageId < 0 || messageId > 0xffffffff) throw new ProtocolError('bad_fragment', 'bad messageId');
  const room = maxChunk - FRAG_HEADER_BYTES;
  const count = Math.max(1, Math.ceil(frame.length / room));
  if (count > 0xffff) throw new ProtocolError('oversize', `frame needs ${count} fragments (> 65535)`);
  const out: Uint8Array[] = [];
  for (let i = 0; i < count; i++) {
    const part = frame.subarray(i * room, Math.min(frame.length, (i + 1) * room));
    const f = new Uint8Array(FRAG_HEADER_BYTES + part.length);
    const dv = new DataView(f.buffer);
    dv.setUint8(0, FRAG_MARKER);
    dv.setUint16(2, i, true);
    dv.setUint16(4, count, true);
    dv.setUint32(8, messageId, true);
    dv.setUint32(12, frame.length, true);
    f.set(part, FRAG_HEADER_BYTES);
    out.push(f);
  }
  return out;
}

export interface ReassemblerOptions {
  /** max declared size of one message (default 64 MiB) */
  maxTotalBytes?: number;
  /** max concurrent partial messages (default 16) */
  maxPartialMessages?: number;
  /** max bytes held across all partial messages (default 2 * maxTotalBytes) */
  maxBufferedBytes?: number;
}

interface Partial_ {
  count: number;
  total: number;
  got: number;
  received: number;
  parts: (Uint8Array | undefined)[];
}

export class Reassembler {
  private readonly maxTotal: number;
  private readonly maxPartial: number;
  private readonly maxBuffered: number;
  private readonly partials = new Map<number, Partial_>(); // insertion order == age
  private buffered = 0;
  /** number of partial messages dropped by the memory bounds */
  evicted = 0;

  constructor(opts: ReassemblerOptions = {}) {
    this.maxTotal = opts.maxTotalBytes ?? 64 * 1024 * 1024;
    this.maxPartial = opts.maxPartialMessages ?? 16;
    this.maxBuffered = opts.maxBufferedBytes ?? this.maxTotal * 2;
  }

  get partialCount(): number {
    return this.partials.size;
  }
  get bufferedBytes(): number {
    return this.buffered;
  }

  reset(): void {
    this.partials.clear();
    this.buffered = 0;
  }

  private drop(id: number): void {
    const p = this.partials.get(id);
    if (p) {
      this.buffered -= p.received;
      this.partials.delete(id);
    }
  }

  /** Feed one fragment; returns the complete frame when the last fragment arrives, else null. */
  push(chunk: Uint8Array): Uint8Array | null {
    if (chunk.length < FRAG_HEADER_BYTES) throw new ProtocolError('bad_fragment', 'fragment shorter than header');
    const dv = new DataView(chunk.buffer, chunk.byteOffset, chunk.byteLength);
    if (dv.getUint8(0) !== FRAG_MARKER) throw new ProtocolError('bad_fragment', 'bad fragment marker');
    const index = dv.getUint16(2, true);
    const count = dv.getUint16(4, true);
    const id = dv.getUint32(8, true);
    const total = dv.getUint32(12, true);
    const dataLen = chunk.length - FRAG_HEADER_BYTES;
    if (count === 0 || index >= count) throw new ProtocolError('bad_fragment', `index ${index} / count ${count}`);
    if (total > this.maxTotal) throw new ProtocolError('oversize', `message ${total} B > max ${this.maxTotal} B`);
    if (dataLen > total) throw new ProtocolError('bad_fragment', 'fragment larger than message');

    let p = this.partials.get(id);
    if (!p) {
      // make room (evict oldest) before admitting a new partial
      while (this.partials.size >= this.maxPartial || this.buffered + total > this.maxBuffered) {
        const oldest = this.partials.keys().next();
        if (oldest.done) break;
        this.drop(oldest.value);
        this.evicted++;
      }
      p = { count, total, got: 0, received: 0, parts: new Array(count) };
      this.partials.set(id, p);
      this.buffered += 0;
    } else if (p.count !== count || p.total !== total) {
      this.drop(id);
      throw new ProtocolError('bad_fragment', `inconsistent header for message ${id}`);
    }
    if (p.parts[index] !== undefined) {
      this.drop(id);
      throw new ProtocolError('bad_fragment', `duplicate fragment ${index} of message ${id}`);
    }
    if (p.received + dataLen > total) {
      this.drop(id);
      throw new ProtocolError('bad_fragment', `message ${id} exceeds declared size`);
    }
    p.parts[index] = chunk.subarray(FRAG_HEADER_BYTES);
    p.got++;
    p.received += dataLen;
    this.buffered += dataLen;
    if (p.got < p.count) return null;

    this.drop(id);
    if (p.received !== total) throw new ProtocolError('bad_fragment', `message ${id}: ${p.received} B != declared ${total} B`);
    const out = new Uint8Array(total);
    let o = 0;
    for (const part of p.parts) {
      out.set(part!, o);
      o += part!.length;
    }
    return out;
  }
}
