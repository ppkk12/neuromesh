/** Minimal GGUF metadata reader: enough to learn `<arch>.block_count` (layers) from a split's first shard. */
import { open } from 'node:fs/promises';

const SIZES: Record<number, number> = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };

/** parse the key/value section of a GGUF header (pure, on a buffer that holds at least the metadata) */
export function ggufMetadata(buf: Buffer): Record<string, unknown> {
  if (buf.toString('latin1', 0, 4) !== 'GGUF') throw new Error('not a GGUF file');
  let o = 4;
  const version = buf.readUInt32LE(o);
  o += 4;
  if (version < 2) throw new Error(`GGUF v${version} is not supported`);
  o += 8; // tensor count
  const kvCount = Number(buf.readBigUInt64LE(o));
  o += 8;
  const str = (): string => {
    const n = Number(buf.readBigUInt64LE(o));
    o += 8;
    const s = buf.toString('utf8', o, o + n);
    o += n;
    return s;
  };
  const scalar = (t: number): unknown => {
    switch (t) {
      case 0: return buf.readUInt8(o++);
      case 1: return buf.readInt8(o++);
      case 2: { const v = buf.readUInt16LE(o); o += 2; return v; }
      case 3: { const v = buf.readInt16LE(o); o += 2; return v; }
      case 4: { const v = buf.readUInt32LE(o); o += 4; return v; }
      case 5: { const v = buf.readInt32LE(o); o += 4; return v; }
      case 6: { const v = buf.readFloatLE(o); o += 4; return v; }
      case 7: return buf.readUInt8(o++) !== 0;
      case 8: return str();
      case 10: { const v = Number(buf.readBigUInt64LE(o)); o += 8; return v; }
      case 11: { const v = Number(buf.readBigInt64LE(o)); o += 8; return v; }
      case 12: { const v = buf.readDoubleLE(o); o += 8; return v; }
      default: throw new Error(`GGUF value type ${t}`);
    }
  };
  const out: Record<string, unknown> = {};
  for (let i = 0; i < kvCount; i++) {
    const key = str();
    const t = buf.readUInt32LE(o);
    o += 4;
    if (t === 9) {
      const et = buf.readUInt32LE(o);
      o += 4;
      const n = Number(buf.readBigUInt64LE(o));
      o += 8;
      // arrays (tokenizer vocab …) are skipped
      if (et === 8) for (let k = 0; k < n; k++) str();
      else if (SIZES[et] !== undefined) o += SIZES[et]! * n;
      else throw new Error(`GGUF array type ${et}`);
      out[key] = `[array ${n}]`;
    } else {
      out[key] = scalar(t);
    }
  }
  return out;
}

/** layers of the model whose first shard is `file` (undefined if unreadable) */
export async function ggufLayers(file: string): Promise<number | undefined> {
  const fh = await open(file, 'r');
  try {
    // a split's first shard is metadata only (a few MB: the tokenizer arrays dominate)
    const size = (await fh.stat()).size;
    const buf = Buffer.alloc(Math.min(size, 64 * 1024 * 1024));
    await fh.read(buf, 0, buf.length, 0);
    const md = ggufMetadata(buf);
    const arch = md['general.architecture'];
    const n = typeof arch === 'string' ? md[`${arch}.block_count`] : undefined;
    return typeof n === 'number' && n > 0 ? n : undefined;
  } catch {
    return undefined;
  } finally {
    await fh.close();
  }
}
