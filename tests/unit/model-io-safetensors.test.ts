import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { openFileReader, SafetensorsReader, writeSafetensors } from '../../src/model/safetensors.js';
import { bf16ToF32, f16ToF32, f32ToBf16, f32ToF16 } from '../../src/model/quant.js';
import { Rng } from '../../src/model/synthetic.js';
import { makeTmp } from './model-io-helpers.js';

function randf(n: number, seed: number): Float32Array {
  const r = new Rng(seed);
  return new Float32Array(n).map(() => r.normal() * 3);
}

/** Build a safetensors image with a hand-written header (for unsupported dtypes / malformed files). */
function rawFile(header: object, data: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(header));
  const out = new Uint8Array(8 + json.byteLength + data.byteLength);
  new DataView(out.buffer).setBigUint64(0, BigInt(json.byteLength), true);
  out.set(json, 8);
  out.set(data, 8 + json.byteLength);
  return out;
}

describe('safetensors', () => {
  let tmp: { dir: string; cleanup: () => Promise<void> };
  beforeAll(async () => (tmp = await makeTmp('st')));
  afterAll(() => tmp.cleanup());

  const a = randf(6 * 40, 1);
  const b = randf(96, 2);
  const c = randf(3 * 4 * 32, 3);

  const image = () =>
    writeSafetensors(
      [
        { name: 'w.f32', dtype: 'F32', shape: [6, 40], data: a },
        { name: 'w.f16', dtype: 'F16', shape: [96], data: b },
        { name: 'w.bf16', dtype: 'BF16', shape: [3, 4, 32], data: c },
      ],
      { format: 'pt', note: 'hello' },
    );

  it('write -> read round trip (bytes) for F32 / F16 / BF16 with metadata', async () => {
    const img = image();
    const hl = Number(new DataView(img.buffer).getBigUint64(0, true));
    expect(hl % 8).toBe(0); // header padded to 8 bytes
    const r = await SafetensorsReader.fromBytes(img);
    expect(r.header.metadata).toEqual({ format: 'pt', note: 'hello' });
    expect(r.names().sort()).toEqual(['w.bf16', 'w.f16', 'w.f32']);
    expect(r.info('w.bf16').shape).toEqual([3, 4, 32]);
    expect(Array.from(await r.readF32('w.f32'))).toEqual(Array.from(a));
    expect(Array.from(await r.readF32('w.f16'))).toEqual(Array.from(b, (v) => f16ToF32(f32ToF16(v))));
    expect(Array.from(await r.readF32('w.bf16'))).toEqual(Array.from(c, (v) => bf16ToF32(f32ToBf16(v))));
    // raw bf16 bytes are the RNE-rounded bits
    const raw = await r.readRaw('w.bf16');
    const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    for (let i = 0; i < c.length; i++) expect(dv.getUint16(i * 2, true)).toBe(f32ToBf16(c[i]));
  });

  it('raw-byte tensors are stored verbatim and bf16 bits round trip exactly', async () => {
    const bits = new Uint8Array(64 * 2);
    const dv = new DataView(bits.buffer);
    for (let i = 0; i < 64; i++) dv.setUint16(i * 2, (i * 2654435761) & 0x7f7f, true); // arbitrary finite bf16 patterns
    const img = writeSafetensors([{ name: 'x', dtype: 'BF16', shape: [2, 32], data: bits }]);
    const r = await SafetensorsReader.fromBytes(img);
    expect(Array.from(await r.readRaw('x'))).toEqual(Array.from(bits));
    expect(Array.from(await r.readRows('x', 1, 1))).toEqual(Array.from(bits.subarray(64)));
  });

  it('lazy file reader reads only requested ranges and matches the in-memory reader', async () => {
    const file = join(tmp.dir, 'm.safetensors');
    await writeFile(file, image());
    const r = await SafetensorsReader.open(file);
    try {
      expect(Array.from(await r.readF32('w.f32'))).toEqual(Array.from(a));
      const rows = await r.readRows('w.f32', 2, 3);
      expect(rows.byteLength).toBe(3 * 40 * 4);
      expect(Array.from(new Float32Array(rows.buffer, rows.byteOffset, 120))).toEqual(Array.from(a.subarray(80, 200)));
      expect(Array.from(await r.readF32('w.bf16'))).toEqual(Array.from(c, (v) => bf16ToF32(f32ToBf16(v))));
    } finally {
      await r.close();
    }
    // the file reader itself: exact range reads and bounds checks
    const fr = await openFileReader(file);
    try {
      const head = await fr.read(0, 8);
      expect(head.byteLength).toBe(8);
      await expect(fr.read(fr.size - 4, 8)).rejects.toThrow(/out of bounds/);
    } finally {
      await fr.close();
    }
  });

  it('rejects unsupported dtypes clearly but still opens the file', async () => {
    const img = rawFile(
      { ids: { dtype: 'I64', shape: [2], data_offsets: [0, 16] }, w: { dtype: 'F32', shape: [2], data_offsets: [16, 24] } },
      new Uint8Array(24),
    );
    const r = await SafetensorsReader.fromBytes(img);
    expect(await r.readF32('w')).toEqual(new Float32Array(2));
    await expect(r.readRaw('ids')).rejects.toThrow(/unsupported dtype I64.*supported: F32, F16, BF16/);
    expect(() => writeSafetensors([{ name: 'q', dtype: 'F8_E4M3' as never, shape: [1], data: new Uint8Array(1) }])).toThrow(/unsupported dtype/);
  });

  it('rejects malformed files', async () => {
    await expect(SafetensorsReader.fromBytes(new Uint8Array(4))).rejects.toThrow(/shorter than 8/);
    const bad = new Uint8Array(16);
    new DataView(bad.buffer).setBigUint64(0, 1000n, true);
    await expect(SafetensorsReader.fromBytes(bad)).rejects.toThrow(/header length/);
    // offsets inconsistent with shape
    await expect(SafetensorsReader.fromBytes(rawFile({ w: { dtype: 'F32', shape: [3], data_offsets: [0, 8] } }, new Uint8Array(8)))).rejects.toThrow(
      /expected 12/,
    );
    // tensor beyond EOF
    await expect(SafetensorsReader.fromBytes(rawFile({ w: { dtype: 'F32', shape: [4], data_offsets: [0, 16] } }, new Uint8Array(8)))).rejects.toThrow(
      /beyond file size/,
    );
    // data size mismatch in writer
    expect(() => writeSafetensors([{ name: 'w', dtype: 'F16', shape: [4], data: new Uint8Array(6) }])).toThrow(/expected 8/);
  });
});
