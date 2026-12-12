/**
 * Review regressions: a peer's manifest / a GGUF header must be rejected cleanly when its numbers are
 * out of shape (negative offsets aliasing the end of a shard, NaN bypassing the context bound, a header
 * length claiming more bytes than the file has).
 */
import { describe, expect, it } from 'vitest';
import { syntheticModel } from '../../src/model/synthetic.js';
import { fsSource, readManifest, validateManifest, writePackage, type ModelManifest } from '../../src/model/package.js';
import { validateConfig } from '../../src/model/config.js';
import { GgufReader } from '../../src/model/gguf.js';
import { makeTmp } from './model-io-helpers.js';

async function manifest(): Promise<ModelManifest> {
  const { dir } = await makeTmp('nm-val-');
  await writePackage(dir, syntheticModel({ seed: 3, config: { numLayers: 2 } }), { modelId: 'val' });
  return readManifest(fsSource(dir));
}

describe('manifest / config validation', () => {
  it('rejects negative or non-integer tensor offsets', async () => {
    const m = await manifest();
    const bad = structuredClone(m);
    bad.shards[1].tensors[0].offset = -64; // -64 % 64 === -0: passed the alignment check before
    expect(() => validateManifest(bad)).toThrow(/offset/);
    const frac = structuredClone(m);
    frac.shards[1].tensors[0].offset = 0.5;
    expect(() => validateManifest(frac)).toThrow(/offset/);
    expect(() => validateManifest(structuredClone(m))).not.toThrow();
  });

  it('rejects non-numeric context length, norm eps, rope theta and bad eos ids', async () => {
    const m = await manifest();
    for (const patch of [{ maxPositionEmbeddings: 'x' }, { maxPositionEmbeddings: NaN }, { rmsNormEps: -1 }, { ropeTheta: 0 }, { eosTokenIds: undefined }, { eosTokenIds: [-1] }, { numLayers: 100000 }]) {
      const cfg = { ...m.config, ...patch } as unknown as ModelManifest['config'];
      expect(() => validateConfig(cfg), JSON.stringify(patch)).toThrow(/invalid model config/);
    }
    expect(() => validateConfig(m.config)).not.toThrow();
  });
});

describe('GGUF header corruption', () => {
  const header = (arrayCount: bigint) => {
    const key = new TextEncoder().encode('general.junk');
    const b = new Uint8Array(4 + 4 + 8 + 8 + 8 + key.length + 4 + 4 + 8);
    const dv = new DataView(b.buffer);
    let o = 0;
    dv.setUint32(o, 0x46554747, true); o += 4; // "GGUF"
    dv.setUint32(o, 3, true); o += 4;
    dv.setBigUint64(o, 0n, true); o += 8; // tensors
    dv.setBigUint64(o, 1n, true); o += 8; // kvs
    dv.setBigUint64(o, BigInt(key.length), true); o += 8;
    b.set(key, o); o += key.length;
    dv.setUint32(o, 9, true); o += 4; // array
    dv.setUint32(o, 0, true); o += 4; // of u8
    dv.setBigUint64(o, arrayCount, true);
    return b;
  };

  it('an array count larger than the file is corrupt (no huge allocation, no re-read of the whole file)', async () => {
    await expect(GgufReader.fromBytes(header(1_000_000_000n))).rejects.toThrow(/corrupt/);
  });

  it('a short array is still read', async () => {
    const h = header(0n);
    const r = await GgufReader.fromBytes(h);
    expect(r.header.metadata.get('general.junk')).toBeDefined();
  });
});
