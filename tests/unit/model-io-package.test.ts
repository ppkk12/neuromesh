import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { createServer, type Server } from 'node:http';
import { readFile, writeFile, readdir } from 'node:fs/promises';
import { join, normalize } from 'node:path';
import type { AddressInfo } from 'node:net';
import { syntheticModel } from '../../src/model/synthetic.js';
import {
  fsSource,
  httpSource,
  loadShards,
  PackageWriter,
  readManifest,
  sha256Hex,
  shardIdsFor,
  SHARD_ALIGN,
  writePackage,
  type PackageSource,
  type PackageTensorInput,
} from '../../src/model/package.js';
import { bitEqual } from '../../src/core/math.js';
import { canonicalOrder } from '../../src/model/convert.js';
import { cpuLogits, makeTmp, TOKS } from './model-io-helpers.js';

/** Wraps a real source and records every path read (to prove partial loading). */
function recording(src: PackageSource): PackageSource & { reads: string[] } {
  const reads: string[] = [];
  return {
    reads,
    readFile: (p) => {
      reads.push(p);
      return src.readFile(p);
    },
  };
}

describe('model package', () => {
  let tmp: { dir: string; cleanup: () => Promise<void> };
  beforeAll(async () => (tmp = await makeTmp('pkg')));
  afterAll(() => tmp.cleanup());

  const w = syntheticModel({ seed: 42, dtype: 'q8_0' });
  const L = w.config.numLayers;

  it('writes manifest + per-layer shards with 64-byte aligned tensors and correct sha256', async () => {
    const dir = join(tmp.dir, 'q8');
    const m = await writePackage(dir, w, { modelId: 'synthetic-q8' });
    const files = (await readdir(dir)).sort();
    expect(files).toEqual(['embed.nmw', 'head.nmw', ...Array.from({ length: L }, (_, i) => `layer-00${i}.nmw`), 'manifest.json'].sort());
    expect(m.shards.map((s) => s.id)).toEqual(['embed', ...Array.from({ length: L }, (_, i) => `layer.${i}`), 'head']);
    expect(m.shards.at(-1)!.tensors.map((t) => t.name)).toEqual(['final_norm']); // tied: no lm_head
    for (const s of m.shards) {
      const bytes = new Uint8Array(await readFile(join(dir, s.file)));
      expect(bytes.byteLength).toBe(s.bytes);
      expect(await sha256Hex(bytes)).toBe(s.sha256);
      for (const t of s.tensors) {
        expect(t.offset % SHARD_ALIGN).toBe(0);
        expect(Array.from(bytes.subarray(t.offset, t.offset + t.bytes))).toEqual(Array.from(w.tensors.get(t.name)!.data));
      }
    }
    expect(m.totalBytes).toBe(m.shards.reduce((a, s) => a + s.bytes, 0));
    expect(await readManifest(fsSource(dir))).toEqual(m);
  });

  it('full load gives bit-identical logits to the in-memory model', async () => {
    const dir = join(tmp.dir, 'q8');
    const src = fsSource(dir);
    const m = await readManifest(src);
    const lw = await loadShards(src, m, m.shards.map((s) => s.id));
    expect(lw.tensors.size).toBe(w.tensors.size);
    for (const t of lw.tensors.values()) expect(t.data.byteOffset % SHARD_ALIGN).toBe(0);
    expect(bitEqual(await cpuLogits(lw, TOKS), await cpuLogits(w, TOKS))).toBe(true);
  });

  it('partial loading reads only the requested shards; split stages reproduce the logits exactly', async () => {
    const dir = join(tmp.dir, 'q8');
    const src = recording(fsSource(dir));
    const m = await readManifest(src);
    // origin: embed + layers [0,2) + head ; remote: layers [2,6)
    const originIds = shardIdsFor(m, { embed: true, head: true, layers: { start: 0, end: 2 } });
    expect(originIds).toEqual(['embed', 'layer.0', 'layer.1', 'head']);
    const remoteIds = shardIdsFor(m, { layers: { start: 2, end: L } });
    src.reads.length = 0;
    const origin = await loadShards(src, m, originIds);
    expect(src.reads).toEqual(['embed.nmw', 'layer-000.nmw', 'layer-001.nmw', 'head.nmw']);
    src.reads.length = 0;
    const remote = await loadShards(src, m, remoteIds);
    expect(src.reads).toEqual(['layer-002.nmw', 'layer-003.nmw', 'layer-004.nmw', 'layer-005.nmw']);
    expect([...remote.tensors.keys()].every((n) => /^layers\.[2-5]\./.test(n))).toBe(true);
    expect(remote.tensors.has('embed')).toBe(false);
    const split = await cpuLogits(origin, TOKS, [
      { w: origin, start: 0, end: 2 },
      { w: remote, start: 2, end: L },
    ]);
    expect(bitEqual(split, await cpuLogits(w, TOKS))).toBe(true);
    // tied head needs the embed shard
    expect(shardIdsFor(m, { head: true })).toEqual(['embed', 'head']);
    expect(() => shardIdsFor(m, { layers: { start: 3, end: L + 1 } })).toThrow(/bad layer range/);
    await expect(loadShards(src, m, ['layer.99'])).rejects.toThrow(/unknown shard/);
  });

  it('detects tampering via SHA-256 (and size)', async () => {
    const dir = join(tmp.dir, 'tamper');
    const m = await writePackage(dir, w, { modelId: 'tamper' });
    const f = join(dir, 'layer-002.nmw');
    const orig = new Uint8Array(await readFile(f));
    const bad = orig.slice();
    bad[1234] ^= 0x01; // one flipped bit
    await writeFile(f, bad);
    const src = fsSource(dir);
    await expect(loadShards(src, m, ['layer.2'])).rejects.toThrow(/layer\.2.*SHA-256 mismatch/);
    await expect(loadShards(src, m, ['layer.1', 'layer.3'])).resolves.toBeDefined(); // others unaffected
    await expect(loadShards(src, m, ['layer.2'], { verify: false })).resolves.toBeDefined();
    await writeFile(f, orig.subarray(0, orig.length - 1));
    await expect(loadShards(src, m, ['layer.2'], { verify: false })).rejects.toThrow(/bytes, manifest says/);
    // manifest validation rejects unsafe paths and broken structure
    const mf = JSON.parse(await readFile(join(dir, 'manifest.json'), 'utf8'));
    mf.shards[1].file = '../../etc/passwd';
    await writeFile(join(dir, 'manifest.json'), JSON.stringify(mf));
    await expect(readManifest(src)).rejects.toThrow(/unsafe path/);
    await expect(src.readFile('../manifest.json')).rejects.toThrow(/unsafe path/);
  });

  it('streaming writer: out-of-order, chunked input gives the same shards; incomplete input fails', async () => {
    const order = canonicalOrder(w.config).reverse();
    const chunked = function* (): Generator<PackageTensorInput> {
      for (const n of order) {
        const t = w.tensors.get(n)!;
        // split into 3 uneven chunks
        const a = Math.floor(t.data.byteLength / 3);
        const parts = [t.data.subarray(0, a), t.data.subarray(a, a + 7), t.data.subarray(a + 7)];
        yield { name: n, dtype: t.dtype, shape: t.shape, data: parts };
      }
    };
    const m1 = await writePackage(join(tmp.dir, 'stream'), { config: w.config, tensors: chunked() }, { modelId: 's' });
    const m0 = await readManifest(fsSource(join(tmp.dir, 'q8')));
    // per-shard tensor order is the same (one tensor per shard for embed; layer order reversed, so compare by content)
    for (const s of m1.shards) {
      const lw = await loadShards(fsSource(join(tmp.dir, 'stream')), m1, [s.id]);
      for (const [n, t] of lw.tensors) expect(Array.from(t.data)).toEqual(Array.from(w.tensors.get(n)!.data));
    }
    expect(m1.totalBytes).toBe(m0.totalBytes);

    const wr = await PackageWriter.create(join(tmp.dir, 'incomplete'), w.config, { modelId: 'x' });
    const e = w.tensors.get('embed')!;
    await wr.add({ name: 'embed', dtype: e.dtype, shape: e.shape, data: e.data });
    await expect(wr.add({ name: 'embed', dtype: e.dtype, shape: e.shape, data: e.data })).rejects.toThrow(/duplicate/);
    await expect(wr.add({ name: 'layers.0.q', dtype: 'q8_0', shape: [256, 256], data: new Uint8Array(10) })).rejects.toThrow(/bytes, expected/);
    await expect(wr.add({ name: 'layers.0.k', dtype: 'q8_0', shape: [1, 256], data: new Uint8Array(10) })).rejects.toThrow(/shape/);
    await expect(wr.add({ name: 'layers.0.attn_norm', dtype: 'q8_0', shape: [256], data: new Uint8Array(10) })).rejects.toThrow(/must be f32/);
    await expect(wr.finish()).rejects.toThrow(/missing|no tensors/);
  });

  it('untied model puts lm_head in the head shard', async () => {
    const u = syntheticModel({ seed: 8, dtype: 'q4_0', embedDtype: 'q8_0', config: { tieWordEmbeddings: false } });
    const dir = join(tmp.dir, 'untied');
    const m = await writePackage(dir, u, { modelId: 'untied' });
    expect(m.shards.at(-1)!.tensors.map((t) => t.name)).toEqual(['final_norm', 'lm_head']);
    expect(shardIdsFor(m, { head: true })).toEqual(['head']);
    const lw = await loadShards(fsSource(dir), m, m.shards.map((s) => s.id));
    expect(bitEqual(await cpuLogits(lw, TOKS), await cpuLogits(u, TOKS))).toBe(true);
  });

  describe('httpSource through a real HTTP server', () => {
    let server: Server;
    let base: string;
    const served: string[] = [];
    beforeAll(async () => {
      const root = join(tmp.dir, 'q8');
      server = createServer(async (req, res) => {
        const rel = decodeURIComponent(new URL(req.url!, 'http://x').pathname).replace(/^\/pkg\//, '');
        served.push(rel);
        const p = normalize(join(root, rel));
        try {
          if (!p.startsWith(root)) throw new Error('outside');
          const data = await readFile(p);
          res.writeHead(200, { 'content-type': 'application/octet-stream', 'content-length': data.byteLength });
          res.end(data);
        } catch {
          res.writeHead(404).end();
        }
      });
      await new Promise<void>((r) => server.listen(0, '127.0.0.1', r));
      base = `http://127.0.0.1:${(server.address() as AddressInfo).port}/pkg`; // no trailing slash on purpose
    });
    afterAll(() => new Promise<void>((r) => server.close(() => r())));

    it('loads manifest and shards over HTTP with verification', async () => {
      const src = httpSource(base);
      const m = await readManifest(src);
      const ids = shardIdsFor(m, { head: true, layers: { start: 0, end: L } });
      served.length = 0;
      const lw = await loadShards(src, m, ids);
      expect(served).toEqual(['embed.nmw', ...Array.from({ length: L }, (_, i) => `layer-00${i}.nmw`), 'head.nmw']);
      expect(bitEqual(await cpuLogits(lw, TOKS), await cpuLogits(w, TOKS))).toBe(true);
      await expect(src.readFile('nope.nmw')).rejects.toThrow(/404/);
    });
  });
});
