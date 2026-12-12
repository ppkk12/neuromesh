/**
 * Parallel, memory-bounded shard loading (src/model/shard-stream.ts) and the origin's streaming first load:
 * shards are fetched several at a time but never more than the byte budget waits on the host, a bad shard fails the
 * load, and an origin whose layers arrive while the GPU uploads them computes exactly what a classic load computes.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { fsSource, loadShards, readManifest, shardIdsFor, writePackage, type ModelManifest, type PackageSource } from '../../src/model/package.js';
import { ShardStream, loadShardsParallel } from '../../src/model/shard-stream.js';
import { syntheticModel } from '../../src/model/synthetic.js';
import type { WeightTensor } from '../../src/model/weights.js';
import { Origin, type OriginEvent } from '../../src/node/origin.js';
import { createHeadExecutor, createLayerExecutor, type ComputeBackend } from '../../src/engine/backend.js';
import { LocalSegment, Pipeline } from '../../src/engine/pipeline.js';
import { bitEqual } from '../../src/core/math.js';
import { getGpuContext } from '../../src/gpu/device.js';

const L = 6;
const PROMPT = [11, 205, 37, 480, 3, 99, 150, 7];
let dir = '';
let manifest: ModelManifest;
let gpu = false;

/** fsSource with per-read delays (later reads of the same index finish first sometimes) and concurrency accounting */
function slowSource(inner: PackageSource, opts: { corrupt?: string } = {}) {
  let active = 0;
  const stats = { maxActive: 0, reads: [] as string[] };
  let n = 0;
  const src: PackageSource = {
    async readFile(p: string) {
      const k = n++;
      active++;
      stats.maxActive = Math.max(stats.maxActive, active);
      stats.reads.push(p);
      try {
        await new Promise((r) => setTimeout(r, 5 + ((k * 7) % 4) * 6));
        const d = await inner.readFile(p);
        if (opts.corrupt && p === opts.corrupt) {
          const c = new Uint8Array(d);
          c[c.length - 1] ^= 0xff;
          return c;
        }
        return d;
      } finally {
        active--;
      }
    },
  };
  return { src, stats };
}

beforeAll(async () => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'nm-stream-'));
  const w = syntheticModel({ seed: 7, dtype: 'q8_0', config: { numLayers: L, tieWordEmbeddings: false } });
  manifest = await writePackage(dir, w, { modelId: 'synthetic-stream' });
  try {
    await getGpuContext();
    gpu = true;
  } catch {
    if (process.env.NEUROMESH_REQUIRE_GPU === '1') throw new Error('WebGPU required');
  }
});
afterAll(() => fs.rmSync(dir, { recursive: true, force: true }));

describe('ShardStream', () => {
  it('fetches in parallel, in order, within the byte budget; a consumer that releases each shard gets all of them', async () => {
    const ids = shardIdsFor(manifest, { layers: { start: 0, end: L } });
    const sizes = new Map(manifest.shards.map((s) => [s.id, s.bytes]));
    const budget = 2 * Math.max(...ids.map((id) => sizes.get(id)!));
    const { src, stats } = slowSource(fsSource(dir));
    const target = new Map<string, WeightTensor>();
    let maxHeld = 0;
    let held = 0;
    const progress: number[] = [];
    const s = new ShardStream(src, manifest, ids, target, {
      concurrency: 4,
      maxHeldBytes: budget,
      onProgress: (p) => progress.push(p.loaded),
    });
    // the reads issued are bounded by the budget: count bytes between read start and release
    for (const id of ids) {
      await s.ready(id);
      held = stats.reads.length - ids.indexOf(id); // shards fetched (or fetching) and not yet consumed, including this one
      maxHeld = Math.max(maxHeld, held);
      const sh = manifest.shards.find((x) => x.id === id)!;
      for (const t of sh.tensors) expect(target.get(t.name)?.data.byteLength).toBe(t.bytes);
      await new Promise((r) => setTimeout(r, 3)); // "GPU upload"
      for (const t of sh.tensors) target.delete(t.name);
      s.release(id);
    }
    await s.all();
    expect(stats.reads).toEqual(ids.map((id) => manifest.shards.find((x) => x.id === id)!.file)); // issued in consumption order
    expect(stats.maxActive).toBeGreaterThanOrEqual(2); // really parallel
    expect(maxHeld).toBeLessThanOrEqual(Math.floor(budget / Math.min(...ids.map((id) => sizes.get(id)!)))); // never more than the budget holds
    expect(progress[progress.length - 1]).toBe(ids.length);
    expect(progress).toEqual([...progress].sort((a, b) => a - b)); // only moves forward
  });

  it('without release, only the budget is fetched (no unbounded read-ahead); holdAll loads everything', async () => {
    const ids = shardIdsFor(manifest, { layers: { start: 0, end: L } });
    const one = Math.max(...ids.map((id) => manifest.shards.find((x) => x.id === id)!.bytes));
    const { src, stats } = slowSource(fsSource(dir));
    const s = new ShardStream(src, manifest, ids, new Map(), { concurrency: 6, maxHeldBytes: 2 * one });
    await s.ready(ids[0]);
    await new Promise((r) => setTimeout(r, 80));
    expect(stats.reads.length).toBeLessThanOrEqual(2);
    s.abort();

    const all = new Map<string, WeightTensor>();
    await loadShardsParallel(fsSource(dir), manifest, shardIdsFor(manifest, { embed: true, head: true, layers: { start: 0, end: L } }), all, { concurrency: 3 });
    const ref = await loadShards(fsSource(dir), manifest, shardIdsFor(manifest, { embed: true, head: true, layers: { start: 0, end: L } }));
    expect([...all.keys()].sort()).toEqual([...ref.tensors.keys()].sort());
    for (const [k, t] of ref.tensors) expect(Buffer.compare(Buffer.from(all.get(k)!.data), Buffer.from(t.data))).toBe(0);
  });

  it('a SHA-256 mismatch fails that shard, the ones after it, and all()', async () => {
    const ids = shardIdsFor(manifest, { layers: { start: 0, end: L } });
    const bad = manifest.shards.find((x) => x.id === ids[2])!;
    const { src } = slowSource(fsSource(dir), { corrupt: bad.file });
    // one fetch at a time: shards 0 and 1 are complete before shard 2 is read (in parallel, shard 2's failure may
    // abort the load before shard 1 arrives, which is also correct: one bad shard fails the whole load)
    const s = new ShardStream(src, manifest, ids, new Map(), { concurrency: 1 });
    await s.ready(ids[0]);
    s.release(ids[0]);
    await s.ready(ids[1]);
    s.release(ids[1]);
    await expect(s.ready(ids[2])).rejects.toThrow(/SHA-256 mismatch/);
    await expect(s.ready(ids[L - 1])).rejects.toThrow();
    await expect(s.all()).rejects.toThrow(/SHA-256 mismatch/);
  });
});

describe('origin first load: streamed layers == classic load', () => {
  const single = async (backend: ComputeBackend) => {
    const src = fsSource(dir);
    const m = await readManifest(src);
    const w = await loadShards(src, m, shardIdsFor(m, { embed: true, head: true, layers: { start: 0, end: L } }));
    const p = new Pipeline(w, [new LocalSegment(await createLayerExecutor(backend, w, { start: 0, end: L }, 128))], await createHeadExecutor(backend, w));
    const r = await p.generate(PROMPT, { maxNewTokens: 8, keepLogits: true });
    await p.dispose();
    return r;
  };

  for (const backend of ['webgpu', 'cpu'] as const) {
    it(`${backend}: same logits bit for bit, bounded read-ahead, progress up to every layer uploaded`, async (ctx) => {
      if (backend === 'webgpu' && !gpu) return ctx.skip();
      const ref = await single(backend);
      const { src, stats } = slowSource(fsSource(dir));
      const events: Extract<OriginEvent, { type: 'load' }>[] = [];
      const origin = await Origin.create({
        source: src,
        manifestUrl: 'http://127.0.0.1:1/manifest.json',
        backend,
        peers: [],
        maxSeq: 128,
        loadConcurrency: 3,
        onEvent: (e) => {
          if (e.type === 'load') events.push(e);
        },
      });
      try {
        const res = await origin.pipeline.generate(PROMPT, { maxNewTokens: 8, keepLogits: true });
        expect(res.tokens).toEqual(ref.tokens);
        for (let i = 0; i < ref.logits.length; i++) expect(bitEqual(ref.logits[i], res.logits[i])).toBe(true);
        expect(stats.maxActive).toBeGreaterThanOrEqual(2);
        const layers = events.filter((e) => e.what === 'layers');
        const lastEv = layers[layers.length - 1];
        expect(lastEv.loaded).toBe(lastEv.total);
        if (backend === 'webgpu') expect(lastEv.uploaded).toBe(lastEv.uploadTotal); // every layer went to the GPU and released its host copy
        expect(layers.map((e) => e.loaded)).toEqual([...layers.map((e) => e.loaded)].sort((a, b) => a - b));
      } finally {
        await origin.close();
      }
    });
  }
});
