/**
 * Looped models must not hold a physical layer twice when several executors coexist (a compute node whose range grew,
 * an origin holding [0,1) and [43,44)): executors created with one PhysWeightCache upload each physical layer once
 * between them, are bit-identical to one executor over the whole range (WebGPU and CPU), disposing one keeps the others
 * working and disposing all frees every GPU buffer (counted on the real device, not assumed).
 */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { join } from 'node:path';
import { PhysWeightCache } from '../../src/core/phys-cache.js';
import { getGpuContext, type GpuContext } from '../../src/gpu/device.js';
import { GpuLayerExecutor } from '../../src/gpu/executor.js';
import { CpuLayerExecutor } from '../../src/cpu/executor.js';
import { createLayerExecutor } from '../../src/engine/backend.js';
import { CompositeExecutor } from '../../src/core/composite.js';
import { embedTokens } from '../../src/core/embed.js';
import { bitEqual } from '../../src/core/math.js';
import { syntheticModel } from '../../src/model/synthetic.js';
import { convertHf } from '../../src/model/convert.js';
import { fsSource, loadShards, readManifest } from '../../src/model/package.js';
import type { WeightDType } from '../../src/model/config.js';
import type { LayerExecutor } from '../../src/core/executor.js';
import type { ModelWeights } from '../../src/model/weights.js';
import { makeTmp } from './model-io-helpers.js';

let ctx: GpuContext;
let live = 0; // GPU buffers created and not yet destroyed (all of them: weights, KV, activations)
const toDispose: { dispose(): void }[] = [];

beforeAll(async () => {
  ctx = await getGpuContext();
  const dev = ctx.device as GPUDevice & { __counted?: boolean };
  if (!dev.__counted) {
    dev.__counted = true;
    const create = dev.createBuffer.bind(dev);
    dev.createBuffer = (d: GPUBufferDescriptor) => {
      const b = create(d);
      live++;
      let gone = false;
      const destroy = b.destroy.bind(b);
      b.destroy = () => {
        if (!gone) live--;
        gone = true;
        destroy();
      };
      return b;
    };
  }
});
afterAll(() => toDispose.forEach((d) => d.dispose()));

const track = <E extends { dispose(): void }>(e: E): E => {
  toDispose.push(e);
  return e;
};
const gpu = (w: ModelWeights, s: number, e: number, cache?: PhysWeightCache) =>
  GpuLayerExecutor.create(ctx, w, { start: s, end: e }, 64, { physCache: cache });

const TOKS = [3, 17, 4, 99, 12, 7, 250, 1];

async function chain(w: ModelWeights, parts: LayerExecutor[]): Promise<Float32Array[]> {
  const outs: Float32Array[] = [];
  let y = embedTokens(w, TOKS);
  for (const p of parts) y = await p.forward(y, TOKS.length, 0);
  outs.push(y);
  for (let s = 0; s < 3; s++) {
    let d = embedTokens(w, [40 + s]);
    for (const p of parts) d = await p.forward(d, 1, TOKS.length + s);
    outs.push(d);
  }
  return outs;
}
const same = (a: Float32Array[], b: Float32Array[]) => a.length === b.length && a.every((x, i) => bitEqual(x, b[i]));

for (const dtype of ['f32', 'q8_0'] as WeightDType[]) {
  describe(`synthetic looped model (${dtype}, 3 physical x 2 loops)`, () => {
    const w = syntheticModel({ preset: 'looped', seed: 5, dtype });
    const L = w.config.numLayers;

    it('WebGPU: split executors with a shared cache upload each physical layer once and match the single executor bit for bit', async () => {
      const single = track(await gpu(w, 0, L));
      const refOut = await chain(w, [single]);
      for (const cuts of [[3], [1], [2], [1, 4], [5], [2, 3, 4]]) {
        const cache = new PhysWeightCache();
        const bounds = [0, ...cuts, L];
        const parts: GpuLayerExecutor[] = [];
        for (let i = 0; i + 1 < bounds.length; i++) parts.push(await gpu(w, bounds[i], bounds[i + 1], cache));
        const uploaded = parts.flatMap((p) => p.uploadedPhysicalLayers);
        expect(new Set(uploaded).size, `cuts ${cuts}: a physical layer uploaded twice`).toBe(uploaded.length);
        expect([...uploaded].sort()).toEqual([0, 1, 2]);
        expect(parts.reduce((n, p) => n + p.weightBytes, 0)).toBe(single.weightBytes);
        expect(cache.layers).toEqual([0, 1, 2]);
        expect(same(await chain(w, parts), refOut), `cuts ${cuts}`).toBe(true);
        parts.forEach((p) => p.dispose());
        expect(cache.layers).toEqual([]);
        expect(cache.refs).toBe(0);
      }
    });

    it('without the cache the same split holds the shared layers twice (what the cache saves)', async () => {
      const single = await gpu(w, 0, L);
      const a = await gpu(w, 0, 3);
      const b = await gpu(w, 3, L);
      expect(a.weightBytes + b.weightBytes).toBe(2 * single.weightBytes);
      [single, a, b].forEach((e) => e.dispose());
    });

    it('the loop norm is attached whichever executor uploads the layer first, and disposing one executor keeps the other working', async () => {
      const single = track(await gpu(w, 0, L));
      const refOut = await chain(w, [single]);
      // [5,6) holds physical layer 2 without a loop norm (the last loop ends in the head); [0,5) needs it for layer 2 @ l=2
      const cache = new PhysWeightCache();
      const tail = await gpu(w, 5, L, cache);
      const head = await gpu(w, 0, 5, cache);
      expect(tail.uploadedPhysicalLayers).toEqual([2]);
      expect(head.uploadedPhysicalLayers).toEqual([0, 1]);
      const both = await chain(w, [head, tail]);
      expect(same(both, refOut)).toBe(true);
      // the owner of physical layer 2 goes away: the layer stays alive for the other executor
      tail.dispose();
      expect(cache.layers).toEqual([0, 1, 2]);
      const h2 = track(await gpu(w, 0, 5)); // private reference over the same range
      head.truncate(0);
      const y = await head.forward(embedTokens(w, TOKS), TOKS.length, 0);
      h2.truncate(0);
      expect(bitEqual(y, await h2.forward(embedTokens(w, TOKS), TOKS.length, 0))).toBe(true);
      head.dispose();
      expect(cache.layers).toEqual([]);
      expect(cache.freed).toBe(3);
    });

    it('disposing every executor returns the device to its starting buffer count', async () => {
      const before = live;
      const cache = new PhysWeightCache();
      const a = await gpu(w, 0, 2, cache);
      const b = await gpu(w, 2, 4, cache);
      const c = await gpu(w, 4, L, cache);
      expect(live).toBeGreaterThan(before);
      const sharedLive = live;
      // the same three executors without the cache hold more buffers
      const plain = [await gpu(w, 0, 2), await gpu(w, 2, 4), await gpu(w, 4, L)];
      const plainLive = live - sharedLive;
      plain.forEach((e) => e.dispose());
      expect(live).toBe(sharedLive);
      expect(plainLive).toBeGreaterThan(sharedLive - before);
      b.dispose();
      c.dispose();
      expect(cache.layers).toEqual([0, 1]); // [0,2) still holds physical layers 0 and 1
      a.dispose();
      expect(cache.layers).toEqual([]);
      expect(live).toBe(before);
    });

    it('a failed create releases its references', async () => {
      const cache = new PhysWeightCache();
      const a = await gpu(w, 0, 3, cache);
      await expect(GpuLayerExecutor.create(ctx, w, { start: 3, end: 7 }, 64, { physCache: cache })).rejects.toThrow();
      expect(cache.refs).toBe(3);
      a.dispose();
      expect(cache.refs).toBe(0);
    });

    it('CompositeExecutor over cached parts == single (as after a compute-node range expansion), via createLayerExecutor', async () => {
      const single = track(await gpu(w, 0, L));
      const refOut = await chain(w, [single]);
      const cache = new PhysWeightCache();
      const kept = await createLayerExecutor('webgpu', w, { start: 1, end: 3 }, 64, { physCache: cache });
      const gap1 = await createLayerExecutor('webgpu', w, { start: 0, end: 1 }, 64, { physCache: cache });
      const gap2 = await createLayerExecutor('webgpu', w, { start: 3, end: L }, 64, { physCache: cache });
      const comp = new CompositeExecutor([gap1, kept, gap2]);
      expect((gap1 as GpuLayerExecutor).uploadedPhysicalLayers).toEqual([0]);
      expect((gap2 as GpuLayerExecutor).uploadedPhysicalLayers).toEqual([]);
      expect(gap2.range).toEqual({ start: 3, end: L });
      expect(same(await chain(w, [comp]), refOut)).toBe(true);
      comp.dispose();
      expect(cache.layers).toEqual([]);
    });

    it('CPU: split executors are bit-identical to one, and share the weight tensors (no per-executor copy of the weights)', async () => {
      const whole = new CpuLayerExecutor(w, { start: 0, end: L }, 64);
      const refOut = await chain(w, [whole]);
      const a = new CpuLayerExecutor(w, { start: 0, end: 3 }, 64);
      const b = new CpuLayerExecutor(w, { start: 3, end: L }, 64);
      expect(same(await chain(w, [a, b]), refOut)).toBe(true);
      // prepared matrices are memoised per tensor: both executors reference the very same objects
      const la = (a as unknown as { layers: { q: unknown; down: unknown }[] }).layers;
      const lb = (b as unknown as { layers: { q: unknown; down: unknown }[] }).layers;
      for (let i = 0; i < 3; i++) {
        expect(lb[i].q).toBe(la[i].q);
        expect(lb[i].down).toBe(la[i].down);
      }
    });
  });
}

describe('Nanbeige tiny fixture (real converted package)', () => {
  it('two halves sharing a cache upload every physical layer once; bytes saved are reported', async () => {
    const tmp = await makeTmp('looped-shared');
    try {
      const r = await convertHf(join(__dirname, '..', 'fixtures', 'nanbeige-tiny'), join(tmp.dir, 'q8'), { dtype: 'q8_0' });
      const src = fsSource(r.outDir);
      const m = await readManifest(src);
      const w = await loadShards(src, m, m.shards.map((s) => s.id));
      const L = w.config.numLayers;
      const P = w.config.loop!.physicalLayers;
      const single = track(await gpu(w, 0, L));
      const refOut = await chain(w, [single]);
      const half = Math.floor(L / 2);
      const cache = new PhysWeightCache();
      const a = await gpu(w, 0, half, cache);
      const b = await gpu(w, half, L, cache);
      const plainA = await gpu(w, 0, half);
      const plainB = await gpu(w, half, L);
      const shared = a.weightBytes + b.weightBytes;
      const plain = plainA.weightBytes + plainB.weightBytes;
      expect(shared).toBe(single.weightBytes);
      expect(plain).toBeGreaterThan(shared);
      expect(a.uploadedPhysicalLayers.length + b.uploadedPhysicalLayers.length).toBe(P);
      expect(same(await chain(w, [a, b]), refOut)).toBe(true);
      console.log(`[nanbeige-tiny q8_0] P=${P} L=${L}: shared ${shared} B, unshared ${plain} B, saved ${plain - shared} B (${((100 * (plain - shared)) / plain).toFixed(1)}%)`);
      [a, b, plainA, plainB].forEach((e) => e.dispose());
      expect(cache.layers).toEqual([]);
    } finally {
      await tmp.cleanup();
    }
  }, 120_000);
});
