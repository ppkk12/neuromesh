/**
 * Distributed pipeline on a LOOPED model (Nanbeige4.3 shape: P physical layers run numLoops times, final norm between the
 * loops), every stage a real compute-node OS process with its own WebGPU device and real WebSocket links. Plans cut the
 * logical layer stack (6 = 3 physical x 2 loops) at the interesting places:
 *   - across the loop boundary           origin[0,1) A[1,3) B[3,5) origin[5,6)
 *   - inside a loop, norm inside a stage origin[0,1) A[1,2) B[2,5) origin[5,6)
 *   - one node holding both copies of a physical layer, ending at the head  origin[0,1) A[1,2) B[2,6)   (layers 2 and 5)
 * Checked against the single-node run: codec f32 -> bit-identical logits at every step, q8o -> identical tokens and
 * cos > 0.999. Also: a node holding layers l and l+P fetches that physical shard ONCE (READY.bytesFetched), KV-cache
 * migration of a looped stage, batched speculative verification with rollback, and self-healing after SIGKILL.
 */
import { afterAll, afterEach, beforeAll, describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { syntheticModel } from '../../src/model/synthetic.js';
import { fsSource, loadShards, readManifest, shardIdsFor, writePackage, type ModelManifest } from '../../src/model/package.js';
import { createStaticServer } from '../../src/server/static.js';
import { Origin, type OriginEvent } from '../../src/node/origin.js';
import { createHeadExecutor, createLayerExecutor } from '../../src/engine/backend.js';
import { LocalSegment, Pipeline, type GenerateResult } from '../../src/engine/pipeline.js';
import { OracleDrafter } from '../../src/engine/draft.js';
import { argmax, bitEqual, cosineSimilarity } from '../../src/core/math.js';
import type { ActCodec } from '../../src/protocol/activation.js';
import type { PlanStage } from '../../src/net/planner.js';
import { spawnComputeNode, tmpDir, type SpawnedNode } from './helpers.js';

const PROMPT = [11, 205, 37, 480, 3, 99, 150, 7, 64, 321, 18, 2];
const STEPS = 24;
const SEED = 10; // (random tiny models repeat tokens; seed 10 gives 7 distinct ones in 24 steps and passes q8o)
const L = 6;

let root = '';
let stat: { url: string; close(): Promise<void> };
let manifest: ModelManifest;
let ref: GenerateResult;
const spawned: SpawnedNode[] = [];

const manifestUrl = () => `${stat.url.replace(/\/$/, '')}/manifest.json`;

beforeAll(async () => {
  root = tmpDir('nm-looped-dist-');
  const w = syntheticModel({ preset: 'looped', seed: SEED, dtype: 'q8_0' });
  await writePackage(root, w, { modelId: 'synthetic-looped-q8_0' });
  stat = await createStaticServer({ root });
  const src = fsSource(root);
  manifest = await readManifest(src);
  const wl = await loadShards(src, manifest, shardIdsFor(manifest, { embed: true, head: true, layers: { start: 0, end: L } }));
  const p = new Pipeline(wl, [new LocalSegment(await createLayerExecutor('webgpu', wl, { start: 0, end: L }, 256))], await createHeadExecutor('webgpu', wl));
  ref = await p.generate(PROMPT, { maxNewTokens: STEPS, keepLogits: true });
  await p.dispose();
}, 180_000);

afterAll(async () => {
  await Promise.all(spawned.map((n) => n.kill('SIGKILL')));
  await stat?.close();
  if (root) fs.rmSync(root, { recursive: true, force: true });
});

// each test's compute processes end with it (a dozen idle WebGPU processes left running starve the next ones)
afterEach(async () => {
  await Promise.all(spawned.splice(0).map((n) => n.kill('SIGKILL')));
});

async function nodes(n: number): Promise<SpawnedNode[]> {
  const ns = await Promise.all(Array.from({ length: n }, (_, i) => spawnComputeNode({ backend: 'webgpu', name: `N${i}` })));
  spawned.push(...ns);
  return ns;
}

function compare(res: GenerateResult, exact: boolean): number {
  expect(res.tokens).toEqual(ref.tokens);
  let minCos = 1;
  for (let i = 0; i < ref.logits.length; i++) {
    if (exact) expect(bitEqual(res.logits[i], ref.logits[i]), `step ${i} logits must be bit-identical`).toBe(true);
    minCos = Math.min(minCos, cosineSimilarity(res.logits[i], ref.logits[i]));
  }
  expect(minCos).toBeGreaterThan(0.999);
  return minCos;
}

interface Ready {
  range: { start: number; end: number };
  bytesFetched: number;
}

async function startOrigin(
  peers: SpawnedNode[],
  codec: ActCodec,
  extra: { plan?: PlanStage[]; headLocal?: number; tailLocal?: number; onEvent?: (e: OriginEvent) => void } = {},
): Promise<{ origin: Origin; readies: Ready[] }> {
  const readies: Ready[] = [];
  const origin = await Origin.create({
    source: fsSource(root),
    manifestUrl: manifestUrl(),
    backend: 'webgpu',
    peers: peers.map((p) => ({ url: p.url })),
    codec,
    maxSeq: 256,
    ...extra,
    log: (m) => {
      const r = /^ready: (\{.*\})$/.exec(m);
      if (r) readies.push(JSON.parse(r[1]) as Ready);
    },
  });
  return { origin, readies };
}

const shardBytes = (ids: string[]) => ids.reduce((s, id) => s + manifest.shards.find((x) => x.id === id)!.bytes, 0);

describe('looped model: origin + 2 compute processes == single node', () => {
  it('the single-node reference is not degenerate; the package has one shard per physical layer', () => {
    expect(new Set(ref.tokens).size).toBeGreaterThanOrEqual(4);
    expect(manifest.config.loop).toEqual({ numLoops: 2, physicalLayers: 3, normBetweenLoops: true });
    expect(manifest.shards.map((s) => s.id)).toEqual(['embed', 'layer.0', 'layer.1', 'layer.2', 'head']);
  });

  const cases: { name: string; plan: (a: string, b: string) => PlanStage[]; fetched: [string[], string[]] }[] = [
    {
      name: 'cut across the loop boundary',
      plan: (a, b) => [{ nodeId: 'origin', start: 0, end: 1 }, { nodeId: a, start: 1, end: 3 }, { nodeId: b, start: 3, end: 5 }, { nodeId: 'origin', start: 5, end: 6 }],
      fetched: [['layer.1', 'layer.2'], ['layer.0', 'layer.1']],
    },
    {
      name: 'cut inside a loop (the loop norm sits in the middle of a stage)',
      plan: (a, b) => [{ nodeId: 'origin', start: 0, end: 1 }, { nodeId: a, start: 1, end: 2 }, { nodeId: b, start: 2, end: 5 }, { nodeId: 'origin', start: 5, end: 6 }],
      fetched: [['layer.1'], ['layer.0', 'layer.1', 'layer.2']],
    },
    {
      name: 'one node holds both copies of physical layer 2 (logical 2 and 5) and ends at the head',
      plan: (a, b) => [{ nodeId: 'origin', start: 0, end: 1 }, { nodeId: a, start: 1, end: 2 }, { nodeId: b, start: 2, end: 6 }],
      fetched: [['layer.1'], ['layer.0', 'layer.1', 'layer.2']],
    },
  ];

  for (const c of cases) {
    it(`${c.name}: f32 codec bit-identical logits, q8o identical tokens`, async () => {
      const [a, b] = await nodes(2);
      const plan = c.plan(a.id, b.id);
      const o32 = await startOrigin([a, b], 'f32', { plan });
      expect(o32.origin.plan).toEqual(plan);
      const r32 = await o32.origin.generate(PROMPT, { maxNewTokens: STEPS, keepLogits: true });
      const cos32 = compare(r32, true);
      expect(r32.recoveries.length).toBe(0);
      // every physical layer is fetched once per node, however many logical layers it runs
      expect(o32.readies.map((r) => r.bytesFetched)).toEqual(c.fetched.map(shardBytes));
      await o32.origin.close();
      const o8 = await startOrigin([a, b], 'q8o', { plan });
      const r8 = await o8.origin.generate(PROMPT, { maxNewTokens: STEPS, keepLogits: true });
      const cos8 = compare(r8, false);
      await o8.origin.close();
      console.log(`[looped 3 nodes, ${c.name}] f32: ${STEPS} steps bit-identical (min cos ${cos32}); q8o: tokens identical, min cos ${cos8.toFixed(7)}; bytesFetched ${o32.readies.map((r) => r.bytesFetched).join(' + ')}`);
    }, 180_000);
  }

  it('a node running logical layers 2 and 5 (physical 2) loads the shard once: bytesFetched == unique shards, less than per-layer sum', async () => {
    const [a, b] = await nodes(2);
    const plan: PlanStage[] = [{ nodeId: 'origin', start: 0, end: 1 }, { nodeId: a.id, start: 1, end: 2 }, { nodeId: b.id, start: 2, end: 6 }];
    const { origin, readies } = await startOrigin([a, b], 'f32', { plan });
    const ids = shardIdsFor(manifest, { layers: { start: 2, end: 6 } });
    expect(ids).toEqual(['layer.0', 'layer.1', 'layer.2']); // 4 logical layers, 3 shards
    const logicalSum = shardBytes(['layer.2', 'layer.0', 'layer.1', 'layer.2']);
    expect(readies[1].range).toEqual({ start: 2, end: 6 });
    expect(readies[1].bytesFetched).toBe(shardBytes(ids));
    expect(readies[1].bytesFetched).toBeLessThan(logicalSum);
    await origin.close();
  }, 120_000);

  it('planner-driven layout (relSpeed) over a looped model; KV-cache migration of a looped stage mid-generation continues bit-identically', async () => {
    const [a, b, c] = await nodes(3);
    // (migrateStage moves a stage whose predecessor is the origin and whose successor is the origin: one remote stage)
    const plan: PlanStage[] = [{ nodeId: 'origin', start: 0, end: 1 }, { nodeId: a.id, start: 1, end: 6 }];
    const { origin } = await startOrigin([a, b, c], 'f32', { plan });
    const first = await origin.pipeline.generate(PROMPT, { maxNewTokens: 10, keepLogits: true });
    // A holds logical layers 1..5 (physical 1, 2, 0, 1, 2: two copies of 1 and 2, five KV caches); its KV moves to C; continue
    await origin.migrateStage(a.id, c.id, 'f32');
    expect(origin.plan[1].nodeId).toBe(c.id);
    const all = [...first.tokens];
    const logits = [...first.logits];
    let next = first.tokens[first.tokens.length - 1];
    for (let i = first.tokens.length; i < STEPS; i++) {
      const row = await origin.pipeline.step([next]);
      logits.push(Float32Array.from(row));
      next = argmax(row);
      all.push(next);
    }
    expect(all).toEqual(ref.tokens);
    for (let i = 0; i < STEPS; i++) expect(bitEqual(logits[i], ref.logits[i]), `step ${i}`).toBe(true);
    // the planner also lays out a valid plan over the 6 logical layers
    await origin.close();
    const planned = await startOrigin([a, b], 'f32', { headLocal: 1, tailLocal: 1 });
    expect(planned.origin.plan[0]).toMatchObject({ nodeId: 'origin', start: 0, end: 1 });
    expect(planned.origin.plan[planned.origin.plan.length - 1]).toMatchObject({ nodeId: 'origin', end: L });
    const r = await planned.origin.generate(PROMPT, { maxNewTokens: STEPS, keepLogits: true });
    compare(r, true);
    await planned.origin.close();
  }, 240_000);

  it('speculative decoding with forced rejections: remote looped stages roll back (TRUNCATE per logical layer), output bit-identical', async () => {
    const [a, b] = await nodes(2);
    const plan: PlanStage[] = [{ nodeId: 'origin', start: 0, end: 1 }, { nodeId: a.id, start: 1, end: 2 }, { nodeId: b.id, start: 2, end: 6 }];
    const { origin } = await startOrigin([a, b], 'f32', { plan });
    const reference = [...PROMPT, ...ref.tokens];
    const wrong = (p: number) => (reference[p] + 1) % manifest.config.vocabSize;
    const draft = new OracleDrafter(reference, { mistakes: new Map([15, 16, 22, 30].map((p) => [p, wrong(p)])) });
    const r = await origin.generate(PROMPT, { maxNewTokens: STEPS, temperature: 0, keepLogits: true, draft, draftK: 4 });
    compare(r, true);
    expect(r.spec!.accepted).toBeLessThan(r.spec!.proposed);
    expect(r.steps.length).toBeLessThan(STEPS);
    await origin.close();
  }, 120_000);

  it('node holding the loop-boundary stage SIGKILLed at step 8 -> healed over the survivor, tokens and f32 logits bit-identical', async () => {
    const [a, b] = await nodes(2);
    const events: OriginEvent[] = [];
    const { origin } = await startOrigin([a, b], 'f32', { headLocal: 1, tailLocal: 1, onEvent: (e) => events.push(e) });
    expect(origin.plan.map((s) => `${s.nodeId}[${s.start},${s.end})`), JSON.stringify(origin.plan)).toEqual([`origin[0,1)`, `${a.id}[1,3)`, `${b.id}[3,5)`, `origin[5,6)`]); // cut at the loop boundary
    const res = await origin.generate(PROMPT, {
      maxNewTokens: STEPS,
      keepLogits: true,
      onToken: (_id, step) => {
        if (step === 8) void a.kill('SIGKILL');
      },
    });
    compare(res, true);
    expect(res.recoveries.length).toBe(1);
    expect(origin.plan.map((s) => s.nodeId)).toEqual(['origin', b.id, 'origin']);
    expect(events.some((e) => e.type === 'healed')).toBe(true);
    console.log(`[looped heal] healed in ${res.recoveries[0].ms.toFixed(0)} ms at step ${res.recoveries[0].step}, replayed ${res.recoveries[0].replayed} tokens; ${STEPS} tokens + logits bit-identical`);
    await origin.close();
  }, 180_000);

  it('a node whose range grows (re-ASSIGN after a heal) uploads a shared physical layer once: fewer GPU bytes than two plain executors, bit-identical', async () => {
    const { ComputeNode } = await import('../../src/node/compute-node.js');
    type Assigned = { type: 'assigned'; range: { start: number; end: number }; uploadedBytes?: number; reused: boolean };
    const evA: Assigned[] = [];
    const evB: Assigned[] = [];
    const mk = (name: string, ev: Assigned[]) => ComputeNode.start({ backend: 'webgpu', name, onEvent: (e) => e.type === 'assigned' && ev.push(e as Assigned) });
    const a = await mk('A', evA);
    const b = await mk('B', evB);
    try {
      const { origin } = await startOrigin([{ url: a.url }, { url: b.url }] as SpawnedNode[], 'f32', { headLocal: 1, tailLocal: 1 });
      expect(origin.plan.map((s) => `${s.nodeId}[${s.start},${s.end})`)).toEqual(['origin[0,1)', `${a.id}[1,3)`, `${b.id}[3,5)`, 'origin[5,6)']);
      expect(evB[0].uploadedBytes).toBeGreaterThan(0);
      const res = await origin.generate(PROMPT, {
        maxNewTokens: STEPS,
        keepLogits: true,
        onToken: (_id, step) => {
          if (step === 8) void a.close();
        },
      });
      compare(res, true);
      expect(res.recoveries.length).toBe(1);
      expect(origin.plan.map((s) => s.nodeId)).toEqual(['origin', b.id, 'origin']);
      // B held [3,5) = physical 0,1 and now also [1,3) = physical 1,2: only physical 2 is new
      const grown = evB[evB.length - 1];
      expect(grown.range).toEqual({ start: 1, end: 5 });
      expect(grown.reused).toBe(true);
      const first = evB[0].uploadedBytes!; // [3,5): physical 0 and 1
      const perLayer = first / 2;
      console.log(`[looped re-ASSIGN] B uploaded ${first} B for [3,5), then ${grown.uploadedBytes} B for [1,3) (plain executors would upload ${2 * perLayer} B: physical layer 1 twice)`);
      expect(grown.uploadedBytes).toBeLessThan(2 * perLayer);
      expect(grown.uploadedBytes).toBeGreaterThan(0);
      await origin.close();
    } finally {
      await Promise.all([a.close(), b.close()]);
    }
  }, 180_000);
});
