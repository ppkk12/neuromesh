/**
 * Batch-relay speculative decoding over real compute-node processes (direct WebSocket):
 *  - origin + 2 compute nodes, drafts verified K at a time in one FORWARD batch; rejected drafts are
 *    rolled back on every node through the next FORWARD's pos0 (KV entries / DeltaNet snapshots):
 *    tokens identical and (f32 codec) logits bit-identical to plain single-node greedy decoding;
 *  - race: a compute node is SIGKILLed right after a verify batch was sent. The batch is discarded,
 *    the layers are re-planned, only committedTokens are replayed, output still identical;
 *  - the same on the Gated DeltaNet hybrid (CPU nodes), where the rollback restores recurrent state.
 */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { syntheticModel } from '../../src/model/synthetic.js';
import { fsSource, loadShards, readManifest, shardIdsFor, writePackage } from '../../src/model/package.js';
import { createStaticServer } from '../../src/server/static.js';
import { Origin } from '../../src/node/origin.js';
import { createHeadExecutor, createLayerExecutor, type ComputeBackend } from '../../src/engine/backend.js';
import { LocalSegment, Pipeline, type GenerateResult } from '../../src/engine/pipeline.js';
import { OracleDrafter, type DraftContext, type DraftProposer } from '../../src/engine/draft.js';
import { bitEqual } from '../../src/core/math.js';
import type { ModelWeights } from '../../src/model/weights.js';
import { spawnComputeNode, tmpDir, type SpawnedNode } from './helpers.js';

const PROMPT = [11, 205, 37, 480, 3, 99, 150, 7, 64, 321, 18, 2];
const STEPS = 28;
const spawned: SpawnedNode[] = [];
const servers: { close(): Promise<void> }[] = [];

afterAll(async () => {
  await Promise.all(spawned.map((n) => n.kill('SIGKILL')));
  await Promise.all(servers.map((s) => s.close()));
});

interface Fixture {
  url: string;
  dir: string;
  ref: GenerateResult;
  reference: number[];
  V: number;
}

async function fixture(w: ModelWeights, backend: ComputeBackend): Promise<Fixture> {
  const dir = tmpDir('nm-spec-');
  await writePackage(dir, w, { modelId: 'synthetic-spec' });
  const stat = await createStaticServer({ root: dir });
  servers.push(stat);
  const src = fsSource(dir);
  const m = await readManifest(src);
  const L = m.config.numLayers;
  const wl = await loadShards(src, m, shardIdsFor(m, { embed: true, head: true, layers: { start: 0, end: L } }));
  const p = new Pipeline(wl, [new LocalSegment(await createLayerExecutor(backend, wl, { start: 0, end: L }, 256))], await createHeadExecutor(backend, wl));
  const ref = await p.generate(PROMPT, { maxNewTokens: STEPS, temperature: 0, keepLogits: true });
  await p.dispose();
  return { url: `${stat.url.replace(/\/$/, '')}/manifest.json`, dir, ref, reference: [...PROMPT, ...ref.tokens], V: m.config.vocabSize };
}

function expectIdentical(r: GenerateResult, f: Fixture): void {
  expect(r.tokens).toEqual(f.ref.tokens);
  for (let i = 0; i < f.ref.logits.length; i++) expect(bitEqual(r.logits[i], f.ref.logits[i]), `token ${i} logits`).toBe(true);
}

/** oracle drafts with forced rejections; calls `onPropose` with the call index after proposing */
function drafter(f: Fixture, onPropose?: (n: number, ctx: DraftContext) => void): DraftProposer & { calls: number } {
  const wrong = (p: number) => (f.reference[p] + 1) % f.V;
  const inner = new OracleDrafter(f.reference, { mistakes: new Map([15, 16, 22, 30, 36].map((p) => [p, wrong(p)])) });
  const d = {
    name: 'oracle-race',
    calls: 0,
    async propose(ctx: DraftContext, k: number) {
      const out = await inner.propose(ctx, k);
      onPropose?.(d.calls++, ctx);
      return out;
    },
  };
  return d;
}

async function origin3(f: Fixture, backend: ComputeBackend): Promise<{ origin: Origin; a: SpawnedNode; b: SpawnedNode }> {
  const [a, b] = await Promise.all(['A', 'B'].map((name) => spawnComputeNode({ backend, name })));
  spawned.push(a, b);
  const origin = await Origin.create({
    source: fsSource(f.dir),
    manifestUrl: f.url,
    backend,
    peers: [{ url: a.url }, { url: b.url }],
    codec: 'f32',
    maxSeq: 256,
    headLocal: 1,
    tailLocal: 1,
  });
  expect(origin.plan.map((s) => s.nodeId)).toEqual(['origin', a.id, b.id, 'origin']);
  return { origin, a, b };
}

describe('speculative decoding across compute nodes', () => {
  let dense: Fixture;
  let hybrid: Fixture;
  beforeAll(async () => {
    dense = await fixture(syntheticModel({ seed: 42, dtype: 'q8_0', config: { numLayers: 8, tieWordEmbeddings: false } }), 'webgpu');
    hybrid = await fixture(syntheticModel({ seed: 7, preset: 'hybrid' }), 'cpu');
  });

  it('origin + 2 nodes, f32: batched verify with rejections == single-node greedy (bit-identical), fewer round trips', async () => {
    const { origin, a, b } = await origin3(dense, 'webgpu');
    const s0 = origin.stats();
    const r = await origin.generate(PROMPT, { maxNewTokens: STEPS, temperature: 0, keepLogits: true, draft: drafter(dense), draftK: 4 });
    expectIdentical(r, dense);
    expect(r.spec!.accepted).toBeLessThan(r.spec!.proposed);
    // one pipeline round trip per verify step instead of one per token
    expect(r.steps.length).toBeLessThan(STEPS / 2);
    const s1 = origin.stats();
    console.log(`[spec 3-node ws f32] ${r.tokens.length} tok in ${r.steps.length} pipeline steps, mean accepted ${r.spec!.meanAccepted.toFixed(2)}, acceptance ${(r.spec!.acceptRate * 100).toFixed(0)}%, frames ${s1.framesSent - s0.framesSent}`);
    // the next conversation on the same origin is still exact (stages were rolled back correctly)
    await origin.reset();
    const r2 = await origin.generate(PROMPT, { maxNewTokens: STEPS, temperature: 0, keepLogits: true });
    expectIdentical(r2, dense);
    await origin.close();
    await Promise.all([a.kill(), b.kill()]);
  });

  it('race: Node 1 is killed right after a verify batch was sent -> batch discarded, committedTokens replayed, identical output', async () => {
    const { origin, a, b } = await origin3(dense, 'webgpu');
    let killed = false;
    const d = drafter(dense, (n) => {
      // the 3rd verify step: propose() returns, the FORWARD batch goes out, the node dies under it
      if (n === 2 && !killed) {
        killed = true;
        setTimeout(() => void a.kill('SIGKILL'), 0);
      }
    });
    const r = await origin.generate(PROMPT, { maxNewTokens: STEPS, temperature: 0, keepLogits: true, draft: d, draftK: 4 });
    expect(killed).toBe(true);
    expectIdentical(r, dense);
    expect(r.recoveries.length).toBe(1);
    expect(r.spec!.discardedBatches).toBe(1);
    expect(origin.plan.some((s) => s.nodeId === a.id)).toBe(false);
    console.log(`[spec race] healed in ${r.recoveries[0].ms.toFixed(0)} ms, replayed ${r.recoveries[0].replayed} committed tokens; ${r.spec!.discardedBatches} batch discarded`);
    await origin.close();
    await b.kill();
  });

  it('Gated DeltaNet hybrid on CPU nodes: rollback of recurrent state across nodes + race kill, identical output', async () => {
    const { origin, a, b } = await origin3(hybrid, 'cpu');
    const r = await origin.generate(PROMPT, { maxNewTokens: STEPS, temperature: 0, keepLogits: true, draft: drafter(hybrid), draftK: 4 });
    expectIdentical(r, hybrid);
    expect(r.spec!.accepted).toBeLessThan(r.spec!.proposed);
    await origin.reset();
    let killed = false;
    const d = drafter(hybrid, (n) => {
      if (n === 3 && !killed) {
        killed = true;
        setTimeout(() => void b.kill('SIGKILL'), 0);
      }
    });
    const r2 = await origin.generate(PROMPT, { maxNewTokens: STEPS, temperature: 0, keepLogits: true, draft: d, draftK: 4 });
    expectIdentical(r2, hybrid);
    expect(r2.recoveries.length).toBe(1);
    await origin.close();
    await a.kill();
  });
});
