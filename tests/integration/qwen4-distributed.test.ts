/**
 * Qwen4-MoE (tests/fixtures/qwen4-tiny converted by the real converter: hyper-connections, per-layer n-gram
 * embedding at layer 1, 16-expert MoE, DeltaNet + gated attention) through the distributed pipeline: origin +
 * 2 compute-node OS processes (own WebGPU devices, real WebSocket links). The n-gram layer needs the token ids,
 * so the origin keeps layers 0..1 whatever headLocal says; compute nodes get only later layers and the residual
 * stream (4 x hidden) on the wire.
 *   - f32 codec: bit-identical logits at every step vs the single node; q8o: identical tokens, cos > 0.999
 *   - a compute node SIGKILLed mid-generation: healed, tokens and f32 logits identical
 */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { convertHf } from '../../src/model/convert.js';
import { fsSource, loadShards, readManifest, shardIdsFor } from '../../src/model/package.js';
import { createStaticServer } from '../../src/server/static.js';
import { Origin, type OriginEvent } from '../../src/node/origin.js';
import { createHeadExecutor, createLayerExecutor } from '../../src/engine/backend.js';
import { LocalSegment, Pipeline, type GenerateResult } from '../../src/engine/pipeline.js';
import { bitEqual, cosineSimilarity } from '../../src/core/math.js';
import type { ActCodec } from '../../src/protocol/activation.js';
import { spawnComputeNode, tmpDir, type SpawnedNode } from './helpers.js';

const FIX = path.join(import.meta.dirname, '..', 'fixtures', 'qwen4-tiny');
const PROMPT = (JSON.parse(fs.readFileSync(path.join(FIX, 'golden.json'), 'utf8')) as { prompt: number[] }).prompt;
const STEPS = 16;
const MAXSEQ = 64;

let root = '';
let stat: { url: string; close(): Promise<void> };
let ref: GenerateResult;
const spawned: SpawnedNode[] = [];

beforeAll(async () => {
  root = tmpDir('nm-qwen4-dist-');
  await convertHf(FIX, path.join(root, 'qwen4'), { dtype: 'f32' });
  stat = await createStaticServer({ root });
  const src = fsSource(path.join(root, 'qwen4'));
  const m = await readManifest(src);
  const n = m.config.numLayers;
  const wl = await loadShards(src, m, shardIdsFor(m, { embed: true, head: true, layers: { start: 0, end: n } }));
  const p = new Pipeline(wl, [new LocalSegment(await createLayerExecutor('webgpu', wl, { start: 0, end: n }, MAXSEQ))], await createHeadExecutor('webgpu', wl));
  ref = await p.generate(PROMPT, { maxNewTokens: STEPS, keepLogits: true });
  await p.dispose();
}, 180_000);

afterAll(async () => {
  await Promise.all(spawned.map((n) => n.kill('SIGKILL')));
  await stat?.close();
  if (root) fs.rmSync(root, { recursive: true, force: true });
});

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

const startOrigin = (peers: SpawnedNode[], codec: ActCodec, onEvent?: (e: OriginEvent) => void) =>
  Origin.create({
    source: fsSource(path.join(root, 'qwen4')),
    manifestUrl: `${stat.url.replace(/\/$/, '')}/qwen4/manifest.json`,
    backend: 'webgpu',
    peers: peers.map((p) => ({ url: p.url })),
    codec,
    maxSeq: MAXSEQ,
    headLocal: 1, // raised to 2 by the n-gram layer (layer 1)
    tailLocal: 1,
    onEvent,
  });

describe('qwen4_moe: origin + compute processes == single node', () => {
  it('the single-node reference is not degenerate', () => {
    expect(new Set(ref.tokens).size).toBeGreaterThanOrEqual(4);
  });

  it('origin keeps the n-gram layer; f32 bit-identical, q8o identical tokens', async () => {
    const [a, b] = await Promise.all(['A', 'B'].map((name) => spawnComputeNode({ backend: 'webgpu', name })));
    spawned.push(a, b);
    const o32 = await startOrigin([a, b], 'f32');
    const plan = o32.plan;
    expect(plan[0]).toMatchObject({ nodeId: 'origin', start: 0, end: 2 });
    for (const s of plan) if (s.nodeId !== 'origin') expect(s.start).toBeGreaterThanOrEqual(2);
    expect(plan.filter((s) => s.nodeId !== 'origin').length).toBeGreaterThanOrEqual(1);
    const r32 = await o32.generate(PROMPT, { maxNewTokens: STEPS, keepLogits: true });
    const cos32 = compare(r32, true);
    await o32.close();
    const o8 = await startOrigin([a, b], 'q8o');
    const r8 = await o8.generate(PROMPT, { maxNewTokens: STEPS, keepLogits: true });
    const cos8 = compare(r8, false);
    await o8.close();
    console.log(`[qwen4 dist] plan ${plan.map((s) => `${s.nodeId}[${s.start},${s.end})`).join(' ')}; f32 bit-identical (min cos ${cos32}); q8o min cos ${cos8.toFixed(7)}`);
    await Promise.all([a.kill(), b.kill()]);
  }, 180_000);

  it('the remote compute node SIGKILLed at step 6 -> healed, tokens and f32 logits identical', async () => {
    const [a, b] = await Promise.all(['A', 'B'].map((name) => spawnComputeNode({ backend: 'webgpu', name })));
    spawned.push(a, b);
    const events: OriginEvent[] = [];
    const origin = await startOrigin([a, b], 'f32', (e) => events.push(e));
    const victim = origin.plan.find((s) => s.nodeId !== 'origin')!.nodeId;
    const node = [a, b].find((n) => n.id === victim)!;
    const res = await origin.generate(PROMPT, {
      maxNewTokens: STEPS,
      keepLogits: true,
      onToken: (_id, step) => {
        if (step === 6) void node.kill('SIGKILL');
      },
    });
    compare(res, true);
    expect(res.recoveries.length).toBe(1);
    expect(events.some((e) => e.type === 'healed')).toBe(true);
    for (const s of origin.plan) if (s.nodeId !== 'origin') expect(s.start).toBeGreaterThanOrEqual(2);
    await origin.close();
    await Promise.all([a.kill(), b.kill()]);
  }, 180_000);
});
