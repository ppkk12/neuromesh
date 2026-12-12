/**
 * Real path: Qwen3-0.6B (Q8_0 package) -> GGUF (llama.cpp tensor names / layouts) -> convertGguf -> package.
 * Requires the package to be byte-identical (same shard sha256) and WebGPU greedy tokens to be identical.
 * Skipped with a message when models/qwen3-0.6b-q8_0 is absent, unless NEUROMESH_REQUIRE_REAL=1.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, describe, expect, it } from 'vitest';
import { fsSource, loadShards, readManifest, shardIdsFor } from '../../src/model/package.js';
import { convertGguf } from '../../src/model/convert.js';
import { weightsToGgufParts, writeGgufFile } from '../../src/model/gguf.js';
import { createHeadExecutor, createLayerExecutor, type ComputeBackend } from '../../src/engine/backend.js';
import { LocalSegment, Pipeline, type GenerateResult } from '../../src/engine/pipeline.js';
import { bitEqual } from '../../src/core/math.js';
import { modelPackage, ROOT } from './helpers.js';

const pkg = modelPackage('qwen3-0.6b-q8_0');
if (!pkg) {
  const msg = 'gguf-convert: models/qwen3-0.6b-q8_0 missing (run npm run convert) - real GGUF round trip skipped';
  if (process.env.NEUROMESH_REQUIRE_REAL === '1') throw new Error(msg);
  console.warn(msg);
}

const goldenPath = path.join(ROOT, 'models/golden/qwen3-0.6b.json');
const golden: { cases: { name: string; ids: number[] }[] } | null = fs.existsSync(goldenPath) ? JSON.parse(fs.readFileSync(goldenPath, 'utf8')) : null;
const PROMPT = golden?.cases.find((c) => c.name === 'ja')?.ids ?? [785, 6722, 315, 9625, 374];
const STEPS = 16;

async function run(dir: string, backend: ComputeBackend): Promise<GenerateResult> {
  const src = fsSource(dir);
  const m = await readManifest(src);
  const L = m.config.numLayers;
  const w = await loadShards(src, m, shardIdsFor(m, { embed: true, head: true, layers: { start: 0, end: L } }));
  const p = new Pipeline(w, [new LocalSegment(await createLayerExecutor(backend, w, { start: 0, end: L }, 512))], await createHeadExecutor(backend, w));
  const r = await p.generate(PROMPT, { maxNewTokens: STEPS, keepLogits: true });
  await p.dispose();
  return r;
}

describe.runIf(!!pkg)('Qwen3-0.6B Q8_0 -> GGUF -> convertGguf (real weights)', () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'nm-gguf-real-'));
  afterAll(() => fs.rmSync(tmp, { recursive: true, force: true }));

  it('converted package is byte-identical and greedy tokens match on WebGPU', async () => {
    const src = fsSource(pkg!);
    const m0 = await readManifest(src);
    const w = await loadShards(src, m0, m0.shards.map((s) => s.id));
    const file = path.join(tmp, 'qwen3-0.6b-q8_0.gguf');
    await writeGgufFile(file, weightsToGgufParts(w, { arch: 'qwen3', name: 'qwen3-0.6b' }));
    const gguf = fs.statSync(file).size;

    const out = path.join(tmp, 'pkg');
    const t0 = performance.now();
    const r = await convertGguf(file, out, { modelId: 'qwen3-0.6b-q8_0', tokenizerFile: path.join(pkg!, 'tokenizer.json') });
    const convMs = performance.now() - t0;
    const m1 = await readManifest(fsSource(out));
    // every tensor byte-identical (the in-shard order differs from the HF converter's, so shard sha256 is not comparable)
    const w1 = await loadShards(fsSource(out), m1, m1.shards.map((s) => s.id));
    expect([...w1.tensors.keys()].sort()).toEqual([...w.tensors.keys()].sort());
    for (const [n, t] of w.tensors) {
      const u = w1.tensors.get(n)!;
      expect([n, u.dtype, u.shape]).toEqual([n, t.dtype, t.shape]);
      expect(Buffer.from(u.data).equals(Buffer.from(t.data)), n).toBe(true);
    }
    // GGUF stores the epsilon as float32 and carries its own token ids; everything else in the config is identical
    const { rmsNormEps: e0, ...c0 } = m0.config;
    const { rmsNormEps: e1, ...c1 } = m1.config;
    expect(c1).toEqual(c0);
    expect(e1).toBe(Math.fround(e0));
    expect(r.warnings ?? []).toEqual([]);

    const a = await run(pkg!, 'webgpu');
    const b = await run(out, 'webgpu');
    expect(b.tokens).toEqual(a.tokens);
    expect(a.tokens.length).toBe(STEPS);
    expect(a.logits && b.logits && a.logits.every((l, i) => bitEqual(l, b.logits![i]))).toBe(true);
    console.log(`[gguf real] gguf ${(gguf / 2 ** 20).toFixed(1)} MiB, convert ${(convMs / 1000).toFixed(1)} s, ${w1.tensors.size} tensors byte-identical, ${STEPS} greedy tokens identical on webgpu: ${a.tokens.join(',')}`);
  }, 600_000);
});
