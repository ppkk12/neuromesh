/**
 * Calibration of DEFAULT_AGREEMENT_POLICY on the real Qwen3-0.6B (Q8_0 package): CPU reference vs WebGPU,
 * teacher-forced on the CPU's greedy continuation of every golden prompt (tests/integration/qwen3-real.test.ts
 * uses the same prompts). Prints the observed maxima; the policy must hold with its safety factor.
 * Skipped when the package / golden files are absent unless NEUROMESH_REQUIRE_REAL=1.
 */
import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { fsSource, loadShards, readManifest, shardIdsFor } from '../../src/model/package.js';
import { createHeadExecutor, createLayerExecutor } from '../../src/engine/backend.js';
import { embedTokens } from '../../src/core/embed.js';
import { argmax } from '../../src/core/math.js';
import { compareLogits, DEFAULT_AGREEMENT_POLICY, sequenceAgreement, withinPolicy } from '../../src/core/agreement.js';
import { modelPackage, ROOT } from './helpers.js';

interface GoldenCase { name: string; ids: number[] }
const goldenPath = path.join(ROOT, 'models/golden/qwen3-0.6b.json');
const golden: { cases: GoldenCase[] } | null = fs.existsSync(goldenPath) ? JSON.parse(fs.readFileSync(goldenPath, 'utf8')) : null;
const pkg = modelPackage('qwen3-0.6b-q8_0');
const have = !!(golden && pkg);
if (!have) {
  const msg = 'agreement-real: models/qwen3-0.6b-q8_0 or models/golden missing';
  if (process.env.NEUROMESH_REQUIRE_REAL === '1') throw new Error(msg);
  console.warn(msg);
}

const STEPS = 24;

describe.runIf(have)('agreement calibration on Qwen3-0.6B Q8_0 (CPU vs WebGPU)', () => {
  it('observed CPU-vs-GPU divergence on the golden prompts stays inside DEFAULT_AGREEMENT_POLICY with the safety factor', async () => {
    const src = fsSource(pkg!);
    const m = await readManifest(src);
    const L = m.config.numLayers;
    const H = m.config.hiddenSize;
    const w = await loadShards(src, m, shardIdsFor(m, { embed: true, head: true, layers: { start: 0, end: L } }));
    const run = async (backend: 'cpu' | 'webgpu', forced: number[] | null, prompt: number[]) => {
      const ex = await createLayerExecutor(backend, w, { start: 0, end: L }, 256);
      const head = await createHeadExecutor(backend, w);
      const rows: Float32Array[] = [];
      const toks: number[] = [];
      let feed = prompt;
      let pos = 0;
      for (let i = 0; i < STEPS; i++) {
        const x = await ex.forward(embedTokens(w, feed), feed.length, pos);
        pos += feed.length;
        const lg = await head.logits(x.subarray((feed.length - 1) * H), 1);
        rows.push(lg);
        const t = forced ? forced[i] : argmax(lg);
        toks.push(t);
        feed = [t];
      }
      ex.dispose();
      head.dispose();
      return { rows, toks };
    };
    let minCos = 1, maxKl = 0, maxLp = 0, maxLogit = 0, flips = 0, nRows = 0;
    let minMarginWhenFlip = Infinity;
    for (const c of golden!.cases) {
      const cpu = await run('cpu', null, c.ids);
      const gpu = await run('webgpu', cpu.toks, c.ids);
      const gpuFree = await run('webgpu', null, c.ids); // free-running greedy on the GPU
      const margins: number[] = [];
      for (let i = 0; i < STEPS; i++) {
        const s = compareLogits(cpu.rows[i], gpu.rows[i]);
        margins.push(s.refMargin);
        minCos = Math.min(minCos, s.cos);
        maxKl = Math.max(maxKl, s.kl);
        maxLp = Math.max(maxLp, s.maxAbsLogprobTopK);
        maxLogit = Math.max(maxLogit, s.maxAbsLogit);
        if (!s.top1Agree) { flips++; minMarginWhenFlip = Math.min(minMarginWhenFlip, s.refMargin); }
        nRows++;
        const v = withinPolicy(s);
        expect(v.ok, `${c.name} step ${i}: ${v.reason}`).toBe(true);
      }
      const seq = sequenceAgreement(cpu.toks, gpuFree.toks, margins);
      console.log(`[agreement-real ${c.name}] free-running greedy: identical=${seq.identical} firstDivergence=${seq.firstDivergence}; min ref margin over steps ${Math.min(...margins).toFixed(4)}`);
      expect(seq.ok, seq.reason).toBe(true);
    }
    console.log(`[agreement-calibration] Qwen3-0.6B Q8_0 CPU vs WebGPU: ${nRows} logit rows (${golden!.cases.length} prompts x ${STEPS}), min cos ${minCos}, max KL ${maxKl.toExponential(3)}, max |dlogprob| top20 ${maxLp.toExponential(3)}, max |dlogit| ${maxLogit.toExponential(3)}, top-1 flips ${flips}${flips ? `, smallest margin at a flip ${minMarginWhenFlip}` : ''}`);
    const P = DEFAULT_AGREEMENT_POLICY;
    expect(1 - minCos).toBeLessThan((1 - P.minCos) / 3);
    expect(maxKl).toBeLessThan(P.maxKl / 5);
    expect(maxLp).toBeLessThan(P.maxAbsLogprobTopK / 5);
  }, 1_800_000);
});
