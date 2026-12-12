/**
 * Real model: Qwen3-0.6B (HF checkpoint converted to NeuroMesh packages).
 *
 *  1. Correctness against an independent implementation: HF transformers (float32) golden logits
 *     and greedy continuations (tools/golden_qwen3.py -> models/golden).
 *  2. Single node vs Split-Privacy distributed (2 and 3 nodes, separate processes, real sockets):
 *     lossless transport is bit-identical; int8+outlier transport keeps cos > 0.999 and the same tokens.
 *
 * Requires models/qwen3-0.6b-{bf16,q8_0,q4_0} (npm run convert) and models/golden (python tools/golden_qwen3.py).
 */
import fs from 'node:fs';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { fsSource, loadShards, readManifest, shardIdsFor } from '../../src/model/package.js';
import { createStaticServer } from '../../src/server/static.js';
import { Origin } from '../../src/node/origin.js';
import { createHeadExecutor, createLayerExecutor, type ComputeBackend } from '../../src/engine/backend.js';
import { LocalSegment, Pipeline, type GenerateResult } from '../../src/engine/pipeline.js';
import { argmax, bitEqual, cosineSimilarity } from '../../src/core/math.js';
import { BpeTokenizer } from '../../src/tokenizer/bpe.js';
import type { ActCodec } from '../../src/protocol/activation.js';
import { modelPackage, ROOT, spawnComputeNode, type SpawnedNode } from './helpers.js';

interface GoldenCase {
  name: string;
  text: string;
  ids: number[];
  top_ids: number[];
  top_logits: number[];
  greedy: number[];
}
const goldenPath = path.join(ROOT, 'models/golden/qwen3-0.6b.json');
const golden: { cases: GoldenCase[] } | null = fs.existsSync(goldenPath) ? JSON.parse(fs.readFileSync(goldenPath, 'utf8')) : null;
const goldenLogits = (name: string) => {
  const b = fs.readFileSync(path.join(ROOT, `models/golden/qwen3-0.6b.${name}.logits.f32`));
  return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
};

const pkgs = { bf16: modelPackage('qwen3-0.6b-bf16'), q8_0: modelPackage('qwen3-0.6b-q8_0'), q4_0: modelPackage('qwen3-0.6b-q4_0') };
const have = !!(golden && pkgs.bf16 && pkgs.q8_0 && pkgs.q4_0);
if (!have) {
  const msg = 'qwen3-real: models/qwen3-0.6b-* or models/golden missing — run the converter and tools/golden_qwen3.py';
  // NEUROMESH_REQUIRE_REAL=1 (CI / release gate): a missing model is a failure, not a silent skip
  if (process.env.NEUROMESH_REQUIRE_REAL === '1') throw new Error(msg);
  console.warn(msg);
}

async function singleRun(dir: string, backend: ComputeBackend, prompt: number[], steps: number): Promise<GenerateResult> {
  const src = fsSource(dir);
  const m = await readManifest(src);
  const L = m.config.numLayers;
  const w = await loadShards(src, m, shardIdsFor(m, { embed: true, head: true, layers: { start: 0, end: L } }));
  const p = new Pipeline(w, [new LocalSegment(await createLayerExecutor(backend, w, { start: 0, end: L }, 512))], await createHeadExecutor(backend, w));
  const r = await p.generate(prompt, { maxNewTokens: steps, keepLogits: true });
  await p.dispose();
  return r;
}

describe.runIf(have)('Qwen3-0.6B (real weights)', () => {
  const ja = golden?.cases.find((c) => c.name === 'ja');

  it('tokenizer reproduces the golden prompt ids', async () => {
    const tok = BpeTokenizer.fromJSON(JSON.parse(fs.readFileSync(path.join(pkgs.q8_0!, 'tokenizer.json'), 'utf8')));
    for (const c of golden!.cases) expect(tok.encode(c.text)).toEqual(c.ids);
  });

  it('CPU reference (bf16 weights) matches HF transformers on the first-token logits of every case', async () => {
    const src = fsSource(pkgs.bf16!);
    const m = await readManifest(src);
    const L = m.config.numLayers;
    const w = await loadShards(src, m, shardIdsFor(m, { embed: true, head: true, layers: { start: 0, end: L } }));
    for (const c of golden!.cases) {
      const p = new Pipeline(w, [new LocalSegment(await createLayerExecutor('cpu', w, { start: 0, end: L }, 64))], await createHeadExecutor('cpu', w));
      const logits = await p.step(c.ids);
      const g = goldenLogits(c.name);
      const cos = cosineSimilarity(logits, g);
      console.log(`[golden ${c.name}] CPU bf16 vs transformers f32: cos ${cos.toFixed(7)}  top1 ${argmax(logits)} vs ${c.top_ids[0]}`);
      expect(cos).toBeGreaterThan(0.9999);
      expect(argmax(logits)).toBe(c.top_ids[0]);
      await p.dispose();
    }
  });

  it('WebGPU (bf16) greedy continuation equals HF transformers for every case', async () => {
    for (const c of golden!.cases) {
      const r = await singleRun(pkgs.bf16!, 'webgpu', c.ids, c.greedy.length);
      const cos = cosineSimilarity(r.logits[0], goldenLogits(c.name));
      console.log(`[golden ${c.name}] WebGPU bf16: cos ${cos.toFixed(7)}, greedy ${r.tokens.length} tokens equal=${JSON.stringify(r.tokens) === JSON.stringify(c.greedy)}`);
      expect(cos).toBeGreaterThan(0.9999);
      expect(r.tokens).toEqual(c.greedy);
    }
  });

  it('WebGPU Q8_0 / Q4_0 stay close to transformers (quantization error only)', async () => {
    for (const [dt, dir, minCos] of [['q8_0', pkgs.q8_0!, 0.995], ['q4_0', pkgs.q4_0!, 0.9]] as const) {
      const r = await singleRun(dir, 'webgpu', ja!.ids, 1);
      const cos = cosineSimilarity(r.logits[0], goldenLogits('ja'));
      console.log(`[golden ja] WebGPU ${dt}: cos ${cos.toFixed(6)} top1 ${r.tokens[0]} vs ${ja!.top_ids[0]}`);
      expect(cos).toBeGreaterThan(minCos);
      expect(r.tokens[0]).toBe(ja!.top_ids[0]);
    }
  });

  describe('single node vs distributed', () => {
    let nodes: SpawnedNode[] = [];
    const servers: { close(): Promise<void> }[] = [];
    beforeAll(async () => {
      nodes = await Promise.all(['A', 'B'].map((name) => spawnComputeNode({ backend: 'webgpu', name })));
    });
    afterAll(async () => {
      await Promise.all(nodes.map((n) => n.kill()));
      for (const s of servers) await s.close();
    });

    const STEPS = 32;
    for (const dt of ['q8_0', 'q4_0'] as const) {
      it(`${dt}: 2 nodes (spec layout) and 3 nodes — f32 bit-identical, q8o (f16 return hop) cos > 0.999 and identical ${STEPS} tokens`, async () => {
        const dir = pkgs[dt]!;
        const stat = await createStaticServer({ root: dir });
        servers.push(stat);
        const manifestUrl = `${stat.url.replace(/\/$/, '')}/manifest.json`;
        const ref = await singleRun(dir, 'webgpu', ja!.ids, STEPS);
        console.log(`[${dt}] single node: prefill ${ref.prefillMs.toFixed(0)} ms, decode ${ref.decodeTokPerSec.toFixed(2)} tok/s`);
        const layouts: Record<string, { nodeId: string; start: number; end: number }[]> = {
          '2-node': [{ nodeId: 'origin', start: 0, end: 14 }, { nodeId: nodes[0].id, start: 14, end: 28 }],
          '3-node': [
            { nodeId: 'origin', start: 0, end: 1 },
            { nodeId: nodes[0].id, start: 1, end: 14 },
            { nodeId: nodes[1].id, start: 14, end: 27 },
            { nodeId: 'origin', start: 27, end: 28 },
          ],
        };
        for (const [name, plan] of Object.entries(layouts)) {
          // f32: lossless; q8o: default (int8+outliers out / between stages, f16 back into the origin);
          // q8o-all: int8 on every hop incl. the return hop (measured; asserted only on cos)
          for (const variant of ['f32', 'q8o', 'q8o-all'] as const) {
            const codec: ActCodec = variant === 'f32' ? 'f32' : 'q8o';
            const returnCodec: ActCodec | undefined = variant === 'q8o-all' ? 'q8o' : undefined;
            const origin = await Origin.create({ source: fsSource(dir), manifestUrl, backend: 'webgpu', peers: nodes.map((n) => ({ url: n.url })), codec, returnCodec, maxSeq: 512, plan });
            const s0 = origin.stats(); // exclude HELLO / ASSIGN / READY from the per-token figure
            const res = await origin.pipeline.generate(ja!.ids, { maxNewTokens: STEPS, keepLogits: true });
            const s1 = origin.stats();
            const s = { bytesSent: s1.bytesSent - s0.bytesSent, bytesReceived: s1.bytesReceived - s0.bytesReceived };
            const nTok = ja!.ids.length + res.tokens.length - 1;
            let minCos = 1;
            let allBit = true;
            for (let i = 0; i < ref.logits.length; i++) {
              minCos = Math.min(minCos, cosineSimilarity(ref.logits[i], res.logits[i]));
              allBit &&= bitEqual(ref.logits[i], res.logits[i]);
            }
            // the origin observes 2 hops per remote segment (out + back); A->B travels directly and is not counted
            const hops = 2 * origin.pipeline.segments.filter((x) => x.where !== 'local').length;
            const perHop = (s.bytesSent + s.bytesReceived) / nTok / hops;
            console.log(
              `[${dt} ${name} ${variant}] tokens equal=${JSON.stringify(res.tokens) === JSON.stringify(ref.tokens)} min cos ${minCos.toFixed(7)} bit-identical=${allBit} ` +
                `wire ${perHop.toFixed(0)} B/token/hop (avg of the ${hops} origin hops) decode ${res.decodeTokPerSec.toFixed(2)} tok/s`,
            );
            if (variant !== 'q8o-all') expect(res.tokens).toEqual(ref.tokens);
            const firstDiff = res.tokens.findIndex((t, i) => t !== ref.tokens[i]);
            // compare logits only while both runs share the same context
            let cosSame = 1;
            for (let i = 0; i < (firstDiff < 0 ? ref.logits.length : firstDiff + 1); i++) cosSame = Math.min(cosSame, cosineSimilarity(ref.logits[i], res.logits[i]));
            if (variant === 'q8o-all') console.log(`  q8o-all first token difference at step ${firstDiff} (min cos over shared context ${cosSame.toFixed(7)})`);
            expect(cosSame).toBeGreaterThan(0.999);
            if (variant === 'f32') expect(allBit).toBe(true);
            await origin.close();
          }
        }
      });
    }
  });
});
