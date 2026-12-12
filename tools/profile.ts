/**
 * Where does a decode token go? Single node, real model, WebGPU (Dawn).
 *
 *  - wall time per decode step from Pipeline.generate (StepTiming): layer stage, head, rest (embedding on the CPU,
 *    sampling, JS); greedy, no speculation
 *  - GPU time per dispatch with timestamp-query (every dispatch in its own pass: an upper bound of the batched
 *    time), grouped by kind of op (qkv / o / gate-up / down matmuls, attention, DeltaNet, norms, …)
 *  - the floor of one CPU <-> GPU round trip (tiny copy + submit + mapAsync), paid twice per token (stage, head)
 *
 * Usage: npx tsx tools/profile.ts --model models/qwen3-0.6b-q4_0 [--steps 32] [--samples 4] [--out results/x.md] [--baseline]
 *   --baseline: the previous kernel path (decode 4 rows per thread for every matrix, T > 1 without the x tile in workgroup memory,
 *   layer stage and head as two submissions)
 */
import fs from 'node:fs';
import path from 'node:path';
import { fsSource, loadShards, readManifest, shardIdsFor } from '../src/model/package.js';
import { createHeadExecutor, createLayerExecutor } from '../src/engine/backend.js';
import { LocalSegment, Pipeline } from '../src/engine/pipeline.js';
import { tokenizerFromJson } from '../src/tokenizer/index.js';
import { chatTemplateFor, encodeChat } from '../src/tokenizer/chat.js';
import { embedTokens } from '../src/core/embed.js';
import { residualWidth } from '../src/model/config.js';
import { getGpuContext } from '../src/gpu/device.js';
import type { GpuHeadExecutor, GpuLayerExecutor, OpTiming } from '../src/gpu/executor.js';
import { MATMUL_TUNING, setMatmulTuning } from '../src/gpu/shaders/matmul.js';

const flag = (n: string, d: string) => {
  const i = process.argv.indexOf(`--${n}`);
  return i >= 0 ? process.argv[i + 1] : d;
};

/** kind of op from a dispatch label: strip the executor / layer prefix and the matrix part suffix */
export function opKind(label: string): string {
  return label
    .replace(/^nm\.L\d+-\d+\.\d+\./, '')
    .replace(/^nm\.head\./, 'head.')
    .replace(/\.p\d+$/, '')
    .replace(/\.e\d+$/, '');
}

async function main() {
  const dir = flag('model', 'models/qwen3-0.6b-q4_0');
  const steps = Number(flag('steps', '32'));
  const samples = Number(flag('samples', '4'));
  const out = flag('out', '');
  const maxSeq = Number(flag('max-seq', '512'));
  const baseline = process.argv.includes('--baseline');
  if (baseline) setMatmulTuning({ decodeWide: MATMUL_TUNING.decode, small: { rg: 2, rpt: 4, tt: 4 }, prefill: { rg: 2, rpt: 4, tt: 4 } });
  const src = fsSource(dir);
  const m = await readManifest(src);
  const L = m.config.numLayers;
  const tok = tokenizerFromJson(JSON.parse(new TextDecoder().decode(await src.readFile('tokenizer.json'))));
  const ids = encodeChat(tok, [{ role: 'user', content: '日本の四季について、短く説明してください。' }], { addGenerationPrompt: true, enableThinking: false, template: chatTemplateFor(m.config.arch) });
  const w = await loadShards(src, m, shardIdsFor(m, { embed: true, head: true, layers: { start: 0, end: L } }));
  const ctx = await getGpuContext();
  const ex = (await createLayerExecutor('webgpu', w, { start: 0, end: L }, maxSeq)) as GpuLayerExecutor;
  const head = (await createHeadExecutor('webgpu', w)) as GpuHeadExecutor;
  const p = new Pipeline(w, [new LocalSegment(ex)], head);
  p.noFuse = baseline;
  await p.generate(ids, { maxNewTokens: 4 }); // warm-up (pipeline compilation)
  await p.reset();
  const r = await p.generate(ids, { maxNewTokens: steps, stopTokens: [] });
  const dec = r.steps.slice(1);
  const avg = (f: (s: (typeof dec)[number]) => number) => dec.reduce((a, s) => a + f(s), 0) / Math.max(1, dec.length);
  const wall = { total: avg((s) => s.total), stage: avg((s) => s.segments[0] ?? 0), head: avg((s) => s.head) };

  // GPU time per dispatch, a few decode positions after the generated text
  const kinds = new Map<string, { ns: number; n: number }>();
  let layerNs = 0;
  let headNs = 0;
  let nOps = 0;
  const x = embedTokens(w, [ids[ids.length - 1]]);
  for (let k = 0; k < samples; k++) {
    const pos = ex.length;
    const add = (t: OpTiming[]) => {
      for (const o of t) {
        const key = opKind(o.label);
        const e = kinds.get(key) ?? { ns: 0, n: 0 };
        e.ns += o.ns;
        e.n++;
        kinds.set(key, e);
      }
      return t.reduce((a, o) => a + o.ns, 0);
    };
    const lt = await ex.profileDecode(x, pos);
    nOps = lt.length;
    layerNs += add(lt);
    headNs += add(await head.profileLogits(new Float32Array(residualWidth(m.config))));
  }

  // batched: one pass with timestamps around it (true GPU time incl. gaps between dispatches) + JS encode time
  let wGpu = 0;
  let wEnc = 0;
  let hGpu = 0;
  for (let k = 0; k < samples; k++) {
    const lw = await ex.profileDecode(x, ex.length, true);
    wGpu += lw[0].ns;
    wEnc += lw[1].ns;
    hGpu += (await head.profileLogits(new Float32Array(residualWidth(m.config)), true))[0].ns;
  }
  // round-trip floor: copy 16 B + submit + mapAsync
  const dev = ctx.device;
  const a = dev.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  const b = dev.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const N = 50;
  const t0 = performance.now();
  for (let i = 0; i < N; i++) {
    dev.queue.writeBuffer(a, 0, new Float32Array(4));
    const enc = dev.createCommandEncoder();
    enc.copyBufferToBuffer(a, 0, b, 0, 16);
    dev.queue.submit([enc.finish()]);
    await b.mapAsync(GPUMapMode.READ);
    b.unmap();
  }
  const rtMs = (performance.now() - t0) / N;
  await p.dispose();

  const totalNs = layerNs + headNs;
  const rows = [...kinds.entries()].sort((x, y) => y[1].ns - x[1].ns);
  const lines = [
    `## ${m.modelId}${baseline ? ' — baseline (previous decode path)' : ''} (${L} layers, hidden ${m.config.hiddenSize}${m.config.loop ? `, looped ${m.config.loop.physicalLayers} x ${m.config.loop.numLoops}` : ''})`,
    '',
    `GPU: ${ctx.adapterInfo.vendor} ${ctx.adapterInfo.architecture} ${ctx.adapterInfo.description} (Dawn, ${ctx.runtime}); features: ${ctx.features.filter((f) => /f16|subgroup|timestamp/.test(f)).join(', ')}`,
    `Prompt ${ids.length} tokens, greedy ${steps} tokens, maxSeq ${maxSeq}.`,
    '',
    `- prefill: ${r.prefillMs.toFixed(0)} ms for ${ids.length} tokens (${((ids.length * 1000) / r.prefillMs).toFixed(1)} tok/s)`,
    `- decode: **${r.decodeTokPerSec.toFixed(2)} tok/s** — wall per token ${wall.total.toFixed(2)} ms = layer stage ${wall.stage.toFixed(2)} + head ${wall.head.toFixed(2)} + rest ${(wall.total - wall.stage - wall.head).toFixed(2)} (embed, sampling, JS)`,
    `- GPU (per-dispatch timestamps, ${nOps} layer dispatches + head per token): layers ${(layerNs / samples / 1e6).toFixed(2)} ms, head ${(headNs / samples / 1e6).toFixed(2)} ms`,
    `- batched (one pass, as in forward): layers GPU ${(wGpu / samples / 1e6).toFixed(2)} ms + JS encode ${(wEnc / samples / 1e6).toFixed(2)} ms; head GPU ${(hGpu / samples / 1e6).toFixed(2)} ms`,
    `- CPU <-> GPU round trip floor: ${rtMs.toFixed(3)} ms (x2 per token: stage + head)`,
    '',
    '| op kind | GPU ms / token | share | dispatches / token |',
    '|---|---:|---:|---:|',
    ...rows.map(([k, e]) => `| ${k} | ${(e.ns / samples / 1e6).toFixed(3)} | ${((100 * e.ns) / totalNs).toFixed(1)}% | ${e.n / samples} |`),
    '',
  ];
  const md = lines.join('\n');
  console.log(md);
  if (out) {
    fs.mkdirSync(path.dirname(out), { recursive: true });
    fs.appendFileSync(out, md + '\n');
  }
  process.exit(0);
}

void main();
