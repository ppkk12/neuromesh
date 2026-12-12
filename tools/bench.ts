/**
 * Benchmark: single node vs Split-Privacy distributed pipeline on one machine (real processes,
 * real WebSocket links, real WebGPU). Measures decode tok/s, prefill time, logits agreement and
 * bytes on the wire per token.
 *
 * Usage: npx tsx tools/bench.ts [--model models/qwen3-0.6b-q8_0] [--steps 48] [--out results/m1-bench.md]
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawn, type ChildProcess } from 'node:child_process';
import { fsSource, loadShards, readManifest, shardIdsFor } from '../src/model/package.js';
import { createStaticServer } from '../src/server/static.js';
import { Origin } from '../src/node/origin.js';
import { createHeadExecutor, createLayerExecutor } from '../src/engine/backend.js';
import { LocalSegment, Pipeline, type GenerateResult } from '../src/engine/pipeline.js';
import { bitEqual, cosineSimilarity } from '../src/core/math.js';
import { tokenizerFromJson, type Tokenizer } from '../src/tokenizer/index.js';
import { renderChat } from '../src/tokenizer/chat.js';
import type { ActCodec } from '../src/protocol/activation.js';

const flag = (n: string, d: string) => {
  const i = process.argv.indexOf(`--${n}`);
  return i >= 0 ? process.argv[i + 1] : d;
};

function spawnNode(name: string): Promise<{ id: string; url: string; proc: ChildProcess }> {
  const proc = spawn(process.execPath, ['--import', 'tsx', 'src/node/cli.ts', 'compute', '--backend', 'webgpu', '--name', name], { stdio: ['pipe', 'pipe', 'inherit'] });
  return new Promise((res, rej) => {
    let buf = '';
    proc.stdout!.on('data', (d: Buffer) => {
      buf += d.toString();
      const m = /NEUROMESH_NODE_READY (\{.*\})/.exec(buf);
      if (m) res({ ...(JSON.parse(m[1]) as { id: string; url: string }), proc });
    });
    proc.once('exit', (c) => rej(new Error(`node exited ${c}`)));
  });
}

async function main() {
  const dir = flag('model', 'models/qwen3-0.6b-q8_0');
  const steps = Number(flag('steps', '48'));
  const out = flag('out', 'results/m1-bench.md');
  const src = fsSource(dir);
  const m = await readManifest(src);
  const L = m.config.numLayers;
  const tok = tokenizerFromJson(JSON.parse(new TextDecoder().decode(await src.readFile('tokenizer.json'))));
  const ids = tok.encode(renderChat([{ role: 'user', content: '日本の四季について、短く説明してください。' }], { addGenerationPrompt: true, enableThinking: false }));

  // single node
  const w = await loadShards(src, m, shardIdsFor(m, { embed: true, head: true, layers: { start: 0, end: L } }));
  const single = new Pipeline(w, [new LocalSegment(await createLayerExecutor('webgpu', w, { start: 0, end: L }, 512))], await createHeadExecutor('webgpu', w));
  await single.generate(ids, { maxNewTokens: 4 }); // warm-up (pipeline compilation)
  await single.reset();
  const ref = await single.generate(ids, { maxNewTokens: steps, keepLogits: true });
  await single.dispose();

  const stat = await createStaticServer({ root: path.resolve(dir) });
  const nodes = await Promise.all([spawnNode('A'), spawnNode('B')]);
  const manifestUrl = `${stat.url.replace(/\/$/, '')}/manifest.json`;
  const half = Math.floor(L / 2);
  const layouts: [string, { nodeId: string; start: number; end: number }[]][] = [
    ['2 nodes: N0[0,' + half + ')+head, N1[' + half + ',' + L + ')', [{ nodeId: 'origin', start: 0, end: half }, { nodeId: nodes[0].id, start: half, end: L }]],
    [
      `3 nodes: N0[0,1)+[${L - 1},${L})+head, N1[1,${half}), N2[${half},${L - 1})`,
      [
        { nodeId: 'origin', start: 0, end: 1 },
        { nodeId: nodes[0].id, start: 1, end: half },
        { nodeId: nodes[1].id, start: half, end: L - 1 },
        { nodeId: 'origin', start: L - 1, end: L },
      ],
    ],
  ];
  const rows: string[] = [];
  const fmt = (r: GenerateResult) => `${r.prefillMs.toFixed(0)} ms | ${r.decodeTokPerSec.toFixed(2)}`;
  const sameUntil = (r: GenerateResult) => {
    const d = r.tokens.findIndex((t, i) => t !== ref.tokens[i]);
    return d < 0 ? ref.logits.length : d + 1;
  };
  rows.push(`| single node (all ${L} layers) | — | ${fmt(ref)} | — | — | — | — | — |`);
  for (const [name, plan] of layouts) {
    for (const codec of ['f32', 'q8o', 'q8'] as ActCodec[]) {
      const o = await Origin.create({ source: src, manifestUrl, backend: 'webgpu', peers: nodes.map((n) => ({ url: n.url })), codec, maxSeq: 512, plan });
      await o.pipeline.generate(ids, { maxNewTokens: 4 });
      await o.pipeline.reset();
      const s0 = o.stats();
      const r = await o.pipeline.generate(ids, { maxNewTokens: steps, keepLogits: true });
      const s1 = o.stats();
      let minCos = 1;
      let bit = true;
      for (let i = 0; i < ref.logits.length; i++) bit &&= bitEqual(ref.logits[i], r.logits[i]);
      // cosine only over the steps where both runs share the same context
      for (let i = 0; i < sameUntil(r); i++) minCos = Math.min(minCos, cosineSimilarity(ref.logits[i], r.logits[i]));
      const diff = r.tokens.findIndex((t, i) => t !== ref.tokens[i]);
      const nTok = ids.length + r.tokens.length - 1;
      const out = (s1.bytesSent - s0.bytesSent) / nTok;
      const back = (s1.bytesReceived - s0.bytesReceived) / nTok;
      const rtt = await o.ping(plan[1].nodeId);
      rows.push(
        `| ${name} | ${codec === 'f32' ? 'f32 (lossless)' : codec + ' + f16 return'} | ${fmt(r)} | ${out.toFixed(0)} | ${back.toFixed(0)} | ${minCos.toFixed(7)} | ${bit ? 'bit-identical' : diff < 0 ? 'identical' : `differs from step ${diff}`} | ${rtt.toFixed(2)} ms |`,
      );
      console.log(rows[rows.length - 1]);
      await o.close();
    }
  }
  for (const n of nodes) n.proc.kill();
  await stat.close();
  const md = [
    `# Benchmark — ${m.modelId}`,
    '',
    `Machine: one PC (Intel Iris Xe, WebGPU via Dawn/D3D12), every node a separate process with its own GPU device, links = WebSocket on 127.0.0.1.`,
    `Prompt: ${ids.length} tokens, greedy ${steps} new tokens. tok/s = decode only (after the first token).`,
    '',
    '| layout | codec | prefill | decode tok/s | origin → remote B/token | remote → origin B/token | min cos(logits) vs single (shared context) | tokens vs single | RTT |',
    '|---|---|---:|---:|---:|---:|---:|---|---:|',
    ...rows,
  ].join('\n');
  fs.mkdirSync(path.dirname(out), { recursive: true });
  fs.writeFileSync(out, md + '\n');
  console.log('\n' + md);
  process.exit(0);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
