/**
 * Benchmark: speculative decoding (n-gram draft, K=4, one FORWARD batch per verify step) vs plain
 * decoding, Qwen3-0.6B, single node and 3 nodes (origin + 2 compute processes, real WebSocket links,
 * real WebGPU on one GPU). The 3-node runs are repeated with an emulated one-way latency on the
 * origin's links (origin -> Node 1 and Node 2 -> origin; the Node 1 -> Node 2 hop stays local).
 * Every row checks the tokens against plain single-node greedy decoding.
 *
 * Usage: npx tsx tools/bench-spec.ts [--model models/qwen3-0.6b-q8_0] [--steps 128] [--latency 0,10] [--out results/m3-spec-bench.md]
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawn, type ChildProcess } from 'node:child_process';
import { fsSource, loadShards, readManifest, shardIdsFor } from '../src/model/package.js';
import { createStaticServer } from '../src/server/static.js';
import { Origin } from '../src/node/origin.js';
import { createHeadExecutor, createLayerExecutor } from '../src/engine/backend.js';
import { LocalSegment, Pipeline, type GenerateOptions, type GenerateResult } from '../src/engine/pipeline.js';
import { NgramDrafter } from '../src/engine/draft.js';
import { withLatency } from '../src/net/delayed-link.js';
import { tokenizerFromJson, type Tokenizer } from '../src/tokenizer/index.js';
import { renderChat } from '../src/tokenizer/chat.js';

const flag = (n: string, d: string) => {
  const i = process.argv.indexOf(`--${n}`);
  return i >= 0 ? process.argv[i + 1] : d;
};

const PROMPTS: [string, string][] = [
  ['ja-explain', '日本の四季について、短く説明してください。'],
  ['code', 'Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring and two example calls.'],
  ['rewrite', '次の文をそのまま3回繰り返してください: 「分散推論では中間活性値だけを送ります。」'],
];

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

interface Target {
  generate(ids: number[], o: GenerateOptions): Promise<GenerateResult>;
  reset(): Promise<void>;
}

type Mode = 'plain' | 'fixed' | 'adaptive';
async function run(t: Target, ids: number[], steps: number, mode: Mode, eos: number[]): Promise<GenerateResult> {
  await t.reset();
  return t.generate(ids, {
    maxNewTokens: steps,
    temperature: 0,
    stopTokens: eos,
    ...(mode === 'plain' ? {} : { draft: new NgramDrafter(), draftK: 4, draftAdaptive: mode === 'adaptive' }),
  });
}

async function main() {
  const dir = flag('model', 'models/qwen3-0.6b-q8_0');
  const steps = Number(flag('steps', '128'));
  const latencies = flag('latency', '0,10').split(',').map(Number);
  const out = flag('out', 'results/m3-spec-bench.md');
  const src = fsSource(dir);
  const m = await readManifest(src);
  const L = m.config.numLayers;
  const eos = m.config.eosTokenIds;
  const tok = tokenizerFromJson(JSON.parse(new TextDecoder().decode(await src.readFile('tokenizer.json'))));
  const prompts = PROMPTS.map(([name, text]) => ({ name, ids: tok.encode(renderChat([{ role: 'user', content: text }], { addGenerationPrompt: true, enableThinking: false })) }));

  const rows: string[] = [];
  const refs = new Map<string, number[]>();
  const sameAs = (ref: number[], r: GenerateResult) =>
    r.tokens.length === ref.length && r.tokens.every((t, i) => t === ref[i]) ? 'identical' : `differs at ${r.tokens.findIndex((t, i) => t !== ref[i])}`;
  const row = async (setup: string, t: Target, p: { name: string; ids: number[] }) => {
    const plain = await run(t, p.ids, steps, 'plain', eos);
    if (!refs.has(p.name)) refs.set(p.name, plain.tokens);
    const fixed = await run(t, p.ids, steps, 'fixed', eos);
    const adapt = await run(t, p.ids, steps, 'adaptive', eos);
    const x = (r: GenerateResult) => `${r.decodeTokPerSec.toFixed(2)} (**${(r.decodeTokPerSec / plain.decodeTokPerSec).toFixed(2)}×**)`;
    const f = fixed.spec!;
    const a = adapt.spec!;
    rows.push(
      `| ${setup} | ${p.name} | ${plain.tokens.length} | ${plain.decodeTokPerSec.toFixed(2)} | ${x(fixed)} | ${f.meanAccepted.toFixed(2)} / ${(f.acceptRate * 100).toFixed(0)}% | ${x(adapt)} | ${a.verifySteps} verify + ${a.plainSteps ?? 0} plain | ${sameAs(refs.get(p.name)!, plain)} | ${sameAs(plain.tokens, fixed)} / ${sameAs(plain.tokens, adapt)} |`,
    );
    console.log(rows[rows.length - 1]);
  };

  // single node
  const w = await loadShards(src, m, shardIdsFor(m, { embed: true, head: true, layers: { start: 0, end: L } }));
  const single = new Pipeline(w, [new LocalSegment(await createLayerExecutor('webgpu', w, { start: 0, end: L }, 1024))], await createHeadExecutor('webgpu', w));
  await run(single, prompts[0].ids, 4, 'fixed', eos); // warm-up (pipeline compilation, both paths)
  await run(single, prompts[0].ids, 4, 'plain', eos);
  for (const p of prompts) await row('single node', single, p);
  await single.dispose();

  // 3 nodes: origin [0,1) + [L-4, L) + head, Node 1 [1, 12), Node 2 [12, L-4)
  const stat = await createStaticServer({ root: path.resolve(dir) });
  const nodes = await Promise.all([spawnNode('A'), spawnNode('B')]);
  const manifestUrl = `${stat.url.replace(/\/$/, '')}/manifest.json`;
  const tail = L - 4;
  const plan = [
    { nodeId: 'origin', start: 0, end: 1 },
    { nodeId: nodes[0].id, start: 1, end: 12 },
    { nodeId: nodes[1].id, start: 12, end: tail },
    { nodeId: 'origin', start: tail, end: L },
  ];
  const rtts: string[] = [];
  for (const lat of latencies) {
    const o = await Origin.create({
      source: src,
      manifestUrl,
      backend: 'webgpu',
      peers: nodes.map((n) => ({ url: n.url })),
      codec: 'q8o',
      maxSeq: 1024,
      plan,
      ...(lat > 0 ? { wrapLink: (l) => withLatency(l, lat) } : {}),
    });
    await run(o, prompts[0].ids, 4, 'fixed', eos);
    await run(o, prompts[0].ids, 4, 'plain', eos);
    rtts.push(`${lat} ms emulated: measured RTT origin↔Node 1 ${(await o.ping(nodes[0].id)).toFixed(2)} ms`);
    const setup = `3 nodes, q8o${lat ? `, +${lat} ms one-way on origin links` : ', localhost'}`;
    for (const p of prompts) await row(setup, o, p);
    await o.close();
  }
  for (const n of nodes) n.proc.kill();
  await stat.close();

  const md = [
    `# Speculative decoding benchmark — ${m.modelId}`,
    '',
    'Machine: one PC (Intel Iris Xe, WebGPU via Dawn/D3D12, 8 GB RAM); every node is a separate process with its own GPU device on the same GPU.',
    `Greedy, up to ${steps} new tokens (stops at EOS). Draft: n-gram prompt lookup (no draft model), K=4, verified in ONE FORWARD batch of K+1 tokens; rejected drafts roll back lazily (next FORWARD's pos0).`,
    'tok/s = decode only (speedup vs plain in the same setup). "accepted/verify" = tokens committed per verify step (accepted drafts + 1).',
    'fixed K=4 always verifies 4 drafts; adaptive chooses 0..4 drafts per step from measured acceptance and step cost (AdaptiveDraftLength).',
    'Last two columns: plain vs plain single-node greedy (q8o is lossy, see below); speculative vs plain in the same setup (must be identical).',
    `3-node plan: origin [0,1)+[${tail},${L})+LM head, Node 1 [1,12), Node 2 [12,${tail}); activations q8o, return hop f16.`,
    ...rtts.map((x) => `- ${x}`),
    '',
    '| setup | prompt | tokens | plain tok/s | fixed K=4 tok/s | fixed: accepted/verify, acceptance | adaptive tok/s | adaptive steps | plain vs single node | fixed / adaptive vs plain |',
    '|---|---|---:|---:|---:|---|---:|---|---|---|',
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
