/**
 * Benchmark: DFlash2 drafting (Nanbeige/Nanbeige4.3-3B-Dflash2 package) vs plain decoding on the real Nanbeige4.3-3B Q4_0 target,
 * single node WebGPU. Greedy, N new tokens per prompt, 3 Japanese + 3 English chat prompts (thinking off). Every row checks that the
 * speculative tokens are identical to the plain ones. Also runs the n-gram drafter (the previous best) for reference.
 *
 * Usage: npx tsx tools/bench-dflash.ts [--target models/nanbeige4.3-3b-q4_0] [--drafter models/nanbeige43-3b-dflash2-q8_0]
 *        [--steps 64] [--k 7] [--maxseq 512] [--prompts all|ja|en] [--no-ngram] [--out results/m6-dflash.md] [--machine <text>]
 * Needs the GPU to itself (3B target + drafter on an 8 GB machine).
 */
import fs from 'node:fs';
import path from "node:path";
import os from "node:os";
import { fsSource, loadShards, readManifest, shardIdsFor } from '../src/model/package.js';
import { loadDflashLazy, readDflashManifest } from '../src/model/dflash.js';
import { createHeadExecutor, createLayerExecutor } from '../src/engine/backend.js';
import { LocalSegment, Pipeline, type GenerateResult } from '../src/engine/pipeline.js';
import { NgramDrafter } from '../src/engine/draft.js';
import { createDflashDrafter } from '../src/engine/dflash.js';
import { tokenizerFromJson } from '../src/tokenizer/index.js';
import { encodeChat } from '../src/tokenizer/chat.js';

const flag = (n: string, d: string) => {
  const i = process.argv.indexOf(`--${n}`);
  return i >= 0 ? process.argv[i + 1] : d;
};
const has = (n: string) => process.argv.includes(`--${n}`);

const PROMPTS: [string, string, string][] = [
  ['ja-seasons', 'ja', '日本の四季について、それぞれの特徴を説明してください。'],
  ['ja-quantum', 'ja', '量子コンピュータとは何か、中学生にもわかるように説明してください。'],
  ['ja-travel', 'ja', '東京から京都へ行く主な方法を、費用と所要時間を比べながら教えてください。'],
  ['en-bsearch', 'en', 'Explain how binary search works and give a short Python example.'],
  ['en-story', 'en', 'Write a short story about a lighthouse keeper who finds a message in a bottle.'],
  ['en-tcp', 'en', 'What are the main differences between TCP and UDP? Answer in a few paragraphs.'],
];

const mean = (a: number[]) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0);

async function main() {
  const tdir = flag('target', 'models/nanbeige4.3-3b-q4_0');
  const ddir = flag('drafter', 'models/nanbeige43-3b-dflash2-q8_0');
  const steps = Number(flag('steps', '64'));
  const K = Number(flag('k', '7'));
  const maxSeq = Number(flag('maxseq', '512'));
  const out = flag('out', 'results/m6-dflash.md');
  const which = flag('prompts', 'all');
  const tsrc = fsSource(tdir);
  const m = await readManifest(tsrc);
  const L = m.config.numLayers;
  const tok = tokenizerFromJson(JSON.parse(new TextDecoder().decode(await tsrc.readFile('tokenizer.json'))));

  // memory-lean target load (8 GB machine, GPU memory is shared with RAM): embed + head resident, layer shards read on demand
  const tw = await loadShards(tsrc, m, shardIdsFor(m, { embed: true, head: true, layers: { start: 0, end: 0 } }));
  const owner = new Map<string, (typeof m.shards)[number]>();
  for (const sh of m.shards) for (const t of sh.tensors) owner.set(t.name, sh);
  let current: (typeof m.shards)[number] | null = null;
  const tensors = tw.tensors;
  const origGet = tensors.get.bind(tensors);
  // one layer shard resident at a time (checkLayers walks all layers first, the uploader then re-reads them in order)
  tensors.get = (name: string) => {
    const have = origGet(name);
    if (have || !/^layers\./.test(name)) return have;
    const sh = owner.get(name)!;
    if (current) for (const t of current.tensors) tensors.delete(t.name);
    current = sh;
    const data = new Uint8Array(fs.readFileSync(path.join(tdir, sh.file)));
    for (const t of sh.tensors) tensors.set(t.name, { name: t.name, dtype: t.dtype, shape: [...t.shape], data: data.subarray(t.offset, t.offset + t.bytes) });
    return origGet(name);
  };
  const layer = await createLayerExecutor('webgpu', tw, { start: 0, end: L }, maxSeq, {
    onPhysicalUploaded: (p) => {
      if (p % 4 === 3) console.error(`uploaded physical layer ${p}, free ${(os.freemem() / 2 ** 20).toFixed(0)} MiB`);
    },
  });
  const pipe = new Pipeline(tw, [new LocalSegment(layer)], await createHeadExecutor('webgpu', tw));
  const dw = loadDflashLazy(ddir, await readDflashManifest(fsSource(ddir)));
  const t0 = performance.now();
  const drafter = await createDflashDrafter('webgpu', dw, tw, maxSeq);
  for (const n of ['fc', 'hidden_norm']) dw.tensors.delete(n);
  console.error(`drafter ready in ${((performance.now() - t0) / 1000).toFixed(1)} s`);

  const run = async (ids: number[], mode: 'plain' | 'dflash' | 'ngram'): Promise<GenerateResult> => {
    await pipe.reset();
    return pipe.generate(ids, {
      maxNewTokens: steps,
      temperature: 0,
      stopTokens: m.config.eosTokenIds,
      ...(mode === 'dflash' ? { draft: drafter, draftK: K } : mode === 'ngram' ? { draft: new NgramDrafter(), draftK: 4 } : {}),
    });
  };
  const sel = PROMPTS.filter((p) => which === 'all' || p[1] === which);
  const first = tok.encode('x');
  void first;
  const encode = (text: string) => encodeChat(tok, [{ role: 'user', content: text }], { addGenerationPrompt: true, enableThinking: false, template: 'nanbeige' });
  // warm-up: pipeline compilation of the plain / verify / drafter paths
  await run(encode('こんにちは'), 'plain');
  await run(encode('こんにちは'), 'dflash');

  const rows: string[] = [];
  const agg = { plain: 0, dflash: 0, n: 0, acc: 0, prop: 0, steps: 0, tokens: 0, ms: { ja: [] as number[], en: [] as number[] } };
  const stepMs = (r: GenerateResult) => mean(r.steps.slice(1).map((s) => s.total));
  for (const [name, lang, text] of sel) {
    const ids = encode(text);
    const plain = await run(ids, 'plain');
    const df = await run(ids, 'dflash');
    const calls0 = drafter.draftCalls;
    const ms0 = drafter.draftMs;
    void calls0;
    void ms0;
    const ng = has('no-ngram') ? null : await run(ids, 'ngram');
    const same = df.tokens.length === plain.tokens.length && df.tokens.every((t, i) => t === plain.tokens[i]);
    const s = df.spec!;
    const speed = df.decodeTokPerSec / plain.decodeTokPerSec;
    agg.plain += plain.decodeTokPerSec;
    agg.dflash += df.decodeTokPerSec;
    agg.n++;
    agg.acc += s.accepted;
    agg.prop += s.proposed;
    agg.steps += s.verifySteps;
    agg.tokens += df.tokens.length - 1;
    (lang === 'ja' ? agg.ms.ja : agg.ms.en).push(speed);
    const row = `| ${name} | ${plain.tokens.length} | ${plain.decodeTokPerSec.toFixed(2)} | ${df.decodeTokPerSec.toFixed(2)} (**${speed.toFixed(2)}x**) | ${(s.acceptRate * 100).toFixed(0)}% (${s.accepted}/${s.proposed}) | ${s.meanAccepted.toFixed(2)} | ${s.verifySteps} | ${stepMs(plain).toFixed(0)} / ${stepMs(df).toFixed(0)} | ${ng ? `${ng.decodeTokPerSec.toFixed(2)} (${(ng.spec!.acceptRate * 100).toFixed(0)}%)` : '-'} | ${same ? 'identical' : 'DIFFERS'} |`;
    rows.push(row);
    console.log(row);
    if (!same) console.error(`MISMATCH ${name}: plain ${JSON.stringify(tok.decode(plain.tokens))}\n dflash ${JSON.stringify(tok.decode(df.tokens))}`);
    else console.error(`[${name}] ${JSON.stringify(tok.decode(df.tokens).slice(0, 120))}`);
  }
  const dcalls = drafter.draftCalls;
  const dms = dcalls ? drafter.draftMs / dcalls : 0;
  const md = [
    `# DFlash2 drafting — Nanbeige4.3-3B Q4_0 + Nanbeige4.3-3B-Dflash2 (${path.basename(ddir)})`,
    '',
    `Machine: ${flag('machine', 'Intel Iris Xe (WebGPU via Dawn/D3D12), 8 GB RAM')}, single node; target ${m.modelId} (looped 22 x 2), drafter backbone + target step on the same GPU.`,
    `Greedy, ${steps} new tokens (stops at EOS), thinking off, K = ${K} drafts per verify step (8-row verify batch), maxSeq ${maxSeq}.`,
    'tok/s = decode only (the first token comes from the prefill); the drafter\'s own time is inside the dflash column. acceptance = accepted / proposed drafts;',
    'accepted/step = tokens committed per verify step (accepted + 1). step ms = mean pipeline step time (plain 1-row step / verify step), without drafter time.',
    `Drafter: ${dcalls} calls, ${dms.toFixed(0)} ms per call on average (context projection + 5-layer block forward + lm_head + selector).`,
    'Last column of tokens: speculative output vs plain output (must be identical).',
    '',
    '| prompt | tokens | plain tok/s | DFlash2 tok/s | acceptance | accepted/step | verify steps | step ms (plain / verify) | n-gram tok/s (accept.) | tokens |',
    '|---|---:|---:|---:|---|---:|---:|---|---|---|',
    ...rows,
    '',
    `Overall: mean plain ${(agg.plain / agg.n).toFixed(2)} tok/s, mean DFlash2 ${(agg.dflash / agg.n).toFixed(2)} tok/s (${(agg.dflash / agg.plain).toFixed(2)}x); ja speedups ${agg.ms.ja.map((x) => x.toFixed(2)).join(', ')}; en speedups ${agg.ms.en.map((x) => x.toFixed(2)).join(', ')}.`,
    `Pooled: acceptance ${agg.prop ? ((agg.acc / agg.prop) * 100).toFixed(0) : 0}%, ${(agg.steps ? (agg.acc + agg.steps) / agg.steps : 0).toFixed(2)} tokens per verify step.`,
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
