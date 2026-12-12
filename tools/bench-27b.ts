/**
 * Benchmark of a real large hybrid model (Qwen3.8-27B abliterated, Q4_0 package) on one cloud GPU:
 *
 *   --mode single : the whole model in one process (WebGPU), 3 prompts (ja / en / code), plain greedy and
 *                   adaptive speculative decoding (n-gram drafts), output text, tok/s, memory. Also runs a
 *                   teacher-forced pass over prompt + generated tokens and stores every logits row
 *                   (<out-dir>/single-logits-<prompt>.f32) as the reference for the distributed run.
 *   --mode dist   : origin + 3 compute processes (each its own WebGPU device on the same GPU, real WebSocket
 *                   links on localhost). Split-Privacy plan: origin keeps embed, layers [0,4) and [L-4,L) and
 *                   the LM head; Node 1..3 split [4, L-4). Same prompts / modes, token agreement and teacher-
 *                   forced logits cos vs the single-node reference, wire bytes per token, per-process memory,
 *                   then a failover run: Node 2 is SIGKILLed mid-generation -> heal time, tokens vs before.
 *
 * Every number comes from real execution (no simulation). Results: <out-dir>/<mode>.json (+ .md table rows).
 *
 * Usage (inside the Modal container, see tools/modal_bench_27b.py):
 *   node --import tsx tools/bench-27b.ts --mode single --model /vol/qwen3.8-27b-q4_0 --out-dir /vol/results [--steps 64]
 *   node --import tsx tools/bench-27b.ts --mode dist   --model /vol/qwen3.8-27b-q4_0 --out-dir /vol/results [--steps 64]
 */
import fs from 'node:fs';
import path from 'node:path';
import { execSync, spawn, type ChildProcess } from 'node:child_process';
import { fsSource, loadShards, readManifest, shardIdsFor, type ModelManifest } from '../src/model/package.js';
import { createStaticServer } from '../src/server/static.js';
import { Origin, defaultCodec } from '../src/node/origin.js';
import { createHeadExecutor, createLayerExecutor } from '../src/engine/backend.js';
import { LocalSegment, Pipeline, type GenerateOptions, type GenerateResult } from '../src/engine/pipeline.js';
import { NgramDrafter } from '../src/engine/draft.js';
import { tokenizerFromJson, type Tokenizer } from '../src/tokenizer/index.js';
import { chatTemplateFor, encodeChat } from '../src/tokenizer/chat.js';
import { argmax, cosineSimilarity } from '../src/core/math.js';
import { stageStateBytes } from '../src/core/executor.js';
import type { ActCodec } from '../src/protocol/activation.js';

const flag = (n: string, d: string) => {
  const i = process.argv.indexOf(`--${n}`);
  return i >= 0 ? process.argv[i + 1] : d;
};

const PROMPTS: [string, string][] = [
  ['ja', '日本の四季について、それぞれの特徴を短く説明してください。'],
  ['en', 'Explain in three sentences why the sky is blue.'],
  ['code', 'Write a Python function that checks whether a string is a palindrome, ignoring case and punctuation. Include a short docstring.'],
];
const MAX_SEQ = 1024;

type Mode = 'plain' | 'adaptive';
interface Target {
  generate(ids: number[], o: GenerateOptions): Promise<GenerateResult>;
  reset(): Promise<void>;
}
interface RunOut {
  tokens: number[];
  text: string;
  prefillMs: number;
  decodeTokPerSec: number;
  spec?: GenerateResult['spec'];
  recoveries: GenerateResult['recoveries'];
}

const mib = (n: number) => +(n / 1048576).toFixed(0);

function rssMiB(pid: number): number | null {
  try {
    const m = /VmRSS:\s+(\d+) kB/.exec(fs.readFileSync(`/proc/${pid}/status`, 'utf8'));
    return m ? Math.round(Number(m[1]) / 1024) : null;
  } catch {
    return null;
  }
}

function gpuMem(): { usedMiB: number | null; perPid: Record<string, number> } {
  const perPid: Record<string, number> = {};
  let usedMiB: number | null = null;
  try {
    usedMiB = Number(execSync('nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits').toString().trim().split('\n')[0]);
    const apps = execSync('nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits').toString().trim();
    for (const line of apps.split('\n').filter(Boolean)) {
      const [pid, mem] = line.split(',').map((s) => s.trim());
      perPid[pid] = Number(mem);
    }
  } catch {
    /* no nvidia-smi */
  }
  return { usedMiB, perPid };
}

function rangeBytes(m: ModelManifest, start: number, end: number): number {
  return shardIdsFor(m, { layers: { start, end } }).map((id) => m.shards.find((s) => s.id === id)!).filter((s) => s.kind === 'layer').reduce((a, s) => a + s.bytes, 0);
}

async function runOnce(t: Target, tok: Tokenizer, ids: number[], steps: number, mode: Mode, eos: number[], extra: Partial<GenerateOptions> = {}): Promise<RunOut> {
  await t.reset();
  const r = await t.generate(ids, {
    maxNewTokens: steps,
    temperature: 0,
    stopTokens: eos,
    ...(mode === 'adaptive' ? { draft: new NgramDrafter(), draftK: 4, draftAdaptive: true } : {}),
    ...extra,
  });
  return {
    tokens: r.tokens,
    text: tok.decode(r.tokens, { skipSpecial: true }),
    prefillMs: +r.prefillMs.toFixed(1),
    decodeTokPerSec: +r.decodeTokPerSec.toFixed(3),
    spec: r.spec,
    recoveries: r.recoveries,
  };
}

/** teacher-forced logits rows for the generated tokens: row i predicts gen[i] from prompt + gen[0..i) */
async function teacherForced(p: Pipeline, prompt: number[], gen: number[]): Promise<Float32Array> {
  await p.reset();
  const seq = [...prompt, ...gen.slice(0, -1)];
  return p.step(seq, gen.length);
}

function spawnNode(name: string): Promise<{ id: string; url: string; proc: ChildProcess }> {
  const proc = spawn(process.execPath, ['--import', 'tsx', 'src/node/cli.ts', 'compute', '--backend', 'webgpu', '--name', name], {
    stdio: ['pipe', 'pipe', 'inherit'],
  });
  return new Promise((res, rej) => {
    let buf = '';
    proc.stdout!.on('data', (d: Buffer) => {
      buf += d.toString();
      const m = /NEUROMESH_NODE_READY (\{.*\})/.exec(buf);
      if (m) res({ ...(JSON.parse(m[1]) as { id: string; url: string }), proc });
    });
    proc.once('exit', (c) => rej(new Error(`node ${name} exited ${c}`)));
  });
}

async function main() {
  const mode = flag('mode', 'single');
  const dir = flag('model', '/vol/qwen3.8-27b-q4_0');
  const outDir = flag('out-dir', 'results/m4');
  const steps = Number(flag('steps', '64'));
  const codecFlag = flag('codec', 'default');
  const outName = mode === 'dist' && codecFlag !== 'default' ? `dist-${codecFlag}` : mode;
  fs.mkdirSync(outDir, { recursive: true });
  const src = fsSource(dir);
  const m = await readManifest(src);
  const cfg = m.config;
  const codec = (codecFlag === 'default' ? defaultCodec(cfg) : codecFlag) as ActCodec;
  const L = cfg.numLayers;
  const eos = cfg.eosTokenIds;
  const tok = tokenizerFromJson(JSON.parse(new TextDecoder().decode(await src.readFile('tokenizer.json'))));
  const template = chatTemplateFor(cfg.arch);
  const prompts = PROMPTS.map(([name, text]) => ({
    name,
    text,
    ids: encodeChat(tok, [{ role: 'user', content: text }], { addGenerationPrompt: true, enableThinking: false, template }),
  }));
  const log = (s: string) => console.log(`[bench-27b ${mode}] ${s}`);
  const t0 = performance.now();
  const result: Record<string, unknown> = { mode, model: m.modelId, steps, maxSeq: MAX_SEQ, packageBytes: m.totalBytes, ngramBytes: m.ngram?.bytes ?? null, gpu: execSafe('nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader') };

  if (mode === 'single') {
    const w = await loadShards(src, m, shardIdsFor(m, { embed: true, head: true, layers: { start: 0, end: L } }));
    const loadT = performance.now();
    const p = new Pipeline(w, [new LocalSegment(await createLayerExecutor('webgpu', w, { start: 0, end: L }, MAX_SEQ))], await createHeadExecutor('webgpu', w));
    log(`loaded + uploaded in ${((performance.now() - t0) / 1000).toFixed(1)} s (read ${((loadT - t0) / 1000).toFixed(1)} s)`);
    await runOnce(p, tok, prompts[0].ids, 2, 'plain', eos); // warm-up (pipeline compilation)
    await runOnce(p, tok, prompts[0].ids, 2, 'adaptive', eos);
    const mem = { rssMiB: rssMiB(process.pid), gpu: gpuMem(), weightMiB: mib(m.totalBytes), stateMiB: mib(stageStateBytes(cfg, { start: 0, end: L }, MAX_SEQ)) };
    const runs: Record<string, { plain: RunOut; adaptive: RunOut }> = {};
    for (const pr of prompts) {
      const plain = await runOnce(p, tok, pr.ids, steps, 'plain', eos);
      log(`${pr.name} plain ${plain.decodeTokPerSec} tok/s, prefill ${plain.prefillMs} ms (${pr.ids.length} tok): ${JSON.stringify(plain.text.slice(0, 160))}`);
      const adaptive = await runOnce(p, tok, pr.ids, steps, 'adaptive', eos);
      log(`${pr.name} adaptive ${adaptive.decodeTokPerSec} tok/s, identical ${same(plain.tokens, adaptive.tokens)}`);
      runs[pr.name] = { plain, adaptive };
      const tf = await teacherForced(p, pr.ids, plain.tokens);
      // the teacher-forced argmax must reproduce the greedy tokens (batch-invariant kernels)
      let tfAgree = 0;
      for (let i = 0; i < plain.tokens.length; i++) if (argmax(tf.subarray(i * cfg.vocabSize, (i + 1) * cfg.vocabSize)) === plain.tokens[i]) tfAgree++;
      (runs[pr.name] as Record<string, unknown>).teacherForcedArgmaxAgree = `${tfAgree}/${plain.tokens.length}`;
      fs.writeFileSync(path.join(outDir, `single-logits-${pr.name}.f32`), Buffer.from(tf.buffer, tf.byteOffset, tf.byteLength));
    }
    Object.assign(result, { promptTokens: Object.fromEntries(prompts.map((x) => [x.name, x.ids.length])), memory: mem, runs, ngramStats: w.ngram?.stats?.() ?? null });
    await p.dispose();
  } else {
    const ref = JSON.parse(fs.readFileSync(path.join(outDir, 'single.json'), 'utf8')) as { runs: Record<string, { plain: RunOut }> };
    const stat = await createStaticServer({ root: path.resolve(dir) });
    const manifestUrl = `${stat.url.replace(/\/$/, '')}/manifest.json`;
    const nodes = await Promise.all([spawnNode('Node1'), spawnNode('Node2'), spawnNode('Node3')]);
    const head = Math.max(4, (cfg.ple?.layer ?? -1) + 1);
    const tail = L - 4;
    const mid = tail - head;
    const cut1 = head + Math.round(mid / 3);
    const cut2 = head + Math.round((2 * mid) / 3);
    const plan = [
      { nodeId: 'origin', start: 0, end: head },
      { nodeId: nodes[0].id, start: head, end: cut1 },
      { nodeId: nodes[1].id, start: cut1, end: cut2 },
      { nodeId: nodes[2].id, start: cut2, end: tail },
      { nodeId: 'origin', start: tail, end: L },
    ];
    const o = await Origin.create({ source: src, manifestUrl, backend: 'webgpu', peers: nodes.map((n) => ({ url: n.url })), codec, maxSeq: MAX_SEQ, plan, headLocal: head, tailLocal: 4, log: (s) => log(`origin: ${s}`) });
    log(`origin + 3 nodes ready in ${((performance.now() - t0) / 1000).toFixed(1)} s; plan ${plan.map((s) => `${s.nodeId === 'origin' ? 'origin' : nodes.findIndex((n) => n.id === s.nodeId) + 1}[${s.start},${s.end})`).join(' ')}`);
    await runOnce(o, tok, prompts[0].ids, 2, 'plain', eos);
    await runOnce(o, tok, prompts[0].ids, 2, 'adaptive', eos);
    const gm = gpuMem();
    const procs = [{ name: 'origin', pid: process.pid, range: `[0,${head})+[${tail},${L})+head`, weightBytes: rangeBytes(m, 0, head) + rangeBytes(m, tail, L) + m.shards.filter((s) => s.kind !== 'layer').reduce((a, s) => a + s.bytes, 0), stateBytes: stageStateBytes(cfg, { start: 0, end: head }, MAX_SEQ) + stageStateBytes(cfg, { start: tail, end: L }, MAX_SEQ) }];
    nodes.forEach((n, i) => {
      const s = plan[i + 1];
      procs.push({ name: `Node${i + 1}`, pid: n.proc.pid!, range: `[${s.start},${s.end})`, weightBytes: rangeBytes(m, s.start, s.end), stateBytes: stageStateBytes(cfg, { start: s.start, end: s.end }, MAX_SEQ) });
    });
    const memory = { gpuUsedMiB: gm.usedMiB, processes: procs.map((p) => ({ name: p.name, range: p.range, weightMiB: mib(p.weightBytes), stateMiB: mib(p.stateBytes), rssMiB: rssMiB(p.pid), gpuMiB: gm.perPid[String(p.pid)] ?? null })) };
    log(`memory ${JSON.stringify(memory)}`);
    const runs: Record<string, unknown> = {};
    for (const pr of prompts) {
      const single = ref.runs[pr.name].plain;
      const b0 = o.stats();
      const plain = await runOnce(o, tok, pr.ids, steps, 'plain', eos);
      const b1 = o.stats();
      const adaptive = await runOnce(o, tok, pr.ids, steps, 'adaptive', eos);
      const n = plain.tokens.length;
      const wire = { outPerTok: Math.round((b1.bytesSent - b0.bytesSent) / (pr.ids.length + n)), inPerTok: Math.round((b1.bytesReceived - b0.bytesReceived) / (pr.ids.length + n)) };
      // teacher-forced logits over the SINGLE-node token sequence: cos and argmax agreement per row
      const tf = await teacherForced(o.pipeline, pr.ids, single.tokens);
      const refRows = new Float32Array(new Uint8Array(fs.readFileSync(path.join(outDir, `single-logits-${pr.name}.f32`))).buffer);
      const V = cfg.vocabSize;
      let minCos = 1;
      let sumCos = 0;
      let agree = 0;
      for (let i = 0; i < single.tokens.length; i++) {
        const a = tf.subarray(i * V, (i + 1) * V);
        const b = refRows.subarray(i * V, (i + 1) * V);
        const c = cosineSimilarity(a, b);
        minCos = Math.min(minCos, c);
        sumCos += c;
        if (argmax(a) === argmax(b)) agree++;
      }
      const match = positionMatch(single.tokens, plain.tokens);
      runs[pr.name] = {
        plain,
        adaptive,
        vsSingle: { tokenMatch: match, identical: same(single.tokens, plain.tokens), adaptiveIdenticalToPlain: same(plain.tokens, adaptive.tokens) },
        teacherForced: { rows: single.tokens.length, minCos: +minCos.toFixed(7), meanCos: +(sumCos / single.tokens.length).toFixed(7), argmaxAgree: `${agree}/${single.tokens.length}` },
        wireBytesPerToken: wire,
      };
      log(`${pr.name}: plain ${plain.decodeTokPerSec} tok/s adaptive ${adaptive.decodeTokPerSec} tok/s, vs single ${match}, tf minCos ${minCos.toFixed(6)}, wire ${wire.outPerTok}/${wire.inPerTok} B/tok`);
    }
    // failover: Node 2 SIGKILLed mid-generation
    const killAt = Math.min(16, steps - 8);
    const fo = await runOnce(o, tok, prompts[0].ids, steps, 'plain', eos, {
      onToken: (_id, step) => {
        if (step === killAt) nodes[1].proc.kill('SIGKILL');
      },
    });
    const before = (runs[prompts[0].name] as { plain: RunOut }).plain;
    const failover = {
      killedNode: 'Node2',
      killedAfterStep: killAt,
      recoveries: fo.recoveries,
      tokensIdenticalToDistBeforeKill: same(before.tokens, fo.tokens),
      tokenMatchVsSingle: positionMatch(ref.runs[prompts[0].name].plain.tokens, fo.tokens),
      decodeTokPerSec: fo.decodeTokPerSec,
      layoutAfter: o.pipeline.segments.map((s) => `${s.where}[${s.range.start},${s.range.end})`),
      text: fo.text,
    };
    log(`failover ${JSON.stringify(failover.recoveries)} identical ${failover.tokensIdenticalToDistBeforeKill}`);
    Object.assign(result, { plan: plan.map((s, i) => ({ stage: i, node: s.nodeId === 'origin' ? 'origin' : `Node${nodes.findIndex((n) => n.id === s.nodeId) + 1}`, start: s.start, end: s.end })), memory, runs, failover, rttMs: await o.ping(nodes[0].id).catch(() => null) });
    await o.close();
    for (const n of nodes) if (n.proc.exitCode === null) n.proc.kill();
    await stat.close();
  }
  result.wallSeconds = +((performance.now() - t0) / 1000).toFixed(1);
  result.codec = codec;
  fs.writeFileSync(path.join(outDir, `${outName}.json`), JSON.stringify(result, null, 1));
  log(`done in ${result.wallSeconds} s -> ${path.join(outDir, `${outName}.json`)}`);
  process.exit(0);
}

function same(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((t, i) => t === b[i]);
}
function positionMatch(ref: number[], got: number[]): string {
  const n = Math.min(ref.length, got.length);
  let eq = 0;
  for (let i = 0; i < n; i++) if (ref[i] === got[i]) eq++;
  const first = ref.findIndex((t, i) => t !== got[i]);
  return `${eq}/${Math.max(ref.length, got.length)} positions equal${first >= 0 ? `, first difference at ${first}` : ''}`;
}
function execSafe(c: string): string | null {
  try {
    return execSync(c).toString().trim();
  } catch {
    return null;
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
