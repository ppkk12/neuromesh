/**
 * Where does a lossy activation codec hurt? One process, the whole model, split at the distributed plan's stage
 * boundaries; at chosen boundaries the residual stream goes through encode -> decode of a wire codec (exactly what
 * a hop does), everything else is identical. Teacher-forced over prompt + the single-node greedy tokens, logits
 * compared with the uncoded run. Also prints the residual-stream statistics at every boundary.
 *
 *   node --import tsx tools/diag-codec.ts --model <pkg> --ref <out-dir>/single.json [--prompt code] [--cuts 4,15,25,36]
 *
 * --mixed <out.json> evaluates MIXED-precision hop schemes instead (no --ref needed: the reference is the uncoded run
 * in this very process): boundary b (input of layer b = output codec of the stage that ends at b) uses f32 below a
 * threshold layer T and a lossy codec (f16 / q8o) from T on. For every prompt: greedy 64 tokens uncoded (free run),
 * then teacher-forced over those tokens with each scheme (argmax agreement, min/mean logits cos, measured wire bytes
 * per token over all boundaries); schemes that keep every prompt at full agreement are then re-run free (greedy
 * generation with the codec in the loop) and the generated tokens compared.
 */
import fs from 'node:fs';
import { fsSource, loadShards, readManifest, shardIdsFor } from '../src/model/package.js';
import { createHeadExecutor, createLayerExecutor } from '../src/engine/backend.js';
import { LocalSegment, Pipeline, type Segment } from '../src/engine/pipeline.js';
import { tokenizerFromJson, type Tokenizer } from '../src/tokenizer/index.js';
import { chatTemplateFor, encodeChat } from '../src/tokenizer/chat.js';
import { argmax, cosineSimilarity } from '../src/core/math.js';
import { residualWidth } from '../src/model/config.js';
import { decodeActivations, encodeActivations, type ActCodec } from '../src/protocol/activation.js';

const flag = (n: string, d: string) => {
  const i = process.argv.indexOf(`--${n}`);
  return i >= 0 ? process.argv[i + 1] : d;
};
const PROMPTS: Record<string, string> = {
  ja: '日本の四季について、それぞれの特徴を短く説明してください。',
  en: 'Explain in three sentences why the sky is blue.',
  ja2: '東京から大阪まで新幹線で移動するときの注意点を3つ挙げてください。',
  en2: 'Summarize the plot of Romeo and Juliet in five short bullet points.',
  code: 'Write a Python function that checks whether a string is a palindrome, ignoring case and punctuation. Include a short docstring.',
};

/** a local segment whose input passes through `codec` (or not) and is measured */
class CodedSegment implements Segment {
  codec: ActCodec | null = null;
  stats: Record<string, number> | null = null;
  /** measured encoded bytes / rows through this boundary since the last resetBytes() */
  bytes = 0;
  rows = 0;
  constructor(readonly inner: LocalSegment, readonly W: number, readonly H: number, readonly hc: number) {}
  get range() { return this.inner.range; }
  get where() { return 'local'; }
  get maxSeq() { return this.inner.maxSeq; }
  get setTokenIds() { return this.inner.setTokenIds; }
  forward(x: Float32Array, nTok: number, pos0: number): Promise<Float32Array> {
    if (!this.stats) this.stats = measure(x, nTok, this.W, this.H, this.hc);
    let y = x;
    if (this.codec) {
      const enc = encodeActivations(x, nTok, this.W, this.codec);
      this.bytes += enc.length;
      this.rows += nTok;
      y = decodeActivations(enc, nTok, this.W, this.codec);
    }
    return this.inner.forward(y, nTok, pos0);
  }
  truncate(len: number) { return this.inner.truncate(len); }
  dispose() { return this.inner.dispose(); }
}

function measure(x: Float32Array, nTok: number, W: number, H: number, hc: number): Record<string, number> {
  let maxAbs = 0;
  let over = 0;
  let topShare = 0;
  let copyCos = 1;
  let rmsMin = Infinity;
  let rmsMax = 0;
  for (let t = 0; t < nTok; t++) {
    const r = x.subarray(t * W, (t + 1) * W);
    let ss = 0;
    const sq: number[] = [];
    for (let i = 0; i < W; i++) {
      const v = Math.abs(r[i]);
      if (v > maxAbs) maxAbs = v;
      if (v > 65504) over++;
      ss += r[i] * r[i];
      sq.push(r[i] * r[i]);
    }
    sq.sort((a, b) => b - a);
    topShare = Math.max(topShare, sq.slice(0, 8).reduce((a, b) => a + b, 0) / ss);
    for (let s = 0; s < hc; s++) {
      let cs = 0;
      for (let i = 0; i < H; i++) cs += r[s * H + i] ** 2;
      const rms = Math.sqrt(cs / H);
      rmsMin = Math.min(rmsMin, rms);
      rmsMax = Math.max(rmsMax, rms);
      if (s > 0) copyCos = Math.min(copyCos, cosineSimilarity(r.subarray(0, H), r.subarray(s * H, (s + 1) * H)));
    }
  }
  return { maxAbs: +maxAbs.toPrecision(5), over65504: over, top8EnergyShare: +topShare.toFixed(4), copyRmsMin: +rmsMin.toPrecision(4), copyRmsMax: +rmsMax.toPrecision(4), minCosCopy0vsS: +copyCos.toFixed(6) };
}

interface Scheme {
  name: string;
  codecs: (ActCodec | null)[]; // per segment (input boundary); index 0 = origin's own head, never coded
}

async function mixed(o: { tok: Tokenizer; cfg: { arch: string; hiddenSize: number }; p: Pipeline; segs: CodedSegment[]; cuts: number[]; V: number; outFile: string; prompts: string[]; steps: number }) {
  const { tok, cfg, p, segs, V } = o;
  const bs = segs.map((s) => s.range.start); // [0, cuts...]
  const mk = (name: string, f: (b: number) => ActCodec | null): Scheme => ({ name, codecs: segs.map((s, i) => (i === 0 ? null : f(s.range.start))) });
  const schemes: Scheme[] = [];
  for (const codec of ['f16', 'q8o'] as ActCodec[]) {
    for (const T of o.cuts) {
      schemes.push(mk(`f32 below ${T}, ${codec} from ${T}`, (b) => (b < T ? 'f32' : codec)));
    }
  }
  // single lossy boundary (which one is fragile?), f16
  for (const b of o.cuts) schemes.push(mk(`f16 only at ${b}`, (x) => (x === b ? 'f16' : 'f32')));
  const rowsBy = (s: CodedSegment) => (s.rows ? s.bytes / s.rows : 0);
  const runFree = async (ids: number[], steps: number) => {
    await p.reset();
    const out: number[] = [];
    let lg = await p.step(ids, 1);
    for (let i = 0; i < steps; i++) {
      const t = argmax(lg.subarray(0, V));
      out.push(t);
      if (i + 1 < steps) lg = await p.step([t], 1);
    }
    return out;
  };
  const template = chatTemplateFor(o.cfg.arch as never);
  const data: Record<string, { ids: number[]; gen: number[]; base: Float32Array }> = {};
  const result: Record<string, unknown> = { boundaries: bs.slice(1), prompts: {}, schemes: [] as unknown[] };
  for (const name of o.prompts) {
    const ids = encodeChat(tok, [{ role: 'user', content: PROMPTS[name] }], { addGenerationPrompt: true, enableThinking: false, template });
    segs.forEach((s) => (s.codec = null));
    const t0 = performance.now();
    const gen = await runFree(ids, o.steps);
    const seq = [...ids, ...gen.slice(0, -1)];
    await p.reset();
    const base = await p.step(seq, gen.length);
    let agree = 0;
    for (let i = 0; i < gen.length; i++) if (argmax(base.subarray(i * V, (i + 1) * V)) === gen[i]) agree++;
    console.log(`[mixed] ${name}: ${ids.length} prompt tok, ${gen.length} greedy tok in ${((performance.now() - t0) / 1000).toFixed(1)} s; teacher-forced argmax == free run: ${agree}/${gen.length}; ${JSON.stringify(tok.decode(gen).slice(0, 80))}`);
    data[name] = { ids, gen, base };
    (result.prompts as Record<string, unknown>)[name] = { promptTokens: ids.length, genTokens: gen.length, baselineTfAgree: agree, tokens: gen };
  }
  for (const sc of schemes) {
    const per: Record<string, { agree: number; n: number; minCos: number; meanCos: number }> = {};
    segs.forEach((s, i) => { s.codec = sc.codecs[i]; s.bytes = 0; s.rows = 0; });
    let allFull = true;
    let minCos = 1;
    for (const name of o.prompts) {
      const { ids, gen, base } = data[name];
      await p.reset();
      const out = await p.step([...ids, ...gen.slice(0, -1)], gen.length);
      let agree = 0;
      let mn = 1;
      let sum = 0;
      for (let i = 0; i < gen.length; i++) {
        const a = out.subarray(i * V, (i + 1) * V);
        const c = cosineSimilarity(a, base.subarray(i * V, (i + 1) * V));
        mn = Math.min(mn, c);
        sum += c;
        if (argmax(a) === gen[i]) agree++;
      }
      per[name] = { agree, n: gen.length, minCos: mn, meanCos: sum / gen.length };
      if (agree !== gen.length) allFull = false;
      minCos = Math.min(minCos, mn);
    }
    // bytes per token summed over every coded hop, measured on the prompt + teacher-forced rows (all rows go through every hop)
    let bytesPerTok = 0;
    segs.forEach((s, i) => {
      if (i === 0) return;
      bytesPerTok += s.codec ? rowsBy(s) : 4 * (residualWidth(o.cfg as never));
    });
    const rec: Record<string, unknown> = { name: sc.name, codecs: sc.codecs.slice(1), per, minCos, allFull, bytesPerTok: Math.round(bytesPerTok) };
    (result.schemes as unknown[]).push(rec);
    console.log(`[mixed] ${sc.name}: ${Object.entries(per).map(([k, v]) => `${k} ${v.agree}/${v.n} minCos ${v.minCos.toFixed(5)}`).join(' | ')} | ${Math.round(bytesPerTok)} B/tok`);
  }
  // free-run check of the schemes that survived teacher forcing (at most 3, cheapest wire first)
  const surv = (result.schemes as { name: string; allFull: boolean; bytesPerTok: number }[]).filter((r) => r.allFull).sort((a, b) => a.bytesPerTok - b.bytesPerTok).slice(0, 3);
  for (const r of surv) {
    const sc = schemes.find((s) => s.name === r.name)!;
    segs.forEach((s, i) => (s.codec = sc.codecs[i]));
    const res: Record<string, number> = {};
    for (const name of o.prompts) {
      const out = await runFree(data[name].ids, o.steps);
      const g = data[name].gen;
      let same = 0;
      while (same < g.length && out[same] === g[same]) same++;
      res[name] = same;
    }
    (r as Record<string, unknown>).freeRunIdenticalPrefix = res;
    console.log(`[mixed] free run ${r.name}: ${Object.entries(res).map(([k, v]) => `${k} ${v}/${o.steps}`).join(' ')}`);
  }
  fs.writeFileSync(o.outFile, JSON.stringify(result, null, 1));
  console.log(`[mixed] results -> ${o.outFile}`);
}

async function main() {
  const dir = flag('model', '/vol/qwen4-35b-a3b-q4_0');
  const promptName = flag('prompt', 'code');
  const cuts = flag('cuts', '4,15,25,36').split(',').map(Number);
  const mixedMode = process.argv.includes('--mixed');
  const ref = mixedMode ? null! : (JSON.parse(fs.readFileSync(flag('ref', '/vol/results-qwen4/single.json'), 'utf8')) as { runs: Record<string, { plain: { tokens: number[] } }> });
  const src = fsSource(dir);
  const m = await readManifest(src);
  const cfg = m.config;
  const L = cfg.numLayers;
  const W = residualWidth(cfg);
  const tok = tokenizerFromJson(JSON.parse(new TextDecoder().decode(await src.readFile('tokenizer.json'))));
  const ids = encodeChat(tok, [{ role: 'user', content: PROMPTS[promptName] }], { addGenerationPrompt: true, enableThinking: false, template: chatTemplateFor(cfg.arch) });
  const gen = mixedMode ? [0] : ref.runs[promptName].plain.tokens;
  const seq = [...ids, ...gen.slice(0, -1)];
  const w = await loadShards(src, m, shardIdsFor(m, { embed: true, head: true, layers: { start: 0, end: L } }));
  const bounds = [0, ...cuts, L];
  const segs: CodedSegment[] = [];
  for (let i = 0; i + 1 < bounds.length; i++) {
    const r = { start: bounds[i], end: bounds[i + 1] };
    segs.push(new CodedSegment(new LocalSegment(await createLayerExecutor('webgpu', w, r, 1024)), W, cfg.hiddenSize, cfg.hyper?.count ?? 1));
  }
  const p = new Pipeline(w, segs, await createHeadExecutor('webgpu', w));
  const V = cfg.vocabSize;
  if (process.argv.includes('--mixed')) {
    await mixed({ tok, cfg, p, segs, cuts, V, outFile: flag('mixed', 'hops.json'), prompts: flag('prompts', 'ja,ja2,en,en2,code').split(','), steps: Number(flag('steps', '64')) });
    process.exit(0);
  }
  const run = async (codecs: (ActCodec | null)[]) => {
    segs.forEach((s, i) => (s.codec = codecs[i]));
    await p.reset();
    return p.step(seq, gen.length);
  };
  const base = await run(segs.map(() => null));
  console.log(`[diag] ${promptName}: ${seq.length} positions, ${gen.length} rows compared; W=${W}`);
  segs.forEach((s, i) => i > 0 && console.log(`[diag] boundary ${s.range.start} stats ${JSON.stringify(s.stats)}`));
  const cmp = (o: Float32Array) => {
    let minCos = 1;
    let agree = 0;
    for (let i = 0; i < gen.length; i++) {
      const a = o.subarray(i * V, (i + 1) * V);
      const b = base.subarray(i * V, (i + 1) * V);
      minCos = Math.min(minCos, cosineSimilarity(a, b));
      if (argmax(a) === argmax(b)) agree++;
    }
    return `minCos ${minCos.toFixed(6)} argmax ${agree}/${gen.length}`;
  };
  const again = await run(segs.map(() => null));
  console.log(`[diag] uncoded rerun: ${cmp(again)}`);
  for (const codec of ['f16', 'q8', 'q8o'] as ActCodec[]) {
    for (let k = 1; k < segs.length; k++) {
      const c = segs.map((_, i) => (i === k ? codec : null));
      console.log(`[diag] ${codec} only at boundary ${segs[k].range.start}: ${cmp(await run(c))}`);
    }
    console.log(`[diag] ${codec} at all boundaries: ${cmp(await run(segs.map((_, i) => (i > 0 ? codec : null))))}`);
  }
  process.exit(0);
}
main().catch((e) => {
  console.error(e);
  process.exit(1);
});
