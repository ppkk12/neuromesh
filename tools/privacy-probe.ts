/**
 * Privacy probe: how much does a compute node learn from the activations it receives?
 *
 * Split-Privacy guarantees that prompt text, token ids and logits never leave the asking device.
 * The activations a remote stage sees are NOT encrypted, though. This tool measures, with public
 * weights only (what any attacker holding the model has), two attacks at every layer boundary k
 * (= the activations entering a remote stage that starts at layer k):
 *
 *   - embedding inversion: nearest embedding row (cosine) to x_k[t]  ->  recovers the input token t?
 *   - logit lens:          final_norm + lm_head applied to x_k[t]    ->  predicts the model's next token?
 *
 * Usage: npx tsx tools/privacy-probe.ts --model models/qwen3-0.6b-q8_0 [--backend webgpu] [--out results/privacy-probe.md]
 */
import fs from 'node:fs';
import path from 'node:path';
import { fsSource, loadShards, readManifest, shardIdsFor } from '../src/model/package.js';
import { createHeadExecutor, createLayerExecutor, type ComputeBackend } from '../src/engine/backend.js';
import { embedTokens } from '../src/core/embed.js';
import { argmax } from '../src/core/math.js';
import { BpeTokenizer } from '../src/tokenizer/bpe.js';
import { renderChat } from '../src/tokenizer/chat.js';
import { TensorNames } from '../src/model/config.js';
import { decodeRows } from '../src/model/quant.js';
import type { ModelWeights } from '../src/model/weights.js';

const TEXTS = [
  '私の口座番号と暗証番号を安全に管理する方法を教えてください。',
  'Summarize the medical report of patient John: diagnosis is type 2 diabetes.',
  '来週の東京出張の予定と、取引先A社との契約金額をまとめて。',
];

function flag(name: string, def: string): string {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : def;
}

async function main() {
  const dir = flag('model', 'models/qwen3-0.6b-q8_0');
  const backend = flag('backend', 'webgpu') as ComputeBackend;
  const out = flag('out', 'results/privacy-probe.md');
  const src = fsSource(dir);
  const m = await readManifest(src);
  const cfg = m.config;
  const L = cfg.numLayers;
  const H = cfg.hiddenSize;
  const w = await loadShards(src, m, shardIdsFor(m, { embed: true, head: true, layers: { start: 0, end: L } }));
  const tok = BpeTokenizer.fromJSON(JSON.parse(new TextDecoder().decode(await src.readFile('tokenizer.json'))));

  // logit lens = the real head; inversion = cosine NN over embedding rows (head with unit norm, divided by row norms)
  const lens = await createHeadExecutor(backend, w);
  const unitNorm = new Float32Array(H).fill(1);
  const invW: ModelWeights = {
    config: { ...cfg, tieWordEmbeddings: true },
    tensors: new Map([
      [TensorNames.embed, w.tensors.get(TensorNames.embed)!],
      [TensorNames.finalNorm, { name: TensorNames.finalNorm, dtype: 'f32', shape: [H], data: new Uint8Array(unitNorm.buffer) }],
    ]),
  };
  const inv = await createHeadExecutor(backend, invW);
  const emb = w.tensors.get(TensorNames.embed)!;
  const rowNorm = new Float32Array(cfg.vocabSize);
  const CH = 4096;
  for (let r0 = 0; r0 < cfg.vocabSize; r0 += CH) {
    const n = Math.min(CH, cfg.vocabSize - r0);
    const rows = decodeRows(emb.data, emb.dtype, H, r0, n);
    for (let r = 0; r < n; r++) {
      let s = 0;
      for (let c = 0; c < H; c++) s += rows[r * H + c] ** 2;
      rowNorm[r0 + r] = Math.sqrt(s) || 1;
    }
  }

  const invHits = new Array(L + 1).fill(0);
  const lensHits = new Array(L + 1).fill(0);
  const invUser = new Array(L + 1).fill(0);
  const lensUser = new Array(L + 1).fill(0);
  let total = 0;
  let totalUser = 0;
  for (const text of TEXTS) {
    const ids = tok.encode(renderChat([{ role: 'user', content: text }], { addGenerationPrompt: true, enableThinking: false }));
    const T = ids.length;
    // positions of the user's own text (the chat template tokens around it are public and predictable)
    const user = tok.encode(text);
    let u0 = -1;
    for (let i = 0; i + user.length <= T && u0 < 0; i++) if (user.every((v, j) => ids[i + j] === v)) u0 = i;
    if (u0 < 0) throw new Error('user text not found as a contiguous token run inside the chat template');
    const isUser = (t: number) => t >= u0 && t < u0 + user.length;
    // boundary activations x_0 (embeddings) .. x_L (last layer output)
    const xs: Float32Array[] = [embedTokens(w, ids)];
    for (let k = 0; k < L; k++) {
      const ex = await createLayerExecutor(backend, w, { start: k, end: k + 1 }, T + 1);
      xs.push(await ex.forward(xs[k], T, 0));
      ex.dispose();
    }
    const finalNext = await lens.logits(xs[L], T);
    const modelNext = Array.from({ length: T }, (_, t) => argmax(finalNext, t * cfg.vocabSize, cfg.vocabSize));
    for (let k = 0; k <= L; k++) {
      const a = await inv.logits(xs[k], T);
      const b = await lens.logits(xs[k], T);
      for (let t = 0; t < T; t++) {
        let best = 0;
        let bv = -Infinity;
        for (let v = 0; v < cfg.vocabSize; v++) {
          const s = a[t * cfg.vocabSize + v] / rowNorm[v];
          if (s > bv) {
            bv = s;
            best = v;
          }
        }
        const inv = best === ids[t];
        const lensOk = argmax(b, t * cfg.vocabSize, cfg.vocabSize) === modelNext[t];
        if (inv) invHits[k]++;
        if (lensOk) lensHits[k]++;
        if (isUser(t)) {
          if (inv) invUser[k]++;
          if (lensOk) lensUser[k]++;
        }
      }
    }
    total += T;
    totalUser += user.length;
  }
  const lines = [
    `# Privacy probe — ${m.modelId} (${backend})`,
    '',
    `${TEXTS.length} prompts, ${total} token positions (${totalUser} of them the user's own text; the rest are chat-template tokens).`,
    'Boundary k = activations entering layer k (what a remote stage starting at layer k receives; a stage ending at layer k produces it).',
    'Attacks use public weights only (no training). Learned inversion attacks are stronger: treat these numbers as lower bounds.',
    '',
    '| boundary k | input-token recovery, all | input-token recovery, user text | next-token (logit lens), all | next-token (logit lens), user text |',
    '|---:|---:|---:|---:|---:|',
    ...invHits.map(
      (h, k) =>
        `| ${k} | ${((100 * h) / total).toFixed(1)}% | ${((100 * invUser[k]) / totalUser).toFixed(1)}% | ${((100 * lensHits[k]) / total).toFixed(1)}% | ${((100 * lensUser[k]) / totalUser).toFixed(1)}% |`,
    ),
  ];
  fs.mkdirSync(path.dirname(out), { recursive: true });
  fs.writeFileSync(out, lines.join('\n') + '\n');
  console.log(lines.join('\n'));
  process.exit(0);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
