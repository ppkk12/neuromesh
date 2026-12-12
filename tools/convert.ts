/**
 * Model converter CLI: HF checkpoint dir or GGUF file -> NeuroMesh model package.
 *
 *   npx tsx tools/convert.ts --hf <dir>    --out <dir> --dtype q8_0|q4_0|f16|bf16|f32 [--embed-dtype ...] [--model-id ...]
 *   npx tsx tools/convert.ts --gguf <file> --out <dir> [--dtype ...] [--embed-dtype ...] [--model-id ...] [--tokenizer <tokenizer.json>]
 *
 * For GGUF, omitting --dtype keeps the stored types (Q8_0/Q4_0 blocks are copied byte-for-byte).
 * Prints per-kind sizes, total size and wall time.
 */
import { convertGguf, convertHf, type ConvertResult } from '../src/model/convert.js';
import { numPhysicalLayers, type WeightDType } from '../src/model/config.js';

const DTYPES: WeightDType[] = ['f32', 'f16', 'bf16', 'q8_0', 'q4_0'];

function usage(msg?: string): never {
  if (msg) console.error(`error: ${msg}\n`);
  console.error(
    'usage: npx tsx tools/convert.ts (--hf <dir> | --gguf <file>) --out <dir> [--dtype q8_0|q4_0|f16|bf16|f32]\n' +
      '                               [--embed-dtype <dtype>] [--ngram-dtype <dtype>] [--model-id <id>] [--tokenizer <tokenizer.json>]',
  );
  process.exit(2);
}

function parseArgs(argv: string[]): Record<string, string> {
  const out: Record<string, string> = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '-h' || a === '--help') usage();
    if (!a.startsWith('--')) usage(`unexpected argument ${a}`);
    const v = argv[i + 1];
    if (v === undefined || v.startsWith('--')) usage(`${a} needs a value`);
    out[a.slice(2)] = v;
    i++;
  }
  return out;
}

function dtypeArg(v: string | undefined, flag: string): WeightDType | undefined {
  if (v === undefined) return undefined;
  if (!DTYPES.includes(v as WeightDType)) usage(`${flag} must be one of ${DTYPES.join(', ')}`);
  return v as WeightDType;
}

const mb = (n: number) => `${(n / 1048576).toFixed(1)} MiB`;

async function main(): Promise<void> {
  const a = parseArgs(process.argv.slice(2));
  const known = new Set(['hf', 'gguf', 'out', 'dtype', 'embed-dtype', 'ngram-dtype', 'model-id', 'tokenizer']);
  for (const k of Object.keys(a)) if (!known.has(k)) usage(`unknown option --${k}`);
  if (!a.out) usage('--out is required');
  if (!!a.hf === !!a.gguf) usage('give exactly one of --hf / --gguf');
  const dtype = dtypeArg(a.dtype, '--dtype');
  const embedDtype = dtypeArg(a['embed-dtype'], '--embed-dtype');
  const ngramDtype = dtypeArg(a['ngram-dtype'], '--ngram-dtype');
  if (a.hf && !dtype) usage('--dtype is required for --hf');
  let n = 0;
  const onTensor = () => {
    n++;
    if (n % 20 === 0) process.stdout.write(`  ${n} tensors...\r`);
  };
  const opts = { dtype, embedDtype, ngramDtype, modelId: a['model-id'], onTensor };
  console.log(`converting ${a.hf ? `HF ${a.hf}` : `GGUF ${a.gguf}`} -> ${a.out} (dtype ${dtype ?? 'keep'}, embed ${embedDtype ?? dtype ?? 'keep'})`);
  const r: ConvertResult = a.hf
    ? await convertHf(a.hf, a.out, opts)
    : await convertGguf(a.gguf, a.out, { ...opts, tokenizerFile: a.tokenizer });
  const m = r.manifest;
  const byKind = { embed: 0, layer: 0, head: 0 };
  for (const s of m.shards) byKind[s.kind] += s.bytes;
  const c = m.config;
  console.log(`model      ${m.modelId}  (${c.arch}, ${c.numLayers} layers${c.loop ? ` = ${c.loop.physicalLayers} stored x ${c.loop.numLoops} loops` : ''}, hidden ${c.hiddenSize}, vocab ${c.vocabSize}, tied ${c.tieWordEmbeddings})`);
  console.log(`embed      ${mb(byKind.embed)}`);
  console.log(`layers     ${mb(byKind.layer)}  (${mb(byKind.layer / numPhysicalLayers(c))} / stored layer)`);
  console.log(`head       ${mb(byKind.head)}`);
  console.log(`total      ${mb(r.totalBytes)}  in ${m.shards.length} shards, ${n} tensors`);
  console.log(`tokenizer  ${m.tokenizer ?? '(none)'}`);
  console.log(`time       ${(r.ms / 1000).toFixed(1)} s`);
  console.log(`peak RSS   ${mb(process.resourceUsage().maxRSS * 1024)}`);
  for (const w of r.warnings ?? []) console.log(`note       ${w}`);
}

main().catch((e: unknown) => {
  console.error(e instanceof Error ? e.message : e);
  process.exit(1);
});
