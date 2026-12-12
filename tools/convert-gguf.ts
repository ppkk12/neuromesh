/**
 * GGUF -> NeuroMesh package converter for the next-generation architectures.
 *
 *   npx tsx tools/convert-gguf.ts <file.gguf> --out <dir> [--dtype q8_0|q4_0|f16|bf16|f32] [--embed-dtype <dtype>]
 *                                 [--model-id <id>] [--tokenizer <tokenizer.json>] [--dry-run]
 *   npx tsx tools/convert-gguf.ts <file.gguf> --dry-run          (inspect only: nothing is written, --out not needed)
 *
 * Architectures: llama, qwen2, qwen3, qwen2moe, qwen3moe, qwen3next (Gated DeltaNet + MoE + output-gated attention; MTP blocks
 * are skipped with a warning). Gemma and anything the engine cannot run (GeGLU, sliding window, soft-capping, embedding scaling,
 * partial rotary, rope scaling, ...) is rejected with the complete list of missing features (exit code 1).
 * Without --dtype the stored types are kept (Q8_0 / Q4_0 blocks are copied byte for byte, also through row re-ordering).
 * The mapping table (tensor names, metadata keys, layout transforms) is documented at the top of src/model/gguf.ts.
 */
import { convertGguf, describeGguf, inspectGgufFile } from '../src/model/convert.js';
import { GgufUnsupportedError } from '../src/model/gguf.js';
import type { WeightDType } from '../src/model/config.js';

const DTYPES: WeightDType[] = ['f32', 'f16', 'bf16', 'q8_0', 'q4_0'];
const FLAGS = new Set(['dry-run']);
const VALUED = new Set(['out', 'dtype', 'embed-dtype', 'model-id', 'tokenizer']);

function usage(msg?: string): never {
  if (msg) console.error(`error: ${msg}\n`);
  console.error(
    'usage: npx tsx tools/convert-gguf.ts <file.gguf> --out <dir> [--dtype q8_0|q4_0|f16|bf16|f32] [--embed-dtype <dtype>]\n' +
      '                                     [--model-id <id>] [--tokenizer <tokenizer.json>] [--dry-run]',
  );
  process.exit(2);
}

function parseArgs(argv: string[]): { file?: string; opt: Record<string, string>; flags: Set<string> } {
  const opt: Record<string, string> = {};
  const flags = new Set<string>();
  let file: string | undefined;
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '-h' || a === '--help') usage();
    if (!a.startsWith('--')) {
      if (file) usage(`unexpected argument ${a}`);
      file = a;
      continue;
    }
    const k = a.slice(2);
    if (FLAGS.has(k)) flags.add(k);
    else if (VALUED.has(k)) {
      const v = argv[++i];
      if (v === undefined || v.startsWith('--')) usage(`${a} needs a value`);
      opt[k] = v;
    } else usage(`unknown option ${a}`);
  }
  return { file, opt, flags };
}

function dtypeArg(v: string | undefined, flag: string): WeightDType | undefined {
  if (v === undefined) return undefined;
  if (!DTYPES.includes(v as WeightDType)) usage(`${flag} must be one of ${DTYPES.join(', ')}`);
  return v as WeightDType;
}

const mb = (n: number) => `${(n / 1048576).toFixed(1)} MiB`;

async function main(): Promise<void> {
  const { file, opt, flags } = parseArgs(process.argv.slice(2));
  if (!file) usage('a GGUF file is required');
  const dtype = dtypeArg(opt.dtype, '--dtype');
  const embedDtype = dtypeArg(opt['embed-dtype'], '--embed-dtype');
  if (flags.has('dry-run')) {
    const insp = await inspectGgufFile(file);
    for (const l of describeGguf(insp, { dtype, embedDtype })) console.log(l);
    process.exit(insp.blockers.length ? 1 : 0);
  }
  if (!opt.out) usage('--out is required (or use --dry-run)');
  let n = 0;
  const onTensor = () => {
    n++;
    if (n % 20 === 0) process.stdout.write(`  ${n} tensors...\r`);
  };
  console.log(`converting ${file} -> ${opt.out} (dtype ${dtype ?? 'keep'}, embed ${embedDtype ?? dtype ?? 'keep'})`);
  try {
    const r = await convertGguf(file, opt.out, { dtype, embedDtype, modelId: opt['model-id'], tokenizerFile: opt.tokenizer, onTensor });
    for (const l of describeGguf(r.inspection!, { dtype, embedDtype })) console.log(l);
    const byKind = { embed: 0, layer: 0, head: 0 };
    for (const s of r.manifest.shards) byKind[s.kind] += s.bytes;
    console.log(`package        ${r.manifest.modelId}: embed ${mb(byKind.embed)}, layers ${mb(byKind.layer)}, head ${mb(byKind.head)}, total ${mb(r.totalBytes)} in ${r.manifest.shards.length} shards, ${n} tensors`);
    console.log(`tokenizer      ${r.manifest.tokenizer ?? '(none: pass --tokenizer <tokenizer.json>)'}`);
    console.log(`time           ${(r.ms / 1000).toFixed(1)} s, peak RSS ${mb(process.resourceUsage().maxRSS * 1024)}`);
  } catch (e) {
    if (e instanceof GgufUnsupportedError) {
      console.error(e.message);
      process.exit(1);
    }
    throw e;
  }
}

main().catch((e: unknown) => {
  console.error(e instanceof Error ? e.message : e);
  process.exit(1);
});
