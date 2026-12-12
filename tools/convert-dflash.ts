/**
 * DFlash2 drafter converter: HF checkpoint dir (config.json + model.safetensors) -> NeuroMesh drafter package.
 *   npx tsx tools/convert-dflash.ts --hf <dir> --out <dir> [--dtype q8_0|q4_0|f16|bf16] [--codebook-dtype f16|q8_0|bf16] [--model-id <id>]
 */
import { convertDflashHf } from '../src/model/dflash.js';
import type { WeightDType } from '../src/model/config.js';

const a = process.argv.slice(2);
const get = (k: string): string | undefined => {
  const i = a.indexOf(`--${k}`);
  return i >= 0 ? a[i + 1] : undefined;
};
const hf = get('hf');
const out = get('out');
if (!hf || !out) {
  console.error('usage: npx tsx tools/convert-dflash.ts --hf <dir> --out <dir> [--dtype q8_0] [--codebook-dtype f16] [--model-id <id>]');
  process.exit(2);
}
const t0 = performance.now();
const m = await convertDflashHf(hf, out, {
  dtype: (get('dtype') ?? 'q8_0') as WeightDType,
  codebookDtype: (get('codebook-dtype') ?? 'f16') as WeightDType,
  modelId: get('model-id'),
  targetModelId: 'alfiwillianz/Nanbeige4.3-3B-Abliterated',
  log: (s) => process.stderr.write(s + '\n'),
});
console.log(`${m.modelId}: ${m.shards.length} shards, ${(m.totalBytes / 2 ** 20).toFixed(0)} MiB, ${((performance.now() - t0) / 1000).toFixed(0)}s`);
