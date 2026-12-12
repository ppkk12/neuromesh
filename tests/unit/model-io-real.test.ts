/**
 * Checks the converted real Qwen3-0.6B packages (models/qwen3-0.6b-{q8_0,q4_0,bf16}, produced by
 * `npx tsx tools/convert.ts --hf <snapshot> ...`). Skipped when a package or the HF snapshot is absent.
 */
import { describe, expect, it } from 'vitest';
import { existsSync, readdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { homedir } from 'node:os';
import { fsSource, loadShards, readManifest, shardIdsFor } from '../../src/model/package.js';
import { SafetensorsReader } from '../../src/model/safetensors.js';
import { encodeTensor, rowBytes } from '../../src/model/quant.js';
import { f32Vector } from '../../src/model/weights.js';
import { CpuLayerExecutor } from '../../src/cpu/executor.js';
import { embedTokens } from '../../src/core/embed.js';
import { cosineSimilarity } from '../../src/core/math.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
const pkg = (n: string) => join(ROOT, 'models', `qwen3-0.6b-${n}`);

function hfSnapshot(): string | undefined {
  if (process.env.NEUROMESH_QWEN3_DIR) return process.env.NEUROMESH_QWEN3_DIR;
  const snaps = join(homedir(), '.cache', 'huggingface', 'hub', 'models--Qwen--Qwen3-0.6B', 'snapshots');
  if (!existsSync(snaps)) return undefined;
  const d = readdirSync(snaps).find((s) => existsSync(join(snaps, s, 'model.safetensors')));
  return d && join(snaps, d);
}

const HF = hfSnapshot();
const have = (n: string) => existsSync(join(pkg(n), 'manifest.json'));
const TOKS = [151644, 872, 198, 9707, 11, 1879, 0]; // arbitrary valid ids

if ((!HF || !have('q8_0') || !have('q4_0') || !have('bf16')) && process.env.NEUROMESH_REQUIRE_REAL === '1') throw new Error('converted Qwen3-0.6B packages missing');
describe.skipIf(!HF || !have('q8_0') || !have('q4_0') || !have('bf16'))('converted Qwen3-0.6B packages', () => {
  const layer0: Record<string, Float32Array> = {};

  it.each([
    ['q8_0', 'q8_0', 'q8_0'],
    ['q4_0', 'q4_0', 'q8_0'],
    ['bf16', 'bf16', 'bf16'],
  ])('%s: manifest, layer 0 + head shapes/dtypes, exact source values, layer-0 forward', async (name, dtype, embedDtype) => {
    const src = fsSource(pkg(name));
    const m = await readManifest(src);
    expect(m.config).toMatchObject({
      arch: 'qwen3', vocabSize: 151936, hiddenSize: 1024, intermediateSize: 3072, numLayers: 28, numHeads: 16, numKvHeads: 8,
      headDim: 128, ropeStyle: 'neox', qkNorm: true, tieWordEmbeddings: true, rmsNormEps: 1e-6, ropeTheta: 1000000,
    });
    expect(m.config.eosTokenIds).toEqual([151645, 151643]);
    expect(m.tokenizer).toBe('tokenizer.json');
    expect(m.shards.length).toBe(30);
    const ids = shardIdsFor(m, { head: true, layers: { start: 0, end: 1 } });
    expect(ids).toEqual(['embed', 'layer.0', 'head']);
    const w = await loadShards(src, m, ids); // SHA-256 verified
    const shapes = Object.fromEntries([...w.tensors.values()].map((t) => [t.name, [t.dtype, ...t.shape]]));
    expect(shapes).toEqual({
      embed: [embedDtype, 151936, 1024],
      'layers.0.attn_norm': ['f32', 1024],
      'layers.0.q': [dtype, 2048, 1024],
      'layers.0.k': [dtype, 1024, 1024],
      'layers.0.v': [dtype, 1024, 1024],
      'layers.0.o': [dtype, 1024, 2048],
      'layers.0.ffn_norm': ['f32', 1024],
      'layers.0.gate': [dtype, 3072, 1024],
      'layers.0.up': [dtype, 3072, 1024],
      'layers.0.down': [dtype, 1024, 3072],
      'layers.0.q_norm': ['f32', 128],
      'layers.0.k_norm': ['f32', 128],
      final_norm: ['f32', 1024],
    });

    const st = await SafetensorsReader.open(join(HF!, 'model.safetensors'));
    try {
      // norms: exact bf16 -> f32 values
      expect(Array.from(f32Vector(w.tensors.get('final_norm')!))).toEqual(Array.from(await st.readF32('model.norm.weight')));
      expect(Array.from(f32Vector(w.tensors.get('layers.0.k_norm')!))).toEqual(Array.from(await st.readF32('model.layers.0.self_attn.k_norm.weight')));
      // a matrix row range: verbatim bf16 bytes, or quantization of the exact bf16 values
      const rows = await st.readRows('model.layers.0.mlp.down_proj.weight', 100, 4);
      const t = w.tensors.get('layers.0.down')!;
      const rb = rowBytes(t.dtype, 3072);
      const got = t.data.subarray(100 * rb, 104 * rb);
      const vals = new Float32Array(4 * 3072);
      const dv = new DataView(rows.buffer, rows.byteOffset, rows.byteLength);
      for (let i = 0; i < vals.length; i++) {
        const u = new Uint32Array([dv.getUint16(i * 2, true) << 16]);
        vals[i] = new Float32Array(u.buffer)[0];
      }
      const want = t.dtype === 'bf16' ? rows : encodeTensor(vals, 4, 3072, t.dtype);
      expect(Buffer.from(got).equals(Buffer.from(want))).toBe(true);
    } finally {
      await st.close();
    }

    // real layer-0 forward on the CPU reference
    const ex = new CpuLayerExecutor(w, { start: 0, end: 1 }, 16);
    layer0[name] = await ex.forward(embedTokens(w, TOKS), TOKS.length, 0);
    expect(layer0[name].every(Number.isFinite)).toBe(true);
  });

  it('quantized layer-0 outputs track bf16', () => {
    expect(cosineSimilarity(layer0.q8_0, layer0.bf16)).toBeGreaterThan(0.999);
    expect(cosineSimilarity(layer0.q4_0, layer0.bf16)).toBeGreaterThan(0.98);
    console.log(
      `layer-0 cos vs bf16: q8_0 ${cosineSimilarity(layer0.q8_0, layer0.bf16).toFixed(6)}, q4_0 ${cosineSimilarity(layer0.q4_0, layer0.bf16).toFixed(6)}`,
    );
  });
});
