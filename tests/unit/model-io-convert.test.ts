import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { join } from 'node:path';
import { syntheticModel } from '../../src/model/synthetic.js';
import { convertGguf, convertHf } from '../../src/model/convert.js';
import { fsSource, loadShards, readManifest } from '../../src/model/package.js';
import { weightsToGguf } from '../../src/model/gguf.js';
import { SafetensorsReader } from '../../src/model/safetensors.js';
import { bf16ToF32, encodeTensor, f32ToBf16 } from '../../src/model/quant.js';
import { argmax, bitEqual, cosineSimilarity } from '../../src/core/math.js';
import type { WeightDType } from '../../src/model/config.js';
import type { ModelWeights } from '../../src/model/weights.js';
import { cpuLogits, makeTmp, TOKS, writeHfDir } from './model-io-helpers.js';

async function loadAll(dir: string): Promise<ModelWeights> {
  const src = fsSource(dir);
  const m = await readManifest(src);
  return loadShards(src, m, m.shards.map((s) => s.id));
}

function expectSameTensors(a: ModelWeights, b: ModelWeights): void {
  expect([...a.tensors.keys()].sort()).toEqual([...b.tensors.keys()].sort());
  for (const [n, t] of a.tensors) {
    const u = b.tensors.get(n)!;
    expect({ n, dtype: t.dtype, shape: t.shape }).toEqual({ n, dtype: u.dtype, shape: u.shape });
    expect(Buffer.from(t.data).equals(Buffer.from(u.data)), n).toBe(true);
  }
}

describe('convertHf (HF safetensors dir -> package)', () => {
  let tmp: { dir: string; cleanup: () => Promise<void> };
  beforeAll(async () => (tmp = await makeTmp('conv')));
  afterAll(() => tmp.cleanup());

  const base = syntheticModel({ seed: 99, dtype: 'f32' });

  it('f32 conversion is bit-exact: tensors and CPU logits equal the in-memory synthetic model', async () => {
    const hf = join(tmp.dir, 'hf-f32');
    const tok = { version: '1.0', model: { type: 'BPE', vocab: { a: 0 }, merges: [] } };
    await writeHfDir(base, hf, { redundantLmHead: true, tokenizer: tok });
    const out = join(tmp.dir, 'pkg-f32');
    const r = await convertHf(hf, out, { dtype: 'f32' });
    expect(r.manifest.config).toMatchObject({ arch: 'qwen3', ropeStyle: 'neox', qkNorm: true, tieWordEmbeddings: true, eosTokenIds: [1] });
    expect(r.manifest.modelId).toBe('pkg-f32');
    expect(r.manifest.tokenizer).toBe('tokenizer.json');
    expect(JSON.parse(await readFile(join(out, 'tokenizer.json'), 'utf8'))).toEqual(tok);
    // redundant lm_head of a tied checkpoint is skipped
    expect(r.manifest.shards.at(-1)!.tensors.map((t) => t.name)).toEqual(['final_norm']);
    const lw = await loadAll(out);
    expectSameTensors(lw, base);
    expect(bitEqual(await cpuLogits(lw, TOKS), await cpuLogits(base, TOKS))).toBe(true);
  });

  it.each<[WeightDType, WeightDType | undefined]>([
    ['q8_0', undefined],
    ['q4_0', 'q8_0'],
    ['f16', undefined],
    ['bf16', undefined],
  ])('dtype %s (embed %s) from a sharded checkpoint equals syntheticModel quantized in memory', async (dtype, embedDtype) => {
    const hf = join(tmp.dir, 'hf-sharded');
    await writeHfDir(base, hf, { sharded: true });
    const out = join(tmp.dir, `pkg-${dtype}`);
    await convertHf(hf, out, { dtype, embedDtype, modelId: `syn-${dtype}` });
    const ref = syntheticModel({ seed: 99, dtype, embedDtype });
    const lw = await loadAll(out);
    expectSameTensors(lw, ref); // chunked streaming quantization == whole-tensor quantization
    expect(bitEqual(await cpuLogits(lw, TOKS), await cpuLogits(ref, TOKS))).toBe(true);
  });

  it('untied model keeps lm_head', async () => {
    const u = syntheticModel({ seed: 5, dtype: 'f32', config: { tieWordEmbeddings: false } });
    const hf = join(tmp.dir, 'hf-untied');
    await writeHfDir(u, hf);
    const lw = await loadAll((await convertHf(hf, join(tmp.dir, 'pkg-untied'), { dtype: 'f32' })).outDir);
    expect(lw.config.tieWordEmbeddings).toBe(false);
    expect(bitEqual(await cpuLogits(lw, TOKS), await cpuLogits(u, TOKS))).toBe(true);
  });

  it('BF16 checkpoint: bf16 target copies bytes verbatim; q8_0 target quantizes the exact bf16 values', async () => {
    const hf = join(tmp.dir, 'hf-bf16');
    await writeHfDir(base, hf, { dtype: 'BF16' });
    const st = await SafetensorsReader.open(join(hf, 'model.safetensors'));
    try {
      const keep = await loadAll((await convertHf(hf, join(tmp.dir, 'pkg-bf16-keep'), { dtype: 'bf16' })).outDir);
      const raw = await st.readRaw('model.layers.3.mlp.down_proj.weight');
      expect(Buffer.from(keep.tensors.get('layers.3.down')!.data).equals(Buffer.from(raw))).toBe(true);
      // norms become f32 with the exact bf16 values
      const nrm = keep.tensors.get('layers.0.attn_norm')!;
      expect(nrm.dtype).toBe('f32');
      const orig = base.tensors.get('layers.0.attn_norm')!;
      const o32 = new Float32Array(orig.data.buffer.slice(orig.data.byteOffset, orig.data.byteOffset + orig.data.byteLength));
      const n32 = new Float32Array(nrm.data.buffer.slice(nrm.data.byteOffset, nrm.data.byteOffset + nrm.data.byteLength));
      expect(Array.from(n32)).toEqual(Array.from(o32, (v) => bf16ToF32(f32ToBf16(v))));

      const q8 = await loadAll((await convertHf(hf, join(tmp.dir, 'pkg-bf16-q8'), { dtype: 'q8_0' })).outDir);
      const vals = await st.readF32('model.layers.3.self_attn.q_proj.weight');
      const [rows, cols] = st.info('model.layers.3.self_attn.q_proj.weight').shape;
      expect(Buffer.from(q8.tensors.get('layers.3.q')!.data).equals(Buffer.from(encodeTensor(vals, rows, cols, 'q8_0')))).toBe(true);
      // bf16-rounded weights still track the f32 model closely
      const a = await cpuLogits(q8, TOKS);
      const b = await cpuLogits(base, TOKS);
      expect(cosineSimilarity(a, b)).toBeGreaterThan(0.999);
      expect(argmax(a, a.length - base.config.vocabSize)).toBe(argmax(b, b.length - base.config.vocabSize));
    } finally {
      await st.close();
    }
  });

  it('rejects unsupported checkpoints clearly', async () => {
    const hf = join(tmp.dir, 'hf-bad');
    await writeHfDir(base, hf, { extraConfig: { rope_scaling: { rope_type: 'yarn', factor: 4 } } });
    await expect(convertHf(hf, join(tmp.dir, 'x1'), { dtype: 'f32' })).rejects.toThrow(/rope_scaling.*unsupported/);
    await writeHfDir(base, hf, { extraConfig: { model_type: 'gemma3' } });
    await expect(convertHf(hf, join(tmp.dir, 'x2'), { dtype: 'f32' })).rejects.toThrow(/unsupported model_type "gemma3"/);
    await writeHfDir(base, hf, { extraConfig: { model_type: 'qwen2', attention_bias: true } });
    await expect(convertHf(hf, join(tmp.dir, 'x3'), { dtype: 'f32' })).rejects.toThrow(/bias/);
    await mkdir(join(tmp.dir, 'empty'), { recursive: true });
    await writeFile(join(tmp.dir, 'empty', 'config.json'), '{}');
    await expect(convertHf(join(tmp.dir, 'empty'), join(tmp.dir, 'x4'), { dtype: 'f32' })).rejects.toThrow(/no model.safetensors/);
  });
});

describe('convertGguf (GGUF file -> package)', () => {
  let tmp: { dir: string; cleanup: () => Promise<void> };
  beforeAll(async () => (tmp = await makeTmp('convg')));
  afterAll(() => tmp.cleanup());

  it.each<[WeightDType, WeightDType]>([
    ['f32', 'f32'],
    ['q8_0', 'q8_0'],
    ['q4_0', 'q8_0'],
    ['f16', 'f16'],
    ['bf16', 'bf16'],
  ])('qwen3 GGUF with %s matrices (embed %s): bytes copied, logits bit-exact', async (dtype, embedDtype) => {
    const w = syntheticModel({ seed: 77, dtype, embedDtype });
    const file = join(tmp.dir, `m-${dtype}.gguf`);
    await writeFile(file, weightsToGguf(w, { arch: 'qwen3' }));
    const r = await convertGguf(file, join(tmp.dir, `pkg-${dtype}`));
    expect(r.manifest.config).toMatchObject({ arch: 'qwen3', ropeStyle: 'neox', qkNorm: true, tieWordEmbeddings: true });
    const lw = await loadAll(r.outDir);
    expectSameTensors(lw, w);
    expect(bitEqual(await cpuLogits(lw, TOKS), await cpuLogits(w, TOKS))).toBe(true);
  });

  it('llama GGUF (normal rope, untied, no QK-norm, v2, alignment 64) is bit-exact', async () => {
    const w = syntheticModel({
      seed: 13,
      dtype: 'q8_0',
      config: { ropeStyle: 'normal', qkNorm: false, tieWordEmbeddings: false, ropeTheta: 500000 },
    });
    const file = join(tmp.dir, 'llama.gguf');
    await writeFile(file, weightsToGguf(w, { arch: 'llama', version: 2, alignment: 64 }));
    const r = await convertGguf(file, join(tmp.dir, 'pkg-llama'));
    expect(r.manifest.config).toMatchObject({ arch: 'llama', ropeStyle: 'normal', qkNorm: false, tieWordEmbeddings: false, ropeTheta: 500000 });
    const lw = await loadAll(r.outDir);
    expectSameTensors(lw, w);
    expect(bitEqual(await cpuLogits(lw, TOKS), await cpuLogits(w, TOKS))).toBe(true);
  });

  it('norms stored as BF16/F16 become f32; --dtype requantizes from the GGUF values', async () => {
    const w = syntheticModel({ seed: 21, dtype: 'f32' });
    const file = join(tmp.dir, 'bf16norm.gguf');
    await writeFile(file, weightsToGguf(w, { arch: 'qwen3', normDtype: 'bf16' }));
    const r = await convertGguf(file, join(tmp.dir, 'pkg-requant'), { dtype: 'q4_0', embedDtype: 'q8_0' });
    const lw = await loadAll(r.outDir);
    const n = lw.tensors.get('layers.2.ffn_norm')!;
    expect(n.dtype).toBe('f32');
    const o = w.tensors.get('layers.2.ffn_norm')!;
    const o32 = new Float32Array(o.data.buffer.slice(o.data.byteOffset, o.data.byteOffset + o.data.byteLength));
    const n32 = new Float32Array(n.data.buffer.slice(n.data.byteOffset, n.data.byteOffset + n.data.byteLength));
    expect(Array.from(n32)).toEqual(Array.from(o32, (v) => bf16ToF32(f32ToBf16(v))));
    const ref = syntheticModel({ seed: 21, dtype: 'q4_0', embedDtype: 'q8_0' });
    expect(Buffer.from(lw.tensors.get('layers.1.up')!.data).equals(Buffer.from(ref.tensors.get('layers.1.up')!.data))).toBe(true);
    expect(lw.tensors.get('embed')!.dtype).toBe('q8_0');
  });
});
