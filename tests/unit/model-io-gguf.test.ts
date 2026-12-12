import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import {
  canonicalNameFromGguf,
  GgmlType,
  GgufReader,
  ggufNameFromCanonical,
  ggufToModelConfig,
  writeGguf,
  type GgufValue,
  type GgufWriteTensor,
} from '../../src/model/gguf.js';
import { encodeTensor, decodeTensor } from '../../src/model/quant.js';
import { Rng } from '../../src/model/synthetic.js';
import type { WeightDType } from '../../src/model/config.js';
import { makeTmp } from './model-io-helpers.js';

function randf(n: number, seed: number): Float32Array {
  const r = new Rng(seed);
  return new Float32Array(n).map(() => r.normal());
}

const ALL_META: [string, GgufValue][] = [
  ['general.architecture', { type: 'string', value: 'qwen3' }],
  ['t.u8', { type: 'u8', value: 250 }],
  ['t.i8', { type: 'i8', value: -100 }],
  ['t.u16', { type: 'u16', value: 65000 }],
  ['t.i16', { type: 'i16', value: -32000 }],
  ['t.u32', { type: 'u32', value: 4000000000 }],
  ['t.i32', { type: 'i32', value: -2000000000 }],
  ['t.f32', { type: 'f32', value: Math.fround(1e-6) }],
  ['t.bool', { type: 'bool', value: true }],
  ['t.bool0', { type: 'bool', value: false }],
  ['t.str', { type: 'string', value: 'こんにちは NeuroMesh' }],
  ['t.u64', { type: 'u64', value: 18446744073709551615n }],
  ['t.i64', { type: 'i64', value: -9223372036854775808n }],
  ['t.f64', { type: 'f64', value: Math.PI }],
  ['t.arr.u32', { type: 'array', value: { elemType: 'u32', values: [1, 2, 3, 4294967295] } }],
  ['t.arr.str', { type: 'array', value: { elemType: 'string', values: ['a', '', 'Ġthe', '<|im_end|>'] } }],
  ['t.arr.empty', { type: 'array', value: { elemType: 'f32', values: [] } }],
  [
    't.arr.nested',
    { type: 'array', value: { elemType: 'array', values: [{ elemType: 'i16', values: [-1, 2] }, { elemType: 'bool', values: [true] }] } },
  ],
];

const TYPES: [WeightDType, number][] = [
  ['f32', GgmlType.F32],
  ['f16', GgmlType.F16],
  ['bf16', GgmlType.BF16],
  ['q8_0', GgmlType.Q8_0],
  ['q4_0', GgmlType.Q4_0],
];

function tensorsOfEveryType(): (GgufWriteTensor & { values: Float32Array; dtype: WeightDType })[] {
  return TYPES.map(([dt, type], i) => {
    const rows = 3 + i;
    const cols = 64;
    const values = randf(rows * cols, 10 + i);
    return { name: `t.${dt}`, type: type as GgufWriteTensor['type'], shape: [rows, cols], data: encodeTensor(values, rows, cols, dt), values, dtype: dt };
  });
}

describe('GGUF reader / writer', () => {
  let tmp: { dir: string; cleanup: () => Promise<void> };
  beforeAll(async () => (tmp = await makeTmp('gguf')));
  afterAll(() => tmp.cleanup());

  it.each([2, 3] as const)('v%i round trip: every metadata type and every tensor type', async (version) => {
    const ts = tensorsOfEveryType();
    const img = writeGguf({ version, metadata: ALL_META, tensors: ts });
    const g = await GgufReader.fromBytes(img);
    expect(g.header.version).toBe(version);
    expect(g.header.alignment).toBe(32);
    expect([...g.metadata.entries()]).toEqual(ALL_META);
    expect(() => g.get('t.u64')).toThrow(/safe integer/); // get() converts only safe bigints
    expect(g.get('t.u32')).toBe(4000000000);
    for (const t of ts) {
      const info = g.tensor(t.name);
      expect(info.dims).toEqual([...t.shape].reverse()); // GGUF ne order
      expect(info.shape).toEqual(t.shape);
      expect(info.type).toBe(t.type);
      expect(info.offset % 32).toBe(0);
      expect(Array.from(await g.readRaw(t.name))).toEqual(Array.from(t.data));
      expect(Array.from(await g.readF32(t.name))).toEqual(Array.from(decodeTensor(t.data, t.dtype, t.shape)));
    }
  });

  it('honours general.alignment and reads lazily from a file', async () => {
    const ts = tensorsOfEveryType();
    const img = writeGguf({ metadata: ALL_META, tensors: ts, alignment: 64 });
    const file = join(tmp.dir, 'a64.gguf');
    await writeFile(file, img);
    const g = await GgufReader.open(file);
    try {
      expect(g.header.alignment).toBe(64);
      expect(g.header.dataOffset % 64).toBe(0);
      for (const t of ts) {
        expect(g.tensor(t.name).offset % 64).toBe(0);
        expect(Array.from(await g.readRaw(t.name))).toEqual(Array.from(t.data));
      }
    } finally {
      await g.close();
    }
  });

  it('parses a header larger than the initial 1 MiB prefix (big vocab arrays)', async () => {
    const tokens = Array.from({ length: 60000 }, (_, i) => `token_${i}_${'x'.repeat(i % 17)}`);
    const img = writeGguf({
      metadata: [['tokenizer.ggml.tokens', { type: 'array', value: { elemType: 'string', values: tokens } }]],
      tensors: [{ name: 'w', type: GgmlType.F32, shape: [2, 32], data: encodeTensor(randf(64, 5), 2, 32, 'f32') }],
    });
    expect(img.byteLength).toBeGreaterThan(1 << 20);
    const g = await GgufReader.fromBytes(img);
    expect((g.get('tokenizer.ggml.tokens') as { values: string[] }).values).toEqual(tokens);
    expect((await g.readF32('w')).length).toBe(64);
  });

  it('rejects unsupported tensor types, versions and bad files clearly', async () => {
    const img = writeGguf({ metadata: [], tensors: [{ name: 'weird', type: GgmlType.F32, shape: [1, 32], data: new Uint8Array(128) }] });
    // patch the stored ggml type to Q4_K (12): name string, u32 n_dims, 2 × u64 dims, then u32 type
    const name = new TextEncoder().encode('weird');
    let p = -1;
    for (let i = 0; i < img.length - name.length; i++) if (name.every((b, j) => img[i + j] === b)) p = i;
    new DataView(img.buffer).setUint32(p + name.length + 4 + 16, 12, true);
    const g = await GgufReader.fromBytes(img);
    expect(g.tensor('weird').typeName).toBe('Q4_K');
    await expect(g.readRaw('weird')).rejects.toThrow(/unsupported type Q4_K \(12\).*supported: F32, F16, BF16, Q8_0, Q4_0/);

    const v1 = writeGguf({ metadata: [], tensors: [] });
    new DataView(v1.buffer).setUint32(4, 1, true);
    await expect(GgufReader.fromBytes(v1)).rejects.toThrow(/version 1/);
    await expect(GgufReader.fromBytes(new TextEncoder().encode('NOTGGUF.........'))).rejects.toThrow(/bad magic/);
    const trunc = writeGguf({ metadata: ALL_META, tensors: [] }).subarray(0, 40);
    await expect(GgufReader.fromBytes(trunc)).rejects.toThrow(/truncated/);
  });

  it('maps tensor names both ways and rejects biases / rope_freqs', () => {
    expect(canonicalNameFromGguf('token_embd.weight')).toBe('embed');
    expect(canonicalNameFromGguf('output.weight')).toBe('lm_head');
    expect(canonicalNameFromGguf('output_norm.weight')).toBe('final_norm');
    expect(canonicalNameFromGguf('blk.12.attn_output.weight')).toBe('layers.12.o');
    expect(canonicalNameFromGguf('blk.0.attn_k_norm.weight')).toBe('layers.0.k_norm');
    expect(canonicalNameFromGguf('blk.3.ffn_gate.weight')).toBe('layers.3.gate');
    for (const n of ['layers.4.q', 'layers.4.down', 'layers.4.q_norm', 'layers.4.attn_norm', 'layers.4.ffn_norm', 'embed', 'lm_head', 'final_norm'])
      expect(canonicalNameFromGguf(ggufNameFromCanonical(n))).toBe(n);
    expect(() => canonicalNameFromGguf('blk.0.attn_q.bias')).toThrow(/unsupported/);
    expect(() => canonicalNameFromGguf('rope_freqs.weight')).toThrow(/unsupported/);
    // MoE / DeltaNet tensors that map 1:1 (3-D experts flatten to rows), fused ones need the layer context
    expect(canonicalNameFromGguf('blk.0.ffn_gate_exps.weight')).toBe('layers.0.experts.gate');
    expect(canonicalNameFromGguf('blk.7.post_attention_norm.weight')).toBe('layers.7.ffn_norm');
    expect(canonicalNameFromGguf('blk.2.ssm_dt.bias')).toBe('layers.2.dn.dt_bias');
    expect(ggufNameFromCanonical('layers.7.ffn_norm', 'qwen3next')).toBe('blk.7.post_attention_norm.weight');
    expect(ggufNameFromCanonical('layers.3.experts.down')).toBe('blk.3.ffn_down_exps.weight');
    expect(() => canonicalNameFromGguf('blk.0.ssm_ba.weight')).toThrow(/fused \/ transformed/);
    expect(() => canonicalNameFromGguf('blk.0.mystery.weight')).toThrow(/unsupported tensor/);
  });
});

/** Minimal GGUF carrying just the tensors the config mapping looks at. */
function archFile(arch: string, meta: [string, GgufValue][], opts: { qNorm?: boolean; output?: boolean; extraTensors?: string[] } = {}) {
  const H = 64;
  const V = 96;
  const tensors: GgufWriteTensor[] = [{ name: 'token_embd.weight', type: GgmlType.F32, shape: [V, H], data: new Uint8Array(V * H * 4) }];
  if (opts.qNorm) tensors.push({ name: 'blk.0.attn_q_norm.weight', type: GgmlType.F32, shape: [32], data: new Uint8Array(128) });
  if (opts.output) tensors.push({ name: 'output.weight', type: GgmlType.Q8_0, shape: [V, H], data: new Uint8Array(V * 2 * 34) });
  for (const n of opts.extraTensors ?? []) tensors.push({ name: n, type: GgmlType.F32, shape: [64], data: new Uint8Array(256) });
  return writeGguf({ metadata: [['general.architecture', { type: 'string', value: arch }], ...meta], tensors });
}

const u32 = (v: number): GgufValue => ({ type: 'u32', value: v });
const f32 = (v: number): GgufValue => ({ type: 'f32', value: v });

describe('GGUF -> ModelConfig', () => {
  it('qwen3 metadata (neox rope, QK-norm, tied)', async () => {
    const g = await GgufReader.fromBytes(
      archFile(
        'qwen3',
        [
          ['qwen3.context_length', u32(40960)],
          ['qwen3.embedding_length', u32(64)],
          ['qwen3.block_count', u32(2)],
          ['qwen3.feed_forward_length', u32(192)],
          ['qwen3.attention.head_count', u32(4)],
          ['qwen3.attention.head_count_kv', u32(2)],
          ['qwen3.attention.key_length', u32(32)],
          ['qwen3.attention.value_length', u32(32)],
          ['qwen3.attention.layer_norm_rms_epsilon', f32(1e-6)],
          ['qwen3.rope.freq_base', f32(1000000)],
          ['tokenizer.ggml.eos_token_id', u32(95)],
          ['tokenizer.ggml.bos_token_id', u32(94)],
        ],
        { qNorm: true },
      ),
    );
    expect(ggufToModelConfig(g)).toEqual({
      arch: 'qwen3',
      vocabSize: 96,
      hiddenSize: 64,
      intermediateSize: 192,
      numLayers: 2,
      numHeads: 4,
      numKvHeads: 2,
      headDim: 32, // key_length (Qwen3 uses head_dim != hidden/heads)
      rmsNormEps: Math.fround(1e-6),
      ropeTheta: 1000000,
      ropeStyle: 'neox',
      qkNorm: true,
      tieWordEmbeddings: true,
      maxPositionEmbeddings: 40960,
      bosTokenId: 94,
      eosTokenIds: [95],
    });
  });

  it('llama metadata (normal rope, no QK-norm, untied, defaults)', async () => {
    const g = await GgufReader.fromBytes(
      archFile(
        'llama',
        [
          ['llama.context_length', u32(8192)],
          ['llama.embedding_length', u32(64)],
          ['llama.block_count', u32(3)],
          ['llama.feed_forward_length', u32(160)],
          ['llama.attention.head_count', u32(8)],
          ['llama.attention.head_count_kv', u32(2)],
          ['llama.attention.layer_norm_rms_epsilon', f32(1e-5)],
          ['llama.rope.freq_base', f32(500000)],
          ['tokenizer.ggml.eos_token_id', u32(2)],
          ['tokenizer.ggml.eot_token_id', u32(3)],
        ],
        { output: true },
      ),
    );
    const c = ggufToModelConfig(g);
    expect(c).toMatchObject({ arch: 'llama', ropeStyle: 'normal', qkNorm: false, tieWordEmbeddings: false, headDim: 8, numLayers: 3 });
    expect(c.eosTokenIds).toEqual([2, 3]);
    expect(c.ropeTheta).toBe(500000);
    expect(c.bosTokenId).toBeUndefined();
  });

  it('rejects unsupported architectures, rope scaling and bias tensors', async () => {
    const base: [string, GgufValue][] = [
      ['qwen2.embedding_length', u32(64)],
      ['qwen2.block_count', u32(1)],
      ['qwen2.feed_forward_length', u32(128)],
      ['qwen2.attention.head_count', u32(2)],
      ['qwen2.attention.layer_norm_rms_epsilon', f32(1e-6)],
    ];
    // qwen2 without bias is accepted
    expect(ggufToModelConfig(await GgufReader.fromBytes(archFile('qwen2', base))).ropeStyle).toBe('neox');
    await expect(GgufReader.fromBytes(archFile('qwen2', base, { extraTensors: ['blk.0.attn_q.bias'] })).then(ggufToModelConfig)).rejects.toThrow(
      /bias.*unsupported/,
    );
    await expect(
      GgufReader.fromBytes(archFile('qwen2', [...base, ['qwen2.rope.scaling.type', { type: 'string', value: 'yarn' }]])).then(ggufToModelConfig),
    ).rejects.toThrow(/rope scaling "yarn" is unsupported/);
    await expect(GgufReader.fromBytes(archFile('qwen2', base, { extraTensors: ['rope_freqs.weight'] })).then(ggufToModelConfig)).rejects.toThrow(
      /rope_freqs/,
    );
    await expect(GgufReader.fromBytes(archFile('mamba', [])).then(ggufToModelConfig)).rejects.toThrow(/unsupported architecture mamba/);
  });
});
