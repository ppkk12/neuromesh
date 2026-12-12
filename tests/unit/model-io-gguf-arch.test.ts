/**
 * GGUF converter for qwen3moe / qwen2moe / qwen3next (Gated DeltaNet + MoE + output-gated attention, MTP) and the rejection of
 * what the engine cannot run (Gemma, partial rotary, rope scaling, ...). Synthetic models are written with the upstream
 * llama.cpp tensor names and layouts (weightsToGguf), converted by convertGguf, and must give bit-identical CPU logits.
 */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { spawnSync } from 'node:child_process';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { syntheticModel } from '../../src/model/synthetic.js';
import { convertGguf, describeGguf, inspectGgufFile } from '../../src/model/convert.js';
import { fsSource, loadShards, readManifest } from '../../src/model/package.js';
import {
  GgmlType,
  GgufReader,
  GgufUnsupportedError,
  inspectGguf,
  weightsToGguf,
  writeGguf,
  type GgufValue,
  type GgufWriteTensor,
  type WeightsToGgufOptions,
} from '../../src/model/gguf.js';
import { decodeTensor } from '../../src/model/quant.js';
import { bitEqual, cosineSimilarity } from '../../src/core/math.js';
import type { MoeConfig, WeightDType } from '../../src/model/config.js';
import type { ModelWeights, WeightTensor } from '../../src/model/weights.js';
import { cpuLogits, makeTmp, TOKS } from './model-io-helpers.js';

async function loadAll(dir: string): Promise<ModelWeights> {
  const src = fsSource(dir);
  const m = await readManifest(src);
  return loadShards(src, m, m.shards.map((s) => s.id));
}

const f32Of = (t: WeightTensor) => decodeTensor(t.data, t.dtype, t.shape);
// llama.cpp loads qwen3next with head_k_dim = head_v_dim = ssm.state_size, so the preset's dV=64 is not expressible: use dK=dV=64
const DN = { deltaNet: { numKHeads: 2, numVHeads: 4, headKDim: 64, headVDim: 64, convKernel: 4 } };
const CLI = join(import.meta.dirname, '../../tools/convert-gguf.ts');

/**
 * The only tensor that is not copied verbatim: llama.cpp stores A = -exp(A_log) and the canonical tensor is ln(-A).
 * The reference weights get the same float32 round trip so that "bit-identical" is meaningful for everything else.
 */
function afterALogRoundTrip(w: ModelWeights): ModelWeights {
  const tensors = new Map(w.tensors);
  for (const [name, t] of w.tensors) {
    if (!name.endsWith('.dn.a_log')) continue;
    const a = f32Of(t);
    const out = new Float32Array(a.length);
    for (let i = 0; i < a.length; i++) out[i] = Math.log(-Math.fround(-Math.exp(a[i])));
    tensors.set(name, { ...t, data: new Uint8Array(out.buffer) });
  }
  // GGUF stores the RMSNorm epsilon as float32
  return { config: { ...w.config, rmsNormEps: Math.fround(w.config.rmsNormEps) }, tensors };
}

function expectSameTensors(a: ModelWeights, b: ModelWeights): void {
  expect([...a.tensors.keys()].sort()).toEqual([...b.tensors.keys()].sort());
  for (const [n, t] of a.tensors) {
    const u = b.tensors.get(n)!;
    expect({ n, dtype: t.dtype, shape: t.shape }).toEqual({ n, dtype: u.dtype, shape: u.shape });
    expect(Buffer.from(t.data).equals(Buffer.from(u.data)), n).toBe(true);
  }
}

const moeOf = (m: Partial<MoeConfig>): MoeConfig => ({
  numExperts: 8, numExpertsPerTok: 2, expertIntermediateSize: 128, sharedExpertIntermediateSize: 128, sharedExpertGate: true, normTopkProb: true, ...m,
});

describe('GGUF -> NeuroMesh: MoE / hybrid architectures', () => {
  let tmp: { dir: string; cleanup: () => Promise<void> };
  beforeAll(async () => (tmp = await makeTmp('ggufarch')));
  afterAll(() => tmp.cleanup());
  let counter = 0;

  async function convert(w: ModelWeights, g: WeightsToGgufOptions, convertOpts: Parameters<typeof convertGguf>[2] = {}) {
    const id = counter++;
    const file = join(tmp.dir, `m${id}.gguf`);
    await writeFile(file, weightsToGguf(w, g));
    const r = await convertGguf(file, join(tmp.dir, `pkg${id}`), convertOpts);
    return { r, file, lw: await loadAll(r.outDir) };
  }

  /** convert, then require identical tensors and bit-identical CPU logits to the (A_log round-tripped) original */
  async function expectBitExact(w: ModelWeights, g: WeightsToGgufOptions) {
    const { r, lw } = await convert(w, g);
    const ref = afterALogRoundTrip(w);
    expectSameTensors(lw, ref);
    const a = await cpuLogits(lw, TOKS);
    const b = await cpuLogits(ref, TOKS);
    expect(bitEqual(a, b)).toBe(true);
    expect(a.every(Number.isFinite)).toBe(true);
    return { r, lw };
  }

  const noShared = { moe: moeOf({ sharedExpertIntermediateSize: 0, sharedExpertGate: false }) };

  describe.each<WeightDType>(['f32', 'q8_0', 'q4_0', 'f16'])('dtype %s', (dtype) => {
    it('qwen3moe: routed experts (3-D ffn_*_exps), top-k renormalized, QK-norm', async () => {
      const w = syntheticModel({ preset: 'moe', dtype, seed: 3, config: noShared });
      const { r } = await expectBitExact(w, { arch: 'qwen3moe' });
      expect(r.manifest.config).toMatchObject({ arch: 'qwen3moe', ropeStyle: 'neox', qkNorm: true, tieWordEmbeddings: false });
      expect(r.manifest.config.moe).toEqual(w.config.moe);
      expect(r.manifest.config.layerTypes).toBeUndefined();
    });

    it('qwen2moe: gated shared expert, no QK-norm, top-k not renormalized', async () => {
      const w = syntheticModel({ preset: 'moe', dtype, seed: 4, config: { qkNorm: false, moe: moeOf({ normTopkProb: false }) } });
      const { r } = await expectBitExact(w, { arch: 'qwen2moe' });
      expect(r.manifest.config.moe).toEqual(w.config.moe);
      expect(r.manifest.config.qkNorm).toBe(false);
    });

    it('qwen3next: Gated DeltaNet x3 + output-gated attention, MoE with gated shared expert', async () => {
      const w = syntheticModel({ preset: 'hybridMoe', config: DN, dtype, seed: 5 });
      const { r } = await expectBitExact(w, { arch: 'qwen3next' });
      const c = r.manifest.config;
      expect(c).toMatchObject({ arch: 'qwen3next', attnOutputGate: true, qkNorm: true });
      expect(c.layerTypes).toEqual(w.config.layerTypes);
      expect(c.deltaNet).toEqual(w.config.deltaNet);
      expect(c.moe).toEqual(w.config.moe);
      expect(c.moeLayers).toBeUndefined();
    });
  });

  describe('alternative upstream layouts read by llama.cpp (q8_0)', () => {
    it.each<[string, NonNullable<WeightsToGgufOptions['layout']>, RegExp]>([
      ['legacy fused ssm_in (q|k|v|z per k-head group)', { legacySsmIn: true }, /de-interleave ssm_in/],
      ['fused attn_qkv in the full-attention layer', { fusedQkv: true }, /split fused attn_qkv/],
      ['fused ffn_gate_up_exps', { fusedGateUpExps: true }, /split fused ffn_gate_up_exps/],
      ['1-D shared expert gate, layers from full_attention_interval', { sharedGate1d: true, recurrentFromInterval: true }, /de-interleave ssm_ba/],
      ['all of them', { legacySsmIn: true, fusedQkv: true, fusedGateUpExps: true, sharedGate1d: true }, /de-interleave per-head q\|gate/],
    ])('qwen3next with %s', async (_n, layout, note) => {
      const w = syntheticModel({ preset: 'hybridMoe', config: DN, dtype: 'q8_0', seed: 6 });
      const { r } = await expectBitExact(w, { arch: 'qwen3next', layout });
      expect(r.inspection!.recipes.some((x) => x.note && note.test(x.note))).toBe(true);
    });

    it('qwen3moe with fused attn_qkv and fused ffn_gate_up_exps', async () => {
      const w = syntheticModel({ preset: 'moe', dtype: 'q4_0', seed: 7, config: noShared });
      await expectBitExact(w, { arch: 'qwen3moe', layout: { fusedQkv: true, fusedGateUpExps: true } });
    });

    it('dense qwen3 with fused attn_qkv', async () => {
      const w = syntheticModel({ dtype: 'q8_0', seed: 8 });
      const { r } = await expectBitExact(w, { arch: 'qwen3', layout: { fusedQkv: true } });
      expect(r.inspection!.recipes.filter((x) => x.note?.startsWith('split fused attn_qkv')).length).toBe(3 * w.config.numLayers);
    });
  });

  it('upstream layouts: the written GGUF follows llama.cpp / HF row orders (independent oracle on the raw rows)', async () => {
    const w = syntheticModel({ preset: 'hybridMoe', config: DN, dtype: 'f32', seed: 9 });
    const c = w.config;
    const d = c.deltaNet!;
    const nK = d.numKHeads;
    const nV = d.numVHeads;
    const dK = d.headKDim;
    const dV = d.headVDim;
    const r = nV / nK;
    const H = c.hiddenSize;
    const rowOf = (t: WeightTensor, i: number) => Buffer.from(t.data.subarray(i * H * 4, (i + 1) * H * 4));
    const rawRow = async (g: GgufReader, name: string, i: number) => Buffer.from((await g.readRaw(name)).subarray(i * H * 4, (i + 1) * H * 4));
    const g = await GgufReader.fromBytes(weightsToGguf(w, { arch: 'qwen3next', layout: { legacySsmIn: true } }));
    // HF in_proj_qkvz output viewed as [nK, 2dK + 2*r*dV]: per group q | k | v(r*dV) | z(r*dV)
    const G = 2 * dK + 2 * r * dV;
    const qkv = w.tensors.get('layers.0.dn.qkv')!;
    const z = w.tensors.get('layers.0.dn.z')!;
    expect(g.tensor('blk.0.ssm_in.weight').shape).toEqual([nK * G, H]);
    for (let gi = 0; gi < nK; gi++) {
      for (let j = 0; j < dK; j++) {
        expect(await rawRow(g, 'blk.0.ssm_in.weight', gi * G + j)).toEqual(rowOf(qkv, gi * dK + j)); // q head gi
        expect(await rawRow(g, 'blk.0.ssm_in.weight', gi * G + dK + j)).toEqual(rowOf(qkv, nK * dK + gi * dK + j)); // k head gi
      }
      for (let t = 0; t < r; t++)
        for (let j = 0; j < dV; j++) {
          const vHead = gi * r + t; // v heads of group gi are the next r heads
          expect(await rawRow(g, 'blk.0.ssm_in.weight', gi * G + 2 * dK + t * dV + j)).toEqual(rowOf(qkv, 2 * nK * dK + vHead * dV + j));
          expect(await rawRow(g, 'blk.0.ssm_in.weight', gi * G + 2 * dK + r * dV + t * dV + j)).toEqual(rowOf(z, vHead * dV + j));
        }
    }
    // in_proj_ba viewed as [nK, 2r]: per group b(r) | a(r)
    const b = w.tensors.get('layers.1.dn.b')!;
    const a = w.tensors.get('layers.1.dn.a')!;
    for (let gi = 0; gi < nK; gi++)
      for (let t = 0; t < r; t++) {
        expect(await rawRow(g, 'blk.1.ssm_ba.weight', gi * 2 * r + t)).toEqual(rowOf(b, gi * r + t));
        expect(await rawRow(g, 'blk.1.ssm_ba.weight', gi * 2 * r + r + t)).toEqual(rowOf(a, gi * r + t));
      }
    // A = -exp(A_log), dt_bias, conv1d [convDim, K]
    const aLog = f32Of(w.tensors.get('layers.2.dn.a_log')!);
    const ssmA = new Float32Array((await g.readRaw('blk.2.ssm_a')).slice().buffer);
    expect(Array.from(ssmA)).toEqual(Array.from(aLog, (x) => Math.fround(-Math.exp(x))));
    expect(g.tensor('blk.2.ssm_a').shape).toEqual([nV]);
    expect(g.has('blk.2.ssm_a.weight')).toBe(false);
    expect(g.tensor('blk.2.ssm_dt.bias').shape).toEqual([nV]);
    expect(g.tensor('blk.2.ssm_conv1d.weight').shape).toEqual([2 * nK * dK + nV * dV, d.convKernel]);
    expect(g.tensor('blk.2.ssm_conv1d.weight').dims).toEqual([d.convKernel, 2 * nK * dK + nV * dV]); // ggml ne = [K, convDim]
    // full attention q: per head [q_h | gate_h]; post_attention_norm is the FFN norm
    const q = w.tensors.get('layers.3.q')!;
    const gate = w.tensors.get('layers.3.q_gate')!;
    const hd = c.headDim;
    expect(g.tensor('blk.3.attn_q.weight').shape).toEqual([2 * c.numHeads * hd, H]);
    for (let h = 0; h < c.numHeads; h++) {
      expect(await rawRow(g, 'blk.3.attn_q.weight', h * 2 * hd)).toEqual(rowOf(q, h * hd));
      expect(await rawRow(g, 'blk.3.attn_q.weight', h * 2 * hd + hd + 5)).toEqual(rowOf(gate, h * hd + 5));
    }
    expect(g.has('blk.0.post_attention_norm.weight')).toBe(true);
    expect(g.has('blk.0.ffn_norm.weight')).toBe(false);
    // 3-D experts: ggml ne [H, Ie, E] and [Ie, H, E]; fused gate_up: expert e rows e*2Ie.. = gate then up
    const m = c.moe!;
    expect(g.tensor('blk.0.ffn_gate_exps.weight').dims).toEqual([H, m.expertIntermediateSize, m.numExperts]);
    expect(g.tensor('blk.0.ffn_down_exps.weight').dims).toEqual([m.expertIntermediateSize, H, m.numExperts]);
    expect(g.tensor('blk.0.ffn_gate_inp_shexp.weight').dims).toEqual([H, 1]);
    const g2 = await GgufReader.fromBytes(weightsToGguf(w, { arch: 'qwen3next', layout: { fusedGateUpExps: true } }));
    const eg = w.tensors.get('layers.0.experts.gate')!;
    const eu = w.tensors.get('layers.0.experts.up')!;
    const Ie = m.expertIntermediateSize;
    expect(g2.tensor('blk.0.ffn_gate_up_exps.weight').shape).toEqual([m.numExperts, 2 * Ie, H]);
    for (const e of [0, 3, 7]) {
      expect(await rawRow(g2, 'blk.0.ffn_gate_up_exps.weight', e * 2 * Ie + 2)).toEqual(rowOf(eg, e * Ie + 2));
      expect(await rawRow(g2, 'blk.0.ffn_gate_up_exps.weight', e * 2 * Ie + Ie + 2)).toEqual(rowOf(eu, e * Ie + 2));
    }
  });

  it('A_log: the converted tensor is ln(-A) of the stored float32 A (float32 rounding only, not bit-identical to the HF A_log)', async () => {
    const w = syntheticModel({ preset: 'hybridMoe', config: DN, dtype: 'f32', seed: 10 });
    const { lw } = await convert(w, { arch: 'qwen3next' });
    const orig = f32Of(w.tensors.get('layers.1.dn.a_log')!);
    const got = f32Of(lw.tensors.get('layers.1.dn.a_log')!);
    let maxRel = 0;
    for (let i = 0; i < orig.length; i++) {
      expect(got[i]).toBe(Math.fround(Math.log(-Math.fround(-Math.exp(orig[i])))));
      maxRel = Math.max(maxRel, Math.abs(got[i] - orig[i]) / Math.abs(orig[i]));
    }
    console.log(`[gguf qwen3next] max relative A_log round-trip error ${maxRel.toExponential(2)}`);
    expect(maxRel).toBeLessThan(1e-6);
  });

  it('--dtype requantizes matrices but keeps conv / A_log / dt_bias / norms / shared gate in f32 (q8_0: cos > 0.99)', async () => {
    const w = syntheticModel({ preset: 'hybridMoe', config: DN, dtype: 'f32', seed: 11 });
    const { lw } = await convert(w, { arch: 'qwen3next' }, { dtype: 'q8_0' });
    expect(lw.tensors.get('layers.0.dn.qkv')!.dtype).toBe('q8_0');
    expect(lw.tensors.get('layers.0.experts.gate')!.dtype).toBe('q8_0');
    for (const n of ['layers.0.dn.conv', 'layers.0.dn.a_log', 'layers.0.dn.dt_bias', 'layers.0.dn.norm', 'layers.0.shared_gate', 'layers.0.attn_norm'])
      expect(lw.tensors.get(n)!.dtype, n).toBe('f32');
    const cos = cosineSimilarity(await cpuLogits(lw, TOKS), await cpuLogits(afterALogRoundTrip(w), TOKS));
    console.log(`[gguf qwen3next f32 -> q8_0] CPU logits cos vs f32 original: ${cos.toFixed(6)}`);
    expect(cos).toBeGreaterThan(0.99);
  });

  it('MTP blocks are skipped with a warning and recorded; the result is identical to a file without them', async () => {
    const w = syntheticModel({ preset: 'hybridMoe', config: DN, dtype: 'q8_0', seed: 12 });
    const { r, lw } = await expectBitExact(w, { arch: 'qwen3next', mtpLayers: 1 });
    expect(r.mtp).toBeDefined();
    expect(r.mtp!.layers).toBe(1);
    expect(r.mtp!.firstLayer).toBe(w.config.numLayers);
    const names = r.mtp!.tensors.map((t) => t.name);
    expect(names).toContain(`blk.${w.config.numLayers}.nextn.eh_proj.weight`);
    expect(names).toContain(`blk.${w.config.numLayers}.nextn.enorm.weight`);
    expect(names).toContain(`blk.${w.config.numLayers}.attn_q.weight`);
    expect(r.mtp!.bytes).toBeGreaterThan(0);
    expect(r.warnings!.some((x) => /MTP\/NextN: 1 draft block/.test(x))).toBe(true);
    expect(lw.config.numLayers).toBe(4);
    expect([...lw.tensors.keys()].every((n) => !/^layers\.[4-9]\./.test(n))).toBe(true);
  });

  it('dry run: summary of arch, layers by kind, experts, dtypes and sizes; the CLI converts and --dry-run writes nothing', async () => {
    const w = syntheticModel({ preset: 'hybridMoe', config: DN, dtype: 'q8_0', seed: 13 });
    const file = join(tmp.dir, 'dry.gguf');
    await writeFile(file, weightsToGguf(w, { arch: 'qwen3next', mtpLayers: 1, layout: { legacySsmIn: true } }));
    const insp = await inspectGgufFile(file);
    expect(insp.blockers).toEqual([]);
    expect(insp.layersByKind).toEqual({ full_attention: 1, gated_delta_net: 3 });
    expect(insp.moeLayerCount).toBe(4);
    expect(insp.sourceDtypes.q8_0.tensors).toBeGreaterThan(0);
    const text = describeGguf(insp).join('\n');
    for (const s of ['architecture   qwen3next', '1 full_attention + 3 gated_delta_net', 'output-gated attention', '8 experts, top-2', 'shared expert 128 (sigmoid-gated)', 'q8_0', 'de-interleave ssm_in', 'mtp            1 draft block', 'convertible    yes'])
      expect(text).toContain(s);

    const dry = spawnSync(process.execPath, ['--import', 'tsx', CLI, file, '--dry-run'], { encoding: 'utf8' });
    expect(dry.status).toBe(0);
    expect(dry.stdout).toContain('architecture   qwen3next');
    expect(dry.stdout).toContain('convertible    yes');
    const out = join(tmp.dir, 'cli-out');
    const run = spawnSync(process.execPath, ['--import', 'tsx', CLI, file, '--out', out, '--dtype', 'q8_0', '--model-id', 'cli-model'], { encoding: 'utf8' });
    expect(run.status, run.stderr).toBe(0);
    expect(run.stdout).toContain('package        cli-model');
    expect(JSON.parse(await readFile(join(out, 'manifest.json'), 'utf8')).modelId).toBe('cli-model');
  });

  it('weightsToGguf refuses models upstream cannot express (dense hybrid, shared expert in qwen3moe, ...)', () => {
    const hybrid = syntheticModel({ preset: 'hybrid', seed: 1 });
    expect(() => weightsToGguf(hybrid, { arch: 'qwen3next' })).toThrow(/not representable as llama.cpp arch "qwen3next".*no moe config/);
    expect(() => weightsToGguf(hybrid, { arch: 'qwen3' })).toThrow(/DeltaNet.*only in qwen3next/);
    const moe = syntheticModel({ preset: 'moe', seed: 1 });
    expect(() => weightsToGguf(moe, { arch: 'qwen3moe' })).toThrow(/no shared expert tensor/);
    expect(() => weightsToGguf(moe, { arch: 'qwen3next' })).toThrow(/layerTypes must be set/);
    expect(() => weightsToGguf(moe, { arch: 'qwen2moe' })).toThrow(/not representable as llama.cpp arch "qwen2moe"/);
    expect(() => weightsToGguf(syntheticModel({ seed: 1 }), { arch: 'qwen3moe' })).toThrow(/no moe config/);
  });
});

// ------------------------------------------------------------------------------------------------ rejection

describe('GGUF rejection: features the engine cannot run are listed, never dropped silently', () => {
  let tmp: { dir: string; cleanup: () => Promise<void> };
  beforeAll(async () => (tmp = await makeTmp('ggufrej')));
  afterAll(() => tmp.cleanup());

  const hybrid = () => syntheticModel({ preset: 'hybridMoe', config: DN, dtype: 'q8_0', seed: 21 });
  const withMeta = (extra: [string, GgufValue][], arch: WeightsToGgufOptions['arch'] = 'qwen3next', w: ModelWeights = hybrid()) =>
    weightsToGguf(w, { arch, extraMetadata: extra });
  const u32 = (v: number): GgufValue => ({ type: 'u32', value: v });
  const f32 = (v: number): GgufValue => ({ type: 'f32', value: v });
  const str = (v: string): GgufValue => ({ type: 'string', value: v });
  const inspect = async (img: Uint8Array) => inspectGguf(await GgufReader.fromBytes(img));

  it('qwen3next partial rotary (real checkpoints use 25%), rope scaling, M-RoPE, soft-capping, ... each get an explicit item', async () => {
    const i = await inspect(
      withMeta([
        ['qwen3next.rope.dimension_count', u32(16)],
        ['qwen3next.rope.scaling.type', str('yarn')],
        ['qwen3next.rope.dimension_sections', { type: 'array', value: { elemType: 'i32', values: [8, 4, 4] } }],
        ['qwen3next.final_logit_softcapping', f32(30)],
        ['qwen3next.attn_logit_softcapping', f32(50)],
        ['qwen3next.attention.sliding_window', u32(512)],
        ['qwen3next.attention.clamp_kqv', f32(8)],
        ['qwen3next.expert_gating_func', u32(2)],
        ['qwen3next.expert_weights_scale', f32(2.5)],
        ['qwen3next.attention.scale', f32(0.5)],
        ['qwen3next.attention.causal', { type: 'bool', value: false }],
      ]),
    );
    const all = i.blockers.join('\n');
    for (const re of [
      /partial rotary embedding: qwen3next\.rope\.dimension_count=16 of head dim 64/,
      /rope scaling "yarn" is unsupported/,
      /multi-section rotary \(M-RoPE\)/,
      /final logit soft-capping: qwen3next\.final_logit_softcapping=30/,
      /attention logit soft-capping: qwen3next\.attn_logit_softcapping=50/,
      /QKV clamping/,
      /expert gating function 2/,
      /routed expert weight scale .*=2\.5/,
      /non-standard attention scale/,
      /non-causal attention/,
    ])
      expect(all).toMatch(re);
    expect(i.warnings.join('\n')).toMatch(/sliding_window=512 is ignored/); // llama.cpp's qwen3next never reads it
    expect(i.blockers.some((b) => /unsupported tensor|missing tensor/.test(b))).toBe(false); // the tensor plan itself is fine
  });

  it('convertGguf throws GgufUnsupportedError with the full list and writes nothing', async () => {
    const file = join(tmp.dir, 'partial.gguf');
    await writeFile(file, withMeta([['qwen3next.rope.dimension_count', u32(16)], ['qwen3next.rope.scaling.type', str('linear')]]));
    const out = join(tmp.dir, 'partial-out');
    const e = await convertGguf(file, out).catch((x: unknown) => x);
    expect(e).toBeInstanceOf(GgufUnsupportedError);
    expect((e as GgufUnsupportedError).blockers.length).toBe(2);
    const msg = (e as Error).message;
    expect(msg).toMatch(/^GGUF qwen3next: cannot convert, 2 unsupported item\(s\):\n {2}- /);
    expect(msg).toMatch(/- GGUF: rope scaling "linear"/);
    expect(msg).toMatch(/- partial rotary embedding/);
    await expect(readFile(join(out, 'manifest.json'))).rejects.toThrow();
    const cli = spawnSync(process.execPath, ['--import', 'tsx', CLI, file, '--dry-run'], { encoding: 'utf8' });
    expect(cli.status).toBe(1);
    expect(cli.stdout).toContain('NOT CONVERTIBLE: 2 unsupported item(s)');
  });

  it('qwen3next DeltaNet epsilon and head-size assumptions are checked', async () => {
    const i = await inspect(withMeta([['qwen3next.attention.layer_norm_rms_epsilon', f32(1e-5)], ['qwen3next.ssm.inner_size', u32(128)]]));
    expect(i.blockers.join('\n')).toMatch(/ssm\.inner_size=128 != time_step_rank\*state_size=128|ssm\.inner_size=128 != time_step_rank\*state_size=\d+/);
    const j = await inspect(withMeta([['qwen3next.attention.layer_norm_rms_epsilon', f32(1e-5)]]));
    expect(j.blockers.join('\n')).toMatch(/L2-norm epsilon.*1e-6/);
  });

  it('bias tensors, unknown tensors, missing tensors, rope_freqs and K-quants are named', async () => {
    const g = await GgufReader.fromBytes(weightsToGguf(hybrid(), { arch: 'qwen3next' }));
    const tensors: GgufWriteTensor[] = [];
    for (const t of g.tensors) {
      if (t.name === 'blk.1.ssm_ba.weight') continue; // missing
      tensors.push({ name: t.name, type: t.type as 0, shape: t.shape, data: await g.readRaw(t.name) });
    }
    tensors.push({ name: 'blk.3.attn_q.bias', type: GgmlType.F32, shape: [4], data: new Uint8Array(16) });
    tensors.push({ name: 'blk.2.mystery.weight', type: GgmlType.F32, shape: [4], data: new Uint8Array(16) });
    tensors.push({ name: 'rope_freqs.weight', type: GgmlType.F32, shape: [4], data: new Uint8Array(16) });
    const bytes = writeGguf({ metadata: [...g.metadata.entries()], tensors });
    // patch blk.0.ffn_gate_exps.weight to ggml type 12 (Q4_K): n_dims=3 -> the type follows the 3 u64 dims
    const nm = new TextEncoder().encode('blk.0.ffn_gate_exps.weight');
    let p = -1;
    for (let k = 0; k < bytes.length - nm.length; k++) if (nm.every((b, j) => bytes[k + j] === b)) p = k;
    new DataView(bytes.buffer, bytes.byteOffset).setUint32(p + nm.length + 4 + 24, 12, true);
    const all = (await inspect(bytes)).blockers.join('\n');
    expect(all).toMatch(/bias tensor "blk\.3\.attn_q\.bias" .*unsupported/);
    expect(all).toMatch(/unsupported tensor "blk\.2\.mystery\.weight" \(not in the verified qwen3next tensor table\)/);
    expect(all).toMatch(/rope_freqs\.weight \(rope scaling\)/);
    expect(all).toMatch(/missing tensor "blk\.1\.ssm_ba\.weight"/);
    expect(all).toMatch(/unsupported type Q4_K/);
  });

  it('shapes that disagree with the metadata are reported with both sides', async () => {
    const i = await inspect(withMeta([['qwen3next.expert_feed_forward_length', u32(64)]]));
    expect(i.blockers.join('\n')).toMatch(/ffn_(gate|up|down)_exps\.weight" ne \[.*does not fit layers\.\d+\.experts\./);
  });

  it('nextn tensors on an architecture whose table has none are rejected', async () => {
    const w = syntheticModel({ preset: 'moe', dtype: 'q8_0', seed: 22, config: { moe: moeOf({ sharedExpertIntermediateSize: 0, sharedExpertGate: false }) } });
    const i = await inspect(withMeta([['qwen3moe.nextn_predict_layers', u32(1)]], 'qwen3moe', w));
    expect(i.blockers.join('\n')).toMatch(/nextn_predict_layers=1: NextN\/MTP tensors are not in the verified qwen3moe table/);
  });

  describe('Gemma family (recognised, not runnable)', () => {
    /** a gemma-shaped file: llama-style dense tensors + sandwich norms; the names are those of constants.py MODEL_TENSORS[GEMMA3] */
    async function gemma(arch: 'gemma' | 'gemma2' | 'gemma3', meta: [string, GgufValue][], numLayers = 2) {
      const w = syntheticModel({ seed: 31, dtype: 'q8_0', config: { numLayers, qkNorm: arch === 'gemma3' } });
      const g = await GgufReader.fromBytes(weightsToGguf(w, { arch: 'qwen3' }));
      const tensors: GgufWriteTensor[] = [];
      for (const t of g.tensors) {
        const base = { name: t.name, type: t.type as 0, shape: t.shape, data: await g.readRaw(t.name) };
        tensors.push(base);
        if (arch !== 'gemma' && t.name.endsWith('.attn_norm.weight')) tensors.push({ ...base, name: t.name.replace('attn_norm', 'post_attention_norm') });
        if (arch !== 'gemma' && t.name.endsWith('.ffn_norm.weight')) tensors.push({ ...base, name: t.name.replace('ffn_norm', 'post_ffw_norm') });
      }
      const c = w.config;
      const metadata: [string, GgufValue][] = [
        ['general.architecture', str(arch)],
        [`${arch}.context_length`, u32(8192)],
        [`${arch}.embedding_length`, u32(c.hiddenSize)],
        [`${arch}.block_count`, u32(c.numLayers)],
        [`${arch}.feed_forward_length`, u32(c.intermediateSize)],
        [`${arch}.attention.head_count`, u32(c.numHeads)],
        [`${arch}.attention.head_count_kv`, u32(c.numKvHeads)],
        [`${arch}.attention.key_length`, u32(c.headDim)],
        [`${arch}.attention.value_length`, u32(c.headDim)],
        [`${arch}.attention.layer_norm_rms_epsilon`, f32(1e-6)],
        [`${arch}.rope.freq_base`, f32(1e6)],
        ...meta,
      ];
      return writeGguf({ metadata, tensors });
    }

    it('gemma3: GeGLU, embedding scaling, sandwich norms, sliding window with local rope base, final soft-capping, rope scaling — all listed', async () => {
      const i = await inspect(
        await gemma('gemma3', [
          ['gemma3.attention.sliding_window', u32(512)],
          ['gemma3.rope.freq_base_swa', f32(10000)],
          ['gemma3.final_logit_softcapping', f32(30)],
          ['gemma3.rope.scaling.type', str('linear')],
          ['gemma3.rope.scaling.factor', f32(8)],
        ]),
      );
      expect(i.arch).toBe('gemma3');
      expect(i.config).toBeDefined(); // the dimensions are fine; the features are what is missing
      expect(i.recipes).toEqual([]);
      const all = i.blockers.join('\n');
      expect(all).toMatch(/GeGLU feed-forward: gemma3 uses GELU\(tanh\)-gated MLP/);
      expect(all).toMatch(/embedding scaling: gemma3 multiplies the token embedding by sqrt\(n_embd\)=16\.0000/);
      expect(all).toMatch(/post-attention \/ post-FFN RMSNorm \(sandwich norms/);
      expect(all).toMatch(/sliding-window attention: window 512, local\/global layer pattern, local rope base 10000 != global 1000000/);
      expect(all).toMatch(/final logit soft-capping: gemma3\.final_logit_softcapping=30/);
      expect(all).toMatch(/rope scaling "linear" is unsupported/);
      expect(all).toMatch(/rope scaling factor 8/);
      expect(all).not.toMatch(/unsupported tensor/); // every gemma3 tensor name is in the verified table
      const file = join(tmp.dir, 'g3.gguf');
      await writeFile(file, await gemma('gemma3', []));
      const e = await convertGguf(file, join(tmp.dir, 'g3-out')).catch((x: unknown) => x);
      expect(e).toBeInstanceOf(GgufUnsupportedError);
      expect((e as Error).message).toMatch(/GGUF gemma3: cannot convert, 3 unsupported item\(s\)/); // GeGLU, embedding scaling, sandwich norms
    });

    it('gemma2 (always sliding window + attention soft-capping) and gemma (GeGLU + embedding scaling only)', async () => {
      const g2 = (await inspect(await gemma('gemma2', []))).blockers.join('\n');
      expect(g2).toMatch(/sliding-window attention: window default 4096/);
      expect(g2).toMatch(/attention logit soft-capping \(tanh cap\) is always on in gemma2/);
      expect(g2).toMatch(/sandwich norms/);
      const g1 = (await inspect(await gemma('gemma', []))).blockers;
      expect(g1.length).toBe(2);
      expect(g1.join('\n')).toMatch(/GeGLU/);
      expect(g1.join('\n')).toMatch(/embedding scaling/);
    });

    it('gemma3 27B-style query scaling 1/sqrt(n_embd/n_head) is reported when it differs from 1/sqrt(head_dim)', async () => {
      const meta: [string, GgufValue][] = [
        ['general.architecture', str('gemma3')],
        ['gemma3.embedding_length', u32(64)],
        ['gemma3.block_count', u32(62)],
        ['gemma3.feed_forward_length', u32(128)],
        ['gemma3.attention.head_count', u32(4)],
        ['gemma3.attention.key_length', u32(32)],
        ['gemma3.attention.layer_norm_rms_epsilon', f32(1e-6)],
      ];
      const img = writeGguf({ metadata: meta, tensors: [{ name: 'token_embd.weight', type: GgmlType.F32, shape: [96, 64], data: new Uint8Array(96 * 64 * 4) }] });
      expect((await inspect(img)).blockers.join('\n')).toMatch(/query scaling 1\/sqrt\(n_embd\/n_head\)=1\/sqrt\(16\) for the 27B variant, engine uses 1\/sqrt\(32\)/);
    });
  });

  it('unknown architectures name what is supported', async () => {
    const i = await inspect(writeGguf({ metadata: [['general.architecture', str('mamba2')]], tensors: [] }));
    expect(i.blockers[0]).toMatch(
      /unsupported architecture mamba2 \(supported: llama, qwen2, qwen3, qwen2moe, qwen3moe, qwen3next; recognised but not runnable: gemma, gemma2, gemma3\)/,
    );
  });
});
