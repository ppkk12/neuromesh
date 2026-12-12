/**
 * WGSL snippets shared by every NeuroMesh kernel.
 *
 * Binding convention (every kernel):
 *   @group(0) — static resources of one dispatch: binding 0 is a small uniform struct whose values are
 *               written once at executor create() time (shapes, strides, flags), then storage buffers.
 *   @group(1) — the per-forward "step" uniform `Step { T, pos0 }` bound with a dynamic offset. Each
 *               prefill chunk inside one submit uses its own 256-byte slot, so no parameter is ever
 *               overwritten while an earlier dispatch of the same submit still needs it.
 *
 * Weight decode helpers never use the `shader-f16` feature:
 *   f16  -> unpack2x16float (exact for every f16 incl. subnormals; checked by tests/unit/gpu-kernels)
 *   bf16 -> bitcast<f32>(bits << 16)
 *   q8_0 -> four sign-extended int8 lanes from one u32 (shift left then arithmetic shift right)
 *   q4_0 -> low / high nibbles minus 8 (GGUF order: byte j holds q[j] (low) and q[j+16] (high))
 *
 * Determinism: no atomics, every reduction is a fixed-shape tree in workgroup memory, so the same
 * input produces bit-identical output on every run.
 */

/**
 * Step = per-chunk dynamic uniform. snapBase / snapOn are used only by the DeltaNet kernels: when snapOn != 0 they
 * write the recurrent state before every token into the rollback snapshot slot (pos0 - snapBase + t), where snapBase
 * is the pos0 of the whole forward() call.
 */
export const STEP_STRUCT = /* wgsl */ `
struct Step { T: u32, pos0: u32, snapBase: u32, snapOn: u32 };
@group(1) @binding(0) var<uniform> S: Step;
`;

export const DECODE_FNS = /* wgsl */ `
fn q8x4(w: u32) -> vec4<f32> {
  let v = bitcast<vec4<i32>>(vec4<u32>(w) << vec4<u32>(24u, 16u, 8u, 0u)) >> vec4<u32>(24u);
  return vec4<f32>(v);
}
fn q4lo(w: u32) -> vec4<f32> {
  let v = (vec4<u32>(w) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(15u);
  return vec4<f32>(vec4<i32>(v) - vec4<i32>(8));
}
fn q4hi(w: u32) -> vec4<f32> {
  let v = (vec4<u32>(w) >> vec4<u32>(4u, 12u, 20u, 28u)) & vec4<u32>(15u);
  return vec4<f32>(vec4<i32>(v) - vec4<i32>(8));
}
fn f16x2(a: u32, b: u32) -> vec4<f32> {
  return vec4<f32>(unpack2x16float(a), unpack2x16float(b));
}
fn bf16x2(a: u32, b: u32) -> vec4<f32> {
  return vec4<f32>(bitcast<f32>(a << 16u), bitcast<f32>(a & 0xffff0000u), bitcast<f32>(b << 16u), bitcast<f32>(b & 0xffff0000u));
}
`;

/** Byte size of the Step uniform and the stride between its dynamic-offset slots. */
export const STEP_BYTES = 16;
export const UNIFORM_SLOT = 256;
