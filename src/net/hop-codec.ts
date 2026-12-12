import type { ActCodec } from '../protocol/activation.js';

/**
 * Activation codec per hop. A hop's codec is chosen by the stage that produces it (ASSIGN.codec = the stage's output
 * codec); the origin chooses the codec of its own output into the first remote stage.
 *
 *  - an explicit `codec` option forces every hop (the return hop too, unless `returnCodec` overrides it; f32 forces f32).
 *  - default, classic residual stream: q8o between stages, f16 into the origin (see CLAUDE.md).
 *  - default, hyper-connection models (Qwen4 35B-A3B): f32 between stages — f16 at any boundary before the last
 *    remote stage flipped near-tied MoE routing (measured, tools/diag-codec.ts --mixed on L4: 63/64 greedy tokens,
 *    min logits cos 0.970-0.997) — but the LAST hop (remote -> origin tail) is f16: with f32 everywhere else, 64/64
 *    greedy tokens x 5 prompts identical and min cos 1.00000 (results/m6-qwen4-hops.md); 12.5% fewer bytes/token.
 */
export function hopCodec(cfg: { hyper?: unknown }, o: { toOrigin: boolean; codec?: ActCodec; returnCodec?: ActCodec }): ActCodec {
  if (o.toOrigin) {
    if (o.returnCodec) return o.returnCodec;
    return o.codec === 'f32' ? 'f32' : 'f16';
  }
  if (o.codec) return o.codec;
  return cfg.hyper ? 'f32' : 'q8o';
}
