/**
 * Token embedding lookup. Always runs on the asking device (Split-Privacy: token ids never leave
 * Node 0) and always on the CPU — it is O(hidden) per token and keeps every backend's
 * layer-0 input bit-identical.
 */
import { TensorNames } from '../model/config.js';
import { decodeRowInto, rowBytes } from '../model/quant.js';
import { getTensor, type ModelWeights } from '../model/weights.js';

/** Layer-0 input [tokens.length, residualWidth]: with hyper-connections every copy starts as the embedding. */
export function embedTokens(w: ModelWeights, tokens: ArrayLike<number>): Float32Array {
  const t = getTensor(w, TensorNames.embed);
  const [vocab, H] = t.shape;
  const c = w.config.hyper?.count ?? 1;
  const out = new Float32Array(tokens.length * H * c);
  const rb = rowBytes(t.dtype, H);
  for (let i = 0; i < tokens.length; i++) {
    const id = tokens[i];
    if (!Number.isInteger(id) || id < 0 || id >= vocab) throw new Error(`token id ${id} out of range`);
    decodeRowInto(t.data, t.dtype, H, id * rb, out, i * H * c);
    for (let s = 1; s < c; s++) out.copyWithin((i * c + s) * H, i * c * H, (i * c + 1) * H);
  }
  return out;
}
