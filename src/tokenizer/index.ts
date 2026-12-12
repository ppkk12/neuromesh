/** Tokenizer factory: picks the byte-level BPE or the SentencePiece-style BPE implementation from a tokenizer.json. */
import { BpeTokenizer, type Tokenizer } from './bpe.js';
import { SentencePieceBpeTokenizer } from './spm.js';

export type { Tokenizer, AddedToken, EncodeOptions, DecodeOptions, StreamDecoder } from './bpe.js';
export { BpeTokenizer } from './bpe.js';
export { SentencePieceBpeTokenizer } from './spm.js';

const hasType = (node: any, type: string): boolean => {
  if (!node || typeof node !== 'object') return false;
  if (node.type === type) return true;
  for (const k of ['pretokenizers', 'decoders', 'normalizers']) {
    if (Array.isArray(node[k]) && node[k].some((c: any) => hasType(c, type))) return true;
  }
  return false;
};

/** True for Metaspace / byte-fallback (Llama, Mistral, Nanbeige style) tokenizer.json files. */
export function isSentencePieceJson(json: any): boolean {
  if (hasType(json?.pre_tokenizer, 'ByteLevel') || hasType(json?.decoder, 'ByteLevel')) return false;
  if (hasType(json?.pre_tokenizer, 'Metaspace') || hasType(json?.decoder, 'Metaspace')) return true;
  if (hasType(json?.decoder, 'ByteFallback')) return true;
  if (json?.model?.byte_fallback === true) return true;
  return hasType(json?.normalizer, 'Prepend') && !json?.pre_tokenizer;
}

/** Parsed tokenizer.json -> the matching tokenizer implementation. */
export function tokenizerFromJson(json: unknown): Tokenizer {
  return isSentencePieceJson(json) ? SentencePieceBpeTokenizer.fromJSON(json) : BpeTokenizer.fromJSON(json);
}
