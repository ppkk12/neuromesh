import { describe, it, expect } from 'vitest';
import { BpeTokenizer } from '../../src/tokenizer/bpe.js';
import { renderChat } from '../../src/tokenizer/chat.js';

/** Tiny hand-built byte-level BPE: exercises merges (string and array form), added tokens, lstrip/rstrip. */
function tiny(mergeAsArrays: boolean) {
  const b2u = (b: number) => String.fromCharCode(b >= 0x21 && b <= 0x7e ? b : 0x100 + b); // only for ASCII used here
  const vocab: Record<string, number> = {};
  let n = 0;
  for (const ch of 'abcdefgh') vocab[ch] = n++;
  vocab[b2u(0x20)] = n++; // 'Ġ' for space is 0x120 under the real table; irrelevant: tests use letters only
  for (const m of ['ab', 'cd', 'abcd', 'abc']) vocab[m] = n++;
  const pairs: [string, string][] = [['a', 'b'], ['c', 'd'], ['ab', 'cd'], ['ab', 'c']];
  const merges = pairs.map((p) => (mergeAsArrays ? p : `${p[0]} ${p[1]}`));
  return {
    model: { type: 'BPE', vocab, merges },
    added_tokens: [
      { id: 100, content: '<s>', special: true, lstrip: false, rstrip: false, single_word: false, normalized: false },
      { id: 101, content: '<l>', special: true, lstrip: true, rstrip: true, single_word: false, normalized: false },
      { id: 102, content: '<n>', special: false, lstrip: false, rstrip: false, single_word: false, normalized: false },
    ],
    normalizer: null,
    pre_tokenizer: { type: 'ByteLevel', add_prefix_space: false, use_regex: true },
    post_processor: null,
  };
}

describe('BpeTokenizer (synthetic vocab)', () => {
  for (const arr of [false, true]) {
    it(`applies merges by rank (${arr ? 'array' : 'string'} merge format)`, () => {
      const t = BpeTokenizer.fromJSON(tiny(arr));
      expect(t.encode('abcd')).toEqual([t.tokenToId('abcd')]);
      expect(t.encode('abc')).toEqual([t.tokenToId('abc')]);
      expect(t.encode('abd')).toEqual([t.tokenToId('ab'), t.tokenToId('d')]);
      expect(t.decode(t.encode('abcdabc'))).toBe('abcdabc');
    });
  }

  it('splits added tokens, honours allowSpecial and lstrip/rstrip', () => {
    const t = BpeTokenizer.fromJSON(tiny(false));
    expect(t.encode('a<s>b')).toEqual([t.tokenToId('a'), 100, t.tokenToId('b')]);
    expect(t.encode('a<s>', { allowSpecial: false })).not.toContain(100);
    expect(t.encode('a<n>', { allowSpecial: false })).toContain(102);
    // lstrip eats whitespace on the left, rstrip on the right
    expect(t.encode('a  <l>  b')).toEqual([t.tokenToId('a'), 101, t.tokenToId('b')]);
    expect(t.decode([t.tokenToId('a')!, 100, 102], { skipSpecial: true })).toBe('a<n>');
  });

  it('unknown ids are ignored by decode, empty text encodes to []', () => {
    const t = BpeTokenizer.fromJSON(tiny(false));
    expect(t.encode('')).toEqual([]);
    expect(t.decode([9999])).toBe('');
    expect(t.vocabSize).toBe(103);
  });
});

describe('renderChat', () => {
  it('basic ChatML', () => {
    expect(renderChat([{ role: 'user', content: 'hi' }], { addGenerationPrompt: true })).toBe(
      '<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n',
    );
    expect(renderChat([{ role: 'user', content: 'hi' }], { addGenerationPrompt: true, enableThinking: false })).toBe(
      '<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
    );
  });
});
