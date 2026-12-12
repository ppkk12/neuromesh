/**
 * Qwen3.5 / Qwen3.8 tokenizer (248K vocab, huihui-ai/Huihui-Qwen3.8-27B-abliterated) vs HuggingFace.
 * The pre-tokenizer regex differs from Qwen3 ([\p{L}\p{M}]+ words, single-digit \p{N}), NFC normalizer.
 * tokenizer.json: models/qwen3.8-27b-tokenizer/ (NEUROMESH_QWEN35_TOKENIZER overrides);
 * fixture: tools/gen_tokenizer_fixture.py models/qwen3.8-27b-tokenizer tests/fixtures/qwen35_tokenizer_cases.json ...
 */
import { describe, it, expect } from 'vitest';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { BpeTokenizer } from '../../src/tokenizer/bpe.js';
import { renderChat, type ChatMessage } from '../../src/tokenizer/chat.js';

const tokPath = process.env.NEUROMESH_QWEN35_TOKENIZER ?? join(__dirname, '..', '..', 'models', 'qwen3.8-27b-tokenizer', 'tokenizer.json');
const fixturePath = join(__dirname, '..', 'fixtures', 'qwen35_tokenizer_cases.json');
const have = existsSync(tokPath);
if (!have && process.env.NEUROMESH_REQUIRE_REAL === '1') throw new Error(`Qwen3.8 tokenizer.json not found at ${tokPath}`);
if (!have) console.warn(`[tokenizer-qwen35] SKIPPED: ${tokPath} not found (set NEUROMESH_QWEN35_TOKENIZER)`);

interface Fixture {
  vocab_size: number;
  cases: { text: string; ids: number[]; decoded: string; ids_nosplit?: number[] }[];
  chat_cases: {
    messages: ChatMessage[];
    options: { addGenerationPrompt: boolean; enableThinking: boolean | null };
    rendered?: string;
    ids?: number[];
    error?: string;
  }[];
}

describe.skipIf(!have)('Qwen3.8 (qwen3_5) tokenizer vs HuggingFace', () => {
  const tk = have ? BpeTokenizer.fromJSON(JSON.parse(readFileSync(tokPath, 'utf8'))) : (null as never);
  const fx: Fixture = JSON.parse(readFileSync(fixturePath, 'utf8'));

  it('vocabulary: 248K entries, ChatML specials', () => {
    expect(tk.vocabSize).toBe(fx.vocab_size);
    expect(tk.vocabSize).toBeGreaterThan(248_000);
    expect(tk.tokenToId('<|im_start|>')).toBe(248045);
    expect(tk.tokenToId('<|im_end|>')).toBe(248046);
    expect(tk.tokenToId('<|endoftext|>')).toBe(248044);
  });

  it('every encode case matches HF ids exactly (incl. split_special_tokens) and decode matches', () => {
    const bad: string[] = [];
    for (const c of fx.cases) {
      const got = tk.encode(c.text);
      if (got.length !== c.ids.length || got.some((v, i) => v !== c.ids[i])) bad.push(JSON.stringify(c.text.slice(0, 60)));
      if (c.ids_nosplit) expect(tk.encode(c.text, { allowSpecial: false }), JSON.stringify(c.text)).toEqual(c.ids_nosplit);
      expect(tk.decode(c.ids), JSON.stringify(c.text)).toBe(c.decoded);
    }
    expect(bad).toEqual([]);
    expect(fx.cases.length).toBeGreaterThanOrEqual(80);
  });

  it('chat template (qwen3_5 flavour) matches apply_chat_template; HF-rejected conversations are rejected', () => {
    let n = 0;
    for (const c of fx.chat_cases) {
      const opts: { addGenerationPrompt: boolean; enableThinking?: boolean; template: 'qwen3_5' } = { addGenerationPrompt: c.options.addGenerationPrompt, template: 'qwen3_5' };
      if (c.options.enableThinking !== null) opts.enableThinking = c.options.enableThinking;
      if (c.error) {
        expect(() => renderChat(c.messages, opts), JSON.stringify(c.messages)).toThrow();
        continue;
      }
      const r = renderChat(c.messages, opts);
      expect(r, JSON.stringify(c.messages)).toBe(c.rendered);
      expect(tk.encode(r)).toEqual(c.ids);
      n++;
    }
    expect(n).toBeGreaterThanOrEqual(40);
  });
});
