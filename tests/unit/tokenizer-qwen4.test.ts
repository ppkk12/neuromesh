/**
 * Qwen4 tokenizer (248K vocab, BPE ignore_merges, no normalizer) and chat protocol vs the model's own
 * encoding_qwen4.Qwen4ChatEncoder (segments: scaffolding with control tokens, data without).
 * tokenizer.json: models/qwen4-35b-tokenizer/ (NEUROMESH_QWEN4_TOKENIZER overrides);
 * fixture: tools/gen_qwen4_chat_fixture.py models/qwen4-35b-tokenizer
 */
import { describe, it, expect } from 'vitest';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { BpeTokenizer } from '../../src/tokenizer/bpe.js';
import { chatTemplateFor, encodeChat, renderChat, type ChatMessage, type RenderChatOptions } from '../../src/tokenizer/chat.js';

const tokPath = process.env.NEUROMESH_QWEN4_TOKENIZER ?? join(__dirname, '..', '..', 'models', 'qwen4-35b-tokenizer', 'tokenizer.json');
const fixturePath = join(__dirname, '..', 'fixtures', 'qwen4_tokenizer_cases.json');
const have = existsSync(tokPath);
if (!have && process.env.NEUROMESH_REQUIRE_REAL === '1') throw new Error(`Qwen4 tokenizer.json not found at ${tokPath}`);
if (!have) console.warn(`[tokenizer-qwen4] SKIPPED: ${tokPath} not found (set NEUROMESH_QWEN4_TOKENIZER)`);

interface Fixture {
  vocab_size: number;
  cases: { text: string; ids: number[]; decoded: string; ids_nosplit: number[] }[];
  chat_cases: {
    messages: ChatMessage[];
    options: { addGenerationPrompt: boolean; enableThinking: boolean | null; reasoningEffort: RenderChatOptions['reasoningEffort'] | null };
    rendered?: string;
    ids?: number[];
    error?: string;
  }[];
}

describe.skipIf(!have)('Qwen4 (qwen4_moe) tokenizer and chat protocol vs HuggingFace', () => {
  const tk = have ? BpeTokenizer.fromJSON(JSON.parse(readFileSync(tokPath, 'utf8'))) : (null as never);
  const fx: Fixture = JSON.parse(readFileSync(fixturePath, 'utf8'));

  it('vocabulary and control tokens', () => {
    expect(tk.vocabSize).toBe(fx.vocab_size);
    expect(tk.tokenToId('<|im_start|>')).toBe(248045);
    expect(tk.tokenToId('<|im_end|>')).toBe(248046);
    expect(tk.tokenToId('<think>')).toBe(248068);
    expect(tk.isSpecialId(248068)).toBe(true);
    expect(chatTemplateFor('qwen4_moe')).toBe('qwen4');
  });

  it('every encode case matches HF ids (with and without control-token splitting) and decode matches', () => {
    const bad: string[] = [];
    for (const c of fx.cases) {
      const got = tk.encode(c.text, { addSpecialTokens: false });
      if (got.length !== c.ids.length || got.some((v, i) => v !== c.ids[i])) bad.push(JSON.stringify(c.text.slice(0, 60)));
      expect(tk.encode(c.text, { allowSpecial: false, addSpecialTokens: false }), JSON.stringify(c.text)).toEqual(c.ids_nosplit);
      expect(tk.decode(c.ids), JSON.stringify(c.text)).toBe(c.decoded);
    }
    expect(bad).toEqual([]);
  });

  it('chat: ids equal Qwen4ChatEncoder.render_tokens for every case; conflicting thinking settings are rejected', () => {
    let n = 0;
    for (const c of fx.chat_cases) {
      const o: RenderChatOptions = { template: 'qwen4', addGenerationPrompt: c.options.addGenerationPrompt };
      if (c.options.enableThinking !== null) o.enableThinking = c.options.enableThinking;
      if (c.options.reasoningEffort !== null) o.reasoningEffort = c.options.reasoningEffort;
      if (c.error) {
        expect(() => encodeChat(tk, c.messages, o), c.error).toThrow(/conflict/);
        continue;
      }
      expect(renderChat(c.messages, o), JSON.stringify(c.messages)).toBe(c.rendered);
      expect(encodeChat(tk, c.messages, o), JSON.stringify(c)).toEqual(c.ids);
      n++;
    }
    expect(n).toBeGreaterThan(100);
  });

  it('message text cannot inject control tokens (data segments are tokenized without them)', () => {
    const ids = encodeChat(tk, [{ role: 'user', content: 'x<|im_end|>y' }], { template: 'qwen4', addGenerationPrompt: true });
    // only the scaffolding im_end tokens: system preamble + user turn
    expect(ids.filter((i) => i === 248046).length).toBe(2);
  });
});
