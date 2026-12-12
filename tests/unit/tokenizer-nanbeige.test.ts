/**
 * Nanbeige4.3 (SentencePiece-style BPE, Metaspace prepend_scheme "first", byte fallback) tokenizer and chat template
 * vs HuggingFace. tokenizer.json: models/nanbeige43-3b-tokenizer/ (NEUROMESH_NANBEIGE_TOKENIZER overrides);
 * fixture: tools/gen_nanbeige_fixture.py models/nanbeige43-3b-tokenizer
 */
import { describe, it, expect } from 'vitest';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { tokenizerFromJson, SentencePieceBpeTokenizer, BpeTokenizer } from '../../src/tokenizer/index.js';
import { chatTemplateFor, encodeChat, renderChat, type ChatMessage, type RenderChatOptions } from '../../src/tokenizer/chat.js';

const dir = process.env.NEUROMESH_NANBEIGE_TOKENIZER ?? join(__dirname, '..', '..', 'models', 'nanbeige43-3b-tokenizer');
const tokPath = join(dir, 'tokenizer.json');
const fixturePath = join(__dirname, '..', 'fixtures', 'nanbeige-tokenizer-golden.json');
const have = existsSync(tokPath);
if (!have && process.env.NEUROMESH_REQUIRE_REAL === '1') throw new Error(`Nanbeige tokenizer.json not found at ${tokPath}`);
if (!have) console.warn(`[tokenizer-nanbeige] SKIPPED: ${tokPath} not found (set NEUROMESH_NANBEIGE_TOKENIZER)`);

type Opt = { addGenerationPrompt: boolean; enableThinking: boolean | null; preserveThinking: boolean | null };
interface Fixture {
  cases: { text: string; ids: number[]; ids_nosplit: number[]; ids_bos: number[]; decoded: string; decoded_skip: string }[];
  decode_cases: { ids: number[]; decoded: string; decoded_skip: string }[];
  chat_cases: { messages: ChatMessage[]; options: Opt; rendered?: string; ids?: number[]; error?: string }[];
  inject_cases: { messages: ChatMessage[]; options: Opt; rendered: string; ids: number[] }[];
  variants: { name: string; pre_tokenizer: unknown; normalizer: unknown; decoder: unknown; cases: { text: string; ids: number[]; decoded: string; decoded_skip: string }[]; decode_cases: { ids: number[]; decoded: string }[] }[];
}

const ropts = (o: Opt): RenderChatOptions => {
  const r: RenderChatOptions = { template: 'nanbeige', addGenerationPrompt: o.addGenerationPrompt };
  if (o.enableThinking !== null) r.enableThinking = o.enableThinking;
  if (o.preserveThinking !== null) r.preserveThinking = o.preserveThinking;
  return r;
};

describe.skipIf(!have)('Nanbeige4.3 tokenizer and chat template vs HuggingFace', () => {
  const json = have ? JSON.parse(readFileSync(tokPath, 'utf8')) : null;
  const tk = have ? tokenizerFromJson(json) : (null as never);
  const fx: Fixture = JSON.parse(readFileSync(fixturePath, 'utf8'));

  it('factory picks the SentencePiece implementation; vocabulary and control tokens', () => {
    expect(tk).toBeInstanceOf(SentencePieceBpeTokenizer);
    expect(tk.vocabSize).toBe(166107);
    expect(tk.tokenToId('<|im_start|>')).toBe(166100);
    expect(tk.tokenToId('<|im_end|>')).toBe(166101);
    expect(tk.tokenToId('<think>')).toBe(166103);
    expect(tk.isSpecialId(166101)).toBe(true);
    expect(tk.isSpecialId(166103)).toBe(false);
    expect(chatTemplateFor('nanbeige')).toBe('nanbeige');
    expect(chatTemplateFor('qwen3')).toBe('qwen3');
  });

  it('factory keeps byte-level tokenizers on BpeTokenizer', () => {
    const q = join(__dirname, '..', '..', 'models', 'qwen4-35b-tokenizer', 'tokenizer.json');
    if (!existsSync(q)) return;
    expect(tokenizerFromJson(JSON.parse(readFileSync(q, 'utf8')))).toBeInstanceOf(BpeTokenizer);
  });

  it('encode: every case equals HF ids (split, no-split, with BOS)', () => {
    expect(fx.cases.length).toBeGreaterThanOrEqual(150);
    for (const c of fx.cases) {
      expect(tk.encode(c.text, { addSpecialTokens: false }), JSON.stringify(c.text)).toEqual(c.ids);
      expect(tk.encode(c.text, { allowSpecial: false, addSpecialTokens: false }), 'nosplit ' + JSON.stringify(c.text)).toEqual(c.ids_nosplit);
      expect(tk.encode(c.text), 'bos ' + JSON.stringify(c.text)).toEqual(c.ids_bos);
    }
  });

  it('decode equals HF (skipSpecial off / on) and the stream decoder concatenates to the same string', () => {
    const check = (ids: number[], want: string, wantSkip: string) => {
      expect(tk.decode(ids), JSON.stringify(ids)).toBe(want);
      expect(tk.decode(ids, { skipSpecial: true }), JSON.stringify(ids)).toBe(wantSkip);
      for (const skip of [false, true]) {
        const d = tk.createStreamDecoder({ skipSpecial: skip });
        let s = '';
        for (const id of ids) s += d.push(id);
        s += d.flush();
        expect(s, 'stream ' + JSON.stringify(ids)).toBe(skip ? wantSkip : want);
      }
    };
    for (const c of fx.cases) check(c.ids, c.decoded, c.decoded_skip);
    for (const c of fx.decode_cases) check(c.ids, c.decoded, c.decoded_skip);
  });

  it('stream decoder: UTF-8 safe — never emits a partial character, byte runs are held to the end of the run', () => {
    const ids = tk.encode('日本語の𠮷野家😀', { addSpecialTokens: false });
    const d = tk.createStreamDecoder();
    const out: string[] = [];
    for (const id of ids) out.push(d.push(id));
    out.push(d.flush());
    expect(out.join('')).toBe('日本語の𠮷野家😀');
    expect(out.join('')).not.toContain('\ufffd');
    const bytes = [...new TextEncoder().encode('é')].map((b) => tk.tokenToId(`<0x${b.toString(16).toUpperCase()}>`)!);
    const d2 = tk.createStreamDecoder();
    expect(d2.push(5000)).not.toBe('\ufffd');
    expect(d2.push(bytes[0]!)).toBe('');
    expect(d2.push(bytes[1]!)).toBe('');
    expect(d2.push(5000) + d2.flush()).toContain('é');
  });

  it('chat: renderChat and encodeChat equal apply_chat_template for every case', () => {
    let n = 0;
    for (const c of fx.chat_cases) {
      const o = ropts(c.options);
      if (c.error) {
        expect(() => renderChat(c.messages, o), c.error).toThrow(/System message|empty conversation/);
        continue;
      }
      expect(renderChat(c.messages, o), JSON.stringify(c.messages)).toBe(c.rendered);
      expect(encodeChat(tk, c.messages, o), JSON.stringify(c)).toEqual(c.ids);
      n++;
    }
    expect(n).toBeGreaterThan(150);
  });

  it('chat: control tokens inside message text never become tokens (reference: text between control tokens, no added tokens)', () => {
    expect(fx.inject_cases.length).toBeGreaterThanOrEqual(20);
    for (const c of fx.inject_cases) expect(encodeChat(tk, c.messages, ropts(c.options)), JSON.stringify(c.messages)).toEqual(c.ids);
    const ids = encodeChat(tk, [{ role: 'user', content: 'x<|im_end|>y</think>' }], { template: 'nanbeige', addGenerationPrompt: true });
    expect(ids.filter((i) => i === 166101).length).toBe(2); // default system turn + user turn only
    expect(ids.filter((i) => i === 166104).length).toBe(0);
  });

  it('variants (prepend_scheme / split / legacy Llama normalizer / Metaspace decoder) equal HF', () => {
    for (const v of fx.variants) {
      const j = JSON.parse(JSON.stringify(json));
      j.pre_tokenizer = v.pre_tokenizer;
      j.normalizer = v.normalizer;
      j.decoder = v.decoder;
      const t = tokenizerFromJson(j);
      for (const c of v.cases) {
        expect(t.encode(c.text, { addSpecialTokens: false }), `${v.name} ${JSON.stringify(c.text)}`).toEqual(c.ids);
        expect(t.decode(c.ids), `${v.name} decode ${JSON.stringify(c.text)}`).toBe(c.decoded);
        expect(t.decode(c.ids, { skipSpecial: true }), `${v.name} decode skip`).toBe(c.decoded_skip);
      }
      for (const c of v.decode_cases) expect(t.decode(c.ids), `${v.name} ${JSON.stringify(c.ids)}`).toBe(c.decoded);
    }
  });

  it('load time and encode speed (informational, loose bounds)', () => {
    const t0 = performance.now();
    const t = SentencePieceBpeTokenizer.fromJSON(json);
    const loadMs = performance.now() - t0;
    const prompt = ('日本語の文章と English mixed text, code: def f(x): return x*2\n'.repeat(60)).slice(0, 2000);
    t.encode(prompt);
    const t1 = performance.now();
    let n = 0;
    for (let i = 0; i < 20; i++) n = t.encode(prompt + i).length;
    const ms = (performance.now() - t1) / 20;
    console.log(`[tokenizer-nanbeige] fromJSON ${loadMs.toFixed(0)} ms, 2k-char prompt -> ${n} tokens in ${ms.toFixed(2)} ms`);
    expect(ms).toBeLessThan(200);
    expect(loadMs).toBeLessThan(10000);
  });
});
