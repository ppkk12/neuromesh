import { homedir } from 'node:os';
import { describe, it, expect } from 'vitest';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { BpeTokenizer, translateRegex } from '../../src/tokenizer/bpe.js';
import { renderChat, type ChatMessage } from '../../src/tokenizer/chat.js';

const DEFAULT_DIR = join(
  homedir(),
  '.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca',
);
const dir = process.env.NEUROMESH_QWEN3_DIR ?? DEFAULT_DIR;
const tokPath = join(dir, 'tokenizer.json');
const fixturePath = join(__dirname, '..', 'fixtures', 'qwen3_tokenizer_cases.json');
const have = existsSync(tokPath) && existsSync(fixturePath);
if (!have && process.env.NEUROMESH_REQUIRE_REAL === '1') throw new Error(`tokenizer.json not found at ${tokPath}`);
if (!have) console.warn(`[tokenizer-qwen3] SKIPPED: ${tokPath} or ${fixturePath} not found (set NEUROMESH_QWEN3_DIR)`);

interface Fixture {
  vocab_size: number;
  cases: { text: string; ids: number[]; decoded: string; ids_nosplit?: number[] }[];
  chat_cases: {
    messages: ChatMessage[];
    options: { addGenerationPrompt: boolean; enableThinking: boolean | null };
    rendered: string;
    ids: number[];
  }[];
}

describe.skipIf(!have)('Qwen3 tokenizer vs HuggingFace', () => {
  const tk = have ? BpeTokenizer.fromJSON(JSON.parse(readFileSync(tokPath, 'utf8'))) : (null as never);
  const fx: Fixture = have ? JSON.parse(readFileSync(fixturePath, 'utf8')) : (null as never);

  it('fixture is large and diverse', () => {
    expect(fx.cases.length).toBeGreaterThanOrEqual(80);
    expect(tk.vocabSize).toBe(fx.vocab_size);
  });

  it('every encode case matches HF ids exactly', () => {
    const bad: string[] = [];
    for (const c of fx.cases) {
      const got = tk.encode(c.text);
      if (got.length !== c.ids.length || got.some((v, i) => v !== c.ids[i]))
        bad.push(JSON.stringify(c.text.slice(0, 60)));
    }
    expect(bad).toEqual([]);
  });

  it('allowSpecial:false matches HF split_special_tokens=True', () => {
    let n = 0;
    for (const c of fx.cases) {
      if (!c.ids_nosplit) continue;
      n++;
      expect(tk.encode(c.text, { allowSpecial: false }), JSON.stringify(c.text)).toEqual(c.ids_nosplit);
    }
    expect(n).toBeGreaterThan(10);
  });

  it('decode matches HF decode, and decode(encode(s)) === NFC(s)', () => {
    for (const c of fx.cases) {
      expect(tk.decode(c.ids), JSON.stringify(c.text)).toBe(c.decoded);
      expect(tk.decode(tk.encode(c.text))).toBe(c.text.normalize('NFC'));
    }
  });

  it('skipSpecial drops only special:true tokens', () => {
    const ids = tk.encode('<|im_start|>user\nhi<|im_end|><think>');
    expect(tk.decode(ids, { skipSpecial: true })).toBe('user\nhi<think>');
  });

  it('token <-> id lookups', () => {
    expect(tk.tokenToId('<|im_end|>')).toBe(151645);
    expect(tk.idToToken(151644)).toBe('<|im_start|>');
    expect(tk.tokenToId('<|endoftext|>')).toBe(151643);
    expect(tk.specialTokens.get('<|im_start|>')).toBe(151644);
    expect(tk.specialTokens.has('<think>')).toBe(false);
    expect(tk.tokenToId('definitely-not-a-token-ǂ')).toBeUndefined();
    expect(tk.idToToken(10 ** 7)).toBeUndefined();
  });

  it('stream decoder equals batch decode across UTF-8 token boundaries', () => {
    const texts = [
      'こんにちは、世界！今日は天気がいいですね。🎉👨‍👩‍👧‍👦 emoji 🇯🇵 e\u0301 한국어 日本語',
      '😀😃😄 mixed <|im_end|> text 吾輩は猫である',
    ];
    let splitSeen = false;
    for (const t of texts) {
      const ids = tk.encode(t);
      const sd = tk.createStreamDecoder();
      let s = '';
      for (const id of ids) {
        const piece = sd.push(id);
        // a token that alone is not valid UTF-8 must produce '' (held back), never U+FFFD
        if (piece === '' && !tk.decode([id]).length) continue;
        if (piece === '' || tk.decode([id]).includes('\ufffd')) splitSeen = true;
        expect(piece.includes('\ufffd')).toBe(false);
        s += piece;
      }
      s += sd.flush();
      expect(s).toBe(tk.decode(ids));
      expect(s).toBe(t.normalize('NFC'));
    }
    expect(splitSeen).toBe(true); // the test actually crossed a split code point
  });

  it('stream decoder flush emits U+FFFD for a dangling partial sequence like batch decode', () => {
    const ids = tk.encode('日本');
    const cut = ids.slice(0, -1);
    const bytesFirst = tk.decode(cut);
    const sd = tk.createStreamDecoder();
    let s = '';
    for (const id of cut) s += sd.push(id);
    s += sd.flush();
    expect(s).toBe(bytesFirst);
  });

  it('chat template matches apply_chat_template', () => {
    expect(fx.chat_cases.length).toBeGreaterThanOrEqual(40);
    for (const c of fx.chat_cases) {
      const opts: { addGenerationPrompt: boolean; enableThinking?: boolean } = {
        addGenerationPrompt: c.options.addGenerationPrompt,
      };
      if (c.options.enableThinking !== null) opts.enableThinking = c.options.enableThinking;
      const r = renderChat(c.messages, opts);
      expect(r, JSON.stringify(c.messages)).toBe(c.rendered);
      expect(tk.encode(r)).toEqual(c.ids);
    }
  });

  it('translateRegex expands (?i:) and Unicode whitespace', () => {
    const re = new RegExp(translateRegex("(?i:'s|'t)|\\s+"), 'gu');
    expect("IT'S".match(re)).toEqual(["'S"]);
    expect('\u0085'.match(re)).toEqual(['\u0085']);
    expect('\ufeff'.match(re)).toBeNull();
  });

  it('is fast and linear on long inputs', () => {
    const para =
      '吾輩は猫である。名前はまだ無い。The quick brown fox jumps over the lazy dog 1234567. def f(x): return x**2\n';
    const long = para.repeat(2000); // ~ 130k chars
    tk.encode(long); // warm
    const t0 = performance.now();
    const ids = tk.encode(long);
    const dt = (performance.now() - t0) / 1000;
    console.log(
      `[tokenizer] ${long.length} chars -> ${ids.length} tokens in ${(dt * 1000).toFixed(1)} ms = ${Math.round(ids.length / dt)} tokens/s`,
    );
    expect(tk.decode(ids)).toBe(long);
    expect(ids.length / dt).toBeGreaterThan(20000);

    // cache-cold throughput: pseudo-random unique words (xorshift), so the per-word cache cannot help much
    let x = 123456789;
    const rnd = () => ((x ^= x << 13), (x ^= x >>> 17), (x ^= x << 5), (x >>> 0));
    const alpha = 'abcdefghijklmnopqrstuvwxyzáéíóúñ日本語中文字';
    const words: string[] = [];
    for (let i = 0; i < 40000; i++) {
      let w = '';
      for (let k = 3 + (rnd() % 8); k > 0; k--) w += alpha[rnd() % alpha.length];
      words.push(w);
    }
    const rand = words.join(' ');
    const t2 = performance.now();
    const rids = tk.encode(rand);
    const dtr = (performance.now() - t2) / 1000;
    console.log(
      `[tokenizer] cache-cold random words: ${rand.length} chars -> ${rids.length} tokens in ${(dtr * 1000).toFixed(1)} ms = ${Math.round(rids.length / dtr)} tokens/s`,
    );
    expect(tk.decode(rids)).toBe(rand);
    expect(rids.length / dtr).toBeGreaterThan(20000);

    // pathological single 100k-char word (no whitespace): must not be quadratic
    const word = 'ab'.repeat(50000);
    const t1 = performance.now();
    const w = tk.encode(word);
    const dtw = performance.now() - t1;
    console.log(`[tokenizer] 100k-char single word -> ${w.length} tokens in ${dtw.toFixed(1)} ms`);
    expect(tk.decode(w)).toBe(word);
    expect(dtw).toBeLessThan(3000);
  });
});
