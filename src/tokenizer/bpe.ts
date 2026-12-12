/**
 * Dependency-free byte-level BPE tokenizer (HF `tokenizer.json`, Qwen2/Qwen3, GPT-2, Llama-3 style).
 *
 * Pipeline (matches HuggingFace `tokenizers` exactly for the supported subset):
 *  1. added_tokens are split out of the raw text first (leftmost, longest wins; lstrip / rstrip /
 *     single_word honoured). With `allowSpecial:false` tokens flagged `special:true` are NOT split out
 *     (their text is tokenized as ordinary text, like HF `split_special_tokens=True`); non-special
 *     added tokens such as `<think>` are always split out, like HF.
 *  2. normalizer (NFC / NFD / NFKC / NFKD / Lowercase / Sequence) is applied per remaining text segment.
 *  3. pre_tokenizer: Sequence[Split(regex, Isolated|Removed), ByteLevel] or a bare ByteLevel (GPT-2 regex
 *     when use_regex). The regex is read from the JSON and translated to a JS `u` regex:
 *       - `(?i:...)` inline case-insensitive groups are expanded into explicit `[xX]` alternatives,
 *       - `\s` / `\S` are rewritten to Rust's Unicode White_Space set (JS `\s` differs on U+0085 / U+FEFF).
 *  4. each pre-token is UTF-8 encoded, bytes mapped with the GPT-2 bytes_to_unicode table, then BPE merged.
 *     The merge loop uses a doubly linked list + binary heap keyed by (rank, position): O(n log n), no
 *     quadratic blowup on very long "words". Results are cached per pre-token (bounded Map).
 *  5. post_processor TemplateProcessing (e.g. Llama-3 BOS) is applied when `addSpecialTokens` (default true,
 *     as in HF `encode`). ByteLevel / absent post-processors add nothing.
 *
 * Decoding concatenates token BYTES (byte-level inverse mapping; added tokens contribute their UTF-8 text)
 * and UTF-8 decodes the whole thing once (invalid sequences -> U+FFFD, same as HF). The stream decoder keeps
 * incomplete trailing UTF-8 sequences until the next token completes them.
 *
 * Pure JS: no node: imports, works in the browser.
 */

export interface AddedToken {
  id: number;
  content: string;
  special: boolean;
  lstrip: boolean;
  rstrip: boolean;
  singleWord: boolean;
  normalized: boolean;
}

export interface EncodeOptions {
  /** Split out tokens flagged special (e.g. `<|im_start|>`). Default true. */
  allowSpecial?: boolean;
  /** Apply post-processor templates (BOS/EOS for Llama-3 style). Default true; no-op for Qwen. */
  addSpecialTokens?: boolean;
}

export interface DecodeOptions {
  skipSpecial?: boolean;
}

export interface StreamDecoder {
  push(id: number): string;
  flush(): string;
}

/** The tokenizer surface shared by BpeTokenizer (byte-level) and SentencePieceBpeTokenizer (Metaspace / byte fallback). */
export interface Tokenizer {
  readonly vocabSize: number;
  readonly specialTokens: ReadonlyMap<string, number>;
  readonly addedTokens: readonly AddedToken[];
  tokenToId(tok: string): number | undefined;
  idToToken(id: number): string | undefined;
  isSpecialId(id: number): boolean;
  encode(text: string, opts?: EncodeOptions): number[];
  decode(ids: number[], opts?: DecodeOptions): string;
  createStreamDecoder(opts?: DecodeOptions): StreamDecoder;
  /** SentencePiece only: encode scaffold/data segments as one text (see chat.ts). */
  encodeSegments?(segs: readonly { text: string; allowSpecial: boolean }[], opts?: { addSpecialTokens?: boolean }): number[];
}

// ---------------------------------------------------------------- byte <-> unicode (GPT-2)

const BYTE_TO_CHAR: string[] = new Array(256);
const CHAR_TO_BYTE = new Int16Array(0x180).fill(-1);
(function initByteTables() {
  const bs: number[] = [];
  for (let b = 0x21; b <= 0x7e; b++) bs.push(b);
  for (let b = 0xa1; b <= 0xac; b++) bs.push(b);
  for (let b = 0xae; b <= 0xff; b++) bs.push(b);
  const present = new Set(bs);
  let n = 0;
  for (let b = 0; b < 256; b++) {
    const cp = present.has(b) ? b : 256 + n++;
    BYTE_TO_CHAR[b] = String.fromCharCode(cp);
    CHAR_TO_BYTE[cp] = b;
  }
})();

const UTF8_ENC = new TextEncoder();

function bytesToMapped(bytes: Uint8Array): string {
  let s = '';
  for (let i = 0; i < bytes.length; i++) s += BYTE_TO_CHAR[bytes[i]!];
  return s;
}

// ---------------------------------------------------------------- regex translation

/** Rust `\s` == Unicode White_Space. JS `\s` differs (has U+FEFF, lacks U+0085). */
const WS_CLASS_BODY = '\\t-\\r \\u0085\\u00a0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000';

/**
 * Translate a Rust-regex (HF `tokenizers` / onig) pattern into an equivalent JS `u`-mode pattern.
 * Handles `(?i:...)` / `(?-i:...)` groups, `\s`, `\S`. Everything else is passed through.
 */
export function translateRegex(src: string): string {
  let out = '';
  let inClass = false;
  const ciStack: boolean[] = [];
  let ci = false;
  const n = src.length;
  let i = 0;
  while (i < n) {
    const c = src[i]!;
    if (c === '\\') {
      const d = src[i + 1];
      if (d === undefined) throw new Error('tokenizer regex: dangling backslash');
      if (d === 's') {
        out += inClass ? WS_CLASS_BODY : `[${WS_CLASS_BODY}]`;
        i += 2;
      } else if (d === 'S') {
        out += inClass ? '\\S' : `[^${WS_CLASS_BODY}]`;
        i += 2;
      } else if ((d === 'p' || d === 'P') && src[i + 2] === '{') {
        const end = src.indexOf('}', i + 3);
        if (end < 0) throw new Error('tokenizer regex: unterminated \\p{');
        out += src.slice(i, end + 1);
        i = end + 1;
      } else {
        out += c + d;
        i += 2;
      }
      continue;
    }
    if (inClass) {
      if (c === ']') inClass = false;
      if (ci && /[a-zA-Z]/.test(c) && src[i + 1] !== '-' && src[i - 1] !== '-') {
        out += c.toLowerCase() + c.toUpperCase();
      } else out += c;
      i++;
      continue;
    }
    if (c === '[') {
      inClass = true;
      out += c;
      i++;
      if (src[i] === '^') {
        out += '^';
        i++;
      }
      if (src[i] === ']') {
        out += '\\]';
        i++;
      }
      continue;
    }
    if (c === '(') {
      ciStack.push(ci);
      if (src.startsWith('(?i:', i)) {
        ci = true;
        out += '(?:';
        i += 4;
      } else if (src.startsWith('(?-i:', i)) {
        ci = false;
        out += '(?:';
        i += 5;
      } else {
        out += c;
        i++;
      }
      continue;
    }
    if (c === ')') {
      ci = ciStack.pop() ?? false;
      out += c;
      i++;
      continue;
    }
    if (ci && /[a-zA-Z]/.test(c)) {
      out += `[${c.toLowerCase()}${c.toUpperCase()}]`;
      i++;
      continue;
    }
    out += c;
    i++;
  }
  return out;
}

const GPT2_PATTERN = "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+";

function escapeRegex(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\\/-]/g, '\\$&');
}

// ---------------------------------------------------------------- pre-tokenizer / normalizer plan

type SplitStep = { kind: 'split'; re: RegExp; behavior: 'Isolated' | 'Removed'; invert: boolean };
type ByteLevelStep = { kind: 'bytelevel'; addPrefixSpace: boolean; re: RegExp | null };
type PreStep = SplitStep | ByteLevelStep;
type NormStep = (s: string) => string;

function buildNormalizer(spec: any): NormStep[] {
  if (!spec) return [];
  switch (spec.type) {
    case 'Sequence':
      return (spec.normalizers as any[]).flatMap(buildNormalizer);
    case 'NFC':
      return [(s) => s.normalize('NFC')];
    case 'NFD':
      return [(s) => s.normalize('NFD')];
    case 'NFKC':
      return [(s) => s.normalize('NFKC')];
    case 'NFKD':
      return [(s) => s.normalize('NFKD')];
    case 'Lowercase':
      return [(s) => s.toLowerCase()];
    default:
      throw new Error(`unsupported normalizer: ${spec.type}`);
  }
}

function buildPreTokenizer(spec: any): PreStep[] {
  if (!spec) return [{ kind: 'bytelevel', addPrefixSpace: false, re: null }];
  switch (spec.type) {
    case 'Sequence':
      return (spec.pretokenizers as any[]).flatMap(buildPreTokenizer);
    case 'Split': {
      const p = spec.pattern;
      const src: string = p.Regex !== undefined ? translateRegex(p.Regex) : escapeRegex(p.String);
      const behavior = spec.behavior as string;
      if (behavior !== 'Isolated' && behavior !== 'Removed') throw new Error(`unsupported Split behavior: ${behavior}`);
      return [{ kind: 'split', re: new RegExp(src, 'gu'), behavior, invert: !!spec.invert }];
    }
    case 'ByteLevel': {
      const useRegex = spec.use_regex !== false;
      return [
        {
          kind: 'bytelevel',
          addPrefixSpace: !!spec.add_prefix_space,
          re: useRegex ? new RegExp(GPT2_PATTERN, 'gu') : null,
        },
      ];
    }
    default:
      throw new Error(`unsupported pre_tokenizer: ${spec.type}`);
  }
}

/** Split `s` by `re`. Isolated: matches and gaps are all pieces. Removed: matches dropped. invert: swap roles. */
function splitBy(s: string, step: SplitStep | { re: RegExp; behavior: 'Isolated' | 'Removed'; invert: boolean }): string[] {
  const out: string[] = [];
  const { re, behavior, invert } = step;
  re.lastIndex = 0;
  let last = 0;
  let m: RegExpExecArray | null;
  const emit = (text: string, isMatch: boolean) => {
    if (text.length === 0) return;
    const asMatch = invert ? !isMatch : isMatch;
    if (behavior === 'Removed' && asMatch) return;
    out.push(text);
  };
  while ((m = re.exec(s)) !== null) {
    if (m[0].length === 0) {
      re.lastIndex++;
      continue;
    }
    if (m.index > last) emit(s.slice(last, m.index), false);
    emit(m[0], true);
    last = m.index + m[0].length;
  }
  if (last < s.length) emit(s.slice(last), false);
  return out;
}

// ---------------------------------------------------------------- tokenizer

const PAIR_MUL = 1 << 20; // ids are < 2^20
const TWO32 = 4294967296;
const CACHE_LIMIT = 100_000;

export class BpeTokenizer implements Tokenizer {
  readonly vocabSize: number;
  /** Tokens flagged `special:true` (content -> id). */
  readonly specialTokens: ReadonlyMap<string, number>;
  /** All added tokens (special and not), in id order. */
  readonly addedTokens: readonly AddedToken[];

  private readonly vocab: Map<string, number>;
  private readonly idToTok: (string | undefined)[];
  private readonly addedById: Map<number, AddedToken>;
  private readonly specialIds: Set<number>;
  private readonly pairRank: Map<number, number>;
  private readonly mergeResult: Int32Array;
  private readonly normSteps: NormStep[];
  private readonly preSteps: PreStep[];
  private readonly prefixIds: number[];
  private readonly suffixIds: number[];
  private readonly unkId: number | undefined;
  private readonly addedRe: RegExp | null; // all added tokens
  private readonly addedReNoSpecial: RegExp | null; // only non-special
  private readonly cache = new Map<string, number[]>();
  /** tokenizer.json model.ignore_merges */
  private readonly ignoreMerges: boolean;
  private readonly tokenBytesCache = new Map<number, Uint8Array>();
  private heap: number[] = [];

  private constructor(json: any) {
    const model = json?.model;
    if (!model || model.type !== 'BPE') throw new Error('tokenizer.json: model.type must be BPE');
    this.vocab = new Map<string, number>();
    this.idToTok = [];
    let maxId = -1;
    for (const [tok, id] of Object.entries(model.vocab as Record<string, number>)) {
      this.vocab.set(tok, id);
      this.idToTok[id] = tok;
      if (id > maxId) maxId = id;
    }
    // added tokens
    const added: AddedToken[] = [];
    for (const a of (json.added_tokens ?? []) as any[]) {
      added.push({
        id: a.id,
        content: a.content,
        special: !!a.special,
        lstrip: !!a.lstrip,
        rstrip: !!a.rstrip,
        singleWord: !!a.single_word,
        normalized: !!a.normalized,
      });
      this.vocab.set(a.content, a.id);
      this.idToTok[a.id] = a.content;
      if (a.id > maxId) maxId = a.id;
    }
    added.sort((x, y) => x.id - y.id);
    this.addedTokens = added;
    this.addedById = new Map(added.map((a) => [a.id, a]));
    this.specialIds = new Set(added.filter((a) => a.special).map((a) => a.id));
    this.specialTokens = new Map(added.filter((a) => a.special).map((a) => [a.content, a.id]));
    this.vocabSize = maxId + 1;
    this.unkId = model.unk_token != null ? this.vocab.get(model.unk_token) : undefined;

    // merges
    const merges = model.merges as (string | [string, string])[];
    this.pairRank = new Map();
    this.mergeResult = new Int32Array(merges.length).fill(-1);
    for (let r = 0; r < merges.length; r++) {
      const m = merges[r]!;
      let a: string, b: string;
      if (typeof m === 'string') {
        const sp = m.indexOf(' ', 1); // first char may itself be mapped, never a raw space
        a = m.slice(0, sp);
        b = m.slice(sp + 1);
      } else {
        a = m[0];
        b = m[1];
      }
      const ia = this.vocab.get(a);
      const ib = this.vocab.get(b);
      const im = this.vocab.get(a + b);
      if (ia === undefined || ib === undefined || im === undefined) continue;
      const key = ia * PAIR_MUL + ib;
      if (this.pairRank.has(key)) continue;
      this.pairRank.set(key, r);
      this.mergeResult[r] = im;
    }

    this.ignoreMerges = model.ignore_merges === true;
    this.normSteps = buildNormalizer(json.normalizer);
    this.preSteps = buildPreTokenizer(json.pre_tokenizer);

    // added-token matchers (longest first => leftmost-longest alternation)
    const byLen = [...added].sort((x, y) => y.content.length - x.content.length);
    const mk = (list: AddedToken[]) =>
      list.length ? new RegExp(list.map((a) => escapeRegex(a.content)).join('|'), 'gu') : null;
    this.addedRe = mk(byLen);
    this.addedReNoSpecial = mk(byLen.filter((a) => !a.special));

    // post-processor: TemplateProcessing "single"
    this.prefixIds = [];
    this.suffixIds = [];
    this.parsePostProcessor(json.post_processor);
  }

  static fromJSON(json: unknown): BpeTokenizer {
    return new BpeTokenizer(json);
  }

  private parsePostProcessor(pp: any): void {
    if (!pp) return;
    if (pp.type === 'Sequence') {
      for (const p of pp.processors ?? []) this.parsePostProcessor(p);
      return;
    }
    if (pp.type !== 'TemplateProcessing') return;
    let seenA = false;
    for (const item of pp.single as any[]) {
      if (item.Sequence) {
        seenA = true;
      } else if (item.SpecialToken) {
        const ids: number[] = pp.special_tokens?.[item.SpecialToken.id]?.ids ?? [];
        (seenA ? this.suffixIds : this.prefixIds).push(...ids);
      }
    }
  }

  tokenToId(tok: string): number | undefined {
    return this.vocab.get(tok);
  }

  idToToken(id: number): string | undefined {
    return this.idToTok[id];
  }

  isSpecialId(id: number): boolean {
    return this.specialIds.has(id);
  }

  // ------------------------------------------------------------ encode

  encode(text: string, opts?: EncodeOptions): number[] {
    const allowSpecial = opts?.allowSpecial ?? true;
    const addSpecial = opts?.addSpecialTokens ?? true;
    const ids: number[] = [];
    if (addSpecial) for (const p of this.prefixIds) ids.push(p);
    const re = allowSpecial ? this.addedRe : this.addedReNoSpecial;
    if (!re || text.length === 0) {
      this.encodeText(text, ids);
    } else {
      this.encodeWithAdded(text, re, ids);
    }
    if (addSpecial) for (const p of this.suffixIds) ids.push(p);
    return ids;
  }

  private encodeWithAdded(text: string, re: RegExp, ids: number[]): void {
    type Seg = { text: string; id: number };
    const segs: Seg[] = [];
    re.lastIndex = 0;
    let last = 0;
    let trimNext = false;
    const pushText = (t: string) => {
      if (trimNext) t = t.replace(/^\s+/u, '');
      trimNext = false;
      if (t.length) segs.push({ text: t, id: -1 });
    };
    let m: RegExpExecArray | null;
    while ((m = re.exec(text)) !== null) {
      const at = this.addedById.get(this.vocab.get(m[0])!)!;
      if (at.singleWord) {
        const before = m.index > 0 ? text[m.index - 1]! : '';
        const after = text[m.index + m[0].length] ?? '';
        if (/\w/u.test(before) || /\w/u.test(after)) {
          re.lastIndex = m.index + 1;
          continue;
        }
      }
      let pre = text.slice(last, m.index);
      if (at.lstrip) pre = pre.replace(/\s+$/u, '');
      pushText(pre);
      segs.push({ text: '', id: at.id });
      trimNext = at.rstrip;
      last = m.index + m[0].length;
    }
    pushText(text.slice(last));
    for (const s of segs) {
      if (s.id >= 0) ids.push(s.id);
      else this.encodeText(s.text, ids);
    }
  }

  /** normalize + pre-tokenize + BPE one added-token-free segment, appending to `out`. */
  private encodeText(text: string, out: number[]): void {
    if (text.length === 0) return;
    for (const n of this.normSteps) text = n(text);
    let pieces: string[] = [text];
    let bytelevelSeen = false;
    for (const step of this.preSteps) {
      if (step.kind === 'split') {
        const next: string[] = [];
        for (const p of pieces) for (const q of splitBy(p, step)) next.push(q);
        pieces = next;
      } else {
        bytelevelSeen = true;
        if (step.addPrefixSpace && pieces.length && !/^\s/u.test(pieces[0]!)) pieces[0] = ' ' + pieces[0];
        if (step.re) {
          const next: string[] = [];
          for (const p of pieces)
            for (const q of splitBy(p, { re: step.re, behavior: 'Isolated', invert: false })) next.push(q);
          pieces = next;
        }
      }
    }
    void bytelevelSeen; // BPE always operates on byte-mapped text for this vocab family
    for (const piece of pieces) {
      let r = this.cache.get(piece);
      if (r === undefined) {
        const mapped = bytesToMapped(UTF8_ENC.encode(piece));
        // BPE model ignore_merges (Qwen4): a pre-token that is itself a vocabulary entry is emitted whole
        const whole = this.ignoreMerges ? this.vocab.get(mapped) : undefined;
        r = whole !== undefined ? [whole] : this.bpe(mapped);
        if (this.cache.size >= CACHE_LIMIT) {
          const first = this.cache.keys().next().value;
          if (first !== undefined) this.cache.delete(first);
        }
        this.cache.set(piece, r);
      }
      for (let i = 0; i < r.length; i++) out.push(r[i]!);
    }
  }

  private heapPush(v: number): void {
    const h = this.heap;
    let i = h.length;
    h.push(v);
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (h[p]! <= v) break;
      h[i] = h[p]!;
      i = p;
    }
    h[i] = v;
  }

  private heapPop(): number {
    const h = this.heap;
    const top = h[0]!;
    const last = h.pop()!;
    const n = h.length;
    if (n > 0) {
      let i = 0;
      for (;;) {
        let c = 2 * i + 1;
        if (c >= n) break;
        if (c + 1 < n && h[c + 1]! < h[c]!) c++;
        if (h[c]! >= last) break;
        h[i] = h[c]!;
        i = c;
      }
      h[i] = last;
    }
    return top;
  }

  /** BPE merge of one byte-mapped pre-token (linked list + heap keyed by rank*2^32+position). */
  private bpe(mapped: string): number[] {
    const n0 = mapped.length;
    const sym: number[] = [];
    for (let i = 0; i < n0; i++) {
      const id = this.vocab.get(mapped[i]!);
      if (id !== undefined) sym.push(id);
      else if (this.unkId !== undefined) sym.push(this.unkId);
    }
    const n = sym.length;
    if (n <= 1) return sym;
    const prev = new Int32Array(n);
    const next = new Int32Array(n);
    for (let i = 0; i < n; i++) {
      prev[i] = i - 1;
      next[i] = i + 1 < n ? i + 1 : -1;
    }
    this.heap.length = 0;
    const pairRank = this.pairRank;
    for (let i = 0; i + 1 < n; i++) {
      const r = pairRank.get(sym[i]! * PAIR_MUL + sym[i + 1]!);
      if (r !== undefined) this.heapPush(r * TWO32 + i);
    }
    while (this.heap.length > 0) {
      const key = this.heapPop();
      const rank = Math.floor(key / TWO32);
      const pos = key - rank * TWO32;
      const a = sym[pos]!;
      if (a < 0) continue;
      const nx = next[pos]!;
      if (nx < 0) continue;
      if (pairRank.get(a * PAIR_MUL + sym[nx]!) !== rank) continue;
      sym[pos] = this.mergeResult[rank]!;
      sym[nx] = -1;
      const nn = next[nx]!;
      next[pos] = nn;
      if (nn >= 0) prev[nn] = pos;
      const pv = prev[pos]!;
      if (pv >= 0) {
        const r = pairRank.get(sym[pv]! * PAIR_MUL + sym[pos]!);
        if (r !== undefined) this.heapPush(r * TWO32 + pv);
      }
      if (nn >= 0) {
        const r = pairRank.get(sym[pos]! * PAIR_MUL + sym[nn]!);
        if (r !== undefined) this.heapPush(r * TWO32 + pos);
      }
    }
    const out: number[] = [];
    for (let i = 0; i >= 0 && i < n; i = next[i]!) out.push(sym[i]!);
    return out;
  }

  // ------------------------------------------------------------ decode

  private tokenBytes(id: number): Uint8Array | undefined {
    let b = this.tokenBytesCache.get(id);
    if (b) return b;
    const tok = this.idToTok[id];
    if (tok === undefined) return undefined;
    if (this.addedById.has(id)) {
      b = UTF8_ENC.encode(tok);
    } else {
      const tmp: number[] = [];
      let bad = false;
      for (let i = 0; i < tok.length; i++) {
        const cp = tok.charCodeAt(i);
        const v = cp < CHAR_TO_BYTE.length ? CHAR_TO_BYTE[cp]! : -1;
        if (v < 0) {
          bad = true;
          break;
        }
        tmp.push(v);
      }
      b = bad ? UTF8_ENC.encode(tok) : Uint8Array.from(tmp);
    }
    this.tokenBytesCache.set(id, b);
    return b;
  }

  decode(ids: number[], opts?: DecodeOptions): string {
    const skip = opts?.skipSpecial ?? false;
    const parts: Uint8Array[] = [];
    let total = 0;
    for (const id of ids) {
      if (skip && this.specialIds.has(id)) continue;
      const b = this.tokenBytes(id);
      if (!b) continue;
      parts.push(b);
      total += b.length;
    }
    const all = new Uint8Array(total);
    let o = 0;
    for (const p of parts) {
      all.set(p, o);
      o += p.length;
    }
    return new TextDecoder('utf-8', { ignoreBOM: true }).decode(all);
  }

  createStreamDecoder(opts?: DecodeOptions): StreamDecoder {
    const skip = opts?.skipSpecial ?? false;
    const dec = new TextDecoder('utf-8', { ignoreBOM: true });
    return {
      push: (id: number): string => {
        if (skip && this.specialIds.has(id)) return '';
        const b = this.tokenBytes(id);
        return b ? dec.decode(b, { stream: true }) : '';
      },
      flush: (): string => dec.decode(),
    };
  }
}
