/**
 * Dependency-free SentencePiece-style BPE tokenizer (HF `tokenizer.json`: model BPE with byte_fallback, Metaspace
 * pre-tokenizer or the older Llama `Prepend ▁` + `Replace " "→▁` normalizer; Llama-2 / Mistral / Nanbeige style).
 *
 * Pipeline (matches HuggingFace `tokenizers` 0.23 exactly for the supported subset):
 *  1. added tokens are split out of the raw text first (non-normalized tokens on the raw text, then normalized
 *     ones on each normalized remainder; leftmost-longest, lstrip / rstrip / single_word honoured). With
 *     `allowSpecial:false` tokens flagged `special:true` are NOT split out (HF `split_special_tokens=True`).
 *  2. normalizer (Sequence of Prepend / Replace / Strip / NFC.. / Lowercase) per remaining text piece.
 *  3. pre_tokenizer Metaspace {replacement, prepend_scheme, split}: spaces -> ▁; `first` prepends ▁ only when the
 *     very first split of the whole text is plain text (a text right after a leading added token gets none —
 *     this is what HF does), `always` prepends to every plain-text split, `never` never. A split that already
 *     starts with ▁ is left alone. With `split:false` the whole piece between two added tokens is ONE BPE word.
 *  4. BPE by merge rank over code points (linked list + heap, O(n log n)); a character missing from the vocab
 *     becomes its UTF-8 `<0xXX>` byte tokens (byte_fallback) or `<unk>` (fused when fuse_unk).
 *  5. post_processor TemplateProcessing (BOS) when `addSpecialTokens` (default true).
 *
 * Decoding runs the tokenizer.json decoder chain (Replace, ByteFallback, Fuse, Strip, Metaspace). The stream decoder
 * runs the same stages incrementally so that concat(push..., flush) === decode(ids) exactly; a run of `<0xXX>`
 * byte tokens is held until it ends (HF decodes a run as a unit: if it is not valid UTF-8 EVERY byte becomes U+FFFD).
 *
 * Pure JS: no node: imports, works in the browser. Merge ranks live in an open-addressing Int32Array hash
 * (no boxed numbers): ~12 MB for 300k merges.
 */
import { translateRegex, type AddedToken, type DecodeOptions, type EncodeOptions, type StreamDecoder, type Tokenizer } from './bpe.js';

export interface SegmentInput {
  text: string;
  /** true: added tokens are recognized inside this segment; false: plain data, never produces added tokens. */
  allowSpecial: boolean;
}

const UTF8_ENC = new TextEncoder();
const REPL = '�';

function escapeRegex(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\\/-]/g, '\\$&');
}

const wellFormed = (s: string): string => {
  const f = (String.prototype as any).toWellFormed as (() => string) | undefined;
  return f ? f.call(s) : s.replace(/[\ud800-\udbff](?![\udc00-\udfff])|(?<![\ud800-\udbff])[\udc00-\udfff]/g, REPL);
};

// ---------------------------------------------------------------- normalizer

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
    case 'Prepend': {
      const p: string = spec.prepend;
      // HF: prepend only to non-empty strings
      return [(s) => (s.length ? p + s : s)];
    }
    case 'Replace': {
      const pat = spec.pattern;
      const to: string = spec.content;
      if (pat.String !== undefined) {
        const from: string = pat.String;
        return [(s) => (from.length ? s.split(from).join(to) : s)];
      }
      if (pat.Regex !== undefined) {
        const re = new RegExp(translateRegex(pat.Regex), 'gu');
        return [(s) => s.replace(re, () => to)];
      }
      throw new Error('unsupported Replace pattern');
    }
    case 'Strip': {
      const l = spec.strip_left !== false;
      const r = spec.strip_right !== false;
      const steps: NormStep[] = [];
      if (l) steps.push((s: string) => s.replace(/^\s+/u, ''));
      if (r) steps.push((s: string) => s.replace(/\s+$/u, ''));
      return steps;
    }
    default:
      throw new Error(`unsupported normalizer for SentencePiece tokenizer: ${spec.type}`);
  }
}

// ---------------------------------------------------------------- pre-tokenizer (Metaspace)

interface MetaspacePlan {
  replacement: string;
  scheme: 'first' | 'always' | 'never';
  split: boolean;
}

function buildPreTokenizer(spec: any): MetaspacePlan | null {
  if (!spec) return null;
  if (spec.type === 'Sequence') {
    const subs = (spec.pretokenizers as any[]).map(buildPreTokenizer).filter((x) => x !== null);
    if (subs.length > 1) throw new Error('unsupported pre_tokenizer Sequence for SentencePiece tokenizer');
    return subs[0] ?? null;
  }
  if (spec.type !== 'Metaspace') throw new Error(`unsupported pre_tokenizer for SentencePiece tokenizer: ${spec.type}`);
  const scheme: string = spec.prepend_scheme ?? (spec.add_prefix_space === false ? 'never' : 'always');
  if (scheme !== 'first' && scheme !== 'always' && scheme !== 'never') throw new Error(`unsupported prepend_scheme: ${scheme}`);
  return { replacement: spec.replacement ?? '▁', scheme, split: spec.split !== false };
}

// ---------------------------------------------------------------- decoder chain

interface DecStage {
  push(t: string, emit: (t: string) => void): void;
  flush(emit: (t: string) => void): void;
}

const BYTE_TOKEN = /^<0x([0-9a-fA-F]{2})>$/;
const FATAL_UTF8 = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });

class ReplaceStage implements DecStage {
  constructor(private readonly from: string, private readonly to: string) {}
  push(t: string, emit: (t: string) => void): void {
    emit(this.from.length ? t.split(this.from).join(this.to) : t);
  }
  flush(): void {}
}

class ByteFallbackStage implements DecStage {
  private run: number[] = [];
  private drain(emit: (t: string) => void): void {
    if (!this.run.length) return;
    const bytes = Uint8Array.from(this.run);
    this.run = [];
    try {
      emit(FATAL_UTF8.decode(bytes));
    } catch {
      for (let i = 0; i < bytes.length; i++) emit(REPL);
    }
  }
  push(t: string, emit: (t: string) => void): void {
    const m = t.length === 6 ? BYTE_TOKEN.exec(t) : null;
    if (m) this.run.push(parseInt(m[1]!, 16));
    else {
      this.drain(emit);
      emit(t);
    }
  }
  flush(emit: (t: string) => void): void {
    this.drain(emit);
  }
}

class PassStage implements DecStage {
  push(t: string, emit: (t: string) => void): void {
    emit(t);
  }
  flush(): void {}
}

/** Strip up to `start` leading / `stop` trailing `content` chars. After a Fuse it acts on the whole joined string. */
class StripStage implements DecStage {
  private startLeft: number;
  private tail = ''; // held back trailing chars (fused mode, stop > 0)
  constructor(private readonly content: string, private readonly start: number, private readonly stop: number, private readonly fused: boolean) {
    this.startLeft = start;
  }
  private stripToken(t: string): string {
    const ch = Array.from(t);
    let a = 0;
    for (let i = 0; i < Math.min(this.start, ch.length); i++) {
      if (ch[i] === this.content) a = i + 1;
      else break;
    }
    let b = ch.length;
    for (let i = 0; i < this.stop; i++) {
      const idx = ch.length - i - 1;
      if (idx >= 0 && ch[idx] === this.content) b = idx;
      else break;
    }
    return b > a ? ch.slice(a, b).join('') : '';
  }
  push(t: string, emit: (t: string) => void): void {
    if (!this.fused) {
      emit(this.stripToken(t));
      return;
    }
    while (this.startLeft > 0 && t.startsWith(this.content)) {
      t = t.slice(this.content.length);
      this.startLeft--;
    }
    if (t.length) this.startLeft = 0;
    if (this.stop === 0) {
      if (t.length) emit(t);
      return;
    }
    const all = Array.from(this.tail + t);
    const keep = Math.max(0, all.length - this.stop);
    if (keep) emit(all.slice(0, keep).join(''));
    this.tail = all.slice(keep).join('');
  }
  flush(emit: (t: string) => void): void {
    if (this.fused && this.stop > 0 && this.tail) {
      const ch = Array.from(this.tail);
      let cut = ch.length;
      for (let i = 0; i < this.stop; i++) {
        const idx = ch.length - i - 1;
        if (idx >= 0 && ch[idx] === this.content) cut = idx;
        else break;
      }
      this.tail = '';
      if (cut > 0) emit(ch.slice(0, cut).join(''));
    }
  }
}

class MetaspaceDecodeStage implements DecStage {
  private first = true;
  constructor(private readonly replacement: string, private readonly scheme: string) {}
  push(t: string, emit: (t: string) => void): void {
    let out = '';
    let i = 0;
    for (const c of t) {
      if (c === this.replacement) {
        if (this.first && i === 0 && this.scheme !== 'never') {
          /* drop the prefix marker of the very first token */
        } else out += ' ';
      } else out += c;
      i++;
    }
    this.first = false;
    emit(out);
  }
  flush(): void {}
}

function buildDecoderStages(spec: any): (() => DecStage)[] {
  const out: (() => DecStage)[] = [];
  let fused = false;
  const walk = (d: any): void => {
    if (!d) return;
    switch (d.type) {
      case 'Sequence':
        for (const x of d.decoders as any[]) walk(x);
        return;
      case 'Replace': {
        if (d.pattern?.String === undefined) throw new Error('unsupported decoder Replace pattern');
        if (fused) throw new Error('unsupported decoder order (Replace after Fuse)');
        const from: string = d.pattern.String;
        const to: string = d.content;
        out.push(() => new ReplaceStage(from, to));
        return;
      }
      case 'ByteFallback':
        if (fused) throw new Error('unsupported decoder order (ByteFallback after Fuse)');
        out.push(() => new ByteFallbackStage());
        return;
      case 'Fuse':
        fused = true;
        out.push(() => new PassStage());
        return;
      case 'Strip': {
        const f = fused;
        const c: string = d.content;
        const start: number = d.start ?? 0;
        const stop: number = d.stop ?? 0;
        out.push(() => new StripStage(c, start, stop, f));
        return;
      }
      case 'Metaspace': {
        if (fused) throw new Error('unsupported decoder order (Metaspace after Fuse)');
        const r: string = d.replacement ?? '▁';
        const s: string = d.prepend_scheme ?? (d.add_prefix_space === false ? 'never' : 'always');
        out.push(() => new MetaspaceDecodeStage(r, s));
        return;
      }
      default:
        throw new Error(`unsupported decoder for SentencePiece tokenizer: ${d.type}`);
    }
  };
  walk(spec);
  return out;
}

// ---------------------------------------------------------------- merge hash

class PairTable {
  private readonly mask: number;
  private readonly ka: Int32Array;
  private readonly kb: Int32Array;
  private readonly val: Int32Array;
  constructor(n: number) {
    let cap = 16;
    while (cap < n * 2) cap <<= 1;
    this.mask = cap - 1;
    this.ka = new Int32Array(cap).fill(-1);
    this.kb = new Int32Array(cap);
    this.val = new Int32Array(cap);
  }
  private slot(a: number, b: number): number {
    return ((Math.imul(a, 0x9e3779b1) ^ Math.imul(b + 0x7f4a7c15, 0x85ebca6b)) >>> 0) & this.mask;
  }
  /** insert if absent (first = lowest rank wins) */
  add(a: number, b: number, v: number): void {
    let i = this.slot(a, b);
    for (;;) {
      const k = this.ka[i]!;
      if (k < 0) {
        this.ka[i] = a;
        this.kb[i] = b;
        this.val[i] = v;
        return;
      }
      if (k === a && this.kb[i] === b) return;
      i = (i + 1) & this.mask;
    }
  }
  /** rank or -1 */
  get(a: number, b: number): number {
    let i = this.slot(a, b);
    for (;;) {
      const k = this.ka[i]!;
      if (k < 0) return -1;
      if (k === a && this.kb[i] === b) return this.val[i]!;
      i = (i + 1) & this.mask;
    }
  }
}

// ---------------------------------------------------------------- tokenizer

const TWO32 = 4294967296;
const CACHE_LIMIT = 50_000;
const CACHE_MAX_WORD = 64;

type Item = { text: string; id: -1 } | { text: ''; id: number };

export class SentencePieceBpeTokenizer implements Tokenizer {
  readonly vocabSize: number;
  readonly specialTokens: ReadonlyMap<string, number>;
  readonly addedTokens: readonly AddedToken[];

  private readonly vocab = new Map<string, number>(); // model vocab only
  private readonly idToTok: (string | undefined)[] = [];
  private readonly addedById: Map<number, AddedToken>;
  private readonly addedByContent: Map<string, AddedToken>;
  private readonly specialIds: Set<number>;
  private readonly pairs: PairTable;
  private readonly mergeResult: Int32Array;
  private readonly normSteps: NormStep[];
  private readonly meta: MetaspacePlan | null;
  private readonly decStages: (() => DecStage)[];
  private readonly prefixIds: number[] = [];
  private readonly suffixIds: number[] = [];
  private readonly unkId: number | undefined;
  private readonly byteFallback: boolean;
  private readonly fuseUnk: boolean;
  private readonly ignoreMerges: boolean;
  private readonly byteIds: Int32Array | null = null; // <0xXX> ids, or null when some are missing
  // matchers: [raw-text (non-normalized) , normalized] x [all, no-special]
  private readonly reRawAll: RegExp | null;
  private readonly reRawPlain: RegExp | null;
  private readonly reNormAll: RegExp | null;
  private readonly reNormPlain: RegExp | null;
  private readonly skipIds: Set<number>;
  private readonly decodeTok: Map<number, string>;
  private readonly normByKey: Map<string, AddedToken>;
  private readonly reEvery: RegExp | null; // all added tokens (segments API)
  private readonly cache = new Map<string, number[]>();
  private heap: number[] = [];

  private constructor(json: any) {
    const model = json?.model;
    if (!model || model.type !== 'BPE') throw new Error('tokenizer.json: model.type must be BPE');
    let maxId = -1;
    for (const [tok, id] of Object.entries(model.vocab as Record<string, number>)) {
      this.vocab.set(tok, id);
      this.idToTok[id] = tok;
      if (id > maxId) maxId = id;
    }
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
      this.idToTok[a.id] = a.content;
      if (a.id > maxId) maxId = a.id;
    }
    added.sort((x, y) => x.id - y.id);
    this.addedTokens = added;
    this.addedById = new Map(added.map((a) => [a.id, a]));
    this.addedByContent = new Map(added.map((a) => [a.content, a]));
    this.specialIds = new Set(added.filter((a) => a.special).map((a) => a.id));
    this.specialTokens = new Map(added.filter((a) => a.special).map((a) => [a.content, a.id]));
    this.vocabSize = maxId + 1;
    this.unkId = model.unk_token != null ? this.vocab.get(model.unk_token) ?? this.addedByContent.get(model.unk_token)?.id : undefined;
    this.byteFallback = model.byte_fallback === true;
    this.fuseUnk = model.fuse_unk === true;
    this.ignoreMerges = model.ignore_merges === true;
    if (this.byteFallback) {
      const ids = new Int32Array(256);
      let ok = true;
      for (let b = 0; b < 256; b++) {
        const id = this.vocab.get(`<0x${b.toString(16).toUpperCase().padStart(2, '0')}>`);
        if (id === undefined) {
          ok = false;
          break;
        }
        ids[b] = id;
      }
      if (ok) this.byteIds = ids;
    }

    // merges
    const merges = model.merges as (string | [string, string])[];
    this.pairs = new PairTable(merges.length);
    this.mergeResult = new Int32Array(merges.length).fill(-1);
    for (let r = 0; r < merges.length; r++) {
      const m = merges[r]!;
      let a: string, b: string;
      if (typeof m === 'string') {
        const sp = m.indexOf(' ', 1);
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
      this.pairs.add(ia, ib, r);
      if (this.mergeResult[r] < 0) this.mergeResult[r] = im;
    }

    this.normSteps = buildNormalizer(json.normalizer);
    this.meta = buildPreTokenizer(json.pre_tokenizer);
    this.decStages = buildDecoderStages(json.decoder);

    const byLen = [...added].sort((x, y) => y.content.length - x.content.length);
    // HF matches `normalized` tokens against the normalized text using the NORMALIZED token content
    // (with the legacy Llama normalizer "<think>" becomes "▁<think>" and no longer matches mid-text)
    this.normByKey = new Map();
    for (const a of added) {
      if (!a.normalized) continue;
      let k = a.content;
      for (const n of this.normSteps) k = n(k);
      if (k.length && !this.normByKey.has(k)) this.normByKey.set(k, a);
    }
    // HF quirk (verified): a special token whose normalized form differs from its content is not skipped by decode(skip_special)
    // ... and its token string at decode time is the normalized form too ("▁<think>"; verified)
    this.decodeTok = new Map();
    for (const [k, v] of this.normByKey) if (k !== v.content) this.decodeTok.set(v.id, k);
    this.skipIds = new Set(added.filter((a) => a.special && !(a.normalized && [...this.normByKey].some(([k, v]) => v === a && k !== a.content))).map((a) => a.id));
    const keyOf = (a: AddedToken) => {
      if (!a.normalized) return a.content;
      for (const [k, v] of this.normByKey) if (v === a) return k;
      return '';
    };
    const mk = (list: AddedToken[]) => {
      const keys = list.map(keyOf).filter((k) => k.length).sort((x, y) => y.length - x.length);
      return keys.length ? new RegExp(keys.map(escapeRegex).join('|'), 'gu') : null;
    };
    this.reEvery = mk(byLen);
    this.reRawAll = mk(byLen.filter((a) => !a.normalized));
    this.reRawPlain = mk(byLen.filter((a) => !a.normalized && !a.special));
    this.reNormAll = mk(byLen.filter((a) => a.normalized));
    this.reNormPlain = mk(byLen.filter((a) => a.normalized && !a.special));
    this.parsePostProcessor(json.post_processor);
  }

  static fromJSON(json: unknown): SentencePieceBpeTokenizer {
    return new SentencePieceBpeTokenizer(json);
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
      if (item.Sequence) seenA = true;
      else if (item.SpecialToken) {
        const ids: number[] = pp.special_tokens?.[item.SpecialToken.id]?.ids ?? [];
        (seenA ? this.suffixIds : this.prefixIds).push(...ids);
      }
    }
  }

  tokenToId(tok: string): number | undefined {
    return this.addedByContent.get(tok)?.id ?? this.vocab.get(tok);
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
    text = wellFormed(text);
    let items: Item[];
    if (text.length === 0) items = [];
    else {
      // phase 1: non-normalized added tokens on the raw text; phase 2: normalized ones on each normalized remainder
      items = [];
      for (const it of this.splitAdded(text, allowSpecial ? this.reRawAll : this.reRawPlain)) {
        if (it.id >= 0) {
          items.push(it);
          continue;
        }
        let t = it.text;
        for (const n of this.normSteps) t = n(t);
        if (t.length === 0) continue;
        for (const it2 of this.splitAdded(t, allowSpecial ? this.reNormAll : this.reNormPlain, true)) items.push(it2);
      }
    }
    this.encodeItems(items, ids);
    if (addSpecial) for (const p of this.suffixIds) ids.push(p);
    return ids;
  }

  /**
   * Encode a list of segments as ONE text: added tokens are recognized only inside `allowSpecial` segments (data
   * segments can never produce them, not even non-special ones like `<think>`), and text on both sides of a segment
   * boundary stays one BPE word — so for conversation text without literal control tokens in the data this equals
   * encode(segments.join('')). Normalization runs per text piece (added tokens are matched on the raw segment text).
   */
  encodeSegments(segs: readonly SegmentInput[], opts?: { addSpecialTokens?: boolean }): number[] {
    const addSpecial = opts?.addSpecialTokens ?? true;
    const ids: number[] = [];
    if (addSpecial) for (const p of this.prefixIds) ids.push(p);
    const items: Item[] = [];
    let cur = '';
    const flush = () => {
      if (!cur.length) return;
      let t = cur;
      cur = '';
      for (const n of this.normSteps) t = n(t);
      if (t.length) items.push({ text: t, id: -1 });
    };
    for (const s of segs) {
      const text = wellFormed(s.text);
      if (!text.length) continue;
      if (!s.allowSpecial) {
        cur += text;
        continue;
      }
      for (const it of this.splitAdded(text, this.reEvery)) {
        if (it.id >= 0) {
          flush();
          items.push(it);
        } else cur += it.text;
      }
    }
    flush();
    this.encodeItems(items, ids);
    if (addSpecial) for (const p of this.suffixIds) ids.push(p);
    return ids;
  }

  /** Split `text` on added tokens matched by `re` (leftmost-longest), honouring single_word / lstrip / rstrip. */
  private splitAdded(text: string, re: RegExp | null, normalizedPhase = false): Item[] {
    if (!re || text.length === 0) return text.length ? [{ text, id: -1 }] : [];
    const out: Item[] = [];
    re.lastIndex = 0;
    let last = 0;
    let trimNext = false;
    const pushText = (t: string) => {
      if (trimNext) t = t.replace(/^\s+/u, '');
      trimNext = false;
      if (t.length) out.push({ text: t, id: -1 });
    };
    let m: RegExpExecArray | null;
    while ((m = re.exec(text)) !== null) {
      const at = (normalizedPhase ? this.normByKey.get(m[0]) : this.addedByContent.get(m[0]))!;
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
      out.push({ text: '', id: at.id });
      trimNext = at.rstrip;
      last = m.index + m[0].length;
    }
    pushText(text.slice(last));
    return out;
  }

  /** Metaspace pre-tokenization + BPE for the split list (index = HF split index, tokens count as splits). */
  private encodeItems(items: Item[], out: number[]): void {
    const meta = this.meta;
    for (let i = 0; i < items.length; i++) {
      const it = items[i]!;
      if (it.id >= 0) {
        out.push(it.id);
        continue;
      }
      let text = it.text;
      if (meta === null) {
        this.encodeWord(text, out);
        continue;
      }
      const rep = meta.replacement;
      text = text.split(' ').join(rep);
      if (!text.startsWith(rep) && (meta.scheme === 'always' || (meta.scheme === 'first' && i === 0))) text = rep + text;
      if (!meta.split) {
        this.encodeWord(text, out);
        continue;
      }
      // split MergedWithNext: every ▁ starts a new word
      let start = 0;
      for (let p = text.indexOf(rep, 1); p >= 0; p = text.indexOf(rep, p + rep.length)) {
        if (p > start) {
          this.encodeWord(text.slice(start, p), out);
          start = p;
        }
      }
      this.encodeWord(text.slice(start), out);
    }
  }

  private encodeWord(word: string, out: number[]): void {
    if (word.length === 0) return;
    const cacheable = word.length <= CACHE_MAX_WORD;
    let r = cacheable ? this.cache.get(word) : undefined;
    if (r === undefined) {
      const whole = this.ignoreMerges ? this.vocab.get(word) : undefined;
      r = whole !== undefined ? [whole] : this.bpe(word);
      if (cacheable) {
        if (this.cache.size >= CACHE_LIMIT) {
          const first = this.cache.keys().next().value;
          if (first !== undefined) this.cache.delete(first);
        }
        this.cache.set(word, r);
      }
    }
    for (let i = 0; i < r.length; i++) out.push(r[i]!);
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

  /** initial symbols: one per code point, byte-fallback / unk for characters outside the vocabulary */
  private symbols(word: string): number[] {
    const sym: number[] = [];
    let prevUnk = false;
    for (const ch of word) {
      const id = this.vocab.get(ch);
      if (id !== undefined) {
        sym.push(id);
        prevUnk = false;
        continue;
      }
      if (this.byteIds) {
        for (const b of UTF8_ENC.encode(ch)) sym.push(this.byteIds[b]!);
        prevUnk = false;
        continue;
      }
      if (this.unkId !== undefined) {
        if (!(this.fuseUnk && prevUnk)) sym.push(this.unkId);
        prevUnk = true;
      }
    }
    return sym;
  }

  private bpe(word: string): number[] {
    const sym = this.symbols(word);
    const n = sym.length;
    if (n <= 1) return sym;
    const prev = new Int32Array(n);
    const next = new Int32Array(n);
    for (let i = 0; i < n; i++) {
      prev[i] = i - 1;
      next[i] = i + 1 < n ? i + 1 : -1;
    }
    this.heap.length = 0;
    const pairs = this.pairs;
    for (let i = 0; i + 1 < n; i++) {
      const r = pairs.get(sym[i]!, sym[i + 1]!);
      if (r >= 0) this.heapPush(r * TWO32 + i);
    }
    while (this.heap.length > 0) {
      const key = this.heapPop();
      const rank = Math.floor(key / TWO32);
      const pos = key - rank * TWO32;
      const a = sym[pos]!;
      if (a < 0) continue;
      const nx = next[pos]!;
      if (nx < 0) continue;
      if (pairs.get(a, sym[nx]!) !== rank) continue;
      sym[pos] = this.mergeResult[rank]!;
      sym[nx] = -1;
      const nn = next[nx]!;
      next[pos] = nn;
      if (nn >= 0) prev[nn] = pos;
      const pv = prev[pos]!;
      if (pv >= 0) {
        const r = pairs.get(sym[pv]!, sym[pos]!);
        if (r >= 0) this.heapPush(r * TWO32 + pv);
      }
      if (nn >= 0) {
        const r = pairs.get(sym[pos]!, sym[nn]!);
        if (r >= 0) this.heapPush(r * TWO32 + pos);
      }
    }
    const out: number[] = [];
    for (let i = 0; i >= 0 && i < n; i = next[i]!) out.push(sym[i]!);
    return out;
  }

  // ------------------------------------------------------------ decode

  private newPipeline(skip: boolean): { push(id: number): string; flush(): string } {
    const stages = this.decStages.map((f) => f());
    let sink = '';
    const emits: ((t: string) => void)[] = new Array(stages.length + 1);
    emits[stages.length] = (t) => {
      sink += t;
    };
    for (let i = stages.length - 1; i >= 0; i--) {
      const st = stages[i]!;
      const down = emits[i + 1]!;
      emits[i] = (t) => st.push(t, down);
    }
    const take = () => {
      const s = sink;
      sink = '';
      return s;
    };
    return {
      push: (id: number) => {
        if (skip && this.skipIds.has(id)) return '';
        const tok = this.decodeTok.get(id) ?? this.idToTok[id];
        if (tok === undefined) return '';
        emits[0]!(tok);
        return take();
      },
      flush: () => {
        for (let i = 0; i < stages.length; i++) stages[i]!.flush(emits[i + 1]!);
        return take();
      },
    };
  }

  decode(ids: number[], opts?: DecodeOptions): string {
    const p = this.newPipeline(opts?.skipSpecial ?? false);
    let s = '';
    for (const id of ids) s += p.push(id);
    return s + p.flush();
  }

  createStreamDecoder(opts?: DecodeOptions): StreamDecoder {
    return this.newPipeline(opts?.skipSpecial ?? false);
  }
}
