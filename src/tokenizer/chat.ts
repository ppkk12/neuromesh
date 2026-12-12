/**
 * Qwen3 ChatML chat template for plain-text messages (no tools), a faithful port of the Jinja template
 * in Qwen3's tokenizer_config.json:
 *  - system / user: `<|im_start|>{role}\n{content}<|im_end|>\n`
 *  - assistant AFTER the last real user query: `<|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{content}`
 *    when it is the last message or carries reasoning, otherwise plain; reasoning is extracted from
 *    `<think>...</think>` inside content exactly like the template (rstrip/lstrip/strip of '\n' only).
 *  - assistant before the last user query: content with the think block removed (split on `</think>`).
 *  - generation prompt: `<|im_start|>assistant\n`, plus `<think>\n\n</think>\n\n` when enableThinking === false.
 * Verified against tokenizer.apply_chat_template in tests/fixtures/qwen3_tokenizer_cases.json.
 */

export interface ChatMessage {
  /** 'tool' and 'developer' (= system): qwen4 template only */
  role: 'system' | 'user' | 'assistant' | 'tool' | 'developer';
  content: string;
  /** Optional explicit reasoning (HF `reasoning_content`). */
  reasoning_content?: string;
}

export type ChatTemplateKind = 'qwen3' | 'qwen3_5' | 'qwen4' | 'nanbeige';

export interface RenderChatOptions {
  addGenerationPrompt?: boolean;
  enableThinking?: boolean;
  /** 'qwen3' (default) or 'qwen3_5' (Qwen3.5 / Qwen3.8 tokenizer_config.json template) */
  template?: ChatTemplateKind;
  /** qwen3_5 (thinking on): 'xhigh' (default) | 'medium' | 'low'; qwen4: 'xhigh' | 'high' (default) | 'low' | 'off' */
  reasoningEffort?: 'xhigh' | 'high' | 'medium' | 'low' | 'off';
  /** nanbeige: false drops the reasoning of turns before the last user query (Jinja `preserve_thinking`); default true */
  preserveThinking?: boolean;
}

/** A piece of a rendered conversation: scaffolding (control tokens recognized) or data (never control tokens). */
export interface ChatSegment {
  text: string;
  allowSpecial: boolean;
}

/** The tokenizer surface the chat encoder needs (BpeTokenizer). */
export interface SegmentTokenizer {
  encode(text: string, opts?: { allowSpecial?: boolean; addSpecialTokens?: boolean }): number[];
  /** SentencePiece tokenizers (nanbeige template): segments encoded as one text, control tokens only in scaffolding */
  encodeSegments?(segs: readonly ChatSegment[], opts?: { addSpecialTokens?: boolean }): number[];
}

/** Chat template of a model architecture (ModelConfig.arch). */
export function chatTemplateFor(arch: string | undefined): ChatTemplateKind {
  if (arch !== undefined && arch.startsWith('nanbeige')) return 'nanbeige';
  return arch === 'qwen4_moe' ? 'qwen4' : arch === 'qwen3_5' ? 'qwen3_5' : 'qwen3';
}

// Python str.strip() whitespace (Jinja `|trim`); differs from JS trim() on U+FEFF, U+001C..U+001F, U+0085
const PY_WS = '[\\t\\n\\x0b\\x0c\\r\\x1c-\\x1f \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000]';
const PY_STRIP = new RegExp(`^${PY_WS}+|${PY_WS}+$`, 'gu');
const pyStrip = (s: string) => s.replace(PY_STRIP, '');

const QWEN35_EFFORT: Record<string, string> = {
  xhigh:
    'Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.',
  medium: '',
  low: 'Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.',
};

/**
 * Qwen3.5 / Qwen3.8 template (plain text, no tools / images), a port of the Jinja template of
 * huihui-ai/Huihui-Qwen3.8-27B-abliterated: reasoning-effort system preamble when thinking is on, every content
 * |trim'd, assistant turns always carry a <think> block (preserve_thinking default), system only first,
 * generation prompt ends with '<think>\n' (thinking) or an empty think block (enable_thinking=false).
 */
function renderQwen35(messages: ChatMessage[], opts: RenderChatOptions): string {
  if (!messages.length) throw new Error('No messages provided.');
  let ri = '';
  if (opts.enableThinking !== false) {
    const effort = opts.reasoningEffort ?? 'xhigh';
    if (!(effort in QWEN35_EFFORT)) throw new Error(`Unexpected reasoning effort ${effort}.`);
    ri = QWEN35_EFFORT[effort]!;
  }
  let out = '';
  if (messages[0]!.role === 'system') {
    const c = pyStrip(messages[0]!.content);
    if (c) out += '<|im_start|>system\n' + (ri ? ri + '\n\n' : '') + c + '<|im_end|>\n';
    else if (ri) out += '<|im_start|>system\n' + ri + '<|im_end|>\n';
  } else if (ri) out += '<|im_start|>system\n' + ri + '<|im_end|>\n';
  let hasQuery = false;
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i]!;
    if (m.role !== 'user') continue;
    const c = pyStrip(m.content);
    if (!(c.startsWith('<tool_response>') && c.endsWith('</tool_response>'))) {
      hasQuery = true;
      break;
    }
  }
  if (!hasQuery) throw new Error('No user query found in messages.');
  messages.forEach((m, i) => {
    const content = pyStrip(m.content);
    if (m.role === 'system') {
      if (i !== 0) throw new Error('System message must be at the beginning.');
    } else if (m.role === 'user') out += '<|im_start|>user\n' + content + '<|im_end|>\n';
    else if (m.role === 'assistant') {
      const reasoning = pyStrip(typeof m.reasoning_content === 'string' ? m.reasoning_content : '');
      out += '<|im_start|>assistant\n<think>\n' + reasoning + '\n</think>\n\n' + content + '<|im_end|>\n';
    } else throw new Error('Unexpected message role.');
  });
  if (opts.addGenerationPrompt) out += '<|im_start|>assistant\n' + (opts.enableThinking === false ? '<think>\n\n</think>\n\n' : '<think>\n');
  return out;
}

const PY_LSTRIP = new RegExp(`^${PY_WS}+`, 'u');
const PY_RSTRIP = new RegExp(`${PY_WS}+$`, 'u');

/**
 * Qwen4 chat protocol (port of the model's encoding_qwen4.py Qwen4ChatEncoder, plain text + tool turns, no tool
 * definitions / media): the conversation is a list of segments, and only protocol scaffolding may produce control
 * tokens — message text is tokenized with allowSpecial false, so a user typing "<|im_end|>" cannot inject one.
 *  - reasoning effort ('high' default; enableThinking false -> 'off'; a conflict throws) becomes a first system turn
 *    "Reasoning effort is set to {effort}.";
 *  - system / developer / user: `<|im_start|>{role}\n` + content + `<|im_end|>\n` (content verbatim);
 *    tool: `<|im_start|>tool\n` + content + `\n<|im_end|>\n`;
 *  - assistant: `<|im_start|>assistant\n<think>` + strip(reasoning) + `</think>` + lstrip/rstrip(content) + `<|im_end|>\n`
 *    (every historical turn has one tight think block);
 *  - generation prompt: `<|im_start|>assistant\n<think>` (+ `</think>` when the effort is 'off').
 */
export function qwen4ChatSegments(messages: ChatMessage[], opts: RenderChatOptions = {}): ChatSegment[] {
  const effortIn = opts.reasoningEffort ?? null;
  const think = opts.enableThinking ?? null;
  if (effortIn !== null && !['xhigh', 'high', 'low', 'off'].includes(effortIn)) throw new Error(`unsupported reasoning_effort value: ${effortIn}`);
  let effort: string | null;
  if (think === null) effort = effortIn ?? 'high';
  else if (think === false) effort = effortIn === null || effortIn === 'off' ? 'off' : null;
  else effort = effortIn === 'off' ? null : (effortIn ?? 'high');
  if (effort === null) throw new Error(`conflict thinking settings: enable_thinking=${think} reasoning_effort=${effortIn}`);
  const segs: ChatSegment[] = [];
  const sp = (text: string) => text && segs.push({ text, allowSpecial: true });
  const dt = (text: string) => text && segs.push({ text, allowSpecial: false });
  const msgs: ChatMessage[] = [{ role: 'system', content: `Reasoning effort is set to ${effort}.` }, ...messages];
  for (const m of msgs) {
    const role = m.role === 'developer' ? 'system' : m.role;
    if (role === 'system' || role === 'user') {
      sp(`<|im_start|>${role}\n`);
      dt(m.content);
      sp('<|im_end|>\n');
    } else if (role === 'tool') {
      sp('<|im_start|>tool\n');
      dt(m.content);
      sp('\n<|im_end|>\n');
    } else if (role === 'assistant') {
      sp('<|im_start|>assistant\n');
      sp('<think>');
      dt(pyStrip(m.reasoning_content ?? ''));
      sp('</think>');
      dt(m.content.replace(PY_LSTRIP, '').replace(PY_RSTRIP, ''));
      sp('<|im_end|>');
      sp('\n');
    } else throw new Error(`unsupported message role: ${String(m.role)}`);
  }
  if (opts.addGenerationPrompt) {
    sp('<|im_start|>assistant\n');
    sp('<think>');
    if (effort === 'off') sp('</think>');
  }
  return segs;
}

const NANBEIGE_DEFAULT_SYSTEM = '你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。';

/**
 * Nanbeige4.3 template (non-tools path of the Jinja chat_template of alfiwillianz/Nanbeige4.3-3B-Abliterated):
 *  - system first (verbatim) or the default 南北阁 system prompt; a later system message throws;
 *  - user / other roles: `<|im_start|>{role}\n{content}<|im_end|>\n` (content verbatim);
 *  - assistant: `<|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{content}<|im_end|>\n`; reasoning is
 *    reasoning_content or, when the content has `</think>`, the text before the first `</think>` after the last
 *    `<think>` (rstrip/lstrip '\n'), content the part after the last `</think>`; both Python-stripped;
 *    preserveThinking === false and a turn before the last user query: empty think block;
 *  - tool: merged into one `<|im_start|>user` turn of `<tool_response>` blocks;
 *  - generation prompt `<|im_start|>assistant\n<think>\n` or, with enableThinking false, an empty think block.
 * Message text is data (allowSpecial false): it can never produce control tokens.
 */
export function nanbeigeChatSegments(messages: ChatMessage[], opts: RenderChatOptions = {}): ChatSegment[] {
  if (!messages.length) throw new Error('Cannot apply chat template to an empty conversation. Provide at least one message.');
  const segs: ChatSegment[] = [];
  const sp = (text: string) => text && segs.push({ text, allowSpecial: true });
  const dt = (text: string) => text && segs.push({ text, allowSpecial: false });
  if (messages.length > 0 && messages[0]!.role === 'system') {
    sp('<|im_start|>system\n');
    dt(messages[0]!.content);
    sp('<|im_end|>\n');
  } else sp('<|im_start|>system\n' + NANBEIGE_DEFAULT_SYSTEM + '<|im_end|>\n');
  let lastQuery = messages.length - 1;
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i]!;
    if (m.role === 'user' && !(m.content.startsWith('<tool_response>') && m.content.endsWith('</tool_response>'))) {
      lastQuery = i;
      break;
    }
  }
  messages.forEach((m, i) => {
    if (m.role === 'system') {
      if (i !== 0) throw new Error('System message must be at the beginning.');
    } else if (m.role === 'assistant') {
      let content = m.content;
      let reasoning = '';
      if (typeof m.reasoning_content === 'string') reasoning = m.reasoning_content;
      else if (content.includes('</think>')) {
        const parts = content.split('</think>');
        const head = rstripNl(parts[0]!).split('<think>');
        reasoning = lstripNl(head[head.length - 1]!);
        content = rstripNl(lstripNl(parts[parts.length - 1]!));
      }
      content = pyStrip(content);
      reasoning = pyStrip(reasoning);
      sp('<|im_start|>assistant\n<think>\n');
      if (opts.preserveThinking === false && i < lastQuery) sp('\n</think>\n\n');
      else {
        dt(reasoning);
        sp('\n</think>\n\n');
      }
      dt(content);
      sp('<|im_end|>\n');
    } else if (m.role === 'tool') {
      if (i > 0 && messages[i - 1]!.role !== 'tool') sp('<|im_start|>user');
      sp('\n<tool_response>\n');
      dt(m.content);
      sp('\n</tool_response>');
      if (i === messages.length - 1 || messages[i + 1]!.role !== 'tool') sp('<|im_end|>\n');
    } else if ((m.role as string) !== '') {
      sp('<|im_start|>' + m.role + '\n');
      dt(m.content);
      sp('<|im_end|>\n');
    }
  });
  if (opts.addGenerationPrompt) sp('<|im_start|>assistant\n' + (opts.enableThinking === false ? '<think>\n\n</think>\n\n' : '<think>\n'));
  return segs;
}

/** Conversation segments for any template (qwen3 / qwen3_5: one scaffolding segment, the rendered template). */
export function chatSegments(messages: ChatMessage[], opts?: RenderChatOptions): ChatSegment[] {
  if (opts?.template === 'qwen4') return qwen4ChatSegments(messages, opts);
  if (opts?.template === 'nanbeige') return nanbeigeChatSegments(messages, opts);
  return [{ text: renderChat(messages, opts), allowSpecial: true }];
}

/** Token ids of a conversation (each segment tokenized on its own, without BOS/EOS post-processing). */
export function encodeChat(tok: SegmentTokenizer, messages: ChatMessage[], opts?: RenderChatOptions): number[] {
  // qwen3 / qwen3_5: the rendered template string encoded as before (control tokens recognized everywhere)
  if (opts?.template === 'nanbeige') {
    if (!tok.encodeSegments) throw new Error("template 'nanbeige' needs a SentencePiece tokenizer (use tokenizerFromJson)");
    return tok.encodeSegments(chatSegments(messages, opts), { addSpecialTokens: false });
  }
  if (opts?.template !== 'qwen4') return tok.encode(renderChat(messages, opts));
  const ids: number[] = [];
  for (const s of chatSegments(messages, opts)) for (const id of tok.encode(s.text, { allowSpecial: s.allowSpecial, addSpecialTokens: false })) ids.push(id);
  return ids;
}

const lstripNl = (s: string) => s.replace(/^\n+/, '');
const rstripNl = (s: string) => s.replace(/\n+$/, '');
const stripNl = (s: string) => lstripNl(rstripNl(s));

export function renderChat(messages: ChatMessage[], opts?: RenderChatOptions): string {
  if (opts?.template === 'qwen4') return qwen4ChatSegments(messages, opts).map((s) => s.text).join('');
  if (opts?.template === 'nanbeige') return nanbeigeChatSegments(messages, opts).map((s) => s.text).join('');
  if (opts?.template === 'qwen3_5') return renderQwen35(messages, opts);
  let out = '';
  if (messages.length > 0 && messages[0]!.role === 'system') {
    out += '<|im_start|>system\n' + messages[0]!.content + '<|im_end|>\n';
  }
  // index of the last user query (template: user message that is not a <tool_response> wrapper)
  let lastQueryIndex = messages.length - 1;
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i]!;
    if (
      m.role === 'user' &&
      !(m.content.startsWith('<tool_response>') && m.content.endsWith('</tool_response>'))
    ) {
      lastQueryIndex = i;
      break;
    }
  }
  for (let i = 0; i < messages.length; i++) {
    const m = messages[i]!;
    let content = m.content;
    if (m.role === 'user' || (m.role === 'system' && i !== 0)) {
      out += '<|im_start|>' + m.role + '\n' + content + '<|im_end|>\n';
    } else if (m.role === 'assistant') {
      let reasoning = '';
      if (typeof m.reasoning_content === 'string') {
        reasoning = m.reasoning_content;
      } else if (content.includes('</think>')) {
        const parts = content.split('</think>');
        const head = rstripNl(parts[0]!).split('<think>');
        reasoning = lstripNl(head[head.length - 1]!);
        content = lstripNl(parts[parts.length - 1]!);
      }
      if (i > lastQueryIndex && (i === messages.length - 1 || reasoning)) {
        out += '<|im_start|>assistant\n<think>\n' + stripNl(reasoning) + '\n</think>\n\n' + lstripNl(content);
      } else {
        out += '<|im_start|>assistant\n' + content;
      }
      out += '<|im_end|>\n';
    }
  }
  if (opts?.addGenerationPrompt) {
    out += '<|im_start|>assistant\n';
    if (opts.enableThinking === false) out += '<think>\n\n</think>\n\n';
  }
  return out;
}
