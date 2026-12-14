/**
 * DeepSeek-style reasoning that arrives inside the content (`<think>…</think>`, or only a closing `</think>` when the
 * chat template opened the tag in the prompt). Pool workers normally send it separately as `reasoning_content`; this
 * covers BYOK endpoints and servers without a reasoning parser.
 */
export interface ThinkSplit {
  reasoning: string;
  content: string;
  /** the reasoning is still being streamed (opened, not closed yet) */
  thinking: boolean;
}

export function splitThink(raw: string): ThinkSplit {
  const lead = raw.match(/^\s*/)![0].length;
  if (raw.startsWith('<think>', lead)) {
    const end = raw.indexOf('</think>', lead + 7);
    if (end < 0) return { reasoning: raw.slice(lead + 7).replace(/^\n/, ''), content: '', thinking: true };
    return { reasoning: raw.slice(lead + 7, end).trim(), content: raw.slice(end + 8).replace(/^\s+/, ''), thinking: false };
  }
  // the template opened <think> already: everything before the first </think> is reasoning
  const end = raw.indexOf('</think>');
  if (end >= 0 && !raw.slice(0, end).includes('<think>')) {
    return { reasoning: raw.slice(0, end).trim(), content: raw.slice(end + 8).replace(/^\s+/, ''), thinking: false };
  }
  return { reasoning: '', content: raw, thinking: false };
}

/** what to show for a message: separate reasoning (reasoning_content) plus whatever was inline in the content */
export function displayParts(content: string, reasoning: string | undefined, streaming: boolean): ThinkSplit {
  const s = splitThink(content);
  const r = [reasoning ?? '', s.reasoning].filter(Boolean).join('\n\n');
  return { reasoning: r, content: s.content, thinking: s.thinking || (streaming && !!reasoning && s.content === '') };
}
