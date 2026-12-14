/**
 * Minimal, safe Markdown -> DOM (no innerHTML): fenced code blocks (with a copy button), inline code, **bold**,
 * *italic*, headings, list bullets and paragraphs. Enough for chat, coding answers and prose.
 */
import { t } from './i18n.js';

export function renderMarkdown(el: HTMLElement, src: string): void {
  const frag = document.createDocumentFragment();
  const lines = src.split('\n');
  let i = 0;
  let para: string[] = [];
  const flush = () => {
    if (!para.length) return;
    const p = document.createElement('p');
    para.forEach((l, k) => {
      if (k) p.append(document.createElement('br'));
      inline(p, l);
    });
    frag.append(p);
    para = [];
  };
  while (i < lines.length) {
    const line = lines[i]!;
    const fence = /^\s*```\s*([\w+#.-]*)/.exec(line);
    if (fence) {
      flush();
      const code: string[] = [];
      i++;
      while (i < lines.length && !/^\s*```\s*$/.test(lines[i]!)) code.push(lines[i++]!);
      i++; // closing fence (or end while streaming)
      frag.append(codeBlock(code.join('\n'), fence[1] ?? ''));
      continue;
    }
    const h = /^(#{1,4})\s+(.*)$/.exec(line);
    if (h) {
      flush();
      const e = document.createElement(`h${Math.min(6, h[1]!.length + 2)}`);
      inline(e, h[2]!);
      frag.append(e);
    } else if (/^\s*([-*+]|\d+\.)\s+/.test(line)) {
      flush();
      const d = document.createElement('div');
      d.className = 'md-li';
      inline(d, line.replace(/^\s*[-*+]\s+/, '• '));
      frag.append(d);
    } else if (line.trim() === '') flush();
    else para.push(line);
    i++;
  }
  flush();
  el.replaceChildren(frag);
}

function codeBlock(code: string, lang: string): HTMLElement {
  const wrap = document.createElement('div');
  wrap.className = 'md-code';
  const head = document.createElement('div');
  head.className = 'md-code-head';
  const l = document.createElement('span');
  l.className = 'md-lang';
  l.textContent = lang || 'text';
  const b = document.createElement('button');
  b.type = 'button';
  b.className = 'md-copy';
  b.textContent = t('copy');
  b.setAttribute('aria-label', `${t('copy')} (${lang || 'text'})`);
  b.onclick = () => {
    void navigator.clipboard?.writeText(code).then(() => {
      b.textContent = t('copied');
      b.classList.add('is-done');
      setTimeout(() => {
        b.textContent = t('copy');
        b.classList.remove('is-done');
      }, 1200);
    });
  };
  head.append(l, b);
  const pre = document.createElement('pre');
  const c = document.createElement('code');
  c.textContent = code;
  pre.append(c);
  wrap.append(head, pre);
  return wrap;
}

/** `code`, **bold**, *italic* */
function inline(el: HTMLElement, s: string): void {
  const re = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*\s][^*]*\*)/g;
  let last = 0;
  for (const m of s.matchAll(re)) {
    if (m.index! > last) el.append(s.slice(last, m.index));
    const t = m[0];
    let e: HTMLElement;
    if (t.startsWith('`')) {
      e = document.createElement('code');
      e.textContent = t.slice(1, -1);
    } else if (t.startsWith('**')) {
      e = document.createElement('strong');
      e.textContent = t.slice(2, -2);
    } else {
      e = document.createElement('em');
      e.textContent = t.slice(1, -1);
    }
    el.append(e);
    last = m.index! + t.length;
  }
  if (last < s.length) el.append(s.slice(last));
}
