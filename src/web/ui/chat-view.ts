/**
 * ChatView: user bubbles on the right, assistant answers as plain text in the column, streamed. Model
 * output is only ever inserted as text (Text nodes via appendData), never as HTML. Each finished
 * answer gets a quiet meta line (measured tok/s, devices, …) and a copy button. Auto-scroll follows
 * the stream unless the user scrolled up.
 */
import { el } from './format.js';

export interface AssistantStream {
  append(text: string): void;
  finish(meta: string[]): void;
  fail(message: string): void;
}

const COPY_SVG = '<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="5" y="5" width="8.5" height="8.5" rx="1.6" fill="none" stroke="currentColor" stroke-width="1.3"/><path d="M3 10.5V3.6C3 3.3 3.3 3 3.6 3h6.9" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linecap="round"/></svg>';

export class ChatView {
  constructor(
    private readonly root: HTMLElement,
    private readonly scroller: HTMLElement,
  ) {
    root.setAttribute('role', 'log');
    root.setAttribute('aria-live', 'off');
  }

  clear(): void {
    this.root.replaceChildren();
  }

  get empty(): boolean {
    return this.root.childElementCount === 0;
  }

  addUser(text: string): void {
    const msg = el('div', 'msg msg-user');
    msg.append(el('div', 'msg-body', text));
    this.root.append(msg);
    this.scrollToEnd(true);
  }

  startAssistant(): AssistantStream {
    const msg = el('div', 'msg msg-ai is-streaming');
    const body = el('div', 'msg-body');
    const txt = document.createTextNode('');
    body.append(txt);
    msg.append(body);
    this.root.append(msg);
    this.scrollToEnd(true);
    let done = false;
    const end = (cls: string) => {
      done = true;
      msg.classList.remove('is-streaming');
      msg.classList.add(cls);
    };
    return {
      append: (text: string) => {
        if (done || !text) return;
        const s = this.nearBottom();
        txt.appendData(text);
        if (s) this.scrollToEnd(false);
      },
      finish: (meta: string[]) => {
        if (done) return;
        const s = this.nearBottom();
        end('is-done');
        const line = el('div', 'msg-meta');
        for (const m of meta) line.append(el('span', '', m));
        const copy = el('button', 'copy');
        copy.type = 'button';
        copy.innerHTML = COPY_SVG;
        copy.append(el('span', '', 'コピー'));
        copy.setAttribute('aria-label', '回答をコピー');
        copy.addEventListener('click', () => {
          void navigator.clipboard?.writeText(txt.data).then(() => {
            copy.lastElementChild!.textContent = 'コピーしました';
            setTimeout(() => (copy.lastElementChild!.textContent = 'コピー'), 1500);
          });
        });
        line.append(copy);
        msg.append(line);
        if (s) this.scrollToEnd(false);
      },
      fail: (message: string) => {
        if (done) return;
        end('is-failed');
        msg.append(el('div', 'msg-error', message));
      },
    };
  }

  private nearBottom(): boolean {
    const r = this.scroller;
    return r.scrollHeight - r.scrollTop - r.clientHeight < 64;
  }

  private scrollToEnd(smooth: boolean): void {
    const behavior: ScrollBehavior = smooth && !(typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches) ? 'smooth' : 'auto';
    this.scroller.scrollTo({ top: this.scroller.scrollHeight, behavior });
  }
}
