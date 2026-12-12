/** EventLog: timestamped, colour-coded mesh events. Newest at the bottom, capped length, sticks to bottom. */
import { el } from './format.js';

export type EventKind = 'join' | 'leave' | 'heal' | 'plan' | 'spec' | 'info' | 'warn' | 'error';

const MAX_ENTRIES = 300;
const TAG: Record<EventKind, string> = {
  join: 'JOIN',
  leave: 'LEAVE',
  heal: 'HEAL',
  plan: 'PLAN',
  spec: 'SPEC',
  info: 'INFO',
  warn: 'WARN',
  error: 'ERROR',
};

export class EventLog {
  constructor(private readonly root: HTMLElement) {
    root.classList.add('event-log');
    root.setAttribute('role', 'log');
    root.setAttribute('aria-live', 'polite');
  }

  add(kind: EventKind, text: string): void {
    const atBottom = this.root.scrollHeight - this.root.scrollTop - this.root.clientHeight < 24;
    const d = new Date();
    const p2 = (n: number) => String(n).padStart(2, '0');
    const row = el('div', `log-row log-${kind}`);
    const time = el('time', 'log-time', `${p2(d.getHours())}:${p2(d.getMinutes())}:${p2(d.getSeconds())}`);
    time.dateTime = d.toISOString();
    row.append(time, el('span', 'log-tag', TAG[kind]), el('span', 'log-text', text));
    this.root.append(row);
    while (this.root.childElementCount > MAX_ENTRIES) this.root.firstElementChild?.remove();
    if (atBottom) this.root.scrollTop = this.root.scrollHeight;
  }
}
