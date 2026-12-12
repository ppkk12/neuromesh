/** Contribute mode: one centered card — join with one tap, assigned layers, processed tokens, contribution, leave. */
import { el, formatBytes, formatInt, formatLayerRanges, STATUS_LABEL } from './format.js';
import type { NodeStatus } from './types.js';

export interface ContributeState {
  joined: boolean;
  busy: boolean;
  status: NodeStatus | 'waiting' | 'off';
  roomName: string;
  backend: string;
  gpu: string | null;
  layers: { start: number; end: number } | null;
  /** tokens that went through this device's layers */
  tokens: number;
  /** layer-tokens computed for other devices (tokens × layers), measured on this device */
  contribution: number;
  memBytes: number | null;
  origins: number;
  /** mutual aid: this tab's chat (origin) is paired with this compute node; layer-tokens others computed for it */
  mutualAid?: { paired: boolean; received: number };
  message?: string;
}

const ICON = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="4" y="5" width="16" height="11" rx="2" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M9 20h6M12 16v4" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>';

export class ContributeCard {
  private readonly card: HTMLElement;
  private readonly body: HTMLElement;
  /** one stable button: rebuilding it would drop keyboard focus and presses that straddle an update */
  private readonly btn: HTMLButtonElement;
  private joined = false;

  /** `extra`: a stable control shown above the button (the lend slider) */
  constructor(root: HTMLElement, private readonly on: { join(): void; leave(): void }, extra?: HTMLElement) {
    this.card = el('div', 'card contrib-card');
    this.body = el('div', 'cc-body');
    const actions = el('div', 'cc-actions');
    this.btn = el('button', 'btn btn-primary btn-lg btn-block') as HTMLButtonElement;
    this.btn.type = 'button';
    this.btn.addEventListener('click', () => (this.joined ? this.on.leave() : this.on.join()));
    actions.append(this.btn);
    this.card.append(this.body, ...(extra ? [extra] : []), actions);
    root.replaceChildren(this.card);
  }

  update(s: ContributeState): void {
    const head = el('div', 'cc-head');
    const icon = el('div', 'cc-icon');
    icon.innerHTML = ICON;
    const ht = el('div');
    ht.append(el('h2', 'cc-title', s.joined ? '計算を提供中' : 'このデバイスで計算を提供'), el('p', 'cc-sub', `${s.roomName} · ${s.gpu ?? s.backend}`));
    head.append(icon, ht);

    const st = el('div', 'cc-state');
    const dotCls = s.status === 'ready' ? 'sdot is-live' : s.status === 'computing' ? 'sdot is-busy' : s.status === 'loading' || s.status === 'connecting' ? 'sdot is-warn' : s.status === 'lost' ? 'sdot is-error' : 'sdot';
    st.append(el('span', dotCls), el('span', '', s.status === 'off' ? '未参加' : s.status === 'waiting' ? '割り当て待ち' : STATUS_LABEL[s.status]));

    const grid = el('div', 'cc-grid');
    const stat = (k: string, v: string, u = '') => {
      const d = el('div', 'cc-stat');
      const val = el('div', 'cc-stat-v', v);
      if (u) val.append(el('span', 'cc-stat-u', u));
      d.append(el('div', 'cc-stat-k', k), val);
      grid.append(d);
    };
    stat('担当レイヤー', s.layers ? formatLayerRanges([s.layers]) : '—');
    stat('処理トークン', formatInt(s.tokens));
    stat('貢献スコア', formatInt(s.contribution), 'layer·tok');
    stat('使用メモリ', s.memBytes ? formatBytes(s.memBytes) : '—');

    const note = el('p', 'cc-note', s.message ?? 'このデバイスには中間層の重みと中間活性値だけが届きます。質問・回答のテキストは届きません。');
    const aid = s.mutualAid?.paired
      ? el('p', 'cc-note cc-aid', `互助モード: 他の端末から受けた計算 ${formatInt(s.mutualAid.received)} layer·tok。計算を提供した相手の質問は、このデバイスで優先して処理されます（相手からも同様）。`)
      : null;
    this.body.replaceChildren(head, st, grid, note, ...(aid ? [aid] : []));

    this.joined = s.joined;
    this.btn.className = s.joined ? 'btn btn-danger btn-lg btn-block' : 'btn btn-primary btn-lg btn-block';
    this.btn.textContent = s.joined ? 'Leave' : '参加して計算を提供';
    this.btn.id = s.joined ? 'contribute-leave' : 'contribute-join';
    this.btn.disabled = s.busy;
  }
}
