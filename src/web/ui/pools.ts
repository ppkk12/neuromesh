/**
 * Public pools (sidebar list), the "GPU memory to lend" slider and the credit summary. DOM only; the numbers come
 * from the signaling server (`GET /pools`, `credit` messages), never from this page.
 */
import { LEND_STEPS_GIB, type PoolStats, type PublicPool } from '../../net/credits.js';
import { el } from './format.js';

/** `wss://host/signal` -> `https://host/pools` (same host and path prefix as the signaling endpoint) */
export function poolsUrlOf(signalUrl: string): string | null {
  try {
    const u = new URL(signalUrl);
    u.protocol = u.protocol === 'wss:' ? 'https:' : 'http:';
    u.pathname = u.pathname.replace(/\/signal\/?$/, '') + '/pools';
    u.search = '';
    return u.href;
  } catch {
    return null;
  }
}

/** parse a `/pools` response: only well-formed entries of known pools */
export function parsePools(v: unknown, known: readonly PublicPool[]): Map<string, PoolStats> {
  const out = new Map<string, PoolStats>();
  const list = v && typeof v === 'object' && Array.isArray((v as { pools?: unknown }).pools) ? (v as { pools: unknown[] }).pools : [];
  const n = (x: unknown) => (typeof x === 'number' && Number.isFinite(x) && x >= 0 ? x : 0);
  for (const p of list) {
    if (!p || typeof p !== 'object') continue;
    const r = p as Record<string, unknown>;
    if (typeof r.id !== 'string' || !known.some((k) => k.id === r.id)) continue;
    out.set(r.id, { id: r.id, devices: Math.floor(n(r.devices)), compute: Math.floor(n(r.compute)), lentGiB: n(r.lentGiB) });
  }
  return out;
}

const fmtGiB = (g: number) => (g >= 10 || Number.isInteger(g) ? g.toFixed(0) : g.toFixed(1));

export function renderPools(root: HTMLElement, pools: readonly PublicPool[], stats: Map<string, PoolStats> | null, current: string, onPick: (id: string) => void): void {
  root.replaceChildren(
    ...pools.map((p) => {
      const s = stats?.get(p.id);
      const li = el('li');
      const b = el('button', 'room-item pool-item');
      b.type = 'button';
      b.dataset.pool = p.id;
      if (p.id === current) b.setAttribute('aria-current', 'true');
      const text = el('span', 'pool-text');
      const sub = el('span', 'pool-sub');
      const dot = el('span', s && s.devices > 0 ? 'sdot is-live' : 'sdot');
      sub.append(dot, el('span', 'num', s ? `${s.devices} 台 · ${fmtGiB(s.lentGiB)} GB` : stats ? '0 台 · 0 GB' : '—'));
      text.append(el('span', 'pool-name', p.label), sub);
      b.append(text);
      b.title = s ? `${p.label}: オンライン ${s.devices} 台（計算 ${s.compute}）・貸出メモリ合計 ${fmtGiB(s.lentGiB)} GB` : p.label;
      b.addEventListener('click', () => onPick(p.id));
      li.append(b);
      return li;
    }),
  );
}

/** A labelled range input over LEND_STEPS_GIB; several instances stay in sync through `set`. */
export class LendSlider {
  readonly root: HTMLElement;
  private readonly input: HTMLInputElement;
  private readonly out: HTMLElement;
  constructor(id: string, gib: number, private readonly onChange: (gib: number) => void, label = '貸し出す GPU メモリ上限') {
    this.root = el('div', 'lend');
    const head = el('div', 'lend-head');
    const lab = el('label', 'lend-label', label);
    lab.htmlFor = id;
    this.out = el('output', 'lend-value num');
    this.out.setAttribute('for', id);
    head.append(lab, this.out);
    this.input = el('input', 'lend-range') as HTMLInputElement;
    Object.assign(this.input, { type: 'range', id, min: '0', max: String(LEND_STEPS_GIB.length - 1), step: '1' });
    const ticks = el('div', 'lend-ticks');
    for (const g of LEND_STEPS_GIB) ticks.append(el('span', '', String(g)));
    this.input.addEventListener('input', () => {
      const g = LEND_STEPS_GIB[Number(this.input.value)] ?? LEND_STEPS_GIB[0];
      this.show(g);
      this.onChange(g);
    });
    this.root.append(head, this.input, ticks);
    this.set(gib);
  }
  set(gib: number): void {
    let i = LEND_STEPS_GIB.findIndex((g) => g >= gib);
    if (i < 0) i = LEND_STEPS_GIB.length - 1;
    this.input.value = String(i);
    this.show(LEND_STEPS_GIB[i]);
  }
  private show(g: number): void {
    this.out.textContent = `${g} GB`;
    this.input.setAttribute('aria-valuetext', `${g} GB`);
  }
}

export interface CreditSummary {
  balance: number;
  tierName: string;
  tier: number;
  next: number | null;
  /** lending right now (GiB), or 0 */
  lending: number;
  rate: number;
}

/** sidebar footer: balance, tier, lending */
export function renderCredit(root: HTMLElement, c: CreditSummary | null, lendSetting: number): void {
  if (!c) {
    root.replaceChildren(el('div', 'credit-row', ''), el('div', 'credit-sub', `貸出設定 ${lendSetting} GB · Contribute で参加するとクレジットが貯まります`));
    root.querySelector('.credit-row')!.append(el('span', 'credit-k', 'クレジット'), el('span', 'credit-v num', '—'));
    return;
  }
  const row = el('div', 'credit-row');
  row.append(el('span', 'credit-k', 'クレジット'), el('span', 'credit-v num', c.balance.toFixed(1)), el('span', `tier tier-${c.tier}`, c.tierName));
  const bar = el('div', 'credit-bar');
  const fill = el('div', 'credit-fill');
  const lo = c.tier === 0 ? 0 : c.tier === 1 ? 30 : 300;
  fill.style.width = `${c.next === null ? 100 : Math.max(2, Math.min(100, ((c.balance - lo) / (c.next - lo)) * 100))}%`;
  bar.append(fill);
  bar.title = c.next === null ? '最上位ティア' : `次のティアまで ${(c.next - c.balance).toFixed(1)} cr`;
  const sub = el('div', 'credit-sub num', c.lending > 0 ? `${c.lending} GB 貸出中 · +${c.rate.toFixed(1)} cr/分` : `貸出設定 ${lendSetting} GB · 貸出していません`);
  root.replaceChildren(row, bar, sub);
}
