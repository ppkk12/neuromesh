/**
 * NeuroMesh v2 web UI: chat with the DeepSeek pool (WSS via the Durable Object), local history (IndexedDB),
 * presets / character cards, credit card with PC <-> phone link codes, and the Contribute page.
 * Conversations stay in this browser; the pool only relays them while a job runs.
 */
import { MODEL_LABEL } from '../pool/constants.js';
import { PoolClient, PoolError, poolWsUrl } from '../pool/client.js';
import { formatLinkCode, linkCodeFromHash, normalizeLinkCode } from '../pool/linkcode.js';
import { type ChatMessage, type CreditInfo, CREDIT_TOKEN_RE, newCreditToken } from '../pool/protocol.js';
import { cardSystemPrompt, macros, parseCharCard } from './charcard.js';
import { type Os, commandsFor, detectOs, launcherAssets, oneLiner } from './commands.js';
import { renderMarkdown } from './markdown.js';
import { renderQr } from './qr.js';
import {
  type Conversation,
  type Msg,
  type Preset,
  deleteConversation,
  deletePreset,
  listConversations,
  listPresets,
  saveConversation,
  savePreset,
  uid,
  wipeConversations,
} from './store.js';

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const el = <K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};

// ---- identity (anonymous credit token, inherited from v1: same localStorage key) -----------------------------
const TOKEN_KEY = 'nm.credit-token';
function deviceToken(): string {
  let t: string | null = null;
  try {
    t = localStorage.getItem(TOKEN_KEY);
  } catch {
    /* private mode */
  }
  if (t && CREDIT_TOKEN_RE.test(t)) return t;
  t = newCreditToken();
  try {
    localStorage.setItem(TOKEN_KEY, t);
  } catch {
    /* a fresh token per load */
  }
  return t;
}
const token = deviceToken();
const api = (path: string, init: RequestInit = {}) =>
  fetch(path, { ...init, headers: { authorization: `Bearer ${token}`, 'content-type': 'application/json', ...(init.headers ?? {}) } });

interface PoolStats {
  workers: number;
  connecting: number;
  slots: number;
  busy: number;
  memGiB: number;
  maxCtx: number;
  queue: { priority: number; free: number };
  running: number;
}

const state = {
  convs: [] as Conversation[],
  current: null as Conversation | null,
  presets: [] as Preset[],
  presetId: localStorage.getItem('nm.preset') ?? 'general',
  gen: null as null | { cancel(): void; convId: string },
  credit: null as CreditInfo | null,
  stats: null as PoolStats | null,
  os: detectOs(navigator.userAgent) as Os,
};

const pool = new PoolClient({
  url: poolWsUrl(location.origin, 'client'),
  token,
  client: 'web',
  onCredit: (c) => {
    state.credit = c;
    renderCredit();
  },
});

// ---- credit card -----------------------------------------------------------------------------------------------
function renderCredit(): void {
  const c = state.credit;
  const card = $('credit-card');
  card.replaceChildren();
  const top = el('div', 'cr-top');
  top.append(el('span', 'cr-bal', c ? c.balance.toFixed(2) : '–'), el('span', `cr-tier${c?.priority ? ' is-priority' : ''}`, c ? (c.priority ? '優先キュー' : '無料キュー') : '…'));
  const sub = el('div', 'cr-sub', c ? `クレジット（${c.tierName}）· GPU を貸すと貯まり、質問が優先されます` : '接続中…');
  const sync = el('button', 'btn btn-secondary btn-block', 'PC ↔ スマホ同期（QR / コード）');
  sync.type = 'button';
  sync.onclick = () => openSync();
  card.append(top, sub, sync);
  $('st-credit').textContent = c ? c.balance.toFixed(1) : '–';
}

async function refreshCredit(): Promise<void> {
  try {
    const r = await api('/api/credit');
    if (r.ok) {
      state.credit = (await r.json()) as CreditInfo;
      renderCredit();
    }
  } catch {
    /* offline */
  }
}

// ---- pool stats --------------------------------------------------------------------------------------------------
async function refreshStats(): Promise<void> {
  try {
    const r = await fetch('/api/pool', { cache: 'no-store' });
    state.stats = r.ok ? ((await r.json()) as PoolStats) : null;
  } catch {
    state.stats = null;
  }
  renderStats();
}

function renderStats(): void {
  const s = state.stats;
  const pill = $('pool-pill');
  pill.classList.toggle('is-live', !!s && s.workers > 0);
  pill.classList.toggle('is-warn', !!s && s.workers === 0);
  pill.classList.toggle('is-error', !s);
  $('pill-text').textContent = s ? `ワーカー ${s.workers} · 待機 ${s.queue.priority + s.queue.free}` : 'オフライン';
  $('st-workers').textContent = s ? String(s.workers) : '–';
  $('st-queue').textContent = s ? String(s.queue.priority + s.queue.free) : '–';
  $('no-workers').hidden = !s || s.workers > 0;
  if (!$('contribute-mode').hidden) renderContributeStats();
}

// ---- conversations -------------------------------------------------------------------------------------------------
const presetOf = (id: string): Preset => state.presets.find((p) => p.id === id) ?? state.presets[0]!;

function newConversation(): Conversation {
  const p = presetOf(state.presetId);
  const c: Conversation = { id: uid(), title: '新しい会話', presetId: p.id, messages: [], updatedAt: Date.now() };
  if (p.greeting) c.messages.push({ id: uid(), role: 'assistant', content: p.greeting });
  return c;
}

async function persist(c: Conversation): Promise<void> {
  c.updatedAt = Date.now();
  if (c.title === '新しい会話') {
    const first = c.messages.find((m) => m.role === 'user');
    if (first) c.title = first.content.replace(/\s+/g, ' ').slice(0, 40);
  }
  if (!c.messages.some((m) => m.role === 'user')) return; // nothing worth keeping yet
  await saveConversation(c);
  if (!state.convs.some((x) => x.id === c.id)) state.convs.unshift(c);
  state.convs.sort((a, b) => b.updatedAt - a.updatedAt);
  renderConvList();
}

function renderConvList(): void {
  const ul = $('conv-list');
  ul.replaceChildren();
  if (!state.convs.length) ul.append(el('li', 'empty-note', 'まだ会話はありません'));
  for (const c of state.convs) {
    const li = el('li', 'conv-item');
    if (state.current?.id === c.id) li.setAttribute('aria-current', 'true');
    const open = el('button', 'conv-open', c.title);
    open.type = 'button';
    open.onclick = () => {
      select(c);
      closeSidebar();
    };
    const del = el('button', 'icon-btn conv-del', '×');
    del.type = 'button';
    del.setAttribute('aria-label', `「${c.title}」を削除`);
    del.onclick = async () => {
      await deleteConversation(c.id);
      state.convs = state.convs.filter((x) => x.id !== c.id);
      if (state.current?.id === c.id) select(newConversation());
      renderConvList();
    };
    li.append(open, del);
    ul.append(li);
  }
}

function select(c: Conversation): void {
  state.current = c;
  state.presetId = c.presetId;
  renderPresetChip();
  renderChat();
  renderConvList();
  showMode('chat');
}

// ---- chat rendering ---------------------------------------------------------------------------------------------------
const nodes = new Map<string, { root: HTMLElement; body: HTMLElement; reasoning: HTMLElement; meta: HTMLElement }>();

function renderChat(): void {
  const c = state.current!;
  const view = $('chat');
  view.replaceChildren();
  nodes.clear();
  $('hero').hidden = c.messages.some((m) => m.role === 'user');
  c.messages.forEach((m, i) => view.append(messageNode(c, m, i)));
}

function messageNode(c: Conversation, m: Msg, i: number): HTMLElement {
  const root = el('div', `msg ${m.role === 'user' ? 'msg-user' : 'msg-ai'}`);
  root.dataset.id = m.id;
  const reasoning = el('details', 'reasoning');
  reasoning.append(el('summary', '', '思考'), el('div'));
  reasoning.hidden = !m.reasoning;
  if (m.reasoning) (reasoning.lastChild as HTMLElement).textContent = m.reasoning;
  const body = el('div', 'msg-body');
  if (m.role === 'assistant') renderMarkdown(body, m.content);
  else body.textContent = m.content;
  const meta = el('span', 'msg-meta');
  const actions = el('div', 'msg-actions');
  const act = (label: string, f: () => void) => {
    const b = el('button', 'act', label);
    b.type = 'button';
    b.onclick = f;
    actions.append(b);
  };
  const busy = () => state.gen !== null;
  act('コピー', () => void navigator.clipboard?.writeText(m.content));
  act('編集', () => !busy() && editMessage(c, m, root, body));
  if (m.role === 'assistant') {
    act('リロール', () => !busy() && void reroll(c, i));
    act('続きを生成', () => !busy() && void generate(c, m, true));
  }
  actions.append(meta);
  root.append(reasoning, body, actions);
  nodes.set(m.id, { root, body, reasoning, meta });
  return root;
}

function editMessage(c: Conversation, m: Msg, root: HTMLElement, body: HTMLElement): void {
  const box = el('textarea', 'edit-box');
  box.value = m.content;
  const row = el('div', 'row gap');
  const save = el('button', 'btn btn-primary', m.role === 'user' ? '保存して再生成' : '保存');
  const saveCont = el('button', 'btn btn-secondary', '保存して続きを生成');
  const cancel = el('button', 'btn btn-ghost', 'キャンセル');
  for (const b of [save, saveCont, cancel]) b.type = 'button';
  row.append(save, ...(m.role === 'assistant' ? [saveCont] : []), cancel);
  body.replaceWith(box);
  root.querySelector('.msg-actions')!.replaceWith(row);
  box.focus();
  cancel.onclick = () => renderChat();
  save.onclick = async () => {
    m.content = box.value;
    m.partial = false;
    if (m.role === 'user') {
      const i = c.messages.indexOf(m);
      c.messages.splice(i + 1);
      const a: Msg = { id: uid(), role: 'assistant', content: '' };
      c.messages.push(a);
      renderChat();
      await generate(c, a, false);
    } else {
      await persist(c);
      renderChat();
    }
  };
  saveCont.onclick = async () => {
    m.content = box.value;
    renderChat();
    await generate(c, m, true);
  };
}

async function reroll(c: Conversation, i: number): Promise<void> {
  const m = c.messages[i]!;
  c.messages.splice(i + 1);
  m.content = '';
  m.reasoning = '';
  m.partial = false;
  renderChat();
  await generate(c, m, false);
}

let raf = 0;
function paint(m: Msg): void {
  if (raf) return;
  raf = requestAnimationFrame(() => {
    raf = 0;
    const n = nodes.get(m.id);
    if (!n) return;
    renderMarkdown(n.body, m.content);
    n.reasoning.hidden = !m.reasoning;
    (n.reasoning.lastChild as HTMLElement).textContent = m.reasoning ?? '';
    const sc = $('chat-scroll');
    if (sc.scrollHeight - sc.scrollTop - sc.clientHeight < 160) sc.scrollTop = sc.scrollHeight;
  });
}

function setStatus(s: string): void {
  $('status').textContent = s;
}

function setGenerating(on: boolean): void {
  $('send').hidden = on;
  $('stop').hidden = !on;
}

/**
 * Generate into `target` (an assistant message of `c`). cont: continue its current text (edit & continue / continue).
 * The request is the preset's system prompt + every message before `target` (+ target itself when continuing).
 */
async function generate(c: Conversation, target: Msg, cont: boolean): Promise<void> {
  if (state.gen) return;
  const p = presetOf(c.presetId);
  const i = c.messages.indexOf(target);
  const history = c.messages.slice(0, i).filter((m) => m.content.trim() !== '');
  const msgs: ChatMessage[] = [];
  if (p.system.trim()) msgs.push({ role: 'system', content: macros(p.system, p.name, 'User') });
  for (const m of history) msgs.push({ role: m.role, content: m.content });
  if (cont) msgs.push({ role: 'assistant', content: target.content });
  const base = cont ? target.content : '';
  if (!cont) {
    target.content = '';
    target.reasoning = '';
  }
  target.partial = false;
  const n = nodes.get(target.id);
  n?.root.classList.add('is-streaming');
  n?.root.querySelector('.msg-error')?.remove();
  setGenerating(true);
  setStatus('送信中…');
  const job = pool.chat(msgs, { temperature: p.temperature, max_tokens: p.maxTokens, reasoning: p.reasoning }, {
    onQueued(lane, pos, workers) {
      setStatus(`${lane === 'priority' ? '優先' : '無料'}キュー ${pos} 番目${workers === 0 ? ' · ワーカー 0 台（参加を待っています）' : ''}`);
    },
    onStart: () => setStatus('生成中…'),
    onDelta(cc, rr) {
      target.content += cc;
      if (rr) target.reasoning = (target.reasoning ?? '') + rr;
      paint(target);
    },
    onRequeued(reset) {
      if (reset) {
        target.content = base;
        target.reasoning = '';
        paint(target);
      }
      setStatus('ワーカーが切断されました — 別のワーカーで続きから再開します');
    },
  }, { continue: cont });
  state.gen = { cancel: job.cancel, convId: c.id };
  try {
    const r = await job.done;
    if (r.finish === 'cancelled') target.partial = true;
    const meta = `${r.usage.completion_tokens} tok${r.charged ? ` · −${r.charged.toFixed(2)} cr` : ''}${r.finish === 'length' ? ' · 上限で停止' : r.finish === 'cancelled' ? ' · 停止' : ''}`;
    setStatus('');
    state.gen = null;
    await persist(c);
    if (state.current === c) {
      renderChat();
      nodes.get(target.id)!.meta.textContent = meta;
    }
  } catch (e) {
    state.gen = null;
    target.partial = true;
    const msg = e instanceof PoolError ? errorText(e) : 'エラーが発生しました';
    setStatus('');
    await persist(c);
    if (state.current === c) {
      renderChat();
      nodes.get(target.id)?.root.append(el('div', 'msg-error', msg));
    }
  } finally {
    setGenerating(false);
    void refreshStats();
  }
}

function errorText(e: PoolError): string {
  switch (e.code) {
    case 'rate_limited': return '無料キューのレート制限です。少し待つか、GPU を貸してクレジットを貯めると優先キューを使えます。';
    case 'too_many_jobs': return '同時に実行できる生成数の上限です。前の生成が終わるのを待ってください。';
    case 'queue_full': return 'キューが満杯です。しばらくしてから再試行してください。';
    case 'queue_timeout': return '待機時間内にワーカーが空きませんでした。再試行してください。';
    case 'too_long': return `会話が長すぎます（${e.message}）。新しい会話にするか古いメッセージを消してください。`;
    case 'worker_lost': return 'ワーカーが続けて切断されました。リロールで再試行できます。';
    case 'disconnected': case 'connect_failed': case 'connect_timeout': return 'プールに接続できませんでした。通信を確認して再試行してください。';
    default: return `${e.code}: ${e.message}`;
  }
}

async function send(text: string): Promise<void> {
  const c = state.current!;
  c.messages.push({ id: uid(), role: 'user', content: text });
  const a: Msg = { id: uid(), role: 'assistant', content: '' };
  c.messages.push(a);
  renderChat();
  $('chat-scroll').scrollTop = $('chat-scroll').scrollHeight;
  await generate(c, a, false);
}

// ---- presets / settings ---------------------------------------------------------------------------------------------
function renderPresetChip(): void {
  const p = presetOf(state.presetId);
  const chip = $('preset-chip');
  chip.replaceChildren();
  if (p.avatar) {
    const img = el('img');
    img.src = p.avatar;
    img.alt = '';
    chip.append(img);
  }
  const b = el('button', 'link-btn', `${p.name}${p.reasoning ? ' · 推論 ON' : ''} · temp ${p.temperature}`);
  b.type = 'button';
  b.onclick = () => openSettings();
  chip.append(b);
}

function fillSettings(): void {
  const sel = $<HTMLSelectElement>('preset-select');
  sel.replaceChildren(...state.presets.map((p) => {
    const o = el('option', '', p.name);
    o.value = p.id;
    return o;
  }));
  sel.value = state.presetId;
  const p = presetOf(state.presetId);
  $<HTMLInputElement>('preset-name').value = p.name;
  $<HTMLTextAreaElement>('preset-system').value = p.system;
  $<HTMLInputElement>('preset-temp').value = String(p.temperature);
  $('temp-v').textContent = String(p.temperature);
  $<HTMLInputElement>('preset-max').value = String(p.maxTokens);
  $<HTMLInputElement>('preset-reasoning').checked = p.reasoning;
  $<HTMLButtonElement>('preset-delete').disabled = !!p.builtin;
}

function openSettings(): void {
  fillSettings();
  $('settings-msg').textContent = '';
  $<HTMLDialogElement>('settings').showModal();
}

function usePreset(id: string): void {
  state.presetId = id;
  localStorage.setItem('nm.preset', id);
  if (state.current) {
    state.current.presetId = id;
    // an empty conversation takes the new preset's greeting
    if (!state.current.messages.some((m) => m.role === 'user')) {
      const g = presetOf(id).greeting;
      state.current.messages = g ? [{ id: uid(), role: 'assistant', content: g }] : [];
      renderChat();
    }
  }
  renderPresetChip();
}

function readSettings(p: Preset): Preset {
  return {
    ...p,
    name: $<HTMLInputElement>('preset-name').value.trim() || p.name,
    system: $<HTMLTextAreaElement>('preset-system').value,
    temperature: Number($<HTMLInputElement>('preset-temp').value),
    maxTokens: Math.max(16, Math.min(8192, Number($<HTMLInputElement>('preset-max').value) || 1024)),
    reasoning: $<HTMLInputElement>('preset-reasoning').checked,
  };
}

async function reloadPresets(): Promise<void> {
  state.presets = await listPresets();
  if (!state.presets.some((p) => p.id === state.presetId)) state.presetId = 'general';
}

/** a small square avatar (data URL) from an image file */
async function avatarOf(file: File): Promise<string | undefined> {
  try {
    const bmp = await createImageBitmap(file);
    const s = 96;
    const cv = document.createElement('canvas');
    cv.width = cv.height = s;
    const k = Math.max(s / bmp.width, s / bmp.height);
    cv.getContext('2d')!.drawImage(bmp, (s - bmp.width * k) / 2, (s - bmp.height * k) / 2, bmp.width * k, bmp.height * k);
    return cv.toDataURL('image/webp', 0.85);
  } catch {
    return undefined;
  }
}

function wireSettings(): void {
  $<HTMLSelectElement>('preset-select').onchange = (e) => {
    usePreset((e.target as HTMLSelectElement).value);
    fillSettings();
  };
  $<HTMLInputElement>('preset-temp').oninput = (e) => ($('temp-v').textContent = (e.target as HTMLInputElement).value);
  $('preset-save').onclick = async () => {
    const p = readSettings(presetOf(state.presetId));
    await savePreset(p);
    await reloadPresets();
    usePreset(p.id);
    fillSettings();
    $('settings-msg').textContent = '保存しました（この端末の IndexedDB）';
  };
  $('preset-new').onclick = async () => {
    const p = { ...readSettings(presetOf(state.presetId)), id: uid(), builtin: false };
    p.name = `${p.name}（コピー）`;
    await savePreset(p);
    await reloadPresets();
    usePreset(p.id);
    fillSettings();
  };
  $('preset-delete').onclick = async () => {
    const p = presetOf(state.presetId);
    if (p.builtin) return;
    await deletePreset(p.id);
    await reloadPresets();
    usePreset('general');
    fillSettings();
  };
  $<HTMLInputElement>('card-file').onchange = async (e) => {
    const input = e.target as HTMLInputElement;
    const f = input.files?.[0];
    input.value = '';
    if (!f) return;
    try {
      const card = parseCharCard(new Uint8Array(await f.arrayBuffer()));
      const avatar = f.type === 'image/png' || f.name.toLowerCase().endsWith('.png') ? await avatarOf(f) : undefined;
      const p: Preset = {
        id: uid(), name: card.name, system: cardSystemPrompt(card), temperature: 0.9, maxTokens: 1024, reasoning: false,
        ...(card.firstMes ? { greeting: macros(card.firstMes, card.name, 'User') } : {}), ...(avatar ? { avatar } : {}),
      };
      await savePreset(p);
      await reloadPresets();
      usePreset(p.id);
      fillSettings();
      $('settings-msg').textContent = `キャラクター「${card.name}」を読み込みました`;
    } catch (err) {
      $('settings-msg').textContent = `読み込めませんでした: ${err instanceof Error ? err.message : String(err)}`;
    }
  };
}

// ---- PC <-> phone sync ---------------------------------------------------------------------------------------------------
let syncTimer = 0;
function openSync(tab: 'issue' | 'enter' = 'issue'): void {
  syncTab(tab);
  $('sync-msg').textContent = '';
  $<HTMLDialogElement>('sync').showModal();
}

function syncTab(tab: 'issue' | 'enter'): void {
  $('sync-tab-issue').setAttribute('aria-selected', String(tab === 'issue'));
  $('sync-tab-enter').setAttribute('aria-selected', String(tab === 'enter'));
  $('sync-issue').hidden = tab !== 'issue';
  $('sync-enter').hidden = tab !== 'enter';
}

async function makeLink(): Promise<void> {
  const r = await api('/api/link', { method: 'POST', body: '{}' });
  const j = (await r.json()) as { code?: string; expiresAt?: number; error?: { message: string } };
  if (!r.ok || !j.code) {
    $('sync-msg').textContent = j.error?.message ?? 'コードを発行できませんでした';
    return;
  }
  const url = `${location.origin}/#link=${j.code}`;
  await renderQr($('sync-qr'), url, 'リンク用 QR コード');
  $('sync-code').textContent = j.code;
  clearInterval(syncTimer);
  const tick = () => {
    const s = Math.max(0, Math.round((j.expiresAt! - Date.now()) / 1000));
    $('sync-exp').textContent = s > 0 ? `スマホのカメラで QR を読み取るか、コードを入力してください（残り ${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}）` : '期限切れです。もう一度発行してください。';
    if (s <= 0) {
      clearInterval(syncTimer);
      $('sync-qr').replaceChildren();
      $('sync-code').textContent = '';
    }
  };
  tick();
  syncTimer = window.setInterval(tick, 1000);
}

async function redeem(code: string): Promise<boolean> {
  const c = normalizeLinkCode(code);
  if (!c) {
    $('sync-msg').textContent = 'コードは 8 文字（XXXX-XXXX）です';
    return false;
  }
  const r = await api('/api/link/redeem', { method: 'POST', body: JSON.stringify({ code: c }) });
  const j = (await r.json()) as CreditInfo & { error?: { message: string } };
  if (!r.ok) {
    $('sync-msg').textContent = j.error?.message ?? 'リンクできませんでした';
    return false;
  }
  state.credit = j;
  renderCredit();
  $('sync-msg').textContent = `リンクしました。クレジット ${j.balance.toFixed(2)} を共有しています。`;
  return true;
}

async function scanQr(): Promise<void> {
  const BD = (window as unknown as { BarcodeDetector?: new (o: { formats: string[] }) => { detect(v: HTMLVideoElement): Promise<{ rawValue: string }[]> } }).BarcodeDetector;
  if (!BD) return;
  const video = $<HTMLVideoElement>('sync-video');
  let stream: MediaStream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });
  } catch {
    $('sync-msg').textContent = 'カメラを使えませんでした。コードを入力してください。';
    return;
  }
  video.srcObject = stream;
  video.hidden = false;
  await video.play();
  const det = new BD({ formats: ['qr_code'] });
  const stop = () => {
    stream.getTracks().forEach((t) => t.stop());
    video.hidden = true;
  };
  const t0 = Date.now();
  const loop = async () => {
    if (!$<HTMLDialogElement>('sync').open || Date.now() - t0 > 60_000) return stop();
    try {
      const found = await det.detect(video);
      const raw = found[0]?.rawValue;
      if (raw) {
        stop();
        let code: string | null = null;
        try {
          code = linkCodeFromHash(new URL(raw).hash);
        } catch {
          code = normalizeLinkCode(raw);
        }
        if (code) {
          $<HTMLInputElement>('sync-input').value = formatLinkCode(code);
          await redeem(code);
        } else $('sync-msg').textContent = 'NeuroMesh のリンク QR ではありません';
        return;
      }
    } catch {
      /* next frame */
    }
    requestAnimationFrame(() => void loop());
  };
  void loop();
}

function wireSync(): void {
  $('sync-tab-issue').onclick = () => syncTab('issue');
  $('sync-tab-enter').onclick = () => syncTab('enter');
  $('sync-make').onclick = () => void makeLink();
  $('sync-redeem').onclick = () => void redeem($<HTMLInputElement>('sync-input').value);
  $('sync-scan').hidden = !('BarcodeDetector' in window) || !navigator.mediaDevices;
  $('sync-scan').onclick = () => void scanQr();
  $('sync-unlink').onclick = async () => {
    if (!confirm('この端末のリンクを解除しますか？（この端末は空の新しいクレジットに戻ります）')) return;
    const r = await api('/api/link/unlink', { method: 'POST', body: '{}' });
    if (r.ok) {
      state.credit = (await r.json()) as CreditInfo;
      renderCredit();
      $('sync-msg').textContent = 'リンクを解除しました';
    }
  };
  $<HTMLDialogElement>('sync').addEventListener('close', () => clearInterval(syncTimer));
}

/** opened from a link QR (`#link=XXXX-XXXX`): confirm, redeem, drop the fragment */
async function linkFromHash(): Promise<void> {
  const code = linkCodeFromHash(location.hash);
  if (!code) return;
  history.replaceState(null, '', location.pathname + location.search);
  openSync('enter');
  $<HTMLInputElement>('sync-input').value = formatLinkCode(code);
  if (confirm(`リンクコード ${formatLinkCode(code)} でこの端末を PC のクレジットにリンクしますか？`)) await redeem(code);
}

// ---- contribute page -------------------------------------------------------------------------------------------------
function cmdBox(text: string): HTMLElement {
  const d = el('div', 'cmd', text);
  const b = el('button', 'btn', 'コピー');
  b.type = 'button';
  b.onclick = () => void navigator.clipboard?.writeText(text).then(() => {
    b.textContent = 'コピー済み';
    setTimeout(() => (b.textContent = 'コピー'), 1200);
  });
  d.append(b);
  return d;
}

let statsBox: HTMLElement | null = null;
function renderContributeStats(): void {
  if (!statsBox) return;
  const s = state.stats;
  statsBox.replaceChildren();
  const kv = el('dl', 'kv');
  const item = (k: string, v: string) => {
    const d = el('div');
    d.append(el('dt', '', k), el('dd', '', v));
    kv.append(d);
  };
  item('オンラインワーカー', s ? String(s.workers) : '–');
  item('生成スロット', s ? `${s.busy}/${s.slots}` : '–');
  item('提供メモリ', s ? `${s.memGiB} GiB` : '–');
  item('待機（優先/無料）', s ? `${s.queue.priority}/${s.queue.free}` : '–');
  statsBox.append(kv);
  if (s && s.workers === 0) {
    statsBox.append(el('div', 'warn-box',
      'いまプールにワーカーがいません。チャットの質問はキューで待機し、最初のワーカーが参加した時点で処理が始まります。' +
      ' DeepSeek V4.1 Flash（IQ2_XXS）は本体 約 139 GB + Engram 110 GB（オンデマンド参照）。目安は VRAM + RAM の合計 160 GB 以上（例: 24 GB GPU + 192 GB RAM、または複数 PC を RPC で束ねる）。'));
  }
}

const OS_NAMES: Record<Os, string> = { windows: 'Windows', mac: 'macOS', linux: 'Linux' };

function osTabs(onChange: () => void): HTMLElement {
  const tabs = el('div', 'os-tabs');
  for (const os of ['windows', 'mac', 'linux'] as Os[]) {
    const b = el('button', 'seg-btn', OS_NAMES[os]);
    b.type = 'button';
    b.setAttribute('aria-selected', String(state.os === os));
    b.onclick = () => {
      state.os = os;
      onChange();
    };
    tabs.append(b);
  }
  return tabs;
}

function renderContribute(): void {
  const wrap = $('contribute');
  wrap.replaceChildren();

  // 1. one click: the launcher does pairing, hardware check, llama.cpp + model download and idle lending
  const start = el('section', 'card start-hero');
  const startBody = el('div', 'start-hero');
  const drawStart = () => {
    const assets = launcherAssets(state.os);
    const btns = el('div', 'start-buttons');
    assets.forEach((a, i) => {
      const link = el('a', `btn ${i === 0 ? 'btn-primary' : 'btn-secondary'} btn-hero`, i === 0 ? `ワンクリックで始める（${a.label} 版ランチャー）` : `${a.label} 版`);
      link.href = `/download/${a.file}`;
      link.setAttribute('download', a.file);
      btns.append(link);
    });
    const steps = el('ol', 'start-steps');
    const step = (t: string, d: string) => {
      const li = el('li');
      li.append(el('strong', '', t), document.createTextNode(d));
      steps.append(li);
    };
    step('ランチャーを起動', 'GPU・メモリ・ディスクを自動診断し、最適なモードを提案します。');
    step('ブラウザで「承認」', '開いたページのボタンを押すだけで、この PC があなたのクレジットに紐づきます。');
    step('寝ている間に自動で稼ぐ', 'llama.cpp とモデルを自動取得。操作していない間だけ貸し、触れば即停止します。');
    const one = el('div');
    one.style.display = 'grid';
    one.style.gap = '8px';
    one.append(
      el('h3', '', '警告なしで今すぐ起動（1 行コピペ）'),
      el('p', 'field-hint', state.os === 'windows' ? 'PowerShell に貼り付けて Enter。ダウンロード警告なしで、ランチャーを入れて起動します。' : 'ターミナルに貼り付けて Enter。ランチャーを入れて起動します。'),
      cmdBox(oneLiner(state.os, location.origin)),
    );
    startBody.replaceChildren(
      osTabs(drawStart),
      el('h2', '', `${OS_NAMES[state.os]} で GPU を貸してクレジットを貯める`),
      el('p', 'field-hint', 'トークンのコピペもコマンドの知識も要りません。ローカルのダッシュボード（http://127.0.0.1:11435/ui）で、貸出 ON / OFF・スケジュール・スマホ同期・SillyTavern / Claude Code 連携までクリックで操作できます。'),
      btns, steps, one,
    );
  };
  drawStart();
  start.append(startBody);

  // 2. pool status (zero-worker notice)
  const status = el('section', 'card');
  status.append(el('h2', '', `${MODEL_LABEL} プール`));
  statsBox = el('div');
  status.append(statsBox);
  renderContributeStats();

  // 3. manual setup for experts (token, llama-server, RPC)
  const adv = el('section', 'card');
  const det = el('details', 'advanced');
  det.append(el('summary', '', '上級者向け: 手動セットアップ（既存の llama-server・RPC・トークン）'));
  det.append(el('p', '', 'ワーカーはこのトークンでクレジットを貯めます（貸出時間 × 提供メモリ + 処理トークン数、サーバー側で計算）。下のコマンドに埋め込み済みです。他人に見せないでください。'));
  const row = el('div', 'token-row');
  const code = el('code', '', `${token.slice(0, 6)}${'•'.repeat(18)}`);
  const show = el('button', 'btn btn-secondary', '表示');
  show.type = 'button';
  show.onclick = () => {
    code.textContent = code.textContent!.includes('•') ? token : `${token.slice(0, 6)}${'•'.repeat(18)}`;
  };
  const copy = el('button', 'btn btn-secondary', 'コピー');
  copy.type = 'button';
  copy.onclick = () => void navigator.clipboard?.writeText(token);
  row.append(code, show, copy);
  const body = el('div');
  body.style.display = 'grid';
  body.style.gap = '10px';
  const drawAdv = () => {
    const c = commandsFor(state.os, location.origin, token);
    body.replaceChildren(
      osTabs(() => { drawAdv(); drawStart(); }),
      el('p', '', '前提: Node.js 22 以上と mainline llama.cpp（b12017 以降）。'),
      el('h3', '', '1. ワーカー CLI（単一ファイル・依存なし）'), cmdBox(c.download),
      el('h3', '', '2. モデル（推奨: Abiray GSQ-RCO IQ2_XXS、本体 138.6 GB + Engram 110.6 GB を shard 6 としてリンク）'), cmdBox(c.model),
      el('h3', '', '3. 起動（llama-server を自動起動して接続）'), cmdBox(c.start),
      el('p', '', 'すでに llama-server を動かしている場合:'), cmdBox(c.startExisting),
      el('h3', '', '複数台の PC で 1 つの DeepSeek を組む（llama.cpp RPC・信頼できる LAN 内のみ）'),
      el('p', '', 'メモリを貸すだけの PC で次を実行し、表示された host:port を主 PC の start に --rpc-peers host:port,… で渡します。'),
      cmdBox(c.rpc),
      el('h3', '', 'SillyTavern / Cline / Claude Code から使う（ローカル API ブリッジ）'), cmdBox(c.serve),
      el('p', '', 'OpenAI 互換: Base URL http://127.0.0.1:11435/v1 · モデル deepseek-v4.1-flash-uncensored。Claude Code: ANTHROPIC_BASE_URL=http://127.0.0.1:11435'),
    );
  };
  drawAdv();
  det.append(row, body);
  adv.append(det);

  const priv = el('section', 'card');
  priv.append(el('h2', '', 'プライバシー'));
  priv.append(el('p', '', '通信はすべて Cloudflare（Durable Object）経由の WSS 中継で、利用者とワーカーは互いの IP アドレスを知りません。サーバーはプロンプトと出力を保存・ログ出力しません（実行中のメモリ上のみ）。ランチャーとワーカーも既定でプロンプト・出力を表示・保存しません。ただしワーカーの PC 上ではプロンプトが処理されるため、機密情報は送らないでください。'));
  wrap.append(start, status, adv, priv);
}

// ---- device pairing (the launcher opened /?pair=<code>) ------------------------------------------------------------
async function pairFromQuery(): Promise<void> {
  const q = new URLSearchParams(location.search);
  const raw = q.get('pair');
  if (!raw) return;
  q.delete('pair');
  history.replaceState(null, '', location.pathname + (q.toString() ? `?${q}` : '') + location.hash);
  const code = normalizeLinkCode(raw);
  const dlg = $<HTMLDialogElement>('pair');
  const msg = $('pair-msg');
  const approve = $<HTMLButtonElement>('pair-approve');
  $('pair-code').textContent = code ? formatLinkCode(code) : raw.slice(0, 12);
  $('pair-actions').hidden = false;
  $('pair-done').hidden = true;
  $('pair-text').hidden = false;
  msg.textContent = '';
  let timer: ReturnType<typeof setInterval> | undefined;
  dlg.addEventListener('close', () => clearInterval(timer), { once: true });
  dlg.showModal();
  const fail = (t: string) => {
    msg.textContent = t;
    approve.disabled = true;
  };
  if (!code) return fail('ペアリングコードの形式が正しくありません。ランチャーの画面から開き直してください。');
  approve.disabled = true;
  $('pair-device').textContent = '確認中…';
  try {
    const r = await fetch(`/api/pair/info?code=${encodeURIComponent(code)}`);
    if (!r.ok) return fail('このペアリングコードは期限切れか無効です。ランチャーの「新しいコード」から開き直してください。');
    const info = (await r.json()) as { device: string; expiresAt: number; approved: boolean };
    $('pair-device').textContent = info.device;
    const tickExp = () => {
      const left = Math.max(0, Math.round((info.expiresAt - Date.now()) / 1000));
      $('pair-exp').textContent = left > 0 ? `あと ${Math.floor(left / 60)}:${String(left % 60).padStart(2, '0')} 有効` : '期限切れ';
      if (left === 0) fail('期限が切れました。ランチャーの「新しいコード」から開き直してください。');
    };
    tickExp();
    timer = setInterval(tickExp, 1000);
    approve.disabled = false;
  } catch {
    return fail('プールに接続できません。');
  }
  approve.onclick = async () => {
    approve.disabled = true;
    msg.textContent = '紐づけています…';
    try {
      const r = await fetch('/api/pair/approve', { method: 'POST', headers: { authorization: `Bearer ${token}`, 'content-type': 'application/json' }, body: JSON.stringify({ code }) });
      if (!r.ok) {
        const e = (await r.json().catch(() => null)) as { error?: { message?: string } } | null;
        msg.textContent = r.status === 429 ? '試行が多すぎます。1 分待ってからやり直してください。' : r.status === 404 ? '期限切れか無効なコードです。' : (e?.error?.message ?? '紐づけに失敗しました。');
        approve.disabled = r.status === 404;
        return;
      }
      clearInterval(timer);
      msg.textContent = '';
      $('pair-actions').hidden = true;
      $('pair-text').hidden = true;
      $('pair-done').hidden = false;
      void refreshCredit();
    } catch {
      msg.textContent = 'プールに接続できません。';
      approve.disabled = false;
    }
  };
}

// ---- shell ---------------------------------------------------------------------------------------------------------
function showMode(m: 'chat' | 'contribute'): void {
  $('mode-chat').setAttribute('aria-selected', String(m === 'chat'));
  $('mode-contribute').setAttribute('aria-selected', String(m === 'contribute'));
  $('chat-mode').hidden = m !== 'chat';
  $('contribute-mode').hidden = m !== 'contribute';
  if (m === 'contribute') renderContribute();
}

function closeSidebar(): void {
  $('sidebar').classList.remove('is-open');
  $('scrim').hidden = true;
  $('menu').setAttribute('aria-expanded', 'false');
}

async function boot(): Promise<void> {
  await reloadPresets();
  state.convs = await listConversations();
  select(newConversation());
  renderCredit();
  wireSettings();
  wireSync();

  $('mode-chat').onclick = () => showMode('chat');
  $('mode-contribute').onclick = () => {
    showMode('contribute');
    closeSidebar();
  };
  for (const b of document.querySelectorAll<HTMLElement>('[data-goto="contribute"]')) b.onclick = () => showMode('contribute');
  $('new-chat').onclick = () => {
    if (state.gen) return;
    select(newConversation());
    closeSidebar();
  };
  $('open-settings').onclick = () => openSettings();
  $('menu').onclick = () => {
    $('sidebar').classList.add('is-open');
    $('scrim').hidden = false;
    $('menu').setAttribute('aria-expanded', 'true');
  };
  $('scrim').onclick = closeSidebar;
  $('wipe').onclick = async () => {
    if (!confirm('この端末に保存した会話履歴をすべて消去します。元に戻せません。よろしいですか？')) return;
    state.gen?.cancel();
    await wipeConversations();
    state.convs = [];
    select(newConversation());
  };
  $('stop').onclick = () => state.gen?.cancel();
  const prompt = $<HTMLTextAreaElement>('prompt');
  const grow = () => {
    prompt.style.height = 'auto';
    prompt.style.height = `${Math.min(220, prompt.scrollHeight)}px`;
  };
  prompt.oninput = grow;
  prompt.onkeydown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      $<HTMLFormElement>('chat-form').requestSubmit();
    }
  };
  $<HTMLFormElement>('chat-form').onsubmit = (e) => {
    e.preventDefault();
    const text = prompt.value.trim();
    if (!text || state.gen) return;
    prompt.value = '';
    grow();
    void send(text);
  };

  void refreshStats();
  setInterval(() => void refreshStats(), 8000);
  void refreshCredit();
  pool.connect().catch(() => setStatus('プールに接続できません（再送信で再接続します）'));
  await pairFromQuery();
  await linkFromHash();
  window.addEventListener('hashchange', () => void linkFromHash());
}

void boot();
