/**
 * NeuroMesh v2 web UI: chat with the DeepSeek pool (WSS via the Durable Object), local history (IndexedDB) with JSON
 * backup, presets / character cards, collapsible reasoning, credit card with PC <-> phone link codes, and the
 * Contribute page. Japanese / English (i18n.ts), light / dark (theme.ts). When the pool has no workers the chat can
 * go to the user's own OpenAI-compatible API (byok.ts) straight from this browser.
 * Conversations stay in this browser; the pool only relays them while a job runs.
 */
import { MODEL_LABEL } from '../pool/constants.js';
import { PoolClient, PoolError, poolWsUrl } from '../pool/client.js';
import { formatLinkCode, linkCodeFromHash, normalizeLinkCode } from '../pool/linkcode.js';
import { type ChatMessage, type CreditInfo, CREDIT_TOKEN_RE, newCreditToken } from '../pool/protocol.js';
import { BackupError, backupFileName, makeBackup, parseBackup } from './backup.js';
import { ByokError, byokChat, forgetByok, loadByok, saveByok, useByok, validBase } from './byok.js';
import { cardSystemPrompt, macros, parseCharCard } from './charcard.js';
import { type Os, commandsFor, detectOs, launcherAssets, oneLiner } from './commands.js';
import { renderMarkdown } from './markdown.js';
import { type Key, type Lang, applyI18n, initLang, lang, setLang, t } from './i18n.js';
import { renderQr } from './qr.js';
import { type ThemePref, applyTheme, setThemePref, themePref, watchSystemTheme } from './theme.js';
import { displayParts, splitThink } from './think.js';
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
  saveConversations,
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
  top.append(el('span', 'cr-bal', c ? c.balance.toFixed(2) : '–'), el('span', `cr-tier${c?.priority ? ' is-priority' : ''}`, c ? (c.priority ? t('credit.priority') : t('credit.free')) : '…'));
  const sub = el('div', 'cr-sub', c ? t('credit.sub', { tier: c.tierName }) : t('credit.connecting'));
  const sync = el('button', 'btn btn-secondary btn-block', t('credit.sync'));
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
  $('pill-text').textContent = s ? t('pill.text', { w: s.workers, q: s.queue.priority + s.queue.free }) : t('pill.offline');
  $('st-workers').textContent = s ? String(s.workers) : '–';
  $('st-queue').textContent = s ? String(s.queue.priority + s.queue.free) : '–';
  $('no-workers').hidden = !s || s.workers > 0;
  // with no workers, point to the BYOK fallback (or say it is in use)
  const byok = useByok(loadByok(), 0);
  $('nw-byok').textContent = byok ? t('nw.byokOn') : t('nw.byok');
  $('nw-settings').hidden = byok;
  if (!$('contribute-mode').hidden) renderContributeStats();
}

// ---- conversations -------------------------------------------------------------------------------------------------
const presetOf = (id: string): Preset => state.presets.find((p) => p.id === id) ?? state.presets[0]!;

/** a conversation without a title yet shows "New chat" in the UI language (older saves used the Japanese label) */
const untitled = (title: string): boolean => title === '' || title === '新しい会話' || title === 'New chat';
const titleOf = (c: Conversation): string => (untitled(c.title) ? t('history.newTitle') : c.title);

function newConversation(): Conversation {
  const p = presetOf(state.presetId);
  const c: Conversation = { id: uid(), title: '', presetId: p.id, messages: [], updatedAt: Date.now() };
  if (p.greeting) c.messages.push({ id: uid(), role: 'assistant', content: p.greeting });
  return c;
}

async function persist(c: Conversation): Promise<void> {
  c.updatedAt = Date.now();
  if (untitled(c.title)) {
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
  if (!state.convs.length) ul.append(el('li', 'empty-note', t('history.empty')));
  for (const c of state.convs) {
    const li = el('li', 'conv-item');
    if (state.current?.id === c.id) li.setAttribute('aria-current', 'true');
    const open = el('button', 'conv-open', titleOf(c));
    open.type = 'button';
    open.onclick = () => {
      select(c);
      closeSidebar();
    };
    const del = el('button', 'icon-btn conv-del', '×');
    del.type = 'button';
    del.setAttribute('aria-label', t('history.delete', { title: titleOf(c) }));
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
interface Node { root: HTMLElement; body: HTMLElement; reasoning: HTMLDetailsElement; summary: HTMLElement; thought: HTMLElement; meta: HTMLElement }
const nodes = new Map<string, Node>();
/** reasoning panels the user opened (kept across re-renders; closed by default) */
const openThoughts = new Set<string>();
/** the message being generated right now */
let streamingId: string | null = null;

function renderChat(): void {
  const c = state.current!;
  const view = $('chat');
  view.replaceChildren();
  nodes.clear();
  $('hero').hidden = c.messages.some((m) => m.role === 'user');
  c.messages.forEach((m, i) => view.append(messageNode(c, m, i)));
}

/** the reasoning fold: compact "Thinking…" while it streams, "Thought process · N chars" after; click to open */
function paintThought(n: Node, m: Msg): ReturnType<typeof displayParts> {
  const parts = displayParts(m.content, m.reasoning, streamingId === m.id);
  n.reasoning.hidden = !parts.reasoning && !parts.thinking;
  n.reasoning.classList.toggle('is-live', parts.thinking);
  n.summary.replaceChildren(
    el('span', 'think-label', parts.thinking ? t('think.live') : t('think.done')),
    ...(parts.reasoning ? [el('span', 'think-count', t('think.chars', { n: parts.reasoning.length }))] : []),
  );
  n.thought.textContent = parts.reasoning;
  return parts;
}

function messageNode(c: Conversation, m: Msg, i: number): HTMLElement {
  const root = el('div', `msg ${m.role === 'user' ? 'msg-user' : 'msg-ai'}`);
  root.dataset.id = m.id;
  const reasoning = el('details', 'reasoning');
  const summary = el('summary');
  const thought = el('div', 'thought');
  reasoning.append(summary, thought);
  reasoning.open = openThoughts.has(m.id);
  const body = el('div', 'msg-body');
  const meta = el('span', 'msg-meta');
  const n: Node = { root, body, reasoning, summary, thought, meta };
  reasoning.addEventListener('toggle', () => {
    if (reasoning.open) openThoughts.add(m.id);
    else openThoughts.delete(m.id);
  });
  if (m.role === 'assistant') renderMarkdown(body, paintThought(n, m).content);
  else {
    reasoning.hidden = true;
    body.textContent = m.content;
  }
  const actions = el('div', 'msg-actions');
  const act = (label: string, f: () => void) => {
    const b = el('button', 'act', label);
    b.type = 'button';
    b.onclick = f;
    actions.append(b);
  };
  const busy = () => state.gen !== null;
  act(t('copy'), () => void navigator.clipboard?.writeText(m.role === 'assistant' ? splitThink(m.content).content : m.content));
  act(t('msg.edit'), () => !busy() && editMessage(c, m, root, body));
  if (m.role === 'assistant') {
    act(t('msg.reroll'), () => !busy() && void reroll(c, i));
    act(t('msg.continue'), () => !busy() && void generate(c, m, true));
  }
  actions.append(meta);
  root.append(reasoning, body, actions);
  nodes.set(m.id, n);
  return root;
}

function editMessage(c: Conversation, m: Msg, root: HTMLElement, body: HTMLElement): void {
  const box = el('textarea', 'edit-box');
  box.value = m.content;
  const row = el('div', 'row gap');
  const save = el('button', 'btn btn-primary', m.role === 'user' ? t('msg.saveRegen') : t('save'));
  const saveCont = el('button', 'btn btn-secondary', t('msg.saveContinue'));
  const cancel = el('button', 'btn btn-ghost', t('cancel'));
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
    renderMarkdown(n.body, paintThought(n, m).content);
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
 * Earlier reasoning is never sent back (only the visible answers). It goes to the pool, or to the user's own API when
 * that is configured and the pool has no workers (or the user chose "always").
 */
async function generate(c: Conversation, target: Msg, cont: boolean): Promise<void> {
  if (state.gen) return;
  const p = presetOf(c.presetId);
  const i = c.messages.indexOf(target);
  const history = c.messages.slice(0, i).filter((m) => m.content.trim() !== '');
  const msgs: ChatMessage[] = [];
  if (p.system.trim()) msgs.push({ role: 'system', content: macros(p.system, p.name, 'User') });
  for (const m of history) msgs.push({ role: m.role, content: m.role === 'assistant' ? splitThink(m.content).content : m.content });
  if (cont) msgs.push({ role: 'assistant', content: target.content });
  const base = cont ? target.content : '';
  if (!cont) {
    target.content = '';
    target.reasoning = '';
  }
  target.partial = false;
  streamingId = target.id;
  const n = nodes.get(target.id);
  n?.root.classList.add('is-streaming');
  n?.root.querySelector('.msg-error')?.remove();
  setGenerating(true);
  setStatus(t('status.sending'));
  const onDelta = (cc: string, rr: string) => {
    target.content += cc;
    if (rr) target.reasoning = (target.reasoning ?? '') + rr;
    paint(target);
  };
  const params = { temperature: p.temperature, max_tokens: p.maxTokens, reasoning: p.reasoning };
  const byok = loadByok();
  const viaByok = useByok(byok, state.stats ? state.stats.workers : null);
  let meta = '';
  try {
    if (viaByok) {
      const ac = new AbortController();
      state.gen = { cancel: () => ac.abort(), convId: c.id };
      setStatus(t('status.byok'));
      const r = await byokChat(byok!, msgs, params, onDelta, ac.signal);
      if (r.finish === 'cancelled') target.partial = true;
      meta = `${r.completionTokens ?? '–'} tok · ${t('meta.byok')}${r.finish === 'length' ? ` · ${t('meta.limit')}` : r.finish === 'cancelled' ? ` · ${t('meta.stopped')}` : ''}`;
    } else {
      const job = pool.chat(msgs, params, {
        onQueued(lane, pos, workers) {
          setStatus(t('status.queue', { lane: t(lane === 'priority' ? 'lane.priority' : 'lane.free'), pos }) + (workers === 0 ? t('status.queueNoWorkers') : ''));
        },
        onStart: () => setStatus(t('status.generating')),
        onDelta,
        onRequeued(reset) {
          if (reset) {
            target.content = base;
            target.reasoning = '';
            paint(target);
          }
          setStatus(t('status.requeued'));
        },
      }, { continue: cont });
      state.gen = { cancel: job.cancel, convId: c.id };
      const r = await job.done;
      if (r.finish === 'cancelled') target.partial = true;
      meta = `${r.usage.completion_tokens} tok${r.charged ? ` · −${r.charged.toFixed(2)} cr` : ''}${r.finish === 'length' ? ` · ${t('meta.limit')}` : r.finish === 'cancelled' ? ` · ${t('meta.stopped')}` : ''}`;
    }
    finishMessage(target);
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
    finishMessage(target);
    const msg = e instanceof PoolError ? errorText(e) : e instanceof ByokError ? t('err.byok', { detail: e.message }) : t('err.generic');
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

/** generation ended: inline <think> reasoning moves to the reasoning field, so the history holds clean answers */
function finishMessage(m: Msg): void {
  streamingId = null;
  const s = splitThink(m.content);
  if (s.reasoning || s.thinking) {
    m.reasoning = [m.reasoning ?? '', s.reasoning].filter(Boolean).join('\n\n');
    m.content = s.content;
  }
}

function errorText(e: PoolError): string {
  switch (e.code) {
    case 'rate_limited': case 'too_many_jobs': case 'queue_full': case 'queue_timeout': case 'worker_lost': case 'slow_client':
      return t(`err.${e.code}` as Key);
    case 'too_long': return t('err.too_long', { detail: e.message });
    case 'disconnected': case 'connect_failed': case 'connect_timeout': return t('err.network');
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
  const b = el('button', 'link-btn', `${p.name}${p.reasoning ? ` · ${t('preset.chipReasoning')}` : ''} · temp ${p.temperature}`);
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

function fillAppearance(): void {
  const pref = themePref();
  for (const b of document.querySelectorAll<HTMLElement>('#theme-seg [data-theme-pref]')) b.setAttribute('aria-checked', String(b.dataset.themePref === pref));
  for (const b of document.querySelectorAll<HTMLElement>('#theme-seg [data-theme-pref]')) b.setAttribute('aria-selected', String(b.dataset.themePref === pref));
  for (const b of document.querySelectorAll<HTMLElement>('#lang-seg [data-lang]')) {
    b.setAttribute('aria-checked', String(b.dataset.lang === lang()));
    b.setAttribute('aria-selected', String(b.dataset.lang === lang()));
  }
}

function fillByok(): void {
  const c = loadByok();
  $<HTMLInputElement>('byok-base').value = c?.base ?? '';
  $<HTMLInputElement>('byok-key').value = c?.key ?? '';
  $<HTMLInputElement>('byok-model').value = c?.model ?? '';
  $<HTMLSelectElement>('byok-mode').value = c?.mode ?? 'auto';
  $('byok-msg').textContent = '';
}

function openSettings(focus?: 'byok'): void {
  fillSettings();
  fillAppearance();
  fillByok();
  $('settings-msg').textContent = '';
  $<HTMLDialogElement>('settings').showModal();
  if (focus === 'byok') {
    $('byok').scrollIntoView({ block: 'start' });
    $('byok-base').focus();
  }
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
  state.presets = await listPresets(lang());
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
    // in effect at once: a message sent while IndexedDB is still writing must already use the saved settings
    state.presets = state.presets.map((x) => (x.id === p.id ? p : x));
    await savePreset(p);
    await reloadPresets();
    usePreset(p.id);
    fillSettings();
    $('settings-msg').textContent = t('preset.saved');
  };
  $('preset-new').onclick = async () => {
    const p = { ...readSettings(presetOf(state.presetId)), id: uid(), builtin: false };
    p.name = `${p.name}${t('preset.copySuffix')}`;
    state.presets = [...state.presets, p];
    usePreset(p.id);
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
      $('settings-msg').textContent = t('preset.cardLoaded', { name: card.name });
    } catch (err) {
      $('settings-msg').textContent = t('preset.cardFailed', { detail: err instanceof Error ? err.message : String(err) });
    }
  };
  for (const b of document.querySelectorAll<HTMLElement>('#theme-seg [data-theme-pref]')) {
    b.onclick = () => {
      setThemePref(b.dataset.themePref as ThemePref);
      fillAppearance();
    };
  }
  for (const b of document.querySelectorAll<HTMLElement>('#lang-seg [data-lang]')) {
    b.onclick = () => {
      switchLang(b.dataset.lang as Lang);
      fillSettings();
      fillAppearance();
    };
  }
  $('byok-save').onclick = () => {
    const base = $<HTMLInputElement>('byok-base').value.trim();
    if (!validBase(base)) {
      $('byok-msg').textContent = t('byok.badUrl');
      return;
    }
    saveByok({ base, key: $<HTMLInputElement>('byok-key').value.trim(), model: $<HTMLInputElement>('byok-model').value.trim(), mode: $<HTMLSelectElement>('byok-mode').value as 'auto' | 'always' | 'off' });
    $('byok-msg').textContent = t('byok.saved');
    renderStats();
  };
  $('byok-forget').onclick = () => {
    forgetByok();
    fillByok();
    $('byok-msg').textContent = t('byok.forgotten');
    renderStats();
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
    $('sync-msg').textContent = j.error?.message ?? t('sync.makeFailed');
    return;
  }
  const url = `${location.origin}/#link=${j.code}`;
  await renderQr($('sync-qr'), url, t('sync.qrAlt'));
  $('sync-code').textContent = j.code;
  clearInterval(syncTimer);
  const tick = () => {
    const s = Math.max(0, Math.round((j.expiresAt! - Date.now()) / 1000));
    $('sync-exp').textContent = s > 0 ? t('sync.left', { t: `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}` }) : t('sync.expired');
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
    $('sync-msg').textContent = t('sync.badCode');
    return false;
  }
  const r = await api('/api/link/redeem', { method: 'POST', body: JSON.stringify({ code: c }) });
  const j = (await r.json()) as CreditInfo & { error?: { message: string } };
  if (!r.ok) {
    $('sync-msg').textContent = j.error?.message ?? t('sync.redeemFailed');
    return false;
  }
  state.credit = j;
  renderCredit();
  $('sync-msg').textContent = t('sync.linked', { b: j.balance.toFixed(2) });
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
    $('sync-msg').textContent = t('sync.noCamera');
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
        } else $('sync-msg').textContent = t('sync.notOurs');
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
    if (!confirm(t('sync.unlinkConfirm'))) return;
    const r = await api('/api/link/unlink', { method: 'POST', body: '{}' });
    if (r.ok) {
      state.credit = (await r.json()) as CreditInfo;
      renderCredit();
      $('sync-msg').textContent = t('sync.unlinked');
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
  if (confirm(t('sync.confirm', { code: formatLinkCode(code) }))) await redeem(code);
}

// ---- contribute page -------------------------------------------------------------------------------------------------
function cmdBox(text: string): HTMLElement {
  const d = el('div', 'cmd', text);
  const b = el('button', 'btn', t('copy'));
  b.type = 'button';
  b.onclick = () => void navigator.clipboard?.writeText(text).then(() => {
    b.textContent = t('copied');
    setTimeout(() => (b.textContent = t('copy')), 1200);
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
  item(t('c.kvWorkers'), s ? String(s.workers) : '–');
  item(t('c.kvSlots'), s ? `${s.busy}/${s.slots}` : '–');
  item(t('c.kvMem'), s ? `${s.memGiB} GiB` : '–');
  item(t('c.kvQueue'), s ? `${s.queue.priority}/${s.queue.free}` : '–');
  statsBox.append(kv);
  if (s && s.workers === 0) statsBox.append(el('div', 'warn-box', t('c.empty')));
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
      const link = el('a', `btn ${i === 0 ? 'btn-primary' : 'btn-secondary'} btn-hero`, i === 0 ? t('c.oneClick', { label: a.label }) : t('c.variant', { label: a.label }));
      link.href = `/download/${a.file}`;
      link.setAttribute('download', a.file);
      btns.append(link);
    });
    const steps = el('ol', 'start-steps');
    const step = (title: string, d: string) => {
      const li = el('li');
      li.append(el('strong', '', title), document.createTextNode(d));
      steps.append(li);
    };
    step(t('c.step1'), t('c.step1d'));
    step(t('c.step2'), t('c.step2d'));
    step(t('c.step3'), t('c.step3d'));
    const one = el('div');
    one.style.display = 'grid';
    one.style.gap = '8px';
    one.append(
      el('h3', '', t('c.oneLiner')),
      el('p', 'field-hint', state.os === 'windows' ? t('c.oneLinerWin') : t('c.oneLinerNix')),
      cmdBox(oneLiner(state.os, location.origin)),
    );
    startBody.replaceChildren(
      osTabs(drawStart),
      el('h2', '', t('c.title', { os: OS_NAMES[state.os] })),
      el('p', 'field-hint', t('c.lead')),
      btns, steps, one,
    );
  };
  drawStart();
  start.append(startBody);

  // 2. pool status (zero-worker notice)
  const status = el('section', 'card');
  status.append(el('h2', '', t('c.pool', { label: MODEL_LABEL })));
  statsBox = el('div');
  status.append(statsBox);
  renderContributeStats();

  // 3. manual setup for experts (token, llama-server, RPC)
  const adv = el('section', 'card');
  const det = el('details', 'advanced');
  det.append(el('summary', '', t('c.adv')));
  det.append(el('p', '', t('c.advToken')));
  const row = el('div', 'token-row');
  const code = el('code', '', `${token.slice(0, 6)}${'•'.repeat(18)}`);
  const show = el('button', 'btn btn-secondary', t('c.show'));
  show.type = 'button';
  show.onclick = () => {
    code.textContent = code.textContent!.includes('•') ? token : `${token.slice(0, 6)}${'•'.repeat(18)}`;
  };
  const copy = el('button', 'btn btn-secondary', t('copy'));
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
      el('p', '', t('c.prereq')),
      el('h3', '', t('c.h1')), cmdBox(c.download),
      el('h3', '', t('c.h2')), cmdBox(c.model),
      el('h3', '', t('c.h3')), cmdBox(c.start),
      el('p', '', t('c.existing')), cmdBox(c.startExisting),
      el('h3', '', t('c.rpcH')),
      el('p', '', t('c.rpcP')),
      cmdBox(c.rpc),
      el('h3', '', t('c.bridgeH')), cmdBox(c.serve),
      el('p', '', t('c.bridgeP')),
    );
  };
  drawAdv();
  det.append(row, body);
  adv.append(det);

  const priv = el('section', 'card');
  priv.append(el('h2', '', t('c.privacy')));
  priv.append(el('p', '', t('c.privacyP')));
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
  const fail = (text: string) => {
    msg.textContent = text;
    approve.disabled = true;
  };
  if (!code) return fail(t('pair.badFormat'));
  approve.disabled = true;
  $('pair-device').textContent = t('pair.checking');
  try {
    const r = await fetch(`/api/pair/info?code=${encodeURIComponent(code)}`);
    if (!r.ok) return fail(t('pair.invalid'));
    const info = (await r.json()) as { device: string; expiresAt: number; approved: boolean };
    $('pair-device').textContent = info.device;
    const tickExp = () => {
      const left = Math.max(0, Math.round((info.expiresAt - Date.now()) / 1000));
      $('pair-exp').textContent = left > 0 ? t('pair.left', { t: `${Math.floor(left / 60)}:${String(left % 60).padStart(2, '0')}` }) : t('pair.expired');
      if (left === 0) fail(t('pair.expiredMsg'));
    };
    tickExp();
    timer = setInterval(tickExp, 1000);
    approve.disabled = false;
  } catch {
    return fail(t('pair.noPool'));
  }
  approve.onclick = async () => {
    approve.disabled = true;
    msg.textContent = t('pair.linking');
    try {
      const r = await fetch('/api/pair/approve', { method: 'POST', headers: { authorization: `Bearer ${token}`, 'content-type': 'application/json' }, body: JSON.stringify({ code }) });
      if (!r.ok) {
        const e = (await r.json().catch(() => null)) as { error?: { message?: string } } | null;
        msg.textContent = r.status === 429 ? t('pair.tooMany') : r.status === 404 ? t('pair.gone') : (e?.error?.message ?? t('pair.failed'));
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
      msg.textContent = t('pair.noPool');
      approve.disabled = false;
    }
  };
}

// ---- shell ---------------------------------------------------------------------------------------------------------
let mode: 'chat' | 'contribute' = 'chat';
function showMode(m: 'chat' | 'contribute'): void {
  mode = m;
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

/** re-translate everything: static markup, then the parts drawn from code */
function switchLang(l: Lang): void {
  if (l === lang()) return;
  setLang(l);
  document.documentElement.lang = l;
  applyI18n(document);
  renderLangToggle();
  renderCredit();
  renderStats();
  void reloadPresets().then(() => {
    renderChat();
    renderConvList();
    renderPresetChip();
  });
  if (mode === 'contribute') renderContribute();
}

function renderLangToggle(): void {
  for (const s of document.querySelectorAll<HTMLElement>('#lang-toggle [data-l]')) s.classList.toggle('is-on', s.dataset.l === lang());
}

function renderThemeToggle(): void {
  const dark = document.documentElement.dataset.theme === 'dark';
  $('theme-toggle').setAttribute('aria-pressed', String(dark));
  $('theme-toggle').title = `${t('theme')}: ${t(dark ? 'theme.dark' : 'theme.light')}`;
}

async function exportBackup(): Promise<void> {
  const blob = new Blob([JSON.stringify(makeBackup(await listConversations(), state.presets), null, 1)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = backupFileName();
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

async function importBackup(file: File): Promise<void> {
  try {
    const b = parseBackup(await file.text());
    await saveConversations(b.conversations);
    for (const p of b.presets) await savePreset(p);
    await reloadPresets();
    state.convs = await listConversations();
    renderConvList();
    setStatus(t('backup.done', { n: b.conversations.length }));
  } catch (e) {
    setStatus(e instanceof BackupError ? t('backup.bad') : t('err.generic'));
  }
}

async function boot(): Promise<void> {
  initLang();
  document.documentElement.lang = lang();
  applyI18n(document);
  renderLangToggle();
  applyTheme();
  renderThemeToggle();
  watchSystemTheme(renderThemeToggle);
  $('lang-toggle').onclick = () => switchLang(lang() === 'ja' ? 'en' : 'ja');
  $('theme-toggle').onclick = () => {
    // quick toggle flips light <-> dark; "System" stays available in Settings
    setThemePref(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
    renderThemeToggle();
  };
  $('backup-export').onclick = () => void exportBackup();
  $<HTMLInputElement>('backup-import').onchange = (e) => {
    const input = e.target as HTMLInputElement;
    const f = input.files?.[0];
    input.value = '';
    if (f) void importBackup(f);
  };
  $('nw-settings').onclick = () => openSettings('byok');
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
    if (!confirm(t('wipe.confirm'))) return;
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
  pool.connect().catch(() => setStatus(t('status.noPool')));
  await pairFromQuery();
  await linkFromHash();
  window.addEventListener('hashchange', () => void linkFromHash());
}

void boot();
