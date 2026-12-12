/**
 * NeuroMesh browser app (one page, two modes over the same room).
 *
 *  - Chat: this tab is an origin (Node 0, "Host"). It loads its own part of the model (embedding,
 *    first layers, last layers, LM head) from the hub into an OPFS cache, plans the middle layers over
 *    every device in the room and chats. Prompt and answer text never leave this tab: only
 *    activations of the middle layers travel.
 *  - Contribute: this tab is a compute node of the room. It loads only the layers it is assigned
 *    (OPFS-cached, SHA-256 verified) and runs them on its GPU (CPU fallback without WebGPU).
 *  Both can run at once (mutual aid): a contributing tab can also ask questions; its own compute node
 *  is then left out of its own plan, and compute nodes serve competing origins by a fair queue.
 *
 * `?join=<room>` opens Contribute for that room (one tap to join), `?room=<room>` opens Chat.
 * Every number on screen is measured from the running engine (no placeholders).
 */
import { tokenizerFromJson, type Tokenizer } from '../tokenizer/index.js';
import { chatTemplateFor, encodeChat, type ChatMessage } from '../tokenizer/chat.js';
import { httpSource, readManifest, sha256Backend, type ModelManifest } from '../model/package.js';
import { cachedPackageSource, openShardCache, type ShardCache } from '../model/opfs-cache.js';
import { SignalingClient, type PeerInfo } from '../net/signaling-client.js';
import { MeshConnector } from '../net/mesh.js';
import { Origin, type OriginEvent } from '../node/origin.js';
import { ComputeNode, type ComputeEvent, type OpenedSource, type TransportPref } from '../node/compute-node.js';
import type { ComputeBackend } from '../engine/backend.js';
import type { ActCodec } from '../protocol/activation.js';
import type { PlanStage } from '../net/planner.js';
import { stageStateBytes } from '../core/executor.js';
import { NgramDrafter } from '../engine/draft.js';
import { ContributionLedger } from '../node/ledger.js';
import { renderQr } from './ui/qr.js';
import { ChatView } from './ui/chat-view.js';
import { MeshInspector } from './ui/inspector.js';
import { kindOf, renderDevices } from './ui/devices.js';
import { isRoomId, renderRooms, touchRoom } from './ui/rooms.js';
import { ContributeCard, type ContributeState } from './ui/contribute.js';
import { el, formatBytes, formatLayerRanges, formatNum } from './ui/format.js';
import type { DeviceView, MeshSummary } from './ui/types.js';
import { isTrustedManifest, modelPresets, parseCustomUrl, presetForUrl, type ModelPreset } from './presets.js';
import { ICE_STORAGE_KEY, resolveIce, turnCredentialsUrl } from './ice.js';
import { CREDIT_RULES, LEND_STEPS_GIB, PUBLIC_POOLS, defaultLendGiB, deviceCreditToken, poolOf, ratePerMinute } from '../net/credits.js';
import type { CreditInfo } from '../net/signaling-client.js';
import { LendSlider, parsePools, poolsUrlOf, renderCredit, renderPools } from './ui/pools.js';

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const params = new URLSearchParams(location.search);
const errMsg = (e: unknown) => (e instanceof Error ? e.message : String(e));
/** a peer-controlled meta field, as a short string (anything else -> fallback; never coerced) */
const metaStr = (meta: unknown, key: 'name' | 'gpu', fallback: string): string => {
  const v = meta && typeof meta === 'object' ? (meta as Record<string, unknown>)[key] : undefined;
  return typeof v === 'string' && v.length > 0 ? v.slice(0, 64) : fallback;
};
let lastStatus = '';
let contributeRefresh: (() => void) | null = null;
/** one-line status under the composer (and in the Contribute card) */
const status = (s: string) => {
  lastStatus = s;
  const e = document.getElementById('status');
  if (e) e.textContent = s;
  contributeRefresh?.();
};

/**
 * Signaling endpoint. Default: `/signal` of the host that served this page. A build can point it at a Cloudflare
 * Worker with VITE_SIGNALING_URL (operator decision, fixed at build time). `?signal=` may only pick another path /
 * port on the page's host or on the configured signaling host: a link must not move a room (and its relayed
 * activations) to someone else's server.
 */
const OWN_SIGNAL = `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/signal`;
const HOME_SIGNAL = (() => {
  const b = import.meta.env.VITE_SIGNALING_URL?.trim();
  if (!b) return OWN_SIGNAL;
  try {
    const u = new URL(b);
    if (u.protocol === 'ws:' || u.protocol === 'wss:') return u.href;
  } catch {
    /* fall through */
  }
  console.warn('VITE_SIGNALING_URL ignored: not a ws(s) URL');
  return OWN_SIGNAL;
})();
function signalUrl(): string {
  const p = params.get('signal');
  if (!p) return HOME_SIGNAL;
  try {
    const u = new URL(p);
    if ((u.protocol === 'ws:' || u.protocol === 'wss:') && (u.hostname === location.hostname || u.hostname === new URL(HOME_SIGNAL).hostname)) return u.href;
  } catch {
    /* ignored below */
  }
  console.warn('?signal= ignored: not on this hub');
  return HOME_SIGNAL;
}

function randomRoom(): string {
  const b = new Uint8Array(16);
  crypto.getRandomValues(b);
  return btoa(String.fromCharCode(...b)).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

interface Env {
  secure: boolean;
  webgpu: boolean;
  gpuName: string | null;
  opfs: boolean;
  sha: 'webcrypto' | 'js';
}

async function probeEnv(): Promise<Env> {
  let gpuName: string | null = null;
  let webgpu = false;
  try {
    const nav = navigator as Navigator & { gpu?: GPU };
    if (nav.gpu) {
      const a = await nav.gpu.requestAdapter();
      if (a) {
        webgpu = true;
        const i = a.info;
        gpuName = [i?.vendor, i?.architecture, i?.description].filter((x) => x).join(' ') || 'WebGPU adapter';
      }
    }
  } catch {
    webgpu = false;
  }
  const opfs = typeof navigator.storage?.getDirectory === 'function' && window.isSecureContext;
  return { secure: window.isSecureContext, webgpu, gpuName, opfs, sha: sha256Backend() };
}

function envWarnings(env: Env): string[] {
  const w: string[] = [];
  if (!env.secure) w.push('このページは secure context ではありません（http://<LAN IP> など）。WebGPU・OPFS・WebCrypto が無効のため、CPU 計算・キャッシュなし・JS 版 SHA-256 で動作します。https で開くと高速になります。');
  if (!env.webgpu) w.push('WebGPU が使えません。CPU（JavaScript）で計算するため非常に遅くなります。');
  if (env.secure && !env.opfs) w.push('OPFS が使えないため、重みは毎回ダウンロードされます。');
  if (env.sha === 'js') w.push('crypto.subtle が無いため、SHA-256 検証は JS 実装で行います（検証は省略しません）。');
  return w;
}

/** HTTP package source with the OPFS shard cache in front (verified either way). */
async function openCached(manifestUrl: string, cache: ShardCache | null, onEvent?: (kind: string, id: string, bytes: number) => void): Promise<OpenedSource & { manifest: ModelManifest; stats: { hits: number; misses: number; bytesFromCache: number; bytesFromNetwork: number } }> {
  const inner = httpSource(new URL(manifestUrl.slice(0, manifestUrl.lastIndexOf('/') + 1), location.href));
  const manifest = await readManifest(inner);
  const src = cachedPackageSource(inner, manifest, cache, { onEvent: (e) => onEvent?.(e.kind, e.shardId, e.bytes) });
  return { source: src, verified: true, cachedShards: () => src.stats.hits, manifest, stats: src.stats };
}

/** model name and quantization (dtype of the first layer matrix) of a manifest */
function modelLabel(m: ModelManifest): { name: string; quant: string } {
  const layer = m.shards.find((s) => s.kind === 'layer');
  const t = layer?.tensors.find((x) => x.shape.length === 2);
  return { name: m.modelId, quant: (t?.dtype ?? '—').toUpperCase() };
}

/** context length of every stage's KV cache (f16) */
const MAX_SEQ = 2048;
const transportPref = (params.get('transport') ?? 'auto') as TransportPref;
/**
 * ICE servers: Google STUN + optional TURN (build env, settings field, Worker-minted credentials).
 * ?ice=none: host candidates only (same LAN / same machine, no STUN request leaves the network).
 */
const iceStored = (() => {
  try {
    return localStorage.getItem(ICE_STORAGE_KEY) ?? '';
  } catch {
    return '';
  }
})();
const minted: unknown = await (async () => {
  if (params.get('ice') === 'none') return undefined;
  const url = turnCredentialsUrl(import.meta.env);
  if (!url) return undefined;
  try {
    const r = await fetch(url, { signal: AbortSignal.timeout(3000), cache: 'no-store' });
    return r.ok ? await r.json() : undefined; // 404 = TURN not configured on that Worker: fine
  } catch {
    return undefined;
  }
})();
const iceResolved = resolveIce({ iceParam: params.get('ice'), env: import.meta.env, userJson: iceStored, minted });
const iceServers: RTCIceServer[] = iceResolved.servers;
const isPhone = /Mobi|Android|iPhone/i.test(navigator.userAgent);

// ------------------------------------------------------------------------------------------- shell

const joinParam = params.get('join');
const room = isRoomId(joinParam) ? joinParam : isRoomId(params.get('room')) ? params.get('room')! : randomRoom();
/** a public pool room (one per preset model, anyone may join) instead of a private invite room */
const pool = poolOf(room);
const roomEntry = pool ? { id: room, name: `${pool.label} 公開プール`, at: Date.now() } : touchRoom(room);
if (!joinParam && params.get('room') !== room) {
  const u = new URL(location.href);
  u.searchParams.set('room', room);
  history.replaceState(null, '', u);
}

function gotoRoom(id: string, m: 'chat' | 'contribute'): void {
  const u = new URL(location.pathname, location.href);
  for (const k of ['signal', 'transport', 'ice', 'model', 'greedy', 'dev']) if (params.has(k)) u.searchParams.set(k, params.get(k) ?? '');
  u.searchParams.set(m === 'chat' ? 'room' : 'join', id);
  location.href = u.href;
}

let mode: 'chat' | 'contribute' = joinParam ? 'contribute' : 'chat';
const modeListeners: ((m: 'chat' | 'contribute') => void)[] = [];
function setMode(m: 'chat' | 'contribute'): void {
  mode = m;
  $('mode-chat').setAttribute('aria-selected', String(m === 'chat'));
  $('mode-contribute').setAttribute('aria-selected', String(m === 'contribute'));
  $('chat-mode').hidden = m !== 'chat';
  $('contribute-mode').hidden = m !== 'contribute';
  for (const f of modeListeners) f(m);
  closeDrawer();
}
$('mode-chat').addEventListener('click', () => setMode('chat'));
$('mode-contribute').addEventListener('click', () => setMode('contribute'));

const sidebar = $('sidebar');
const scrim = $('scrim');
function closeDrawer(): void {
  sidebar.classList.remove('is-open');
  scrim.hidden = true;
  $('menu').setAttribute('aria-expanded', 'false');
}
$('menu').addEventListener('click', () => {
  const open = !sidebar.classList.contains('is-open');
  sidebar.classList.toggle('is-open', open);
  scrim.hidden = !open;
  $('menu').setAttribute('aria-expanded', String(open));
});
scrim.addEventListener('click', closeDrawer);

$('room-name').textContent = roomEntry.name;
renderRooms($('rooms'), room, (id) => (id === room ? closeDrawer() : gotoRoom(id, 'chat')));

// public pools: live device count and lent memory from the signaling server (GET /pools)
const poolsUrl = poolsUrlOf(signalUrl());
let poolStats: ReturnType<typeof parsePools> | null = null;
const drawPools = () => renderPools($('pools'), PUBLIC_POOLS, poolStats, room, (id) => (id === room ? closeDrawer() : gotoRoom(id, 'chat')));
async function refreshPools(): Promise<void> {
  if (!poolsUrl) return;
  try {
    const r = await fetch(poolsUrl, { cache: 'no-store', referrerPolicy: 'no-referrer' });
    if (r.ok) poolStats = parsePools(await r.json(), PUBLIC_POOLS);
  } catch {
    /* signaling host unreachable: keep the last numbers */
  }
  drawPools();
}
drawPools();
void refreshPools();
setInterval(() => void (document.hidden ? undefined : refreshPools()), 15_000);

// contribution credit: an anonymous token of this browser (no login); the server computes every credit
const creditToken = (() => {
  try {
    return deviceCreditToken(localStorage, (n) => crypto.getRandomValues(new Uint8Array(n)));
  } catch {
    return deviceCreditToken(null, (n) => crypto.getRandomValues(new Uint8Array(n)));
  }
})();
const LEND_KEY = 'nm.lend';
let lendGiB = (() => {
  const v = Number(localStorage.getItem(LEND_KEY));
  return (LEND_STEPS_GIB as readonly number[]).includes(v) ? v : defaultLendGiB((navigator as Navigator & { deviceMemory?: number }).deviceMemory, isPhone);
})();
const lendSliders: LendSlider[] = [];
function setLend(g: number): void {
  lendGiB = g;
  try {
    localStorage.setItem(LEND_KEY, String(g));
  } catch {
    /* private mode */
  }
  for (const s of lendSliders) s.set(g);
  contrib.node?.setLend(g);
  drawCredit();
}
let creditInfo: CreditInfo | null = null;
const onCredit = (c: CreditInfo) => {
  creditInfo = c;
  (window as unknown as { __nmCredit?: CreditInfo }).__nmCredit = c;
  drawCredit();
};
function drawCredit(): void {
  const lending = contrib.node ? lendGiB : 0;
  renderCredit($('credit'), creditInfo && { ...creditInfo, lending, rate: ratePerMinute(lending) }, lendGiB);
}
$('new-room').addEventListener('click', () => gotoRoom(randomRoom(), 'chat'));

// invite (Add Device)
const invite = new URL(location.pathname, location.href);
invite.searchParams.set('join', room);
for (const k of ['transport', 'ice']) if (params.get(k)) invite.searchParams.set(k, params.get(k)!);
if (params.get('signal') && signalUrl() !== HOME_SIGNAL) invite.searchParams.set('signal', signalUrl());
($('invite-link') as HTMLInputElement).value = invite.href;
$('room-code').textContent = room;
let qrDone = false;
$('add-device').addEventListener('click', () => {
  if (!qrDone) {
    qrDone = true;
    void renderQr($('qr'), invite.href);
  }
  ($('add-dialog') as HTMLDialogElement).showModal();
});
const copyBtn = (btnId: string, text: () => string) =>
  $(btnId).addEventListener('click', () => {
    void navigator.clipboard?.writeText(text()).then(() => {
      const b = $(btnId);
      b.textContent = 'コピーしました';
      setTimeout(() => (b.textContent = 'コピー'), 1500);
    });
  });
copyBtn('copy-invite', () => invite.href);
copyBtn('copy-code', () => room);

const inspector = new MeshInspector($('insp-body'));
const log = inspector.log;

// ------------------------------------------------------------------------------------------- state

const env = await probeEnv();
const backend: ComputeBackend = env.webgpu ? 'webgpu' : 'cpu';
{
  const warns = envWarnings(env);
  for (const w of warns) log.add('warn', w);
  const box = $('warnings');
  box.replaceChildren(...warns.map((w) => el('p', '', w)));
  box.hidden = warns.length === 0;
  for (const w of iceResolved.warnings) log.add('warn', `ICE: ${w}`);
}
const cachePromise: Promise<ShardCache | null> = env.opfs ? openShardCache().catch(() => null) : Promise.resolve(null);

const modelInput = $('model-url') as HTMLInputElement;
const presetSel = $('model-preset') as HTMLSelectElement;
const dev = params.get('dev') === '1';
const presets: ModelPreset[] = modelPresets(import.meta.env, dev, location.href);
const MODEL_KEY = 'nm.model';
const loadSaved = (): { preset?: string; custom?: string } => {
  try {
    return JSON.parse(localStorage.getItem(MODEL_KEY) ?? '{}') as { preset?: string; custom?: string };
  } catch {
    return {};
  }
};
// a deep link may only preselect a model on this hub (another host is typed in the Custom field by the user)
const linkedModel = (() => {
  try {
    const u = new URL(params.get('model') ?? '', location.href);
    return params.get('model') && isTrustedManifest(presets, u.href, location.href) ? u.href : null;
  } catch {
    return null;
  }
})();
presetSel.replaceChildren(...presets.map((p) => Object.assign(document.createElement('option'), { value: p.id, textContent: p.label })));
{
  const saved = loadSaved();
  const lp = linkedModel ? presetForUrl(presets, linkedModel) : undefined;
  if (linkedModel && !lp) {
    presetSel.value = 'custom';
    modelInput.value = linkedModel;
  } else {
    presetSel.value = lp?.id ?? (presets.some((p) => p.id === saved.preset) ? saved.preset! : 'small');
    if (presetSel.value === 'custom') modelInput.value = saved.custom ?? '';
  }
  // a public pool serves one model: its preset, fixed
  if (pool && presets.some((p) => p.id === pool.preset)) {
    presetSel.value = pool.preset;
    presetSel.disabled = true;
    presetSel.title = `${pool.label} 公開プールのモデル（変更するには自分のルームを使います）`;
  }
}
/** the manifest URL chosen in the dropdown / Custom field (null while the Custom field is empty or invalid) */
function chosenManifest(): { url: string | null; cross: boolean; error?: string } {
  const p = presets.find((x) => x.id === presetSel.value)!;
  if (p.url) return { url: p.url, cross: !isTrustedManifest(presets, p.url, location.href) };
  const c = parseCustomUrl(modelInput.value, location.href);
  return { url: c.url, cross: c.url ? !isTrustedManifest(presets, c.url, location.href) : c.crossOrigin, error: c.error };
}
/** dropdown -> description, Custom field visibility, cross-origin warning; keeps #model-url in sync with a preset */
function syncModelUi(): void {
  const p = presets.find((x) => x.id === presetSel.value)!;
  $('model-preset-desc').textContent = p.note;
  $('model-custom-field').hidden = p.id !== 'custom';
  if (p.url) modelInput.value = p.url;
  const c = chosenManifest();
  const warn = $('model-cross-warn');
  warn.hidden = !(c.cross && c.url);
  warn.textContent = c.cross ? 'このハブ上でもプリセットでもないモデルです。参加端末はそれ以外の manifest を取得しないため層を担当できず、この端末だけで全層を計算します。' : '';
  try {
    // (a pool's fixed model is not remembered as this browser's choice)
    if (!pool) localStorage.setItem(MODEL_KEY, JSON.stringify({ preset: p.id, custom: p.id === 'custom' ? modelInput.value : loadSaved().custom }));
  } catch {
    /* private mode */
  }
}
syncModelUi();

/** sidebar MODEL section: manifest summary and how much of it the OPFS cache holds */
let manifestPreview: ModelManifest | null = null;
/** generation of the model choice: a slow answer for an earlier choice must not overwrite a newer one */
let modelInfoGen = 0;
async function refreshModelInfo(): Promise<void> {
  const box = $('model-info');
  const gen = modelInfoGen;
  try {
    const chosen = chosenManifest();
    if (!chosen.url) throw new Error(chosen.error ?? 'モデルを選んでください');
    const url = new URL(chosen.url);
    let m = manifestPreview;
    if (!m) {
      m = await readManifest(httpSource(new URL(url.href.slice(0, url.href.lastIndexOf('/') + 1))));
      if (gen !== modelInfoGen) return;
      manifestPreview = m;
    }
    const cache = await cachePromise;
    const have = cache ? new Set((await cache.list()).map((x) => x.sha)) : null;
    if (gen !== modelInfoGen) return;
    const cached = have ? m.shards.filter((s) => have.has(s.sha256)) : [];
    const { name, quant } = modelLabel(m);
    const rows: [string, string][] = [
      ['量子化', quant],
      ['レイヤー', String(m.config.numLayers)],
      ['OPFS', have ? `${cached.length}/${m.shards.length} · ${formatBytes(cached.reduce((a, s) => a + s.bytes, 0))}` : '無効'],
    ];
    const dl = el('dl', 'mi-rows');
    for (const [k, v] of rows) dl.append(el('dt', '', k), el('dd', '', v));
    box.replaceChildren(el('div', 'mi-name', name), dl);
    refreshAll();
  } catch (e) {
    if (gen === modelInfoGen) box.replaceChildren(el('div', 'empty-note', `マニフェストを読めません: ${errMsg(e)}`));
  }
}
function onModelChange(): void {
  modelInfoGen++;
  manifestPreview = null;
  syncModelUi();
  void refreshModelInfo();
}
modelInput.addEventListener('change', onModelChange);
presetSel.addEventListener('change', onModelChange);
// ICE servers field (settings): stored locally, applied on the next load
{
  const f = $('ice-servers') as HTMLTextAreaElement;
  f.value = iceStored;
  f.addEventListener('change', () => {
    try {
      if (f.value.trim()) localStorage.setItem(ICE_STORAGE_KEY, f.value);
      else localStorage.removeItem(ICE_STORAGE_KEY);
    } catch {
      /* private mode */
    }
    $('ice-note').textContent = '保存しました。ページを再読み込みすると反映されます。';
  });
}

// ---------------------------------------------------------------------------- origin state (used by chat and mutual aid)

interface Turn {
  role: 'user' | 'assistant';
  content: string;
}

const host = {
  sig: null as SignalingClient | null,
  mesh: null as MeshConnector | null,
  origin: null as Origin | null,
  tokenizer: null as Tokenizer | null,
  manifest: null as ModelManifest | null,
  busy: false,
  connecting: false,
  rebalanceWanted: false,
  phase: 'off' as MeshSummary['phase'],
  healFrom: 'idle' as MeshSummary['phase'],
  tokPerSec: null as number | null,
  /** per-device bytes per decoded token (last answer) */
  perTok: new Map<string, { out: number; in: number }>(),
  lost: new Set<string>(),
  history: [] as Turn[],
  abort: null as AbortController | null,
};

// ---------------------------------------------------------------------------- mutual aid

/**
 * One ledger per tab: work this tab's compute node gave to each origin, and work other devices' compute
 * nodes did for this tab's chat. When the tab both chats and contributes, its two signaling connections
 * pair (server-stamped, secret token), so other devices can serve contributors first.
 */
const ledger = new ContributionLedger((originId) => contrib.node?.signaling?.peer(originId)?.paired);
const pairToken = (() => {
  const b = new Uint8Array(24);
  crypto.getRandomValues(b);
  return btoa(String.fromCharCode(...b)).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
})();
let pairing = false;
// what other devices' compute nodes processed for this tab's chat, reported to the server's credit book (it pays them)
const pendingWork = new Map<string, number>();
ledger.onReceived = (peer, lt) => pendingWork.set(peer, (pendingWork.get(peer) ?? 0) + lt);
setInterval(() => {
  const sig = host.sig;
  if (!sig?.open) return pendingWork.clear();
  for (const [peer, lt] of pendingWork) {
    try {
      if (sig.peer(peer)) sig.reportWork(peer, lt);
    } catch {
      /* closing */
    }
  }
  pendingWork.clear();
}, CREDIT_RULES.heartbeatMs);
/** compute peers that joined while this tab's own contributor was connecting (see connectHost) */
const deferredJoins: PeerInfo[] = [];
let onHostPeerJoined: ((p: PeerInfo) => void) | null = null;
const flushDeferredJoins = () => {
  for (const p of deferredJoins.splice(0)) if (p.peerId !== contrib.node?.id && host.sig?.peer(p.peerId)) onHostPeerJoined?.(p);
};
async function tryPair(): Promise<void> {
  const a = host.sig;
  const b = contrib.node?.signaling;
  if (pairing || !a || !b || (a.pairedWith && a.pairedWith === contrib.node?.id)) return;
  pairing = true;
  try {
    await Promise.all([a.pair(pairToken), b.pair(pairToken)]);
    log.add('info', '互助モード: このタブの質問者と計算ノードを紐付けました');
  } catch (e) {
    console.debug(`pairing failed: ${errMsg(e)}`);
  } finally {
    pairing = false;
    refreshAll();
  }
}

// ---------------------------------------------------------------------------- contribute (compute)

const contrib = {
  node: null as ComputeNode | null,
  busy: false,
  status: 'off' as ContributeState['status'],
  layers: null as { start: number; end: number } | null,
  memBytes: null as number | null,
  tokens: 0,
  origins: new Set<string>(),
  lastForward: 0,
  message: undefined as string | undefined,
};
const cardSlider = new LendSlider('lend-contribute', lendGiB, (g) => setLend(g));
const settingsSlider = new LendSlider('lend-settings', lendGiB, (g) => setLend(g));
lendSliders.push(cardSlider, settingsSlider);
$('lend-settings-slot').replaceWith(settingsSlider.root);
const contributeCard = new ContributeCard($('contribute'), { join: () => void contributeJoin(), leave: () => void contributeLeave() }, cardSlider.root);
drawCredit();
let contributeShown = '';
contributeRefresh = () => {
  const computing = contrib.status === 'ready' && performance.now() - contrib.lastForward < 600;
  const state: ContributeState = {
    joined: !!contrib.node,
    busy: contrib.busy,
    status: computing ? 'computing' : contrib.status,
    roomName: roomEntry.name,
    backend,
    gpu: env.webgpu ? env.gpuName : 'CPU（WebGPU なし）',
    layers: contrib.layers,
    tokens: contrib.tokens,
    contribution: ledger.totalGiven,
    memBytes: contrib.memBytes,
    origins: contrib.origins.size,
    mutualAid: { paired: !!(host.sig?.pairedWith && host.sig.pairedWith === contrib.node?.id), received: ledger.totalReceived },
    message: contrib.message ?? (contrib.node || contrib.busy ? lastStatus : undefined),
  };
  const shown = JSON.stringify(state);
  if (shown === contributeShown) return;
  contributeShown = shown;
  contributeCard.update(state);
};
contributeRefresh();
setInterval(() => contributeRefresh?.(), 500);

async function contributeJoin(): Promise<void> {
  if (contrib.node || contrib.busy) return;
  contrib.busy = true;
  contrib.status = 'connecting';
  contrib.message = undefined;
  status('シグナリングサーバーに接続中…');
  const cache = await cachePromise;
  await (navigator.storage?.persist?.().catch(() => false) ?? Promise.resolve(false));
  try {
    const node = await ComputeNode.start({
      backend,
      name: `${isPhone ? 'スマホ' : 'ブラウザ'} (${backend})`,
      gpu: env.gpuName ?? 'CPU',
      listen: false,
      // weights + state of every origin served stay inside the GPU memory this device lends (slider)
      memBudgetBytes: Math.round(lendGiB * 2 ** 30),
      credit: { token: creditToken, lendGiB },
      signalingUrl: signalUrl(),
      room,
      transport: transportPref,
      iceServers,
      openSource: async (manifestUrl) => {
        // fetch only from this hub or the operator's preset URLs (a peer must not make this device fetch arbitrary URLs)
        if (!isTrustedManifest(presets, manifestUrl, location.href)) throw new Error('manifest is neither on this hub nor a preset');
        return openCached(manifestUrl, cache);
      },
      onEvent: onComputeEvent,
      ledger,
      log: (m: string) => console.debug(m),
    });
    contrib.node = node;
    node.signaling?.on('credit', onCredit);
    if (node.signaling?.lastCredit) onCredit(node.signaling.lastCredit);
    void tryPair();
    contrib.status = 'waiting';
    (window as unknown as { __nmNodeId?: string }).__nmNodeId = node.id;
    log.add('join', 'Contribute: ルームに参加しました');
    void refreshPools();
    status('参加しました。質問者からの割り当てを待っています。');
  } catch (e) {
    contrib.status = 'off';
    contrib.message = `接続できません: ${errMsg(e)}`;
    status(`接続できません: ${errMsg(e)}`);
  } finally {
    contrib.busy = false;
    flushDeferredJoins(); // peers that joined meanwhile, minus our own compute node
    contributeRefresh?.();
    refreshAll();
  }
}

async function contributeLeave(): Promise<void> {
  const n = contrib.node;
  if (!n) return;
  contrib.busy = true;
  contributeRefresh?.();
  await n.close().catch(() => undefined);
  Object.assign(contrib, { node: null, busy: false, status: 'off', layers: null, memBytes: null, message: undefined });
  contrib.origins.clear();
  log.add('leave', 'Contribute: ルームから退出しました');
  drawCredit();
  void refreshPools();
  status('退出しました。');
  refreshAll();
}

function onComputeEvent(e: ComputeEvent): void {
  switch (e.type) {
    case 'loading':
      contrib.status = 'loading';
      contrib.layers = e.range;
      contrib.origins.add(e.origin);
      status(`Layer ${e.range.start}–${e.range.end - 1} の重み（${e.shards} シャード）を取得・検証中…`);
      break;
    case 'assigned':
      contrib.status = 'ready';
      contrib.layers = e.range;
      contrib.origins.add(e.origin);
      contrib.memBytes = e.weightBytes + e.kvBytes || contrib.memBytes;
      status(`Layer ${e.range.start}–${e.range.end - 1} を担当（読み込み ${(e.loadMs / 1000).toFixed(1)} s${e.cachedShards ? `、OPFS キャッシュ ${e.cachedShards} シャード` : ''}${e.reused ? '、重み再利用' : ''}）`);
      void refreshModelInfo();
      break;
    case 'forward':
      contrib.tokens += e.nTok;
      contrib.lastForward = performance.now();
      break;
    case 'released':
      contrib.status = 'waiting';
      contrib.layers = null;
      contrib.memBytes = null;
      status('質問者が切断しました。次の割り当てを待っています。');
      break;
    case 'error':
      status(`エラー: ${e.message}`);
      break;
    default:
      break;
  }
  refreshAll();
}

// ------------------------------------------------------------------------------------ chat (origin)

const chatView = new ChatView($('chat'), $('chat-scroll'));

/** compute peers in the room (signaling view), minus this tab's own compute node */
const roomCompute = (): PeerInfo[] =>
  (host.sig?.peers() ?? []).filter((p) => p.role === 'compute' && p.peerId !== contrib.node?.id && p.peerId !== host.sig?.pairedWith && !(contrib.busy && !contrib.node));

async function connectHost(): Promise<void> {
  if (host.sig || host.connecting) return;
  host.connecting = true;
  try {
    host.sig = await SignalingClient.connect(signalUrl(), { room, role: 'origin', meta: { name: 'Host', gpu: (env.gpuName ?? '').slice(0, 128) }, credit: creditToken });
    host.sig.on('credit', onCredit);
    if (host.sig.lastCredit) onCredit(host.sig.lastCredit);
  } catch (e) {
    status(`シグナリングに接続できません: ${errMsg(e)}`);
    log.add('error', `シグナリングに接続できません: ${errMsg(e)}`);
    return;
  } finally {
    host.connecting = false;
  }
  host.mesh = await MeshConnector.create({ signaling: host.sig, transport: transportPref, iceServers, log: (m: string) => console.debug(m) });
  void tryPair();
  log.add('info', `${roomEntry.name} を開きました。「Add Device」の招待リンクか QR から参加できます。`);
  onHostPeerJoined = (p) => {
    if (p.role !== 'compute' || p.peerId === contrib.node?.id) return refreshAll();
    // this tab is joining as a contributor right now: the newcomer may be our own compute node (its id is
    // known only once the join finishes); decide after it
    if (contrib.busy && !contrib.node) {
      deferredJoins.push(p);
      return refreshAll();
    }
    host.lost.delete(p.peerId);
    const gpu = metaStr(p.meta, 'gpu', '');
    log.add('join', `${metaStr(p.meta, 'name', p.peerId.slice(0, 6))} が参加しました${gpu ? `（${gpu}）` : ''}`);
    const o = host.origin;
    if (o) {
      void o
        .addPeer({ id: p.peerId })
        .then((s) => {
          log.add('info', `${s.name || s.id.slice(0, 6)} と ${s.transport === 'rtc' ? 'WebRTC P2P' : s.transport === 'relay' ? 'リレー' : s.transport} で接続しました。次の質問から層を再配置します。`);
          host.rebalanceWanted = true;
          refreshAll();
        })
        .catch((e) => log.add('warn', `${p.peerId.slice(0, 6)} に接続できません: ${errMsg(e)}`));
    }
    refreshAll();
  };
  host.sig.on('peer-joined', (p) => onHostPeerJoined?.(p));
  host.sig.on('peer-left', (id) => {
    const name = host.origin?.peerSummary(id)?.name;
    if (host.origin?.plan.some((s) => s.nodeId === id)) {
      log.add('leave', `${name || id.slice(0, 6)} が退出しました`);
      host.lost.add(id);
      if (!host.busy) host.rebalanceWanted = true;
    }
    refreshAll();
  });
  status('準備OK — 「メッシュを開始」を押すと、参加済みの端末に層を割り当てて推論を始めます。');
  refreshAll();
}

/** weights (embed + head + the origin's layers) and state the origin holds for a plan */
const originMemOf = (plan: PlanStage[]): number | null => {
  const m = host.manifest;
  if (!m) return null;
  const mine = plan.filter((s) => s.nodeId === 'origin');
  const bytes = m.shards.filter((s) => s.kind !== 'layer' || mine.some((p) => s.layer! >= p.start && s.layer! < p.end)).reduce((a, s) => a + s.bytes, 0);
  return bytes + mine.reduce((a, s) => a + stageStateBytes(m.config, s, MAX_SEQ), 0);
};

/** first load of the origin: cache hits and start time for the progress line */
let cacheHits = 0;
let loadT0 = 0;
let loadPhase = '';
const onOriginEvent = (e: OriginEvent) => {
  const o = host.origin;
  const metaName = (id: string) => {
    const n = host.sig?.peer(id)?.meta?.name;
    return typeof n === 'string' ? n.slice(0, 64) : '';
  };
  const nameOf = (id: string) => (id === 'origin' ? 'Host' : o?.peerSummary(id)?.name || metaName(id) || id.slice(0, 6));
  switch (e.type) {
    case 'load': {
      // parallel download + layer-by-layer GPU upload: one line that only moves forward
      const pct = e.totalBytes ? Math.floor((100 * e.loadedBytes) / e.totalBytes) : 100;
      if (e.what !== loadPhase) {
        loadPhase = e.what;
        loadT0 = performance.now();
      }
      const secs = (performance.now() - loadT0) / 1000;
      const rate = secs > 1 ? ` · ${(e.loadedBytes / 2 ** 20 / secs).toFixed(0)} MiB/s` : '';
      const cached = cacheHits ? ` · キャッシュ ${cacheHits}` : '';
      if (e.what === 'embed-head') status(`ダウンロード中 Embedding・LM Head ${e.loaded}/${e.total} シャード · ${pct}%${rate}${cached}`);
      else if (e.uploaded < e.uploadTotal || e.loaded < e.total)
        status(`ダウンロード中 ${e.loaded}/${e.total} シャード · ${pct}%${rate} · GPU 転送 ${e.uploaded}/${e.uploadTotal} 層${cached}`);
      break;
    }
    case 'plan':
      if (host.lost.size) {
        const gone = [...host.lost];
        setTimeout(() => {
          for (const id of gone) host.lost.delete(id);
          refreshAll();
        }, 5000);
      }
      log.add('plan', `層の割り当て: ${e.plan.map((s) => `${nameOf(s.nodeId)} ${formatLayerRanges([s])}`).join(' → ')}`);
      break;
    case 'peer-lost':
      for (const id of e.ids) host.lost.add(id);
      log.add('leave', `計算ノードを喪失: ${e.ids.map((id) => id.slice(0, 6)).join(', ')}`);
      break;
    case 'heal-start':
      host.healFrom = host.phase;
      host.phase = 'healing';
      log.add('heal', '自己修復中: 残りのデバイスで層を再配置しています…');
      break;
    case 'healed':
      if (host.phase === 'healing') host.phase = host.healFrom;
      if (roomCompute().some((p) => !o?.peers().some((q) => q.id === p.peerId))) host.rebalanceWanted = true;
      log.add('heal', `自己修復完了（${e.ms.toFixed(0)} ms）。確定済みトークンを再計算して生成を続けます。`);
      break;
    case 'peer-refused':
      log.add('warn', `${nameOf(e.id)} が層の担当を断りました: ${e.reason}（以後の割り当てから外します）`);
      break;
    case 'heal-failed':
      log.add('error', `自己修復に失敗: ${e.reason}`);
      break;
    default:
      break;
  }
  refreshAll();
};

function devicesView(): DeviceView[] {
  const o = host.origin;
  const plan = o?.plan ?? [];
  const layersOf = (id: string) => plan.filter((s) => s.nodeId === id).map((s) => ({ start: s.start, end: s.end }));
  const active = host.phase === 'prefill' || host.phase === 'decode';
  if (!host.sig) {
    // contribute only: this device
    if (!contrib.node) return [];
    const st = contrib.status === 'waiting' || contrib.status === 'off' ? 'connecting' : contrib.status;
    return [{ id: contrib.node.id, name: 'このデバイス', role: 'peer', kind: isPhone ? 'phone' : 'laptop', layers: contrib.layers ? [contrib.layers] : [], status: st, gpu: env.gpuName ?? undefined }];
  }
  const out: DeviceView[] = [
    { id: 'origin', name: 'このデバイス', role: 'host', kind: isPhone ? 'phone' : 'laptop', layers: layersOf('origin'), status: active ? 'computing' : o ? 'ready' : host.busy ? 'loading' : 'connecting', gpu: env.gpuName ?? 'CPU', transport: 'local' },
  ];
  const known = new Set<string>();
  for (const p of o?.peers() ?? []) {
    known.add(p.id);
    const inPlan = plan.some((s) => s.nodeId === p.id);
    const t = host.perTok.get(p.id);
    out.push({ id: p.id, name: p.name || p.id.slice(0, 6), role: 'peer', kind: kindOf(p.name), layers: layersOf(p.id), status: inPlan ? (active ? 'computing' : 'ready') : 'connecting', gpu: p.gpu, transport: p.transport, rttMs: p.rttMs ?? undefined, outPerTok: t?.out, inPerTok: t?.in });
  }
  for (const p of roomCompute()) {
    if (known.has(p.peerId)) continue;
    const name = metaStr(p.meta, 'name', p.peerId.slice(0, 6));
    out.push({ id: p.peerId, name, role: 'peer', kind: kindOf(name), layers: [], status: 'connecting', gpu: metaStr(p.meta, 'gpu', '') || undefined });
  }
  for (const id of host.lost) if (!out.some((n) => n.id === id)) out.push({ id, name: id.slice(0, 6), role: 'peer', kind: 'laptop', layers: [], status: 'lost' });
  return out;
}

let specStats: MeshSummary['spec'] = null;
/** speculative decoding: 'ngram' (adaptive number of drafts), 'ngram-fixed' (always K) or 'off'; ?spec= presets it */
const specMode = (): string => ($('spec') as HTMLSelectElement).value;
{
  const preset = params.get('spec');
  if (preset === 'off' || preset === 'ngram' || preset === 'fixed') ($('spec') as HTMLSelectElement).value = preset === 'fixed' ? 'ngram-fixed' : preset;
}
function refreshAll(): void {
  const o = host.origin;
  // machine-readable state for automated end-to-end checks (ids, plan, transports — no text)
  (window as unknown as { __nmState?: unknown }).__nmState = {
    room,
    mode,
    ready: !!o,
    plan: o?.plan ?? [],
    peers: o?.peers().map((p) => ({ id: p.id, transport: p.transport, rttMs: p.rttMs })) ?? [],
    signalingPeers: roomCompute().map((p) => p.peerId),
    contributing: contrib.node ? { id: contrib.node.id, layers: contrib.layers, tokens: contrib.tokens } : null,
  };
  const devices = devicesView();
  renderDevices($('devices'), devices);
  const nDev = o ? 1 + new Set(o.plan.filter((s) => s.nodeId !== 'origin').map((s) => s.nodeId)).size : devices.filter((d) => d.status !== 'lost').length || 1;
  const summary: MeshSummary = { devices: nDev, tokPerSec: host.tokPerSec, phase: host.phase, spec: specStats };
  const pill = $('mesh-pill');
  pill.classList.toggle('is-live', !!o && host.phase !== 'healing');
  pill.classList.toggle('is-warn', host.phase === 'healing' || (!o && host.busy));
  $('pill-text').replaceChildren(
    el('span', '', `${nDev} Device${nDev === 1 ? '' : 's'}`),
    el('span', '', ` · ${host.tokPerSec == null ? '—' : formatNum(host.tokPerSec, 1)} tok/s`),
    el('span', 'pill-sp', ' · Split-Privacy'),
  );
  inspector.update(
    devices.filter((d) => d.status !== 'lost'),
    host.manifest?.config.numLayers ?? manifestPreview?.config.numLayers ?? 0,
    summary,
  );
  // welcome card
  const mp = host.manifest ?? manifestPreview;
  const rows: [string, string][] = [
    ['モデル', mp ? modelLabel(mp).name : '—'],
    ['参加デバイス', `${roomCompute().length} 台 + このデバイス`],
    ['計算', env.webgpu ? 'WebGPU' : 'CPU'],
  ];
  $('start-summary').replaceChildren(
    ...rows.map(([k, v]) => {
      const r = el('div', 'ss-row');
      r.append(el('span', 'ss-k', k), el('span', 'ss-v', v));
      return r;
    }),
  );
  $('welcome').hidden = !!o && !chatView.empty;
  const sb = $('start') as HTMLButtonElement;
  sb.disabled = !!o || host.busy || !host.sig;
  sb.textContent = o ? '開始済み' : host.busy ? '準備中…' : 'メッシュを開始';
}

modeListeners.push((m) => {
  if (m === 'chat') void connectHost();
  refreshAll();
});

const startBtn = $('start') as HTMLButtonElement;
const sendBtn = $('send') as HTMLButtonElement;
const stopBtn = $('stop') as HTMLButtonElement;
const promptBox = $('prompt') as HTMLTextAreaElement;
sendBtn.disabled = true;

startBtn.addEventListener('click', async () => {
  if (host.origin || host.busy || !host.sig || !host.mesh) return;
  host.busy = true;
  refreshAll();
  try {
    const cache = await cachePromise;
    await (navigator.storage?.persist?.().catch(() => false) ?? Promise.resolve(false));
    const chosen = chosenManifest();
    if (!chosen.url) throw new Error(chosen.error ?? 'モデルを選んでください');
    const manifestUrl = chosen.url;
    if (!isTrustedManifest(presets, manifestUrl, location.href))
      log.add('warn', '参加端末はこのハブ上のモデルとプリセットのモデルしか取得しません（任意 URL を取得させない安全策）。この URL では参加端末は層を担当できず、この端末が全層を計算します。');
    status('マニフェストとトークナイザを取得中…');
    cacheHits = 0;
    loadPhase = '';
    // shards arrive in parallel: the 'load' events of the origin draw the progress line, this only counts cache hits
    const opened = await openCached(manifestUrl, cache, (kind) => {
      if (kind === 'hit') cacheHits++;
    });
    host.manifest = opened.manifest;
    host.tokenizer = tokenizerFromJson(JSON.parse(new TextDecoder().decode(await opened.source.readFile(host.manifest.tokenizer ?? 'tokenizer.json'))));
    const peers = roomCompute().map((p) => ({ id: p.peerId }));
    status(`計算デバイス ${peers.length} 台に層を割り当て中…`);
    const t0 = performance.now();
    host.origin = await Origin.create({
      source: opened.source,
      sourceVerified: true,
      manifestUrl,
      backend,
      peers,
      dialer: host.mesh,
      signaling: host.sig,
      id: host.sig.peerId,
      codec: (v => (v === 'auto' ? undefined : (v as ActCodec)))(($('codec') as HTMLSelectElement).value),
      maxSeq: MAX_SEQ,
      requireAllPeers: false,
      onEvent: onOriginEvent,
      ledger,
      log: (m) => console.debug(m),
    });
    host.phase = 'idle';
    // devices that joined while the mesh was starting: connect them now, they get layers on the next question
    const o = host.origin;
    const have = new Set(o.peers().map((p) => p.id));
    for (const p of roomCompute()) {
      if (have.has(p.peerId) || peers.some((q) => q.id === p.peerId)) continue;
      void o
        .addPeer({ id: p.peerId })
        .then(() => {
          host.rebalanceWanted = true;
          refreshAll();
        })
        .catch((e) => log.add('warn', `${p.peerId.slice(0, 6)} に接続できません: ${errMsg(e)}`));
    }
    const mem = originMemOf(o.plan);
    log.add('info', `準備完了（${((performance.now() - t0) / 1000).toFixed(1)} s）。OPFS キャッシュ: ヒット ${opened.stats.hits} / 取得 ${opened.stats.misses} シャード。このデバイスの使用メモリ ${formatBytes(mem)}。`);
    status(`${host.manifest.modelId} 準備完了 — このデバイスは Embedding・先頭 ${o.plan[0].end} 層・末尾層・LM Head を担当`);
    sendBtn.disabled = false;
    void refreshModelInfo();
    void o.probe(3000).then(refreshAll);
    setInterval(() => void (host.origin && !host.busy ? host.origin.probe(3000).then(refreshAll) : undefined), 3000);
    promptBox.focus();
  } catch (e) {
    status(`開始できません: ${errMsg(e)}`);
    log.add('error', `開始できません: ${errMsg(e)}`);
    host.origin = null;
  } finally {
    host.busy = false;
    refreshAll();
  }
});

const autoGrow = () => {
  promptBox.style.height = 'auto';
  promptBox.style.height = `${Math.min(200, promptBox.scrollHeight)}px`;
};
promptBox.addEventListener('input', autoGrow);
promptBox.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    ($('chat-form') as HTMLFormElement).requestSubmit();
  }
});
stopBtn.addEventListener('click', () => host.abort?.abort());
$('new-chat').addEventListener('click', () => {
  if (host.busy) return;
  host.history = [];
  chatView.clear();
  setMode('chat');
  refreshAll();
  promptBox.focus();
});

$('chat-form').addEventListener('submit', async (ev) => {
  ev.preventDefault();
  const text = promptBox.value.trim();
  const o = host.origin;
  const tokenizer = host.tokenizer;
  const manifest = host.manifest;
  if (!text || !o || !tokenizer || !manifest || host.busy) return;
  host.busy = true;
  host.abort = new AbortController();
  sendBtn.hidden = true;
  stopBtn.hidden = false;
  promptBox.value = '';
  autoGrow();
  chatView.addUser(text);
  const userTurn: Turn = { role: 'user', content: text };
  host.history.push(userTurn);
  $('welcome').hidden = true;
  const out = chatView.startAssistant();
  (window as unknown as { __nmProgress?: number; __nmLast?: unknown }).__nmProgress = 0;
  (window as unknown as { __nmLast?: unknown }).__nmLast = undefined;
  try {
    if (host.rebalanceWanted) {
      status('参加・退出したデバイスを反映して層を再配置中…');
      await o.rebalance();
      host.rebalanceWanted = false; // only once it worked: a failed rebalance is retried next time
    } else await o.reset();
    const messages: ChatMessage[] = host.history.map((t) => ({ role: t.role, content: t.content }));
    const ids = encodeChat(tokenizer, messages, { addGenerationPrompt: true, enableThinking: false, template: chatTemplateFor(manifest.config.arch) });
    const dec = tokenizer.createStreamDecoder({ skipSpecial: true });
    if (MAX_SEQ - ids.length < 2) throw new Error(`会話が長すぎます（コンテキスト ${MAX_SEQ} トークン）。新しいルームで始めてください。`);
    const maxNew = Math.max(1, Math.min(MAX_SEQ - ids.length, Number(($('max-new') as HTMLInputElement).value) || 256));
    let answer = '';
    host.phase = 'prefill';
    status(`プロンプト ${ids.length} トークンを処理中（テキストはこのデバイスから出ません）…`);
    const s0 = o.stats();
    let decodeStart = 0;
    let decodeBase = 0;
    const snapLinks = () => new Map([...o.links].map(([id, l]) => [id, { s: l.stats.bytesSent, r: l.stats.bytesReceived }]));
    let linkAt = snapLinks();
    refreshAll();
    const r = await o.generate(ids, {
      maxNewTokens: maxNew,
      stopTokens: manifest.config.eosTokenIds,
      signal: host.abort.signal,
      // speculative decoding: n-gram drafts verified K=4 at a time in one pipeline round trip (?spec=off / settings to disable)
      ...(specMode() !== 'off' ? { draft: new NgramDrafter(), draftK: 4, draftAdaptive: specMode() === 'ngram' } : {}),
      // ?greedy: deterministic decoding (automated single-vs-distributed comparisons)
      ...(params.has('greedy') ? { temperature: 0 } : { temperature: 0.7, topP: 0.8, topK: 20, seed: (Math.random() * 2 ** 31) | 0 }),
      onToken: (id, i) => {
        (window as unknown as { __nmProgress?: number }).__nmProgress = i + 1;
        const piece = dec.push(id);
        answer += piece;
        out.append(piece);
      },
      onStep: ({ step, replay }) => {
        const emitted = (window as unknown as { __nmProgress?: number }).__nmProgress ?? 0;
        if (step === 0 || replay) {
          // the prefill, or a replay of the whole history after a self-heal: per-token rates restart after it
          host.phase = 'decode';
          decodeStart = performance.now();
          decodeBase = emitted;
          linkAt = snapLinks();
        } else {
          const decoded = emitted - decodeBase;
          if (decoded <= 0) return;
          host.tokPerSec = (decoded * 1000) / (performance.now() - decodeStart);
          for (const [id, l] of o.links) {
            const a = linkAt.get(id);
            if (a) host.perTok.set(id, { out: (l.stats.bytesSent - a.s) / decoded, in: (l.stats.bytesReceived - a.r) / decoded });
          }
          if (step % 4 === 0) refreshAll();
        }
      },
    });
    const tail = dec.flush();
    answer += tail;
    out.append(tail);
    host.history.push({ role: 'assistant', content: answer });
    const s1 = o.stats();
    const devices = 1 + new Set(o.plan.filter((s) => s.nodeId !== 'origin').map((s) => s.nodeId)).size;
    const meta = [`${formatNum(r.decodeTokPerSec, 1)} tok/s`, `${devices} device${devices === 1 ? '' : 's'}`, `${r.tokens.length} tok`, `prefill ${r.prefillMs.toFixed(0)} ms`];
    if (r.recoveries.length) meta.push(`自己修復 ${r.recoveries.length} 回（${r.recoveries.map((x) => `${x.ms.toFixed(0)} ms`).join(', ')}）`);
    if (r.spec && r.spec.verifySteps) {
      specStats = { meanAccepted: r.spec.meanAccepted, acceptRate: r.spec.acceptRate, steps: r.spec.verifySteps };
      meta.push(`spec ${formatNum(r.spec.meanAccepted, 2)} tok/step · 受理 ${Math.round(r.spec.acceptRate * 100)}%`);
      log.add('spec', `投機デコード: 検証 ${r.spec.verifySteps} 回・提案 ${r.spec.proposed}・受理 ${r.spec.accepted}（受理率 ${Math.round(r.spec.acceptRate * 100)}%、平均 ${formatNum(r.spec.meanAccepted, 2)} トークン/検証）${r.spec.discardedBatches ? `・切断で破棄 ${r.spec.discardedBatches} バッチ` : ''}`);
    }
    if (r.aborted) meta.push('停止');
    out.finish(meta);
    host.tokPerSec = r.decodeTokPerSec || host.tokPerSec;
    status(`${meta.join(' · ')} · 通信 ${((s1.bytesSent - s0.bytesSent) / 1024).toFixed(0)} KB 送信 / ${((s1.bytesReceived - s0.bytesReceived) / 1024).toFixed(0)} KB 受信`);
    // machine-readable record for automated end-to-end checks (numbers only, no text)
    (window as unknown as { __nmLast?: unknown }).__nmLast = { tokens: r.tokens, prefillMs: r.prefillMs, decodeTokPerSec: r.decodeTokPerSec, recoveries: r.recoveries, plan: o.plan, bytesSent: s1.bytesSent - s0.bytesSent, bytesReceived: s1.bytesReceived - s0.bytesReceived, aborted: !!r.aborted, spec: r.spec ?? null };
  } catch (e) {
    out.fail(errMsg(e));
    // this turn (and an assistant answer already recorded for it) leaves the conversation
    const at = host.history.indexOf(userTurn);
    if (at >= 0) host.history.splice(at);
    log.add('error', `生成に失敗: ${errMsg(e)}`);
    status(`生成に失敗: ${errMsg(e)}`);
  } finally {
    host.phase = 'idle';
    host.busy = false;
    host.abort = null;
    void host.origin?.probe(3000).then(refreshAll);
    sendBtn.hidden = false;
    stopBtn.hidden = true;
    sendBtn.disabled = false;
    refreshAll();
  }
});

window.addEventListener('beforeunload', () => {
  void host.origin?.close();
  host.sig?.close();
  void contrib.node?.close();
});
window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') closeDrawer();
});

void refreshModelInfo();
setMode(mode);
if (mode === 'contribute') status('「参加して計算を提供」を押すと、このデバイスがルームの計算に加わります。');
