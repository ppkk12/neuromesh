/** Formatting helpers shared by the UI components. Pure functions of their inputs (no invented values). */
import type { DeviceView, MeshSummary, NodeStatus } from './types.js';

export const DASH = '—';

type Range = { start: number; end: number };

/** Half-open ranges -> compact "L0–L5, L24–L27". Empty ranges are skipped; nothing left -> "". */
export function formatLayerRanges(ranges: readonly Range[]): string {
  return ranges
    .filter((r) => r.end > r.start)
    .map((r) => (r.end - r.start === 1 ? `L${r.start}` : `L${r.start}–L${r.end - 1}`))
    .join(', ');
}

/** Half-open range -> "Layer 1–12" (or "Layer 5" for a single layer). */
export function formatLayerRange(r: Range): string {
  return r.end - r.start <= 1 ? `Layer ${r.start}` : `Layer ${r.start}–${r.end - 1}`;
}

export function countLayers(ranges: readonly Range[]): number {
  return ranges.reduce((s, r) => s + Math.max(0, r.end - r.start), 0);
}

export function formatBytes(n: number | null | undefined): string {
  if (n == null || !Number.isFinite(n)) return DASH;
  const a = Math.abs(n);
  if (a < 1024) return `${Math.round(n)} B`;
  if (a < 1024 ** 2) return `${(n / 1024).toFixed(1)} KiB`;
  if (a < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(a < 10 * 1024 ** 2 ? 1 : 0)} MiB`;
  return `${(n / 1024 ** 3).toFixed(2)} GiB`;
}

export function formatMs(ms: number | null | undefined): string {
  if (ms == null || !Number.isFinite(ms)) return DASH;
  return ms < 10 ? `${ms.toFixed(1)} ms` : `${Math.round(ms)} ms`;
}

/** Fixed decimals scaled to magnitude; null/NaN -> "—". */
export function formatNum(v: number | null | undefined, digits?: number): string {
  if (v == null || !Number.isFinite(v)) return DASH;
  const d = digits ?? (Math.abs(v) >= 100 ? 0 : Math.abs(v) >= 10 ? 1 : 2);
  return v.toLocaleString('ja-JP', { minimumFractionDigits: d, maximumFractionDigits: d });
}

export function formatInt(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return DASH;
  return Math.round(v).toLocaleString('ja-JP');
}

export const STATUS_LABEL: Record<NodeStatus | 'waiting', string> = {
  waiting: '待機中',
  connecting: '接続中',
  loading: '読み込み中',
  ready: '準備完了',
  computing: '計算中',
  lost: '切断',
};

export const STATUS_SUB: Record<NodeStatus | 'waiting', string> = {
  waiting: 'WAITING',
  connecting: 'CONNECTING',
  loading: 'LOADING',
  ready: 'READY',
  computing: 'COMPUTING',
  lost: 'LOST',
};

export const TRANSPORT_LABEL: Record<NonNullable<DeviceView['transport']>, string> = {
  local: 'ローカル',
  rtc: 'WebRTC P2P',
  relay: 'Relay',
  ws: 'WebSocket',
};

export const PHASE_LABEL: Record<MeshSummary['phase'], { ja: string; en: string }> = {
  off: { ja: '未開始', en: 'OFF' },
  idle: { ja: '待機中', en: 'IDLE' },
  prefill: { ja: 'プリフィル', en: 'PREFILL' },
  decode: { ja: '生成中', en: 'DECODE' },
  healing: { ja: '自己修復中', en: 'HEALING' },
};

/** Small DOM helper: element with class and optional text (text is always set via textContent). */
export function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

export function setText(e: Element, text: string): void {
  if (e.textContent !== text) e.textContent = text;
}

export function prefersReducedMotion(): boolean {
  return typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
}
