/**
 * Model presets of the web UI. Pure logic (no DOM) so it can be unit-tested; main.ts feeds it import.meta.env.
 *
 * The visible dropdown lists: Nanbeige4.3-3B Abliterated (light, looped 22 x 2 layers), Qwen3.5-4B Abliterated
 * (2 devices), Qwen3.8-27B Abliterated, Qwen4-35B-A3B Abliterated, "Custom Model URL / Local Shard". The 0.6B test
 * model appears only with ?dev=1. Preset manifests default to this hub (/models/...), and point elsewhere (Hugging Face
 * resolve URLs, R2) with VITE_MODEL_NANBEIGE_URL / VITE_MODEL_SMALL_URL / VITE_MODEL_QWEN38_URL / VITE_MODEL_QWEN4_URL
 * at build time. Those operator-chosen URLs are *trusted*: participating
 * devices fetch them (see isTrustedManifest); a URL typed by a user is not.
 */
export type PresetId = 'nanbeige' | 'small' | 'qwen38' | 'qwen4' | 'custom' | 'dev-qwen3-0.6b';

export interface ModelPreset {
  id: PresetId;
  label: string;
  /** one line under the dropdown */
  note: string;
  /** manifest URL (null for custom: the user types it) */
  url: string | null;
}

export interface PresetEnv {
  VITE_MODEL_SMALL_URL?: string;
  VITE_MODEL_QWEN4_URL?: string;
  VITE_MODEL_QWEN38_URL?: string;
  VITE_MODEL_NANBEIGE_URL?: string;
}

export const DEFAULT_NANBEIGE_PATH = '/models/nanbeige4.3-3b-q4_0/manifest.json';
export const DEFAULT_SMALL_PATH = '/models/qwen3.5-4b-q4_0/manifest.json';
export const DEFAULT_QWEN4_PATH = '/models/qwen4-35b-a3b-q4_0/manifest.json';
export const DEFAULT_QWEN38_PATH = '/models/qwen3.8-27b-q4_0/manifest.json';
export const DEV_MODEL_PATH = '/models/qwen3-0.6b-q8_0/manifest.json';

const nonEmpty = (s: string | undefined): string | undefined => (s && s.trim() ? s.trim() : undefined);

export function modelPresets(env: PresetEnv, dev: boolean, base: string): ModelPreset[] {
  const abs = (v: string | undefined, fallback: string) => new URL(nonEmpty(v) ?? fallback, base).href;
  const list: ModelPreset[] = [
    { id: 'nanbeige', label: 'Nanbeige4.3-3B Abliterated（軽量・15B級）', note: '3B（22 層 × 2 ループ）・無検閲・約 2.4 GB。8 GB の PC 1 台でも動く', url: abs(env.VITE_MODEL_NANBEIGE_URL, DEFAULT_NANBEIGE_PATH) },
    { id: 'small', label: 'Qwen3.5-4B Abliterated（2 台向け）', note: '4B・無検閲・約 2.3 GB。8 GB の PC ＋スマホ 1 台で動く', url: abs(env.VITE_MODEL_SMALL_URL, DEFAULT_SMALL_PATH) },
    { id: 'qwen38', label: 'Qwen3.8-27B Abliterated', note: '27B dense・無検閲・約 15 GB。3 台以上 / 24 GB GPU', url: abs(env.VITE_MODEL_QWEN38_URL, DEFAULT_QWEN38_PATH) },
    { id: 'qwen4', label: 'Qwen4-35B-A3B Abliterated', note: '35B（アクティブ 3B）MoE・無検閲・約 19 GB（＋質問端末が行単位で読む n-gram 表）', url: abs(env.VITE_MODEL_QWEN4_URL, DEFAULT_QWEN4_PATH) },
    { id: 'custom', label: 'Custom Model URL / Local Shard', note: '任意の manifest.json（HF の resolve URL・R2/HTTPS・同一オリジンのパス）', url: null },
  ];
  if (dev) list.push({ id: 'dev-qwen3-0.6b', label: 'Qwen3-0.6B（開発用テストモデル）', note: '動作確認用の小型モデル', url: abs(undefined, DEV_MODEL_PATH) });
  return list;
}

export interface CustomUrl {
  url: string | null;
  crossOrigin: boolean;
  error?: string;
}

/**
 * A user-typed manifest URL: http(s) absolute URL or a path relative to this hub. Anything else (javascript:, data:,
 * file:, ...) is refused. `crossOrigin` drives the "participating devices cannot take layers" warning.
 */
export function parseCustomUrl(input: string, base: string): CustomUrl {
  const t = input.trim();
  if (!t) return { url: null, crossOrigin: false, error: 'URL を入力してください' };
  let u: URL;
  try {
    u = new URL(t, base);
  } catch {
    return { url: null, crossOrigin: false, error: 'URL として解釈できません' };
  }
  if (u.protocol !== 'https:' && u.protocol !== 'http:') return { url: null, crossOrigin: false, error: 'http(s) の URL だけ使えます' };
  if (u.username || u.password) return { url: null, crossOrigin: false, error: 'URL に認証情報を含めないでください' };
  return { url: u.href, crossOrigin: u.origin !== new URL(base).origin };
}

/**
 * May a device fetch this manifest (and the shards next to it)? Same origin as the page, or exactly one of the
 * operator's preset URLs baked into this build. A peer's ASSIGN or a typed URL pointing anywhere else is refused,
 * so nobody can make a participating device fetch arbitrary URLs.
 */
export function isTrustedManifest(list: ModelPreset[], url: string, base: string): boolean {
  let u: URL;
  try {
    u = new URL(url, base);
  } catch {
    return false;
  }
  return u.origin === new URL(base).origin || list.some((p) => p.url !== null && p.url === u.href);
}

/** which preset a (same-origin) manifest URL corresponds to, for ?model= deep links */
export function presetForUrl(list: ModelPreset[], url: string): ModelPreset | undefined {
  return list.find((p) => p.url === url);
}
