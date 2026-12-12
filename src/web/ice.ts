/**
 * ICE (STUN/TURN) configuration of the web UI. Pure logic; main.ts supplies import.meta.env, localStorage text and
 * the optional Worker /turn-credentials response.
 *
 *   servers = Google STUN (default)  +  build-time TURN (VITE_ICE_SERVERS and/or VITE_TURN_*)  +  the user's
 *             settings field (localStorage)  +  short-lived credentials minted by the Worker (/turn-credentials)
 *   ?ice=none -> [] (host candidates only: same LAN / tests; no STUN or TURN request leaves the device)
 * No credentials live in the repository: they come from the build environment, the user, or Worker secrets.
 */
export const GOOGLE_STUN: RTCIceServer = { urls: 'stun:stun.l.google.com:19302' };
export const ICE_STORAGE_KEY = 'nm.iceServers';

export interface IceEnv {
  /** JSON array of RTCIceServer */
  VITE_ICE_SERVERS?: string;
  VITE_TURN_URL?: string;
  VITE_TURN_USERNAME?: string;
  VITE_TURN_CREDENTIAL?: string;
  /** "0" drops the Google STUN default */
  VITE_ICE_DEFAULT_STUN?: string;
}

const URL_RE = /^(stun|stuns|turn|turns):[^\s]+$/i;

export interface ParsedIce {
  servers: RTCIceServer[];
  /** human-readable problems (invalid entries are dropped, never half-applied) */
  warnings: string[];
}

/** validate a JSON text holding an RTCIceServer array (or a single object) */
export function parseIceServers(text: string, what: string): ParsedIce {
  const out: ParsedIce = { servers: [], warnings: [] };
  if (!text.trim()) return out;
  let v: unknown;
  try {
    v = JSON.parse(text);
  } catch {
    out.warnings.push(`${what}: JSON として読めません`);
    return out;
  }
  const arr = Array.isArray(v) ? v : [v];
  arr.forEach((e, i) => {
    const r = sanitizeServer(e);
    if (typeof r === 'string') out.warnings.push(`${what}[${i}]: ${r}`);
    else out.servers.push(r);
  });
  return out;
}

export function sanitizeServer(e: unknown): RTCIceServer | string {
  if (typeof e !== 'object' || e === null || Array.isArray(e)) return 'オブジェクトではありません';
  const o = e as Record<string, unknown>;
  const urls = typeof o.urls === 'string' ? [o.urls] : Array.isArray(o.urls) ? o.urls : null;
  if (!urls || urls.length === 0 || urls.length > 16 || !urls.every((u) => typeof u === 'string' && URL_RE.test(u))) return 'urls は stun:/turn: 形式の文字列（配列可）にしてください';
  const needsCred = urls.some((u) => /^turns?:/i.test(u as string));
  if (needsCred && (typeof o.username !== 'string' || typeof o.credential !== 'string')) return 'turn には username と credential が必要です';
  if (o.username !== undefined && typeof o.username !== 'string') return 'username は文字列です';
  if (o.credential !== undefined && typeof o.credential !== 'string') return 'credential は文字列です';
  const s: RTCIceServer = { urls: typeof o.urls === 'string' ? o.urls : (urls as string[]) };
  if (typeof o.username === 'string') s.username = o.username;
  if (typeof o.credential === 'string') s.credential = o.credential;
  return s;
}

/** build-time servers: VITE_ICE_SERVERS plus the single-server shortcut VITE_TURN_URL/USERNAME/CREDENTIAL */
export function buildTimeServers(env: IceEnv): ParsedIce {
  const out = parseIceServers(env.VITE_ICE_SERVERS ?? '', 'VITE_ICE_SERVERS');
  if (env.VITE_TURN_URL?.trim()) {
    const urls = env.VITE_TURN_URL.split(',').map((s) => s.trim()).filter(Boolean);
    const r = sanitizeServer({ urls, username: env.VITE_TURN_USERNAME, credential: env.VITE_TURN_CREDENTIAL });
    if (typeof r === 'string') out.warnings.push(`VITE_TURN_URL: ${r}`);
    else out.servers.push(r);
  }
  return out;
}

export interface IceInputs {
  /** value of ?ice= */
  iceParam: string | null;
  env: IceEnv;
  /** raw localStorage text of the settings field */
  userJson: string;
  /** body of a successful /turn-credentials response */
  minted?: unknown;
}

export function resolveIce(i: IceInputs): ParsedIce {
  if (i.iceParam === 'none') return { servers: [], warnings: [] };
  const warnings: string[] = [];
  const servers: RTCIceServer[] = [];
  if (i.env.VITE_ICE_DEFAULT_STUN !== '0') servers.push(GOOGLE_STUN);
  const b = buildTimeServers(i.env);
  const u = parseIceServers(i.userJson, '設定の ICE servers');
  servers.push(...b.servers, ...u.servers);
  warnings.push(...b.warnings, ...u.warnings);
  const m = i.minted as { iceServers?: unknown } | undefined;
  if (m && Array.isArray(m.iceServers)) {
    for (const e of m.iceServers) {
      const r = sanitizeServer(e);
      if (typeof r !== 'string') servers.push(r);
    }
  }
  return { servers, warnings };
}

/** Where to ask for minted TURN credentials: explicit VITE_TURN_CREDENTIALS_URL, else the Worker behind VITE_SIGNALING_URL. */
export function turnCredentialsUrl(env: { VITE_TURN_CREDENTIALS_URL?: string; VITE_SIGNALING_URL?: string }): string | null {
  const explicit = env.VITE_TURN_CREDENTIALS_URL?.trim();
  if (explicit) return explicit;
  const sig = env.VITE_SIGNALING_URL?.trim();
  if (!sig) return null;
  try {
    const u = new URL(sig);
    u.protocol = u.protocol === 'wss:' ? 'https:' : 'http:';
    u.pathname = '/turn-credentials';
    u.search = '';
    return u.href;
  } catch {
    return null;
  }
}
