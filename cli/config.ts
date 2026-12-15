/**
 * Launcher settings and the credit token, kept in the user's home (`~/.neuromesh`, or NEUROMESH_HOME):
 *   config.json  lending mode, schedule, model choice, bandwidth cap …   (no secrets)
 *   token        the credit token (file mode 0600; written by device pairing or created on first run)
 * Nothing here ever holds a prompt or an output.
 */
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { modelById } from '../src/pool/constants.js';
import { CREDIT_TOKEN_RE, newCreditToken } from '../src/pool/protocol.js';

export type LendMode = 'smart' | 'schedule' | 'manual';

export interface LauncherConfig {
  /** master switch: false = never lend (the API bridge still works) */
  enabled: boolean;
  mode: LendMode;
  /** smart idle: lend after this many minutes without keyboard / mouse input */
  idleMinutes: number;
  /** smart idle: pause while a full-screen app or game runs */
  pauseOnFullscreen: boolean;
  /** schedule: local time window "HH:MM" (may cross midnight) */
  schedule: { from: string; to: string };
  /** stop llama-server while paused, so games get the VRAM back (reloading takes a few minutes) */
  freeMemoryOnPause: boolean;
  /** chosen model (RECOMMENDED_MODELS id); empty = not chosen yet */
  modelId: string;
  /** advanced: use a llama-server that is already running instead of the managed one */
  llamaUrl: string;
  /** llama.cpp rpc-server peers on the LAN ("host:port") */
  rpcPeers: string[];
  ctx: number;
  slots: number;
  /** download cap in MB/s (0 = unlimited) */
  bandwidthMBps: number;
  /** pairing finished (the token belongs to the user's browser account) */
  paired: boolean;
}

export const DEFAULT_CONFIG: LauncherConfig = {
  enabled: true,
  mode: 'smart',
  idleMinutes: 5,
  pauseOnFullscreen: true,
  schedule: { from: '01:00', to: '08:00' },
  freeMemoryOnPause: true,
  modelId: '',
  llamaUrl: '',
  rpcPeers: [],
  ctx: 8192,
  slots: 1,
  bandwidthMBps: 0,
  paired: false,
};

export const homeDir = (): string => process.env.NEUROMESH_HOME || path.join(os.homedir(), '.neuromesh');

const TIME_RE = /^([01]\d|2[0-3]):[0-5]\d$/;

/** keep only known keys with valid values (the dashboard posts partial updates) */
export function sanitizeConfig(input: unknown, base: LauncherConfig = DEFAULT_CONFIG): LauncherConfig {
  const c: LauncherConfig = { ...base, schedule: { ...base.schedule }, rpcPeers: [...base.rpcPeers] };
  if (typeof input !== 'object' || input === null) return c;
  const i = input as Record<string, unknown>;
  const num = (v: unknown, lo: number, hi: number): number | undefined =>
    typeof v === 'number' && Number.isFinite(v) && v >= lo && v <= hi ? v : undefined;
  if (typeof i.enabled === 'boolean') c.enabled = i.enabled;
  if (i.mode === 'smart' || i.mode === 'schedule' || i.mode === 'manual') c.mode = i.mode;
  c.idleMinutes = num(i.idleMinutes, 1, 240) ?? c.idleMinutes;
  if (typeof i.pauseOnFullscreen === 'boolean') c.pauseOnFullscreen = i.pauseOnFullscreen;
  if (typeof i.freeMemoryOnPause === 'boolean') c.freeMemoryOnPause = i.freeMemoryOnPause;
  if (typeof i.schedule === 'object' && i.schedule !== null) {
    const s = i.schedule as Record<string, unknown>;
    if (typeof s.from === 'string' && TIME_RE.test(s.from)) c.schedule.from = s.from;
    if (typeof s.to === 'string' && TIME_RE.test(s.to)) c.schedule.to = s.to;
  }
  // an id from an older release (a model the pool no longer serves) is dropped, so the launcher recommends again
  if (typeof i.modelId === 'string' && (i.modelId === '' || modelById(i.modelId))) c.modelId = i.modelId;
  if (typeof i.llamaUrl === 'string' && (i.llamaUrl === '' || /^https?:\/\/[^\s]+$/.test(i.llamaUrl))) c.llamaUrl = i.llamaUrl.replace(/\/+$/, '');
  if (Array.isArray(i.rpcPeers)) c.rpcPeers = i.rpcPeers.filter((p): p is string => typeof p === 'string' && /^[\w.-]+:\d{1,5}$/.test(p)).slice(0, 16);
  c.ctx = num(i.ctx, 1024, 262144) ?? c.ctx;
  c.slots = num(i.slots, 1, 16) ?? c.slots;
  c.bandwidthMBps = num(i.bandwidthMBps, 0, 10_000) ?? c.bandwidthMBps;
  if (typeof i.paired === 'boolean') c.paired = i.paired;
  return c;
}

export class Store {
  constructor(readonly dir: string = homeDir()) {}

  private file(name: string): string {
    return path.join(this.dir, name);
  }

  private write(name: string, body: string, mode = 0o644): void {
    mkdirSync(this.dir, { recursive: true });
    const tmp = this.file(`${name}.tmp`);
    writeFileSync(tmp, body, { mode });
    // Windows refuses to rename onto a file another process has open (a reader, the indexer, antivirus): retry
    // briefly, then fall back to writing in place
    for (let i = 0; ; i++) {
      try {
        renameSync(tmp, this.file(name));
        return;
      } catch (e) {
        const code = (e as NodeJS.ErrnoException).code;
        if ((code !== 'EPERM' && code !== 'EBUSY' && code !== 'EACCES') || i >= 20) {
          writeFileSync(this.file(name), body, { mode });
          rmSync(tmp, { force: true });
          return;
        }
        Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 10);
      }
    }
  }

  loadConfig(): LauncherConfig {
    try {
      return sanitizeConfig(JSON.parse(readFileSync(this.file('config.json'), 'utf8')));
    } catch {
      return { ...DEFAULT_CONFIG, schedule: { ...DEFAULT_CONFIG.schedule }, rpcPeers: [] };
    }
  }

  saveConfig(c: LauncherConfig): void {
    this.write('config.json', `${JSON.stringify(c, null, 2)}\n`);
  }

  /** the saved token, or a new one (saved) */
  token(): { token: string; created: boolean } {
    const f = this.file('token');
    if (existsSync(f)) {
      const t = readFileSync(f, 'utf8').trim();
      if (CREDIT_TOKEN_RE.test(t)) return { token: t, created: false };
    }
    const t = newCreditToken();
    this.saveToken(t);
    return { token: t, created: true };
  }

  saveToken(t: string): void {
    if (!CREDIT_TOKEN_RE.test(t)) throw new Error('invalid token');
    this.write('token', t, 0o600);
  }

  path(...p: string[]): string {
    return path.join(this.dir, ...p);
  }
}
