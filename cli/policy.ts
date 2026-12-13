/**
 * When to lend (pure: tested in tests/unit).
 *   smart     lend after `idleMinutes` without input; stop at the first input, or while a full-screen app / game runs
 *   schedule  lend inside a local time window ("01:00"-"08:00", may cross midnight)
 *   manual    lend whenever the switch is on
 * The big switch (`enabled`) overrides every mode.
 */
import type { LauncherConfig } from './config.js';
import type { Activity } from './idle.js';

export interface Decision {
  lend: boolean;
  /** Japanese, for the dashboard */
  reason: string;
  /** smart idle: seconds until lending starts if the user stays away */
  startsInSec?: number;
}

const toMin = (hhmm: string): number => {
  const [h, m] = hhmm.split(':').map(Number);
  return (h ?? 0) * 60 + (m ?? 0);
};

/** is `now` (local time) inside [from, to)? A window that ends before it starts crosses midnight. */
export function inWindow(now: Date, from: string, to: string): boolean {
  const t = now.getHours() * 60 + now.getMinutes();
  const a = toMin(from);
  const b = toMin(to);
  if (a === b) return true;
  return a < b ? t >= a && t < b : t >= a || t < b;
}

export function decide(c: Pick<LauncherConfig, 'enabled' | 'mode' | 'idleMinutes' | 'pauseOnFullscreen' | 'schedule'>, a: Activity, now: Date): Decision {
  if (!c.enabled) return { lend: false, reason: '貸出スイッチがオフです' };
  if (c.mode === 'manual') return { lend: true, reason: '手動でオンにしています' };
  if (c.mode === 'schedule') {
    return inWindow(now, c.schedule.from, c.schedule.to)
      ? { lend: true, reason: `スケジュール中（${c.schedule.from}〜${c.schedule.to}）` }
      : { lend: false, reason: `スケジュール外（次は ${c.schedule.from} から）` };
  }
  if (c.pauseOnFullscreen && a.fullscreen) return { lend: false, reason: '全画面アプリ・ゲームを検出したので一時停止中' };
  if (a.idleSeconds === null) return { lend: false, reason: 'この環境では無操作時間を取得できません。スケジュールか手動を使ってください' };
  const need = c.idleMinutes * 60;
  if (a.idleSeconds >= need) return { lend: true, reason: `無操作 ${Math.floor(a.idleSeconds / 60)} 分のため貸出中` };
  const left = Math.ceil(need - a.idleSeconds);
  return { lend: false, reason: `PC を使用中（あと ${Math.ceil(left / 60)} 分操作がなければ貸出）`, startsInSec: left };
}
