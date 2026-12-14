/**
 * Credits (server-authoritative, no login). The account key is SHA-256 of an anonymous token the device keeps
 * (inherited from v1: the token is created locally, the server only ever stores its hash). Rules:
 *
 *   earn (worker)   tokens: the main source. Tokens it generated for OTHER accounts (completion + prompt x promptWeight),
 *                           capped by what the DO itself relayed / sent, times a speed factor from the generation speed
 *                           the DO measured itself (0.5x for a crawling worker .. 1.5x for a fast one).
 *                   time:   a small availability bonus: lent memory (self-reported, so capped at timeMemCapGiB) x
 *                           minutes, only after the worker passed the DO's probe and while it heartbeats with a
 *                           healthy llama-server; a silent gap is paid for at most graceMs.
 *   spend (client)  a job in the priority lane costs the same token formula; an account with balance >= minPriority
 *                   is served from the priority lane, everybody else from the free lane (rate limited).
 *
 * The balance decays (half-life 7 days) so priority follows recent contribution. 1 credit ~= 1000 tokens.
 * Pure functions: callers pass `now`.
 */
import { LIMITS } from './constants.js';
import type { CreditInfo, Usage } from './protocol.js';

export const CREDIT_RULES = {
  /** credits per lent GiB per minute (availability bonus: at most ~1.9 credits per hour) */
  perGiBMinute: 0.0005,
  /** self-reported memory counts for the time bonus up to this (GiB) */
  timeMemCapGiB: 64,
  /** generation speed (tok/s, measured by the DO) that earns exactly the token formula; the factor is clamped */
  refTps: 20,
  speedFactor: [0.5, 1.5] as const,
  graceMs: 45_000,
  /** credits per 1000 weighted tokens */
  perKTok: 1,
  promptWeight: 0.25,
  halfLifeMs: 7 * 24 * 3600_000,
  /** balance needed to use the priority lane */
  minPriority: 1,
  tiers: [10, 200] as const,
} as const;

export const TIER_NAMES = ['Free', 'Contributor', 'Priority'] as const;

export interface CreditAccount {
  /** balance at `at` */
  b: number;
  at: number;
  /** contribution time paid up to here (one account earns time once, however many workers it runs) */
  paid?: number;
}

export const clampMemGiB = (vram: number, ram: number): number =>
  Math.min(LIMITS.maxWorkerMemGiB, Math.max(0, (Number.isFinite(vram) ? vram : 0) + (Number.isFinite(ram) ? ram : 0)));

export function decayed(balance: number, dtMs: number): number {
  return dtMs > 0 ? balance * Math.pow(0.5, dtMs / CREDIT_RULES.halfLifeMs) : balance;
}

export function timeCredit(dtMs: number, memGiB: number): number {
  if (!(dtMs > 0)) return 0;
  return (Math.min(dtMs, CREDIT_RULES.graceMs) / 60_000) * Math.min(memGiB, CREDIT_RULES.timeMemCapGiB, LIMITS.maxWorkerMemGiB) * CREDIT_RULES.perGiBMinute;
}

/** speed factor of a worker's earnings from the generation speed the DO measured (unknown speed: 1) */
export function speedFactor(tps: number | undefined): number {
  if (tps === undefined || !Number.isFinite(tps) || tps <= 0) return 1;
  const [lo, hi] = CREDIT_RULES.speedFactor;
  return Math.min(hi, Math.max(lo, tps / CREDIT_RULES.refTps));
}

/** what a worker earns for a finished job: the token formula x its measured speed factor */
export const workerEarn = (u: Usage, tps: number | undefined): number => tokenCredit(u) * speedFactor(tps);

/** generation speed from the accepted completion tokens and the span between the first and the last relayed output.
 *  Spans under 1 s count as 1 s (a worker that dumps its answer in one frame does not look infinitely fast); a short
 *  answer that does not even reach refTps within that second is too short to judge (undefined: factor 1). */
export function measuredTps(completionTokens: number, firstOutAt: number | undefined, lastOutAt: number): number | undefined {
  if (firstOutAt === undefined || !(completionTokens > 0)) return undefined;
  const span = (lastOutAt - firstOutAt) / 1000;
  if (span < 1 && completionTokens < CREDIT_RULES.refTps) return undefined;
  return completionTokens / Math.max(1, span);
}

export const tokenCredit = (u: Usage): number =>
  ((Math.max(0, u.completion_tokens) + Math.max(0, u.prompt_tokens) * CREDIT_RULES.promptWeight) / 1000) * CREDIT_RULES.perKTok;

export const tierOf = (b: number): number => (b >= CREDIT_RULES.tiers[1] ? 2 : b >= CREDIT_RULES.tiers[0] ? 1 : 0);

export function creditInfo(balance: number): CreditInfo {
  const t = tierOf(balance);
  return { balance: Math.round(balance * 1000) / 1000, tier: t, tierName: TIER_NAMES[t], priority: balance >= CREDIT_RULES.minPriority };
}

export function balanceOf(a: CreditAccount | undefined, now: number): number {
  return a ? decayed(a.b, now - a.at) : 0;
}

export type CreditOp =
  | { op: 'time'; memGiB: number; from: number }
  | { op: 'earn'; amount: number }
  | { op: 'spend'; amount: number }
  | { op: 'merge'; balance: number };

/** apply one operation; returns the new account (undefined: nothing to store) */
export function applyCredit(acct: CreditAccount | undefined, o: CreditOp, now: number): CreditAccount | undefined {
  const base = balanceOf(acct, now);
  let b = base;
  let paid = acct?.paid;
  switch (o.op) {
    case 'time': {
      const start = Math.max(Number.isFinite(o.from) ? o.from : now, paid ?? 0);
      b += timeCredit(now - start, o.memGiB);
      paid = Math.max(paid ?? 0, now);
      break;
    }
    case 'earn':
      if (Number.isFinite(o.amount) && o.amount > 0) b += o.amount;
      break;
    case 'spend':
      if (Number.isFinite(o.amount) && o.amount > 0) b = Math.max(0, b - o.amount);
      break;
    case 'merge':
      if (Number.isFinite(o.balance) && o.balance > 0) b += o.balance;
      break;
  }
  if (!acct && b <= 0 && paid === undefined) return undefined;
  const next: CreditAccount = { b, at: now };
  if (paid !== undefined) next.paid = paid;
  return next;
}

/** SHA-256 hex (account key of a token) */
export async function sha256Hex(s: string): Promise<string> {
  const d = new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(s)));
  let h = '';
  for (const x of d) h += x.toString(16).padStart(2, '0');
  return h;
}
