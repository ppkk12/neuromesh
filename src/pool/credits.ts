/**
 * Credits (server-authoritative, no login). The account key is SHA-256 of an anonymous token the device keeps
 * (inherited from v1: the token is created locally, the server only ever stores its hash). Rules:
 *
 *   earn (worker)   time:   lent memory (VRAM + RAM, clamped) x minutes, while the worker heartbeats with a healthy
 *                           llama-server; a silent gap is paid for at most graceMs.
 *                   tokens: tokens it processed for OTHER accounts (completion + prompt x promptWeight), capped by
 *                           what the DO itself relayed / sent.
 *   spend (client)  a job in the priority lane costs the same token formula; an account with balance >= minPriority
 *                   is served from the priority lane, everybody else from the free lane (rate limited).
 *
 * The balance decays (half-life 7 days) so priority follows recent contribution. 1 credit ~= 1000 tokens.
 * Pure functions: callers pass `now`.
 */
import { LIMITS } from './constants.js';
import type { CreditInfo, Usage } from './protocol.js';

export const CREDIT_RULES = {
  /** credits per lent GiB per minute */
  perGiBMinute: 0.01,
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
  return (Math.min(dtMs, CREDIT_RULES.graceMs) / 60_000) * Math.min(memGiB, LIMITS.maxWorkerMemGiB) * CREDIT_RULES.perGiBMinute;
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
