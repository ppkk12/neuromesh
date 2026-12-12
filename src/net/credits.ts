/**
 * Public pools and contribution credits: pure rules shared by the browser, the Node signaling server and the
 * Cloudflare Worker (no I/O, no clock of its own - callers pass `now`).
 *
 * Public pools: one fixed room per preset model (`public-<model>`), next to the private invite rooms (random 128-bit
 * ids). Anyone may join a pool; the servers aggregate its online devices and the GPU memory they lend.
 *
 * Credits (no login): a device keeps a random anonymous token in localStorage and presents it in `join` (never in
 * `meta`, which the room sees). The SERVER computes every credit; nothing a client claims about itself is taken as is:
 *  - time credit: while a compute connection is joined and heartbeating, `lent GiB x minutes` (lent memory clamped to
 *    [0, MAX_LEND_GIB]; a silent gap counts at most `graceMs`, so a frozen tab stops earning);
 *  - work credit: an ORIGIN reports how much a compute peer of its room processed for it (layer x tokens); the server
 *    accepts it only from a different device (not the peer itself, not its paired connection, not the same token),
 *    for a compute member of the same room, and caps it at `maxLayerTokPerSec` x elapsed time per (origin, peer).
 * The balance decays (half-life 7 days), so priority follows recent lending. Tier = Standard / Contributor / Priority;
 * compute nodes use the tier as a scheduling weight (1 / 2 / 4) when origins compete for them.
 * Limits (stated in the README): lending is declared by the client (clamped), and work reports come from origins, so
 * a person running several devices can farm credits - the effect is bounded by the tier weight (at most 4x) and the
 * scheduler's bounded head start, never by blocking anyone.
 */

export interface PublicPool {
  /** room id (valid ROOM_ID_RE) */
  id: string;
  /** web preset id of the model */
  preset: 'nanbeige' | 'small' | 'qwen38' | 'qwen4';
  label: string;
}

export const PUBLIC_POOLS: readonly PublicPool[] = [
  { id: 'public-nanbeige43-3b', preset: 'nanbeige', label: 'Nanbeige4.3-3B' },
  { id: 'public-qwen35-4b', preset: 'small', label: 'Qwen3.5-4B' },
  { id: 'public-qwen38-27b', preset: 'qwen38', label: 'Qwen3.8-27B' },
  { id: 'public-qwen4-35b-a3b', preset: 'qwen4', label: 'Qwen4-35B-A3B' },
];

export const isPublicPool = (room: string): boolean => PUBLIC_POOLS.some((p) => p.id === room);
export const poolOf = (room: string): PublicPool | undefined => PUBLIC_POOLS.find((p) => p.id === room);

/** what `GET /pools` returns per pool */
export interface PoolStats {
  id: string;
  /** devices online (a device's paired origin + compute connections count once) */
  devices: number;
  /** compute connections */
  compute: number;
  /** GPU memory lent by the compute connections, GiB (each clamped) */
  lentGiB: number;
}

/** slider steps of the "GPU memory to lend" control, GiB */
export const LEND_STEPS_GIB = [1, 2, 4, 6, 8, 12, 16] as const;
export const MAX_LEND_GIB = 16;

/** server-side clamp of a declared lend amount: not a finite number -> 0, else [0, MAX_LEND_GIB], 0.5 GiB steps */
export function clampLendGiB(x: unknown): number {
  if (typeof x !== 'number' || !Number.isFinite(x) || x <= 0) return 0;
  return Math.min(MAX_LEND_GIB, Math.round(x * 2) / 2);
}

/** a safe default for this device: phones 1 GiB, <= 8 GiB RAM 2 GiB, else 4 GiB */
export function defaultLendGiB(deviceMemoryGiB: number | undefined, phone: boolean): number {
  if (phone || (deviceMemoryGiB !== undefined && deviceMemoryGiB <= 4)) return 1;
  if (deviceMemoryGiB === undefined || deviceMemoryGiB <= 8) return 2;
  return 4;
}

export const CREDIT_TOKEN_RE = /^[A-Za-z0-9_-]{32,64}$/;

export const CREDIT_RULES = {
  /** credits per lent GiB per minute of heartbeating contribution */
  perGiBMinute: 1,
  /** clients heartbeat this often */
  heartbeatMs: 20_000,
  /** at most this much of a silent gap is paid */
  graceMs: 45_000,
  /** work credit: layer x tokens per credit */
  layerTokPerCredit: 2000,
  /** cap on reported work per (origin, peer): layer x tokens per second */
  maxLayerTokPerSec: 4000,
  /** first report of a (origin, peer) pair may cover at most this much time */
  firstReportMs: 20_000,
  /** a work report may cover at most this much time */
  maxReportMs: 60_000,
  halfLifeMs: 7 * 24 * 3600_000,
  /** balance thresholds of Contributor and Priority */
  tiers: [30, 300] as const,
} as const;

export type Tier = 0 | 1 | 2;
export const TIER_NAMES = ['Standard', 'Contributor', 'Priority'] as const;
/** scheduling weight of a tier (FairScheduler: a waiting job of weight w is served as if it arrived (w-1) x head start earlier) */
export const TIER_WEIGHT = [1, 2, 4] as const;

export function tierOf(balance: number): Tier {
  return balance >= CREDIT_RULES.tiers[1] ? 2 : balance >= CREDIT_RULES.tiers[0] ? 1 : 0;
}

/** credits per minute while lending `gib` */
export const ratePerMinute = (gib: number): number => clampLendGiB(gib) * CREDIT_RULES.perGiBMinute;

/** time credit for `dtMs` of contribution since the last accrual (a gap beyond graceMs is not paid) */
export function timeCredit(dtMs: number, lendGiB: number): number {
  if (!Number.isFinite(dtMs) || dtMs <= 0) return 0;
  return (Math.min(dtMs, CREDIT_RULES.graceMs) / 60_000) * ratePerMinute(lendGiB);
}

/**
 * Work credit for a report of `layerTok` covering the time since the previous report of the same (origin, peer)
 * (`sinceMs`, or undefined for the first report). Returns the accepted amount and its credit.
 */
export function workCredit(layerTok: unknown, sinceMs: number | undefined): { accepted: number; credit: number } {
  if (typeof layerTok !== 'number' || !Number.isFinite(layerTok) || layerTok <= 0) return { accepted: 0, credit: 0 };
  const span = Math.min(sinceMs === undefined || !(sinceMs >= 0) ? CREDIT_RULES.firstReportMs : sinceMs, CREDIT_RULES.maxReportMs);
  const accepted = Math.min(Math.floor(layerTok), Math.floor((span / 1000) * CREDIT_RULES.maxLayerTokPerSec));
  return { accepted, credit: accepted / CREDIT_RULES.layerTokPerCredit };
}

export function decayed(balance: number, dtMs: number): number {
  if (!(dtMs > 0)) return balance;
  return balance * Math.pow(0.5, dtMs / CREDIT_RULES.halfLifeMs);
}

export interface CreditAccount {
  /** balance at `at` */
  b: number;
  /** ms since epoch */
  at: number;
  /** contribution time is paid up to here (one token earns time once, however many connections it has) */
  paid?: number;
}

export interface CreditView {
  balance: number;
  tier: Tier;
  tierName: (typeof TIER_NAMES)[number];
  /** balance of the next tier (null at the top) */
  next: number | null;
}

export function viewOf(balance: number): CreditView {
  const tier = tierOf(balance);
  return { balance, tier, tierName: TIER_NAMES[tier], next: tier === 0 ? CREDIT_RULES.tiers[0] : tier === 1 ? CREDIT_RULES.tiers[1] : null };
}

/**
 * One credit operation on a token's account (the servers run these; the Worker inside one Durable Object so the
 * read-modify-write is serialised):
 *   time: a compute connection that was alive since `from` (its join or previous heartbeat) lends `lend` GiB now;
 *         paid for max(from, acct.paid) .. now, at most graceMs.
 *   work: add `amount` credits (already capped by workCredit in the room that saw the report).
 *   get:  read only.
 * Returns the new account (undefined = nothing to store) and the view.
 */
export type CreditOp = { op: 'time'; lend: number; from: number } | { op: 'work'; amount: number } | { op: 'get' };

export function applyCredit(acct: CreditAccount | undefined, o: CreditOp, now: number): { acct: CreditAccount | undefined; view: CreditView } {
  let add = 0;
  let paid = acct?.paid;
  if (o.op === 'time') {
    const start = Math.max(Number.isFinite(o.from) ? o.from : now, paid ?? 0);
    add = timeCredit(now - start, o.lend);
    paid = Math.max(paid ?? 0, now);
  } else if (o.op === 'work' && Number.isFinite(o.amount) && o.amount > 0) {
    add = Math.min(o.amount, (CREDIT_RULES.maxReportMs / 1000) * CREDIT_RULES.maxLayerTokPerSec / CREDIT_RULES.layerTokPerCredit);
  }
  const base = acct ? decayed(acct.b, now - acct.at) : 0;
  if (!acct && add <= 0 && o.op !== 'time') return { acct: undefined, view: viewOf(0) };
  const next: CreditAccount = { b: base + add, at: now };
  if (paid !== undefined) next.paid = paid;
  return { acct: next, view: viewOf(next.b) };
}

/** In-memory credit book (Node server; the Worker keeps the same records in a Durable Object's storage). */
export class CreditBook {
  private readonly accounts = new Map<string, CreditAccount>();
  constructor(private readonly now: () => number = () => Date.now()) {}
  apply(token: string, o: CreditOp): CreditView {
    const r = applyCredit(this.accounts.get(token), o, this.now());
    if (r.acct) this.accounts.set(token, r.acct);
    return r.view;
  }
  get size(): number {
    return this.accounts.size;
  }
}

/** `hb` (compute heartbeat): optional new lend amount */
export function checkHeartbeat(m: Record<string, unknown>): { lend: number | undefined } {
  return { lend: m.lend === undefined ? undefined : clampLendGiB(m.lend) };
}

/** `work` (origin reports what a compute peer processed for it) */
export function checkWork(m: Record<string, unknown>): { peer: string; layerTok: number } | null {
  if (typeof m.peer !== 'string' || m.peer.length === 0 || m.peer.length > 64) return null;
  if (typeof m.layerTok !== 'number' || !Number.isFinite(m.layerTok) || m.layerTok < 0) return null;
  return { peer: m.peer, layerTok: m.layerTok };
}

/** the `credit` message a server sends to a connection */
export function creditMessage(v: CreditView, lend: number): { type: 'credit'; balance: number; tier: Tier; tierName: string; next: number | null; lend: number; rate: number } {
  return { type: 'credit', balance: Math.round(v.balance * 100) / 100, tier: v.tier, tierName: v.tierName, next: v.next, lend, rate: ratePerMinute(lend) };
}

/** pool stats from a room's members (`token` = credit token or undefined, `paired` = server-stamped partner) */
export function poolStats(id: string, members: Iterable<{ peerId: string; role: 'origin' | 'compute'; paired?: string; token?: string; lend: number }>): PoolStats {
  const devices = new Set<string>();
  let compute = 0;
  let lentGiB = 0;
  for (const m of members) {
    devices.add(m.token ? `t:${m.token}` : m.paired ? `p:${[m.peerId, m.paired].sort().join('|')}` : `i:${m.peerId}`);
    if (m.role === 'compute') {
      compute++;
      lentGiB += clampLendGiB(m.lend);
    }
  }
  return { id, devices: devices.size, compute, lentGiB };
}

/** browser: the device's anonymous credit token (created on first use) */
export function deviceCreditToken(storage: { getItem(k: string): string | null; setItem(k: string, v: string): void } | null, random: (n: number) => Uint8Array): string {
  const KEY = 'nm.credit-token';
  const have = storage?.getItem(KEY);
  if (have && CREDIT_TOKEN_RE.test(have)) return have;
  const b = random(32);
  let s = '';
  for (const x of b) s += String.fromCharCode(x);
  const tok = btoa(s).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
  try {
    storage?.setItem(KEY, tok);
  } catch {
    /* private mode: a fresh token per load */
  }
  return tok;
}
