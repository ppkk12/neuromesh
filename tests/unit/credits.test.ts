/** Public pools and contribution credits: the pure rules of src/net/credits.ts and the web helpers around them. */
import { describe, expect, it } from 'vitest';
import {
  CREDIT_RULES,
  CreditBook,
  LEND_STEPS_GIB,
  MAX_LEND_GIB,
  PUBLIC_POOLS,
  TIER_WEIGHT,
  applyCredit,
  checkWork,
  clampLendGiB,
  decayed,
  defaultLendGiB,
  deviceCreditToken,
  CREDIT_TOKEN_RE,
  poolStats,
  tierOf,
  timeCredit,
  workCredit,
} from '../../src/net/credits.js';
import { ROOM_ID_RE } from '../../src/net/signaling-types.js';
import { checkJoin } from '../../src/server/signaling-core.js';
import { parsePools, poolsUrlOf } from '../../src/web/ui/pools.js';

const MIN = 60_000;

describe('public pools', () => {
  it('one valid room id per preset model', () => {
    expect(PUBLIC_POOLS.map((p) => p.id)).toEqual(['public-nanbeige43-3b', 'public-qwen35-4b', 'public-qwen38-27b', 'public-qwen4-35b-a3b']);
    for (const p of PUBLIC_POOLS) expect(ROOM_ID_RE.test(p.id), p.id).toBe(true);
  });

  it('aggregates devices (a paired origin+compute or one token = one device) and lent GiB (each clamped)', () => {
    const s = poolStats('public-qwen35-4b', [
      { peerId: 'a1', role: 'origin', paired: 'a2', token: 'tokA', lend: 0 },
      { peerId: 'a2', role: 'compute', paired: 'a1', token: 'tokA', lend: 4 },
      { peerId: 'b1', role: 'compute', token: 'tokB', lend: 1e9 }, // clamped to 16
      { peerId: 'c1', role: 'origin', paired: 'c2', lend: 0 }, // no token: paired ids
      { peerId: 'c2', role: 'compute', paired: 'c1', lend: Number.NaN }, // NaN -> 0
      { peerId: 'd1', role: 'compute', lend: -3 }, // negative -> 0
      { peerId: 'e1', role: 'compute', token: 'tokA', lend: 2 }, // a second compute tab of device A
    ]);
    expect(s).toEqual({ id: 'public-qwen35-4b', devices: 4, compute: 5, lentGiB: 4 + 16 + 2 });
  });

  it('web helpers: /pools URL from the signaling URL, response parsing drops unknown / malformed entries', () => {
    expect(poolsUrlOf('wss://neuromesh-signaling.example.workers.dev/signal')).toBe('https://neuromesh-signaling.example.workers.dev/pools');
    expect(poolsUrlOf('ws://127.0.0.1:8080/signal?x=1')).toBe('http://127.0.0.1:8080/pools');
    expect(poolsUrlOf('not a url')).toBeNull();
    const m = parsePools({ pools: [{ id: 'public-qwen35-4b', devices: 2.7, compute: 1, lentGiB: 6 }, { id: 'evil', devices: 9 }, { id: 'public-qwen4-35b-a3b', devices: -1, compute: 'x', lentGiB: Infinity }, null] }, PUBLIC_POOLS);
    expect([...m.values()]).toEqual([
      { id: 'public-qwen35-4b', devices: 2, compute: 1, lentGiB: 6 },
      { id: 'public-qwen4-35b-a3b', devices: 0, compute: 0, lentGiB: 0 },
    ]);
    expect(parsePools('garbage', PUBLIC_POOLS).size).toBe(0);
  });
});

describe('lending', () => {
  it('slider steps and a server-side clamp of anything a client declares', () => {
    expect([...LEND_STEPS_GIB]).toEqual([1, 2, 4, 6, 8, 12, 16]);
    expect(clampLendGiB(4)).toBe(4);
    expect(clampLendGiB(1e12)).toBe(MAX_LEND_GIB);
    expect(clampLendGiB(Infinity)).toBe(0);
    expect(clampLendGiB(Number.NaN)).toBe(0);
    expect(clampLendGiB(-8)).toBe(0);
    expect(clampLendGiB('16')).toBe(0);
    expect(clampLendGiB(2.26)).toBe(2.5);
  });

  it('safe default by device', () => {
    expect(defaultLendGiB(8, true)).toBe(1);
    expect(defaultLendGiB(4, false)).toBe(1);
    expect(defaultLendGiB(8, false)).toBe(2);
    expect(defaultLendGiB(undefined, false)).toBe(2);
    expect(defaultLendGiB(16, false)).toBe(4);
  });

  it('join: credit token format checked, lend clamped and only for compute', () => {
    const base = { type: 'join', room: 'r'.repeat(16), meta: {} };
    const c = checkJoin({ ...base, role: 'compute', credit: 'A'.repeat(43), lend: 999 });
    expect(c.ok && c.lend).toBe(16);
    expect(c.ok && c.credit).toBe('A'.repeat(43));
    const o = checkJoin({ ...base, role: 'origin', credit: 'A'.repeat(43), lend: 8 });
    expect(o.ok && o.lend).toBe(0);
    expect(checkJoin({ ...base, role: 'compute', credit: 'short' }).ok).toBe(false);
    expect(checkJoin({ ...base, role: 'compute', credit: 'x'.repeat(40) + '<>' }).ok).toBe(false);
    expect(checkJoin({ ...base, role: 'compute', credit: 42 }).ok).toBe(false);
  });

  it('device token: created once, kept in storage, url-safe', () => {
    const store = new Map<string, string>();
    const storage = { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => void store.set(k, v) };
    let n = 0;
    const rnd = (len: number) => Uint8Array.from({ length: len }, () => (n++ * 37) & 255);
    const t = deviceCreditToken(storage, rnd);
    expect(CREDIT_TOKEN_RE.test(t)).toBe(true);
    expect(deviceCreditToken(storage, rnd)).toBe(t);
    store.set('nm.credit-token', 'tampered!');
    expect(deviceCreditToken(storage, rnd)).not.toBe('tampered!');
  });
});

describe('credit accrual (amount x time + tokens)', () => {
  it('time credit = lent GiB x minutes, gaps beyond the grace period are not paid', () => {
    expect(timeCredit(MIN, 2)).toBeCloseTo((CREDIT_RULES.graceMs / MIN) * 2, 9); // one heartbeat covers at most graceMs
    expect(timeCredit(20_000, 2)).toBeCloseTo((20 / 60) * 2, 9);
    expect(timeCredit(20_000, 1e9)).toBeCloseTo((20 / 60) * 16, 9); // clamped amount
    expect(timeCredit(-5, 4)).toBe(0);
    expect(timeCredit(Number.NaN, 4)).toBe(0);
  });

  it('heartbeats every 20 s for 10 min at 4 GiB earn 40 credits; one token never earns time twice', () => {
    const book = new CreditBook(() => t);
    let t = 1_000_000;
    const t0 = t;
    let fromA = t0;
    let fromB = t0;
    for (let i = 0; i < 30; i++) {
      t += 20_000;
      book.apply('tok', { op: 'time', lend: 4, from: fromA });
      fromA = t;
      // a second connection of the same device heartbeats in between: no extra time
      book.apply('tok', { op: 'time', lend: 4, from: fromB });
      fromB = t;
    }
    expect(book.apply('tok', { op: 'get' }).balance).toBeCloseTo(40 * Math.pow(0.5, 0), 1);
    expect(book.apply('tok', { op: 'get' }).balance).toBeLessThanOrEqual(40);
  });

  it('a frozen client (no heartbeat for 10 min) is paid at most the grace period', () => {
    let t = 5_000_000;
    const book = new CreditBook(() => t);
    const from = t;
    t += 10 * MIN;
    const v = book.apply('tok', { op: 'time', lend: 8, from });
    expect(v.balance).toBeCloseTo((CREDIT_RULES.graceMs / MIN) * 8, 6);
  });

  it('a forged clock (`from` in the future / NaN) earns nothing extra', () => {
    const r1 = applyCredit(undefined, { op: 'time', lend: 16, from: 9e15 }, 1000);
    expect(r1.view.balance).toBe(0);
    const r2 = applyCredit(undefined, { op: 'time', lend: 16, from: Number.NaN }, 1000);
    expect(r2.view.balance).toBe(0);
  });

  it('work credit: capped by elapsed time per (origin, peer) and per report; junk refused', () => {
    // first report: at most firstReportMs of max throughput
    const cap1 = (CREDIT_RULES.firstReportMs / 1000) * CREDIT_RULES.maxLayerTokPerSec;
    expect(workCredit(1e12, undefined)).toEqual({ accepted: cap1, credit: cap1 / CREDIT_RULES.layerTokPerCredit });
    expect(workCredit(2000, 10_000)).toEqual({ accepted: 2000, credit: 1 });
    // 1 s after the previous report: at most 1 s of throughput
    expect(workCredit(1e9, 1000).accepted).toBe(CREDIT_RULES.maxLayerTokPerSec);
    // a report never covers more than maxReportMs
    expect(workCredit(1e12, 3600_000).accepted).toBe((CREDIT_RULES.maxReportMs / 1000) * CREDIT_RULES.maxLayerTokPerSec);
    for (const bad of [-1, Number.NaN, Infinity, '5', null]) expect(workCredit(bad, 10_000).credit, String(bad)).toBe(0);
    expect(checkWork({ peer: 'p', layerTok: 5 })).toEqual({ peer: 'p', layerTok: 5 });
    expect(checkWork({ peer: '', layerTok: 5 })).toBeNull();
    expect(checkWork({ peer: 'p', layerTok: -1 })).toBeNull();
    expect(checkWork({ peer: 'p'.repeat(65), layerTok: 1 })).toBeNull();
    // the book refuses an over-sized work credit even if a room asked for it
    const r = applyCredit(undefined, { op: 'work', amount: 1e9 }, 0);
    expect(r.view.balance).toBe((CREDIT_RULES.maxReportMs / 1000) * CREDIT_RULES.maxLayerTokPerSec / CREDIT_RULES.layerTokPerCredit);
  });

  it('tiers, weights and decay (half-life 7 days)', () => {
    expect(tierOf(0)).toBe(0);
    expect(tierOf(29.99)).toBe(0);
    expect(tierOf(30)).toBe(1);
    expect(tierOf(300)).toBe(2);
    expect([...TIER_WEIGHT]).toEqual([1, 2, 4]);
    expect(decayed(100, CREDIT_RULES.halfLifeMs)).toBeCloseTo(50, 9);
    let t = 0;
    const book = new CreditBook(() => t);
    book.apply('x', { op: 'work', amount: 80 });
    t = CREDIT_RULES.halfLifeMs * 2;
    expect(book.apply('x', { op: 'get' }).balance).toBeCloseTo(20, 9);
    // reading an unknown token stores nothing
    book.apply('nobody', { op: 'get' });
    expect(book.size).toBe(1);
  });
});
