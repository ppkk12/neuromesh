import { describe, expect, it } from 'vitest';
import { CREDIT_RULES, applyCredit, balanceOf, clampMemGiB, creditInfo, decayed, measuredTps, sha256Hex, speedFactor, timeCredit, tokenCredit, workerEarn } from '../../src/pool/credits.js';
import { LINK_ALPHABET, formatLinkCode, linkCodeFromHash, newLinkCode, normalizeLinkCode } from '../../src/pool/linkcode.js';
import { CREDIT_TOKEN_RE, checkChat, checkMessages, checkParams, checkRegister, checkToolDeltas, estimateTokens, newCreditToken } from '../../src/pool/protocol.js';
import { Scheduler, takeToken } from '../../src/pool/scheduler.js';
import { poolWsUrl } from '../../src/pool/client.js';

describe('protocol', () => {
  it('validates chat requests', () => {
    expect(checkChat({ id: 'a1', messages: [{ role: 'user', content: 'hi' }] }).ok).toBe(true);
    expect(checkChat({ id: 'bad id!', messages: [{ role: 'user', content: 'hi' }] })).toMatchObject({ ok: false, code: 'bad_request' });
    expect(checkChat({ id: 'a', messages: [] })).toMatchObject({ ok: false });
    expect(checkChat({ id: 'a', messages: [{ role: 'root', content: 'x' }] })).toMatchObject({ ok: false });
    expect(checkChat({ id: 'a', messages: [{ role: 'user', content: 'x' }], continue: true })).toMatchObject({ ok: false });
    expect(checkChat({ id: 'a', messages: [{ role: 'user', content: 'x' }, { role: 'assistant', content: 'y' }], continue: true }).ok).toBe(true);
  });

  it('keeps text parts and tool calls, requires tool_call_id', () => {
    const r = checkMessages([
      { role: 'user', content: [{ type: 'text', text: 'a' }, { type: 'image_url' }, { type: 'text', text: 'b' }] },
      { role: 'assistant', content: null, tool_calls: [{ id: 'c1', type: 'function', function: { name: 'f', arguments: { x: 1 } } }] },
      { role: 'tool', tool_call_id: 'c1', content: '42' },
    ]);
    expect(r.ok && r.value).toEqual([
      { role: 'user', content: 'ab' },
      { role: 'assistant', content: '', tool_calls: [{ id: 'c1', type: 'function', function: { name: 'f', arguments: '{"x":1}' } }] },
      { role: 'tool', content: '42', tool_call_id: 'c1' },
    ]);
    expect(checkMessages([{ role: 'tool', content: 'x' }]).ok).toBe(false);
  });

  it('clamps generation parameters per lane', () => {
    expect(checkParams({ temperature: 9, top_p: -1, max_tokens: 99999, stop: ['a', '', 3], reasoning: true, junk: 1 }, 2048)).toEqual({
      temperature: 2, top_p: 0, max_tokens: 2048, stop: ['a'], reasoning: true,
    });
    expect(checkParams(undefined, 8192).max_tokens).toBe(1024);
    expect(checkParams({ tools: [{ type: 'function' }], tool_choice: 'auto' }, 100)).toMatchObject({ tools: [{ type: 'function' }], tool_choice: 'auto' });
  });

  it('validates worker registration and tool deltas', () => {
    const tok = newCreditToken();
    expect(CREDIT_TOKEN_RE.test(tok)).toBe(true);
    const r = checkRegister({ token: tok, model: 'm', vramGiB: 5000, ramGiB: -3, ctx: 16384, slots: 99 });
    expect(r.ok && r.value).toMatchObject({ vramGiB: 1024, ramGiB: 0, ctx: 16384, slots: 16 });
    expect(checkRegister({ token: 'x', model: 'm', ctx: 4096 }).ok).toBe(false);
    expect(checkRegister({ token: tok, model: 'm', ctx: 100 }).ok).toBe(false);
    expect(checkToolDeltas([{ index: 0, id: 'a', function: { name: 'f', arguments: '{' } }])).toEqual([{ index: 0, id: 'a', function: { name: 'f', arguments: '{' } }]);
    expect(checkToolDeltas([{ index: -1 }])).toBeUndefined();
  });

  it('estimates tokens conservatively', () => {
    expect(estimateTokens('abc')).toBe(1);
    expect(estimateTokens('こんにちは')).toBe(5);
    expect(estimateTokens('😀')).toBe(2);
  });

  it('builds ws urls from the origin', () => {
    expect(poolWsUrl('https://a.example/x?y#z', 'client')).toBe('wss://a.example/ws/client');
    expect(poolWsUrl('http://127.0.0.1:8787', 'worker')).toBe('ws://127.0.0.1:8787/ws/worker');
  });
});

describe('credits', () => {
  it('pays lent memory x time only as a small bonus: memory capped at 64 GiB, gaps capped at 45 s', () => {
    const perMin = CREDIT_RULES.timeMemCapGiB * CREDIT_RULES.perGiBMinute;
    expect(timeCredit(60_000, 100)).toBeCloseTo((CREDIT_RULES.graceMs / 60_000) * perMin, 9); // capped at 45 s
    expect(timeCredit(30_000, 100)).toBeCloseTo(0.016, 9);
    // claiming 1 TB does not pay more than 64 GiB, and an hour of idle lending is worth < 2 credits
    expect(timeCredit(30_000, 1024)).toBe(timeCredit(30_000, 64));
    expect(timeCredit(30_000, 16)).toBeCloseTo(0.004, 9);
    expect(perMin * 60).toBeLessThan(2);
    expect(timeCredit(-1, 100)).toBe(0);
    expect(clampMemGiB(24, 2000)).toBe(1024);
  });

  it('weights tokens and decays balances', () => {
    expect(tokenCredit({ prompt_tokens: 4000, completion_tokens: 1000 })).toBeCloseTo(2, 6);
    expect(decayed(100, CREDIT_RULES.halfLifeMs)).toBeCloseTo(50, 6);
  });

  it('earns mainly for finished tokens, weighted by the speed the DO measured (0.5x .. 1.5x)', () => {
    const u = { prompt_tokens: 4000, completion_tokens: 1000 };
    expect(speedFactor(undefined)).toBe(1);
    expect(speedFactor(CREDIT_RULES.refTps)).toBe(1);
    expect(speedFactor(5)).toBe(0.5);
    expect(speedFactor(30)).toBeCloseTo(1.5, 9);
    expect(speedFactor(10_000)).toBe(1.5);
    expect(speedFactor(Number.NaN)).toBe(1);
    expect(workerEarn(u, 10)).toBeCloseTo(1, 9);
    expect(workerEarn(u, 40)).toBeCloseTo(3, 9);
    // a busy hour at 20 tok/s (72k tokens) is worth over 30x an idle hour of the time bonus (~1.9 credits)
    const idleHour = 60 * CREDIT_RULES.timeMemCapGiB * CREDIT_RULES.perGiBMinute;
    expect(workerEarn({ prompt_tokens: 0, completion_tokens: 72_000 }, 20)).toBeGreaterThan(30 * idleHour);
  });

  it('measures generation speed from relayed output, never from the worker report', () => {
    expect(measuredTps(100, 0, 10_000)).toBe(10);
    // one frame: span 0 counts as 1 s
    expect(measuredTps(1000, 5_000, 5_000)).toBe(1000);
    // a short answer inside a second is not judged
    expect(measuredTps(3, 0, 200)).toBeUndefined();
    expect(measuredTps(0, 0, 5_000)).toBeUndefined();
    expect(measuredTps(10, undefined, 5_000)).toBeUndefined();
  });

  it('applies operations (time once per account, spend floors at 0)', () => {
    let a = applyCredit(undefined, { op: 'earn', amount: 5 }, 0);
    expect(a!.b).toBe(5);
    a = applyCredit(a, { op: 'time', memGiB: 100, from: 0 }, 30_000);
    expect(a!.b).toBeCloseTo(5.016, 3); // 7-day half-life decay over 30 s is ~0.0002
    // a second worker of the same account reporting the same span earns nothing more
    a = applyCredit(a, { op: 'time', memGiB: 100, from: 0 }, 30_000);
    expect(a!.b).toBeCloseTo(5.016, 3);
    a = applyCredit(a, { op: 'spend', amount: 99 }, 30_000);
    expect(a!.b).toBe(0);
    expect(applyCredit(undefined, { op: 'spend', amount: 1 }, 0)).toBeUndefined();
    expect(balanceOf(undefined, 0)).toBe(0);
    expect(creditInfo(0.5).priority).toBe(false);
    expect(creditInfo(CREDIT_RULES.minPriority).priority).toBe(true);
  });

  it('hashes tokens', async () => {
    expect(await sha256Hex('abc')).toBe('ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');
  });
});

describe('scheduler', () => {
  const job = (id: string, lane: 'priority' | 'free', at = 0) => ({ id, lane, enqueuedAt: at });

  it('serves the priority lane first, FIFO within a lane', () => {
    const s = new Scheduler();
    s.enqueue(job('f1', 'free'));
    s.enqueue(job('p1', 'priority'));
    s.enqueue(job('f2', 'free'));
    s.enqueue(job('p2', 'priority'));
    expect([...s.positions()]).toEqual([['p1', 1], ['p2', 2], ['f1', 3], ['f2', 4]]);
    expect([1, 2, 3, 4].map(() => s.next(0)!.id)).toEqual(['p1', 'p2', 'f1', 'f2']);
    expect(s.next(0)).toBeUndefined();
  });

  it('does not starve the free lane', () => {
    const s = new Scheduler({ burst: 2, freeMaxWaitMs: 1000 });
    s.enqueue(job('f', 'free', 0));
    for (let i = 0; i < 5; i++) s.enqueue(job(`p${i}`, 'priority', 0));
    const order = [1, 2, 3, 4].map(() => s.next(5000)!.id);
    expect(order).toEqual(['p0', 'p1', 'f', 'p2']);
  });

  it('requeues at the head, skips jobs that fit no worker, expires', () => {
    const s = new Scheduler();
    s.enqueue(job('a', 'free'));
    s.requeueFront(job('r', 'free'));
    expect(s.next(0, (j) => j.id !== 'r')!.id).toBe('a');
    expect(s.next(0)!.id).toBe('r');
    s.enqueue(job('old', 'priority', 0));
    s.enqueue(job('new', 'priority', 900));
    expect(s.expire(1000, 500).map((j) => j.id)).toEqual(['old']);
    expect(s.remove('new')!.id).toBe('new');
    expect(s.size).toBe(0);
  });

  it('token bucket', () => {
    let b = { level: 2, ok: true };
    b = takeToken(b.level, 0, 0, 2, 1);
    b = takeToken(b.level, 0, 0, 2, 1);
    expect(b).toEqual({ level: 0, ok: true });
    expect(takeToken(0, 0, 1000, 2, 1).ok).toBe(false);
    expect(takeToken(0, 0, 60_000, 2, 1).ok).toBe(true);
  });
});

describe('link codes', () => {
  it('are 8 symbols of the alphabet, normalised from user input', () => {
    for (let i = 0; i < 200; i++) {
      const c = newLinkCode();
      expect(c).toHaveLength(8);
      for (const ch of c) expect(LINK_ALPHABET).toContain(ch);
    }
    expect(formatLinkCode('ABCDEFGH')).toBe('ABCD-EFGH');
    expect(normalizeLinkCode(' abcd-efgh ')).toBe('ABCDEFGH');
    expect(normalizeLinkCode('ABCD-EFG0')).toBeNull(); // 0 is not in the alphabet
    expect(normalizeLinkCode('ABC')).toBeNull();
    expect(linkCodeFromHash('#link=ABCD-EFGH')).toBe('ABCDEFGH');
    expect(linkCodeFromHash('#x=1&link=abcd-efgh')).toBe('ABCDEFGH');
    expect(linkCodeFromHash('#other')).toBeNull();
  });
});
