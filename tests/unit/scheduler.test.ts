/**
 * FairScheduler (FCFS with a weighted head start) and ContributionLedger: FIFO per flow, one job at a
 * time, contributors first, bounded waiting for everyone else (no starvation), ledger credit/weight.
 * A virtual clock makes the timing cases deterministic.
 */
import { describe, expect, it } from 'vitest';
import { FairScheduler } from '../../src/node/scheduler.js';
import { ContributionLedger, CREDIT_UNIT, MAX_WEIGHT } from '../../src/node/ledger.js';

const tick = () => new Promise((r) => setTimeout(r, 0));

describe('FairScheduler', () => {
  it('runs one job at a time and keeps each flow FIFO', async () => {
    let clock = 0;
    const s = new FairScheduler(undefined, undefined, () => clock++);
    const log: string[] = [];
    let running = 0;
    let maxRunning = 0;
    for (let i = 0; i < 5; i++)
      for (const f of ['a', 'b']) {
        s.push(f, 1, async () => {
          running++;
          maxRunning = Math.max(maxRunning, running);
          await tick();
          log.push(`${f}${i}`);
          running--;
        });
      }
    await s.idle();
    expect(maxRunning).toBe(1);
    expect(log.filter((x) => x[0] === 'a')).toEqual(['a0', 'a1', 'a2', 'a3', 'a4']);
    expect(log.filter((x) => x[0] === 'b')).toEqual(['b0', 'b1', 'b2', 'b3', 'b4']);
    // equal weights alternate
    expect(log.slice(0, 4)).toEqual(['a0', 'b0', 'a1', 'b1']);
  });

  it('backlogged flows: the contributor gets most of the node, the other is served once its wait exceeds the head start', async () => {
    const w: Record<string, number> = { heavy: 4, light: 1 };
    let clock = 0;
    // jobs of 10 time units, head start 30 per weight unit -> light waits at most ~90 + one job
    const s = new FairScheduler((f) => w[f], undefined, () => clock, 30);
    const order: string[] = [];
    for (let i = 0; i < 200; i++) for (const f of ['heavy', 'light']) s.push(f, 10, async () => void (order.push(f), (clock += 10)));
    await s.idle();
    const first = order.slice(0, 100);
    const heavy = first.filter((f) => f === 'heavy').length;
    expect(heavy).toBeGreaterThanOrEqual(80);
    expect(heavy).toBeLessThanOrEqual(95);
    // never starved: between two light jobs at most 90/10 + 1 (tie) + 1 (the job running when light queued) heavy jobs
    let run = 0;
    let maxRun = 0;
    for (const f of first) maxRun = Math.max(maxRun, (run = f === 'heavy' ? run + 1 : 0));
    expect(maxRun).toBeLessThanOrEqual(11);
    expect(s.served.get('heavy')).toBe(2000);
    expect(s.decisions.length).toBeGreaterThan(0);
  });

  it('lockstep flows (each sends its next job only after the previous one ran): the contributor is served first', async () => {
    let clock = 0;
    const w: Record<string, number> = { contributor: 4, a: 1, b: 1 };
    const s = new FairScheduler((f) => w[f], undefined, () => clock, 30);
    const served: string[] = [];
    // a job takes 10 time units (and yields, so the other flows' next jobs queue up meanwhile); each flow
    // sends its next job one macrotask after its previous one finished (its network round trip)
    const loop = (f: string, n: number) => {
      if (n === 0) return;
      s.push(f, 10, async () => {
        await new Promise((r) => setTimeout(r, 0));
        clock += 10;
        served.push(f);
        setTimeout(() => loop(f, n - 1), 0);
      });
    };
    for (const f of ['a', 'b', 'contributor']) loop(f, 30);
    for (let i = 0; i < 200 && served.length < 90; i++) await new Promise((r) => setTimeout(r, 1));
    await s.idle();
    const contended = s.decisions.filter((d) => d.waiting.includes('contributor'));
    const wins = contended.filter((d) => d.flow === 'contributor').length;
    expect(contended.length).toBeGreaterThan(10);
    expect(wins / contended.length).toBeGreaterThan(0.75);
    expect(served.filter((f) => f === 'a').length).toBe(30); // everyone finishes
  });

  it('a flow that was idle gets no burst of credit for the idle time: equal weights alternate', async () => {
    let clock = 0;
    const s = new FairScheduler(undefined, undefined, () => clock++);
    const order: string[] = [];
    for (let i = 0; i < 20; i++) s.push('busy', 1, async () => void order.push('busy'));
    await s.idle();
    for (let i = 0; i < 6; i++) for (const f of ['busy', 'late']) s.push(f, 1, async () => void order.push(f));
    await s.idle();
    expect(order.slice(20, 26)).toEqual(['busy', 'late', 'busy', 'late', 'busy', 'late']);
  });

  it('a failing job does not stop the queue', async () => {
    const errors: unknown[] = [];
    const s = new FairScheduler(undefined, (e) => errors.push(e));
    let ran = false;
    s.push('a', 1, async () => {
      throw new Error('boom');
    });
    s.push('a', 1, async () => {
      ran = true;
    });
    await s.idle();
    expect(ran).toBe(true);
    expect(errors.length).toBe(1);
  });
});

describe('ContributionLedger', () => {
  it('credit = work received from the origin’s paired compute node - work already given to that origin; weight in [1, 4]', () => {
    const pairs: Record<string, string> = { originA: 'computeA', originB: 'computeB' };
    const l = new ContributionLedger((o) => pairs[o]);
    expect(l.weight('originA')).toBe(1);
    l.addReceived('computeA', CREDIT_UNIT / 2);
    expect(l.credit('originA')).toBe(CREDIT_UNIT / 2);
    expect(l.weight('originA')).toBeCloseTo(1 + (MAX_WEIGHT - 1) / 2);
    l.addReceived('computeA', 10 * CREDIT_UNIT);
    expect(l.weight('originA')).toBe(MAX_WEIGHT); // bounded
    l.addGiven('originA', 11 * CREDIT_UNIT);
    expect(l.weight('originA')).toBe(1); // paid back
    // an origin cannot claim someone else's compute: credit follows the server-stamped pairing only
    l.addReceived('computeX', 5 * CREDIT_UNIT);
    expect(l.weight('originB')).toBe(1);
    expect(l.totalGiven).toBe(11 * CREDIT_UNIT);
  });
});
