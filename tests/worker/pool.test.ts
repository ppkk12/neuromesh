/**
 * PoolDO against local workerd (`wrangler dev`): registration, WSS streaming relay, priority scheduling, credits,
 * one-time link codes, requeue on worker loss / heartbeat timeout, cancel, free-lane rate limit, zero-log.
 * Run: npm run test:worker
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { PoolError } from '../../src/pool/client.js';
import { CREDIT_RULES, tokenCredit } from '../../src/pool/credits.js';
import { BASE, FakeWorker, client, credit, dump, grant, hasWorkerd, rawBalance, reset, sleep, stats, token, until, workerdLog } from '../helpers/pool.js';

const d = hasWorkerd ? describe : describe.skip;
const open: { close(): void }[] = [];
const track = <T extends { close(): void }>(x: T): T => (open.push(x), x);
const user = (content: string) => [{ role: 'user' as const, content }];

d('PoolDO (workerd)', () => {
  beforeEach(async () => {
    await reset();
  });
  afterEach(async () => {
    for (const x of open.splice(0)) x.close();
    await until(async () => (await stats()).workers === 0, 'workers gone');
  });

  it('serves the UI and reports an empty pool', async () => {
    const html = await (await fetch(`${BASE}/`)).text();
    expect(html).toContain('DeepSeek V4.1 Flash 1214');
    expect((await fetch(`${BASE}/neuromesh-worker.mjs`)).status).toBe(200);
    const s = await stats();
    expect(s).toMatchObject({ workers: 0, slots: 0, queue: { priority: 0, free: 0 } });
    expect((await fetch(`${BASE}/api/credit`)).status).toBe(401);
  });

  it('refuses a worker of another model', async () => {
    const w = track(new FakeWorker(token(), { model: 'Qwen3-8B-Q4_K_M.gguf' }));
    await expect(w.connect()).rejects.toThrow(/wrong_model/);
    // the previous snapshot: the pool says 1214, so 1017 may not answer
    const old = track(new FakeWorker(token(), { model: 'DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf' }));
    await expect(old.connect()).rejects.toThrow(/wrong_model/);
  });

  it('streams tokens client -> DO -> worker -> DO -> client without revealing ids or tokens', async () => {
    const w = track(new FakeWorker());
    await w.connect();
    expect((await stats()).workers).toBe(1);
    expect((await stats()).memGiB).toBe(100);
    const ctok = token();
    const c = track(client(ctok));
    const seen: string[] = [];
    const job = c.chat(user('こんにちは'), { max_tokens: 64, temperature: 0.5, reasoning: true }, { onDelta: (cc, rr) => seen.push(cc || `r:${rr}`) });
    const j = await w.nextJob();
    expect(j.messages).toEqual(user('こんにちは'));
    expect(j.params).toMatchObject({ max_tokens: 64, temperature: 0.5, reasoning: true });
    expect(j.id).not.toBe(job.id); // the worker sees a server job id, never the client's
    expect(JSON.stringify(j)).not.toContain(ctok);
    w.delta(j.id, '', '思考');
    w.delta(j.id, 'こん');
    w.delta(j.id, 'にちは');
    w.done(j.id, { prompt_tokens: 12, completion_tokens: 2 });
    const r = await job.done;
    expect(seen).toEqual(['r:思考', 'こん', 'にちは']);
    expect(r.finish).toBe('stop');
    expect(r.usage.completion_tokens).toBe(2);
    expect(r.charged).toBe(0); // free lane
  });

  it('caps the usage a worker reports by what the DO relayed', async () => {
    const w = track(new FakeWorker());
    await w.connect();
    const c = track(client());
    const job = c.chat(user('hi'), { max_tokens: 64 });
    const j = await w.nextJob();
    w.delta(j.id, 'ok');
    w.done(j.id, { prompt_tokens: 1_000_000, completion_tokens: 1_000_000 });
    const r = await job.done;
    expect(r.usage.completion_tokens).toBeLessThan(20);
    expect(r.usage.prompt_tokens).toBeLessThan(200);
  });

  it('serves the priority lane before the free lane, and reports queue positions', async () => {
    const w = track(new FakeWorker());
    await w.connect();
    const busy = track(client());
    const a = busy.chat(user('A'), {});
    const ja = await w.nextJob(1);
    const free = track(client());
    const fpos: number[] = [];
    const f = free.chat(user('F'), {}, { onQueued: (lane, pos) => fpos.push(pos) });
    await until(() => fpos.length > 0, 'free queued');
    const ptok = token();
    await grant(ptok, 50);
    const pri = track(client(ptok));
    let plane = '';
    const p = pri.chat(user('P'), {}, { onQueued: (lane) => (plane = lane) });
    await until(() => plane, 'priority queued');
    expect(plane).toBe('priority');
    await until(() => fpos[fpos.length - 1] === 2, 'free moved to #2');
    expect((await stats()).queue).toEqual({ priority: 1, free: 1 });
    w.done(ja.id);
    await a.done;
    const j2 = await w.nextJob(2);
    expect(j2.messages[0]!.content).toBe('P');
    w.delta(j2.id, 'x'.repeat(300));
    w.done(j2.id, { prompt_tokens: 100, completion_tokens: 100 });
    const pr = await p.done;
    expect(pr.charged).toBeGreaterThan(0);
    expect(pr.credit.balance).toBeLessThan(50);
    const j3 = await w.nextJob(3);
    expect(j3.messages[0]!.content).toBe('F');
    w.done(j3.id);
    await f.done;
  });

  it('credits a worker mainly for tokens (x its measured speed) plus a small capped time bonus', async () => {
    const w = track(new FakeWorker());
    await w.connect({ heartbeat: false });
    await sleep(1500);
    w.heartbeat();
    await until(() => w.credit > 0, 'time credit');
    // availability bonus: 100 GiB declared, counted as 64 GiB x 0.0005 credit/GiB-min x ~1.5 s (shown rounded)
    expect(w.credit).toBeGreaterThan(0);
    expect(w.credit).toBeLessThan(0.002);
    const before = await rawBalance(w.tok);
    const c = track(client());
    const job = c.chat(user('hi'), {});
    const j = await w.nextJob();
    w.delta(j.id, 'a'.repeat(3000));
    w.done(j.id, { prompt_tokens: 400, completion_tokens: 1000 });
    const res = await job.done;
    // 1000 completion + prompt x 0.25 (the reported 400 capped at 2 x estimate + 64); dumped in one frame, so the
    // measured speed is >= 1000 tok/s and the factor clamps at 1.5x
    expect(res.usage.completion_tokens).toBe(1000);
    expect((await rawBalance(w.tok)) - before).toBeCloseTo(tokenCredit(res.usage) * CREDIT_RULES.speedFactor[1], 6);
  });

  it('a crawling worker earns half the token formula (speed measured by the DO, not reported)', async () => {
    const w = track(new FakeWorker());
    await w.connect({ heartbeat: false });
    const before = await rawBalance(w.tok);
    const c = track(client());
    const job = c.chat(user('hi'), {});
    const j = await w.nextJob();
    for (let i = 0; i < 9; i++) {
      w.delta(j.id, 'word ');
      await sleep(250);
    }
    // ~9 tokens over ~2 s: 4.5 tok/s, far below the 20 tok/s reference -> 0.5x
    w.done(j.id, { prompt_tokens: 10, completion_tokens: 9 });
    const res = await job.done;
    expect((await rawBalance(w.tok)) - before).toBeCloseTo(tokenCredit(res.usage) * CREDIT_RULES.speedFactor[0], 6);
  });

  it('does not credit a worker for its own account', async () => {
    const tok = token();
    const w = track(new FakeWorker(tok));
    await w.connect({ heartbeat: false });
    const c = track(client(tok));
    const job = c.chat(user('hi'), {});
    const j = await w.nextJob();
    w.delta(j.id, 'a'.repeat(3000));
    w.done(j.id, { prompt_tokens: 10, completion_tokens: 1000 });
    await job.done;
    expect((await credit(tok)).balance).toBeLessThan(0.05);
  });

  it('PC <-> phone: a one-time link code shares the account (expires, single use)', async () => {
    const pc = token();
    await grant(pc, 42);
    const r = await fetch(`${BASE}/api/link`, { method: 'POST', headers: { authorization: `Bearer ${pc}` } });
    const { code, ttlMs } = (await r.json()) as { code: string; ttlMs: number };
    expect(code).toMatch(/^[2-9A-HJKMNP-Z]{4}-[2-9A-HJKMNP-Z]{4}$/);
    expect(ttlMs).toBe(4000);
    const phone = token();
    await grant(phone, 3);
    const red = (tok: string, c: string) => fetch(`${BASE}/api/link/redeem`, { method: 'POST', headers: { authorization: `Bearer ${tok}` }, body: JSON.stringify({ code: c }) });
    const ok = await red(phone, code.toLowerCase());
    expect(ok.status).toBe(200);
    // the phone's own balance moved into the shared account
    expect((await credit(phone)).balance).toBeCloseTo(45, 1);
    expect((await credit(pc)).balance).toBeCloseTo(45, 1);
    expect((await credit(phone)).linked).toBe(true);
    // single use
    expect((await red(token(), code)).status).toBe(404);
    // the phone spends the PC's credits in the priority lane
    const w = track(new FakeWorker());
    await w.connect();
    const c = track(client(phone));
    let lane = '';
    const job = c.chat(user('夜にスマホから'), {}, { onQueued: (l) => (lane = l) });
    const j = await w.nextJob();
    w.delta(j.id, 'x'.repeat(600));
    w.done(j.id, { prompt_tokens: 0, completion_tokens: 1000 });
    const res = await job.done;
    expect(res.charged).toBeGreaterThan(0);
    expect((await credit(pc)).balance).toBeCloseTo(45 - res.charged, 1);
    void lane;
    // expiry
    const r2 = await fetch(`${BASE}/api/link`, { method: 'POST', headers: { authorization: `Bearer ${pc}` } });
    const c2 = ((await r2.json()) as { code: string }).code;
    await sleep(4300);
    expect((await red(token(), c2)).status).toBe(404);
    // unlink gives the phone a fresh account
    await fetch(`${BASE}/api/link/unlink`, { method: 'POST', headers: { authorization: `Bearer ${phone}` } });
    expect((await credit(phone)).balance).toBe(0);
  });

  it('requeues a running job when its worker disconnects and resumes from the streamed text', async () => {
    const w1 = track(new FakeWorker());
    await w1.connect();
    const c = track(client());
    let text = '';
    const requeues: boolean[] = [];
    const job = c.chat(user('長い話'), { max_tokens: 200 }, { onDelta: (cc) => (text += cc), onRequeued: (r) => requeues.push(r) });
    const j1 = await w1.nextJob();
    w1.delta(j1.id, '前半');
    await until(() => text === '前半', 'first part');
    w1.close();
    await until(() => requeues.length === 1, 'requeued');
    expect(requeues[0]).toBe(false); // keep what was shown
    const w2 = track(new FakeWorker());
    await w2.connect();
    const j2 = await w2.nextJob();
    expect(j2.continue).toBe(true);
    expect(j2.messages[j2.messages.length - 1]).toEqual({ role: 'assistant', content: '前半' });
    w2.delta(j2.id, '後半');
    w2.done(j2.id);
    await job.done;
    expect(text).toBe('前半後半');
  });

  it('drops a worker that stops heartbeating and requeues its job from scratch', async () => {
    const w1 = track(new FakeWorker());
    await w1.connect({ heartbeat: false });
    const c = track(client());
    const requeues: boolean[] = [];
    const job = c.chat(user('hb'), {}, { onRequeued: (r) => requeues.push(r) });
    await w1.nextJob();
    await until(() => w1.closed, 'heartbeat timeout close', 12_000);
    await until(() => requeues.length === 1, 'requeued');
    expect(requeues[0]).toBe(true); // nothing streamed: restart
    const w2 = track(new FakeWorker());
    await w2.connect();
    const j2 = await w2.nextJob();
    expect(j2.continue).toBe(false);
    w2.delta(j2.id, 'ok');
    w2.done(j2.id);
    expect((await job.done).finish).toBe('stop');
  });

  it('cancels queued and running jobs, and cancels on client disconnect', async () => {
    const w = track(new FakeWorker());
    await w.connect();
    const c = track(client());
    const run = c.chat(user('run'), {});
    const j = await w.nextJob();
    w.delta(j.id, 'partial');
    await sleep(100);
    run.cancel();
    expect((await run.done).finish).toBe('cancelled');
    await until(() => w.cancels.includes(j.id), 'worker got cancel');
    // a queued job (the only slot is busy) is removed from the queue
    const busy = c.chat(user('busy'), {});
    const jb = await w.nextJob();
    const c3 = track(client());
    const queued = c3.chat(user('queued'), {});
    await until(async () => (await stats()).queue.free === 1, 'queued');
    queued.cancel();
    expect((await queued.done).finish).toBe('cancelled');
    expect((await stats()).queue.free).toBe(0);
    w.done(jb.id);
    await busy.done;
    // a client that goes away cancels its job at the worker
    const c2 = client();
    const run2 = c2.chat(user('bye'), {});
    run2.done.catch(() => {});
    const j2 = await w.nextJob();
    c2.close();
    await until(() => w.cancels.includes(j2.id), 'cancel after client close');
  });

  it('rate-limits the free lane per account and allows one free job at a time', async () => {
    const w = track(new FakeWorker());
    await w.connect();
    const c = track(client());
    const first = c.chat(user('1'), {});
    await w.nextJob(1);
    await expect(c.chat(user('2'), {}).done).rejects.toMatchObject({ code: 'too_many_jobs' });
    w.done(w.jobs[0]!.id);
    await first.done;
    for (let i = 2; i <= 3; i++) {
      const x = c.chat(user(String(i)), {});
      const jj = await w.nextJob(i);
      w.done(jj.id);
      await x.done;
    }
    const e = await c.chat(user('4'), {}).done.catch((x: unknown) => x);
    expect(e).toBeInstanceOf(PoolError);
    expect((e as PoolError).code).toBe('rate_limited');
  });

  it('rejects prompts larger than every online worker context', async () => {
    const w = track(new FakeWorker(token(), { ctx: 1024 }));
    await w.connect();
    const c = track(client());
    await expect(c.chat(user('長'.repeat(5000)), {}).done).rejects.toMatchObject({ code: 'too_long' });
  });

  it('queues while no worker is online and runs once one joins', async () => {
    const c = track(client());
    const pos: number[] = [];
    let workers = -1;
    const job = c.chat(user('wait'), {}, { onQueued: (_l, p, n) => { pos.push(p); workers = n; } });
    await until(() => pos.length, 'queued');
    expect(workers).toBe(0);
    const w = track(new FakeWorker());
    await w.connect();
    const j = await w.nextJob();
    w.done(j.id);
    expect((await job.done).finish).toBe('stop');
  });

  it('zero-log: no prompt, output or token in storage, socket attachments or the runtime log', async () => {
    const secret = `ZL-PROMPT-${token().slice(0, 12)}`;
    const out = `ZL-OUTPUT-${token().slice(0, 12)}`;
    const wtok = token();
    const ctok = token();
    await grant(ctok, 10);
    const w = track(new FakeWorker(wtok));
    await w.connect();
    const c = track(client(ctok));
    const job = c.chat([{ role: 'system', content: secret }, ...user(secret)], {});
    const j = await w.nextJob();
    w.delta(j.id, out);
    // while running: still nothing persisted
    const mid = await dump();
    w.done(j.id);
    await job.done;
    await fetch(`${BASE}/api/link`, { method: 'POST', headers: { authorization: `Bearer ${ctok}` } });
    const all = mid + (await dump());
    for (const s of [secret, out, wtok, ctok]) expect(all).not.toContain(s);
    expect(all).toContain('"a:'); // balances are stored (by token hash)
    await sleep(300);
    const log = workerdLog();
    expect(log.length).toBeGreaterThan(0);
    for (const s of [secret, out, wtok, ctok]) expect(log).not.toContain(s);
  });

  it('rejects a bad token in hello', async () => {
    const c = track(client('short'));
    await expect(c.connect()).rejects.toMatchObject({ code: 'bad_token' });
  });

  it('limits link-code brute force per address', async () => {
    const tok = token();
    const codes: number[] = [];
    for (let i = 0; i < 7; i++) {
      const r = await fetch(`${BASE}/api/link/redeem`, { method: 'POST', headers: { authorization: `Bearer ${tok}` }, body: JSON.stringify({ code: 'ABCD-EFGH' }) });
      codes.push(r.status);
    }
    expect(codes.slice(0, 5).every((s) => s === 404)).toBe(true);
    expect(codes[6]).toBe(429);
  });
});
