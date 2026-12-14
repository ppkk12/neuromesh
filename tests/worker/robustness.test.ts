/**
 * PoolDO robustness against local workerd: the connection probe of new workers, flow control towards slow clients
 * (window, hold-back, cut-off), and the pool client's acknowledgements keeping a long stream intact.
 * Test settings (tests/run-workerd.mjs): PROBE_TIMEOUT_MS 3000, FLOW_WINDOW_BYTES 4096, FLOW_STALL_MS 1500.
 * Run: npm run test:worker
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { PROBE_PREFIX } from '../../src/pool/constants.js';
import { tokenCredit } from '../../src/pool/credits.js';
import { poolWsUrl } from '../../src/pool/client.js';
import { BASE, FakeWorker, client, hasWorkerd, rawBalance, reset, sleep, stats, token, until } from '../helpers/pool.js';

const d = hasWorkerd ? describe : describe.skip;
const open: { close(): void }[] = [];
const track = <T extends { close(): void }>(x: T): T => (open.push(x), x);
const user = (content: string) => [{ role: 'user' as const, content }];

type Msg = { t: string; id?: string; c?: string; code?: string; ackBytes?: number };
/** a client speaking the wire protocol directly (to control acknowledgements) */
async function rawClient(flow: boolean) {
  const ws = new WebSocket(poolWsUrl(BASE, 'client'));
  const msgs: Msg[] = [];
  await new Promise<void>((r, j) => {
    ws.onopen = () => r();
    ws.onerror = () => j(new Error('ws error'));
  });
  ws.onmessage = (ev) => msgs.push(JSON.parse(String(ev.data)) as Msg);
  const send = (m: unknown) => ws.send(JSON.stringify(m));
  send({ t: 'hello', token: token(), flow });
  const ready = await until(() => msgs.find((m) => m.t === 'ready'), 'ready');
  return { ws, msgs, send, ready, close: () => ws.close(), deltas: (id: string) => msgs.filter((m) => m.t === 'delta' && m.id === id) };
}

d('PoolDO robustness (workerd)', () => {
  beforeEach(async () => {
    await reset();
  });
  afterEach(async () => {
    for (const x of open.splice(0)) x.close();
    await until(async () => { const s = await stats(); return s.workers === 0 && s.connecting === 0; }, 'workers gone');
  });

  it('probes a new worker with a 2-token job before giving it user jobs', async () => {
    const w = track(new FakeWorker());
    const c = track(client());
    const job = c.chat(user('hi'), {});
    await sleep(200);
    await w.connect();
    expect(w.probes).toHaveLength(1);
    expect(w.probes[0]!.id.startsWith(PROBE_PREFIX)).toBe(true);
    expect(w.probes[0]!.params).toMatchObject({ max_tokens: 2, reasoning: false });
    expect(w.msgs.findIndex((m) => m.t === 'active')).toBeLessThan(w.msgs.findIndex((m) => m.t === 'job' && !m.id.startsWith(PROBE_PREFIX)));
    const j = await w.nextJob();
    expect(j.messages[0]!.content).toBe('hi');
    w.delta(j.id, 'ok');
    w.done(j.id);
    const res = await job.done;
    // the probe itself earns nothing: the worker's balance is exactly what the user job paid (a short answer is
    // too short to judge its speed: factor 1)
    expect(await rawBalance(w.tok)).toBeCloseTo(tokenCredit(res.usage), 6);
  });

  it('keeps a worker that ignores the probe out of the pool and disconnects it after the deadline', async () => {
    const w = track(new FakeWorker());
    await w.connect({ probe: 'ignore' });
    expect(await stats()).toMatchObject({ workers: 0, connecting: 1 });
    const c = track(client());
    const job = c.chat(user('hi'), {});
    await until(() => w.closed, 'probe timeout', 8000);
    expect(w.closeCode).toBe(1011);
    expect(w.msgs.some((m) => m.t === 'error' && m.code === 'probe_failed')).toBe(true);
    expect(w.jobs).toHaveLength(0);
    // the request is still queued for a healthy worker
    const good = track(new FakeWorker());
    await good.connect();
    const j = await good.nextJob();
    good.done(j.id);
    await job.done;
  });

  it('disconnects a worker whose probe answer is empty', async () => {
    const w = track(new FakeWorker());
    await w.connect({ probe: 'empty' });
    await until(() => w.closed, 'closed');
    expect(w.msgs.some((m) => m.t === 'error' && m.code === 'probe_failed')).toBe(true);
  });

  it('holds output back for a client that stops acknowledging, then cuts the job off after the deadline (worker still paid)', async () => {
    const w = track(new FakeWorker());
    await w.connect();
    const rc = track(await rawClient(true));
    expect(rc.ready.ackBytes).toBe(1024);
    rc.send({ t: 'chat', id: 'j1', messages: user('stream please') });
    const j = await w.nextJob();
    const chunk = 'x'.repeat(2000);
    for (let i = 0; i < 3; i++) w.delta(j.id, chunk);
    await until(() => rc.deltas('j1').length >= 2, 'window filled');
    await sleep(300);
    // 4096-byte window: the third 2000-byte delta waits
    expect(rc.deltas('j1')).toHaveLength(2);
    rc.send({ t: 'ack', id: 'j1', n: 4000 });
    await until(() => rc.deltas('j1').length === 3, 'held-back output after the ack');
    // stops reading: the window fills again and output waits; nothing is acknowledged for 1.5 s -> cut off
    const t0 = Date.now();
    for (let i = 0; i < 3; i++) w.delta(j.id, chunk);
    const e = await until(() => rc.msgs.find((m) => m.t === 'error' && m.id === 'j1'), 'slow_client');
    expect(e.code).toBe('slow_client');
    expect(Date.now() - t0).toBeGreaterThan(1000);
    expect(rc.deltas('j1')).toHaveLength(4);
    await until(() => w.cancels.includes(j.id), 'worker told to stop');
    expect(await rawBalance(w.tok)).toBeGreaterThan(0);
    expect((await stats()).running).toBe(0);
  });

  it('a client without flow control (older version) still gets everything at once', async () => {
    const w = track(new FakeWorker());
    await w.connect();
    const rc = track(await rawClient(false));
    expect(rc.ready.ackBytes).toBeUndefined();
    rc.send({ t: 'chat', id: 'j1', messages: user('x') });
    const j = await w.nextJob();
    for (let i = 0; i < 12; i++) w.delta(j.id, 'y'.repeat(2000));
    w.done(j.id);
    await until(() => rc.msgs.some((m) => m.t === 'done'), 'done');
    expect(rc.deltas('j1').map((m) => m.c).join('')).toHaveLength(24_000);
  });

  it('the pool client acknowledges as it reads: a long stream arrives intact and in order', async () => {
    const w = track(new FakeWorker());
    await w.connect();
    const c = track(client());
    let text = '';
    const job = c.chat(user('long'), {}, { onDelta: (x) => (text += x) });
    const j = await w.nextJob();
    let want = '';
    for (let i = 0; i < 60; i++) {
      const part = `${String(i).padStart(3, '0')}${'z'.repeat(1500)}`;
      want += part;
      w.delta(j.id, part);
    }
    w.done(j.id, { prompt_tokens: 5, completion_tokens: 30_000 });
    await job.done;
    expect(text).toBe(want);
  });
});
