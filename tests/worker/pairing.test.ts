/**
 * Device pairing on local workerd: launcher start -> browser approve -> launcher picks up a NEW token of the browser's
 * account (no token copied anywhere), single pickup, wrong secret, expiry, brute-force limit, merge of the launcher's
 * own earlier balance, label sanitising, storage holding no raw token or secret. Also the installers and the
 * launcher download route served by the Worker.
 * Run: npm run test:worker
 */
import { beforeEach, describe, expect, it } from 'vitest';
import { BASE, credit, dump, grant, hasWorkerd, reset, sleep, token, workerdLog } from '../helpers/pool.js';

const d = hasWorkerd ? describe : describe.skip;
const post = (p: string, body: unknown, tok?: string) =>
  fetch(`${BASE}${p}`, { method: 'POST', headers: { 'content-type': 'application/json', ...(tok ? { authorization: `Bearer ${tok}` } : {}) }, body: JSON.stringify(body) });

interface Start { code: string; secret: string; expiresAt: number; ttlMs: number }

d('device pairing (workerd)', () => {
  beforeEach(async () => {
    await reset();
  });

  it('start -> info -> pending -> approve -> the launcher receives a token of the browser account (once)', async () => {
    const browser = token();
    await grant(browser, 7);
    const s = (await (await post('/api/pair/start', { device: 'Windows · RTX 4090 24 GB · RAM 192 GB' })).json()) as Start;
    expect(s.code).toMatch(/^[2-9A-HJKMNP-Z]{4}-[2-9A-HJKMNP-Z]{4}$/);
    expect(s.secret.length).toBeGreaterThanOrEqual(32);
    expect(s.ttlMs).toBe(4000);

    const info = (await (await fetch(`${BASE}/api/pair/info?code=${s.code}`)).json()) as { device: string; approved: boolean };
    expect(info).toMatchObject({ device: 'Windows · RTX 4090 24 GB · RAM 192 GB', approved: false });
    expect(((await (await post('/api/pair/poll', { code: s.code, secret: s.secret })).json()) as { status: string }).status).toBe('pending');

    // approving needs the browser's token
    expect((await post('/api/pair/approve', { code: s.code })).status).toBe(401);
    const ap = await post('/api/pair/approve', { code: s.code.replace('-', '').toLowerCase() }, browser);
    expect(ap.status).toBe(200);
    expect(((await ap.json()) as { device: string }).device).toContain('RTX 4090');

    const done = (await (await post('/api/pair/poll', { code: s.code, secret: s.secret })).json()) as { status: string; token: string; balance: number };
    expect(done.status).toBe('approved');
    expect(done.token).not.toBe(browser);
    expect(done.balance).toBeCloseTo(7, 1);
    // the launcher's new token spends and earns on the browser's account
    expect(await credit(done.token)).toMatchObject({ linked: true });
    expect((await credit(done.token)).balance).toBeCloseTo(7, 1);
    await grant(done.token, 2);
    expect((await credit(browser)).balance).toBeCloseTo(9, 1);

    // picked up once: the pairing is gone
    expect((await post('/api/pair/poll', { code: s.code, secret: s.secret })).status).toBe(404);
    expect((await fetch(`${BASE}/api/pair/info?code=${s.code}`)).status).toBe(404);

    // nothing secret is stored or logged: no raw token, no poll secret
    const all = await dump();
    for (const x of [browser, done.token, s.secret]) expect(all).not.toContain(x);
    await sleep(200);
    const log = workerdLog();
    for (const x of [browser, done.token, s.secret]) expect(log).not.toContain(x);
  });

  it('a wrong secret never gets the token; another account cannot re-approve', async () => {
    const s = (await (await post('/api/pair/start', { device: 'PC' })).json()) as Start;
    const a = token();
    expect((await post('/api/pair/approve', { code: s.code }, a)).status).toBe(200);
    expect((await post('/api/pair/approve', { code: s.code }, token())).status).toBe(409);
    expect((await post('/api/pair/poll', { code: s.code, secret: 'x'.repeat(43) })).status).toBe(404);
    expect((await post('/api/pair/poll', { code: s.code })).status).toBe(404);
    const ok = (await (await post('/api/pair/poll', { code: s.code, secret: s.secret })).json()) as { status: string };
    expect(ok.status).toBe('approved');
  });

  it("the launcher's own earlier balance joins the browser account", async () => {
    const browser = token();
    const launcherOld = token();
    await grant(browser, 4);
    await grant(launcherOld, 3);
    const s = (await (await post('/api/pair/start', {})).json()) as Start;
    await post('/api/pair/approve', { code: s.code }, browser);
    const r = (await (await post('/api/pair/poll', { code: s.code, secret: s.secret, token: launcherOld })).json()) as { balance: number };
    expect(r.balance).toBeCloseTo(7, 1);
    expect((await credit(browser)).balance).toBeCloseTo(7, 1);
    expect(await credit(launcherOld)).toMatchObject({ linked: true });
  });

  it('expires after the TTL; the device label is sanitised', async () => {
    const s = (await (await post('/api/pair/start', { device: '<img src=x onerror=alert(1)>\u0007PC'.padEnd(200, 'x') })).json()) as Start;
    const info = (await (await fetch(`${BASE}/api/pair/info?code=${s.code}`)).json()) as { device: string };
    expect(info.device).not.toMatch(/[<>\u0007]/);
    expect(info.device.length).toBeLessThanOrEqual(80);
    await sleep(4300);
    expect((await fetch(`${BASE}/api/pair/info?code=${s.code}`)).status).toBe(404);
    expect((await post('/api/pair/approve', { code: s.code }, token())).status).toBe(404);
    expect((await post('/api/pair/poll', { code: s.code, secret: s.secret })).status).toBe(404);
  });

  it('an approval just before expiry still reaches the launcher after the code would have expired', async () => {
    const browser = token();
    const s = (await (await post('/api/pair/start', { device: 'PC' })).json()) as Start;
    await sleep(3000);
    expect((await post('/api/pair/approve', { code: s.code }, browser)).status).toBe(200);
    await sleep(2000); // past the 4 s TTL, the launcher's next poll
    const done = (await (await post('/api/pair/poll', { code: s.code, secret: s.secret })).json()) as { status: string; token: string };
    expect(done.status).toBe('approved');
    expect(await credit(done.token)).toMatchObject({ linked: true });
    // the token is handed out only once
    expect((await post('/api/pair/poll', { code: s.code, secret: s.secret })).status).toBe(404);
  });

  it('limits approval brute force per address', async () => {
    const tok = token();
    const codes: number[] = [];
    for (let i = 0; i < 7; i++) codes.push((await post('/api/pair/approve', { code: 'ABCD-EFGH' }, tok)).status);
    expect(codes.slice(0, 5).every((c) => c === 404)).toBe(true);
    expect(codes[6]).toBe(429);
  });

  it('serves the installers with this origin filled in, and a clean page when no launcher release exists', async () => {
    const ps = await fetch(`${BASE}/install.ps1`);
    expect(ps.status).toBe(200);
    const pst = await ps.text();
    expect(pst).toContain(`$Origin = '${BASE}'`);
    expect(pst).not.toContain('__NEUROMESH_ORIGIN__');
    const sh = await (await fetch(`${BASE}/install.sh`)).text();
    expect(sh.startsWith('#!/bin/sh\n')).toBe(true);
    expect(sh).not.toContain('\r');
    expect(sh).toContain(`ORIGIN='${BASE}'`);
    const dl = await fetch(`${BASE}/download/neuromesh-win-x64.exe`, { redirect: 'manual' });
    expect(dl.status).toBe(404);
    expect(await dl.text()).toContain('1 行コピペ');
    expect((await fetch(`${BASE}/download/evil.exe`, { redirect: 'manual' })).status).toBe(200); // SPA fallback, not a redirect
  });
});
