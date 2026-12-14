/**
 * E2E of the launcher (bundled CLI, no arguments but --server/--port/--no-open) against PoolDO on local workerd, in
 * a real browser (Edge / Chrome via playwright-core):
 *   dashboard http://127.0.0.1:<port>/ui -> device pairing approved in the web UI (/?pair=…) -> the launcher gets a
 *   token of that browser account -> smart idle (fake activity file) lends / pauses -> a chat through the
 *   launcher's own OpenAI bridge is served by its worker -> SillyTavern test, Claude Code command, phone QR,
 *   "open chat" link, mode switch saved; the dashboard API refuses other origins / hosts; Contribute page.
 * Run: npm run build && npm run test:e2e
 */
import { type ChildProcess, spawn } from 'node:child_process';
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import http from 'node:http';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { type Browser, chromium } from 'playwright-core';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { BASE, credit, grant, hasWorkerd, stats, token, until } from '../helpers/pool.js';
import { type MockLlama, startMockLlama } from '../helpers/mock-llama.js';

const CLI = path.resolve('dist/cli/neuromesh-worker.mjs');
const d = hasWorkerd && existsSync(CLI) ? describe : describe.skip;

async function browser(): Promise<Browser> {
  for (const channel of ['msedge', 'chrome']) {
    try {
      return await chromium.launch({ channel, headless: true });
    } catch {
      /* next */
    }
  }
  throw new Error('no Edge / Chrome installed for the UI test');
}

/** raw HTTP GET with a chosen Host header (fetch does not allow overriding it) */
function rawGet(port: number, p: string, headers: Record<string, string>): Promise<{ status: number; headers: http.IncomingHttpHeaders }> {
  return new Promise((resolve, reject) => {
    http.get({ host: '127.0.0.1', port, path: p, headers }, (res) => {
      res.resume();
      resolve({ status: res.statusCode ?? 0, headers: res.headers });
    }).on('error', reject);
  });
}

d('E2E: launcher dashboard + device pairing + smart idle', () => {
  let mock: MockLlama;
  let br: Browser;
  let proc: ChildProcess;
  const out: string[] = [];
  const home = mkdtempSync(path.join(tmpdir(), 'nm-home-'));
  const activity = path.join(home, 'activity.json');
  const port = 11800 + Math.floor(Math.random() * 400);
  const ui = `http://127.0.0.1:${port}/ui`;
  const setActivity = (idleSeconds: number, fullscreen = false) => writeFileSync(activity, JSON.stringify({ idleSeconds, fullscreen }));

  beforeAll(async () => {
    await fetch(`${BASE}/api/__test/reset`, { method: 'POST' });
    mock = await startMockLlama({ tokenDelayMs: 5 });
    setActivity(5);
    // an advanced setup: an existing llama-server (the mock), smart idle after 1 minute
    writeFileSync(path.join(home, 'config.json'), JSON.stringify({ mode: 'smart', idleMinutes: 1, llamaUrl: mock.url, enabled: true }));
    proc = spawn(process.execPath, [CLI, '--server', BASE, '--port', String(port), '--no-open'], {
      stdio: ['ignore', 'pipe', 'pipe'],
      env: { ...process.env, NEUROMESH_HOME: home, NEUROMESH_FAKE_ACTIVITY: activity },
    });
    proc.stdout!.on('data', (x) => out.push(String(x)));
    proc.stderr!.on('data', (x) => out.push(String(x)));
    await until(() => out.join('').includes('pairing: approve this PC'), 'launcher up', 30_000);
    br = await browser();
  });
  afterAll(async () => {
    try { proc.kill(); } catch { /* gone */ }
    await br?.close();
    await mock?.close();
    await new Promise((r) => setTimeout(r, 300));
    rmSync(home, { recursive: true, force: true });
  });

  it('pairs with one click in the browser: the launcher receives a token of that account (nothing copied)', async () => {
    const firstToken = readFileSync(path.join(home, 'token'), 'utf8').trim();
    const dash = await br.newPage({ locale: 'ja-JP' });
    await dash.goto(ui);
    await dash.waitForFunction(() => /^[2-9A-Z]{4}-[2-9A-Z]{4}$/.test(document.getElementById('pair-code')!.textContent ?? ''));
    expect(await dash.textContent('#pair-status')).toBe('承認待ち');

    // the user's own browser, with credits on its account
    const ctx = await br.newContext({ locale: 'ja-JP' });
    const page = await ctx.newPage();
    await page.goto(BASE);
    const browserTok = await page.evaluate(() => localStorage.getItem('nm.credit-token')!);
    await grant(browserTok, 7);

    // test codes live 4 s (PAIR_TTL_MS), so take a fresh one with the dashboard's 新しいコード button right before
    // approving; the launcher logs the URL of every code it issues
    const firstCode = (await dash.textContent('#pair-code'))!;
    await dash.click('#pair-new');
    await dash.waitForFunction((c) => {
      const t = document.getElementById('pair-code')!.textContent ?? '';
      return t !== c && /^[2-9A-Z]{4}-[2-9A-Z]{4}$/.test(t);
    }, firstCode);
    const code = (await dash.textContent('#pair-code'))!;
    const urls = [...out.join('').matchAll(/approve this PC in the browser → (\S+)/g)].map((m) => m[1]);
    const pairUrl = urls.at(-1)!;
    expect(pairUrl).toBe(`${BASE}/?pair=${code}`);
    await page.goto(pairUrl);
    await page.waitForSelector('#pair[open]');
    await until(async () => ((await page.textContent('#pair-device')) ?? '').includes('RAM'), 'device label');
    expect(await page.textContent('#pair-code')).toBe(code);
    expect(page.url()).not.toContain('pair=');
    await page.click('#pair-approve');
    await page.waitForSelector('#pair-done:not([hidden])');

    // the launcher picked up its new token by itself
    await until(() => out.join('').includes('pairing: approved'), 'launcher approved', 15_000);
    const newToken = readFileSync(path.join(home, 'token'), 'utf8').trim();
    expect(newToken).not.toBe(firstToken);
    expect(newToken).not.toBe(browserTok);
    expect((await credit(newToken)).balance).toBeCloseTo(7, 0);
    await dash.waitForSelector('#paired-ok:not([hidden])');
    await until(async () => (await dash.textContent('#credit')) === '7.00', 'dashboard credit', 20_000);
    // the browser's token never reaches the launcher's files
    for (const f of readdirSync(home)) expect(readFileSync(path.join(home, f), 'utf8')).not.toContain(browserTok);
    await ctx.close();
    await dash.close();
  });

  it('smart idle: lends after the idle time, pauses at the first input and for a full-screen game', async () => {
    const dash = await br.newPage({ locale: 'ja-JP' });
    await dash.goto(ui);
    await until(async () => (await dash.textContent('#lend-state')) === '待機中', 'waiting');
    expect(await dash.textContent('#lend-detail')).toContain('あと 1 分');
    expect((await stats()).workers).toBe(0);

    setActivity(75);
    await until(async () => (await dash.textContent('#lend-state')) === '貸出中', 'lending', 20_000);
    await until(async () => (await stats()).workers === 1, 'worker in pool', 20_000);

    // a request through the launcher's own OpenAI bridge is served by this launcher's worker
    const r = (await (await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, { method: 'POST', body: JSON.stringify({ messages: [{ role: 'user', content: 'ランチャー経由' }] }) })).json()) as { choices: { message: { content: string } }[] };
    expect(r.choices[0]!.message.content).toBe('応答: ランチャー経由');
    await until(async () => (await dash.textContent('#st-jobs')) === '1', 'job counted');

    setActivity(0.5);
    await until(async () => (await dash.textContent('#lend-state')) === '待機中', 'paused on input', 15_000);
    await until(async () => (await stats()).workers === 0, 'worker left the pool', 15_000);

    setActivity(999, true);
    await until(async () => ((await dash.textContent('#lend-detail')) ?? '').includes('全画面'), 'fullscreen pause', 15_000);
    expect((await stats()).workers).toBe(0);
    await dash.close();
  });

  it('dashboard: big switch, mode switch saved, SillyTavern test, Claude Code command, phone QR, open chat', async () => {
    const dash = await br.newPage({ locale: 'ja-JP' });
    await dash.goto(ui);
    await until(async () => (await dash.getAttribute('#lend-switch', 'aria-checked')) === 'true', 'switch on');
    await dash.click('[data-mode="schedule"]');
    await until(() => JSON.parse(readFileSync(path.join(home, 'config.json'), 'utf8')).mode === 'schedule', 'mode saved');
    await dash.waitForSelector('#mode-schedule:not([hidden])');
    await dash.click('[data-mode="manual"]');
    await until(async () => (await dash.textContent('#lend-state')) === '貸出中', 'manual lends', 20_000);
    await dash.click('#lend-switch');
    await until(async () => (await dash.textContent('#lend-state')) === 'オフ', 'switched off', 15_000);
    expect(JSON.parse(readFileSync(path.join(home, 'config.json'), 'utf8'))).toMatchObject({ enabled: false, mode: 'manual' });

    expect(await dash.textContent('#st-url')).toBe(`http://127.0.0.1:${port}/v1`);
    await dash.click('#test');
    await until(async () => ((await dash.textContent('#test-out')) ?? '').includes('接続 OK'), 'connection test');
    expect(await dash.textContent('#cc-cmd')).toContain(`ANTHROPIC_BASE_URL${process.platform === 'win32' ? '="' : '='}http://127.0.0.1:${port}`);
    // hardware check of this machine is shown
    await until(async () => ((await dash.textContent('#hw-kv')) ?? '').includes('RAM'), 'hardware shown', 30_000);
    expect(await dash.textContent('#rec-summary')).not.toBe('ハードウェアを調べています…');

    await dash.click('#qr-make');
    await dash.waitForSelector('#qr-box svg');
    const qrCode = (await dash.textContent('#qr-code'))!;
    expect(qrCode).toMatch(/^[2-9A-Z]{4}-[2-9A-Z]{4}$/);

    const [chat] = await Promise.all([dash.waitForEvent('popup'), dash.click('#open-chat')]);
    await until(() => chat.url().startsWith(BASE), 'chat tab', 15_000);
    await chat.waitForLoadState();
    await chat.close();
    await dash.close();
  });

  it('dashboard in English: auto-detected, the launcher\'s own status texts translated, JA / EN toggle remembered', async () => {
    const ctx = await br.newContext({ locale: 'en-US' });
    const dash = await ctx.newPage();
    await dash.goto(ui);
    await dash.waitForFunction(() => document.getElementById('ver')!.textContent !== '');
    expect(await dash.getAttribute('html', 'lang')).toBe('en');
    const EN = ['Off', 'Waiting', 'Loading', 'Lending', 'Error', 'Use-only mode', 'Needs setup'];
    expect(EN).toContain(await dash.textContent('#lend-state'));
    expect(await dash.textContent('#lend-detail')).not.toMatch(/[\u3040-\u30ff]/);
    expect(await dash.textContent('#mode-h')).toBe('When to lend');
    await until(async () => ((await dash.textContent('#hw-kv')) ?? '').includes('Free disk'), 'hardware in English', 30_000);
    expect(await dash.textContent('#rec-summary')).not.toMatch(/[぀-ヿ]/);
    expect(await dash.evaluate(() => document.body.innerText)).not.toMatch(/[぀-ヿ]/);
    await dash.click('#lang');
    expect(await dash.getAttribute('html', 'lang')).toBe('ja');
    expect(await dash.textContent('#mode-h')).toBe('稼働モード');
    expect(['オフ', '待機中', '読み込み中', '貸出中', 'エラー', '使う専用モード', 'セットアップ待ち']).toContain(await dash.textContent('#lend-state'));
    await dash.reload();
    await dash.waitForFunction(() => document.getElementById('ver')!.textContent !== '');
    expect(await dash.textContent('#mode-h')).toBe('稼働モード');
    await ctx.close();
  });

  it('the dashboard API is only for this page: key, host and CORS checks', async () => {
    expect((await fetch(`http://127.0.0.1:${port}/ui/api/state`)).status).toBe(401);
    const evil = await rawGet(port, '/ui', { host: `evil.example:${port}` });
    expect(evil.status).toBe(403);
    const page = await rawGet(port, '/ui', { host: `127.0.0.1:${port}`, origin: 'https://evil.example' });
    expect(page.status).toBe(200);
    expect(page.headers['access-control-allow-origin']).toBeUndefined();
    // the OpenAI bridge itself stays CORS-enabled for browser apps (SillyTavern)
    expect((await fetch(`http://127.0.0.1:${port}/v1/models`)).headers.get('access-control-allow-origin')).toBe('*');
  });

  it('Contribute page: one-click launcher download and the one-line installer for the detected OS', async () => {
    const ctx = await br.newContext({ locale: 'ja-JP', userAgent: 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0 Safari/537.36' });
    const page = await ctx.newPage();
    await page.goto(BASE);
    await page.click('#mode-contribute');
    const dl = page.locator('.start-buttons a').first();
    expect(await dl.getAttribute('href')).toBe('/download/neuromesh-win-x64.exe');
    expect(await dl.textContent()).toContain('ワンクリックで始める');
    const text = (await page.textContent('#contribute'))!;
    expect(text).toContain(`irm ${BASE}/install.ps1 | iex`);
    await page.click('.os-tabs button:nth-child(2)');
    expect(await page.textContent('#contribute')).toContain(`curl -fsSL ${BASE}/install.sh | sh`);
    expect(await page.locator('.start-buttons a').count()).toBe(2);
    await ctx.close();
  });

  it('zero-log: the launcher printed no prompt, output or token', () => {
    const all = out.join('');
    expect(all).toContain('job done');
    for (const s of ['ランチャー経由', '応答', readFileSync(path.join(home, 'token'), 'utf8').trim()]) expect(all).not.toContain(s);
  });
});
