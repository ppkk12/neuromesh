/**
 * End to end, all real processes and sockets: bundled worker CLI (dist/cli) in `start` mode on top of a
 * llama-server-compatible server  <-WSS->  PoolDO on local workerd  <-WSS->  (a) the bundled CLI in `serve` mode
 * (OpenAI + Anthropic APIs) and (b) the web UI in a real browser (Edge/Chrome via playwright-core).
 * Run: npm run build && npm run test:e2e
 */
import { type ChildProcess, spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { chromium, type Browser } from 'playwright-core';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { BASE, grant, hasWorkerd, stats, token, until } from '../helpers/pool.js';
import { type MockLlama, startMockLlama } from '../helpers/mock-llama.js';

const CLI = path.resolve('dist/cli/neuromesh-worker.mjs');
const d = hasWorkerd && existsSync(CLI) ? describe : describe.skip;

interface Proc { p: ChildProcess; out: string[] }
const procs: Proc[] = [];
function cli(args: string[]): Proc {
  const p = spawn(process.execPath, [CLI, ...args], { stdio: ['ignore', 'pipe', 'pipe'] });
  const r: Proc = { p, out: [] };
  p.stdout!.on('data', (x) => r.out.push(String(x)));
  p.stderr!.on('data', (x) => r.out.push(String(x)));
  procs.push(r);
  return r;
}
const kill = (r: Proc) => { try { r.p.kill(); } catch { /* gone */ } };
const allOutput = () => procs.map((r) => r.out.join('')).join('\n');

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

d('E2E: worker CLI <-> DO (workerd) <-> browser UI / local OpenAI API', () => {
  let mock: MockLlama;
  let worker: Proc;
  const wtok = token();
  const apiTok = token();
  const port = 11400 + Math.floor(Math.random() * 400);
  const api = `http://127.0.0.1:${port}`;
  let br: Browser;

  beforeAll(async () => {
    await fetch(`${BASE}/api/__test/reset`, { method: 'POST' });
    mock = await startMockLlama({ tokenDelayMs: 10 });
    await grant(apiTok, 100);
    cli(['serve', '--server', BASE, '--token', apiTok, '--port', String(port)]);
    await until(async () => (await fetch(`${api}/health`).catch(() => null))?.ok, 'serve up');
    br = await browser();
  });
  afterAll(async () => {
    for (const r of procs) kill(r);
    await br?.close();
    await mock?.close();
  });

  it('UI: zero-worker notice, then the worker CLI registers', async () => {
    const page = await br.newPage({ locale: 'ja-JP' });
    await page.goto(BASE);
    await page.waitForFunction(() => document.getElementById('pill-text')!.textContent!.includes('ワーカー 0'));
    expect(await page.isVisible('#no-workers')).toBe(true);
    worker = cli(['start', '--server', BASE, '--token', wtok, '--llama-url', mock.url, '--vram', '24', '--ram', '128']);
    await until(() => worker.out.join('').includes('registered as'), 'worker registered', 20_000);
    expect(worker.out.join('')).toMatch(/ctx 8192 × 2 slot\(s\) · 24 GiB VRAM \+ 128 GiB RAM/);
    // the DO's 2-token probe through the real CLI and llama-server (mock) admits it to the pool
    await until(() => worker.out.join('').includes('connection check passed'), 'probe passed', 10_000);
    expect((await stats()).memGiB).toBe(152);
    await page.reload();
    await page.waitForFunction(() => document.getElementById('pill-text')!.textContent!.includes('ワーカー 1'), null, { timeout: 15_000 });
    expect(await page.isVisible('#no-workers')).toBe(false);
    await page.close();
  });

  it('OpenAI API bridge: models, non-stream, stream, tools', async () => {
    const models = (await (await fetch(`${api}/v1/models`)).json()) as { data: { id: string }[] };
    expect(models.data[0]!.id).toBe('deepseek-v4.1-flash-1214-uncensored');
    const r = (await (await fetch(`${api}/v1/chat/completions`, { method: 'POST', body: JSON.stringify({ model: 'x', messages: [{ role: 'user', content: '富士山' }] }) })).json()) as {
      choices: { message: { content: string }; finish_reason: string }[]; usage: { completion_tokens: number };
    };
    expect(r.choices[0]!.message.content).toBe('応答: 富士山');
    expect(r.choices[0]!.finish_reason).toBe('stop');
    const s = await fetch(`${api}/v1/chat/completions`, { method: 'POST', body: JSON.stringify({ stream: true, stream_options: { include_usage: true }, reasoning_effort: 'high', messages: [{ role: 'user', content: '桜' }] }) });
    const sse = await s.text();
    const events = sse.split('\n\n').filter((x) => x.startsWith('data: {')).map((x) => JSON.parse(x.slice(6)) as { choices: { delta: { content?: string; reasoning_content?: string } }[]; usage?: unknown });
    expect(events.map((e) => e.choices[0]?.delta.content ?? '').join('')).toBe('応答: 桜');
    expect(events.map((e) => e.choices[0]?.delta.reasoning_content ?? '').join('')).toBe('考え中…');
    expect(events.at(-1)!.usage).toBeTruthy();
    expect(sse.trim().endsWith('data: [DONE]')).toBe(true);
    const t = (await (await fetch(`${api}/v1/chat/completions`, { method: 'POST', body: JSON.stringify({ messages: [{ role: 'user', content: 'use a tool' }], tools: [{ type: 'function', function: { name: 'weather', parameters: { type: 'object' } } }] }) })).json()) as {
      choices: { message: { tool_calls: { function: { name: string; arguments: string } }[] }; finish_reason: string }[];
    };
    expect(t.choices[0]!.finish_reason).toBe('tool_calls');
    expect(t.choices[0]!.message.tool_calls[0]!.function).toEqual({ name: 'weather', arguments: '{"city":"Tokyo"}' });
  });

  it('Anthropic Messages bridge (Claude Code): text, stream, tool_use', async () => {
    const r = (await (await fetch(`${api}/v1/messages`, { method: 'POST', body: JSON.stringify({ model: 'claude-x', max_tokens: 200, messages: [{ role: 'user', content: 'こんにちは' }] }) })).json()) as { content: { type: string; text: string }[]; stop_reason: string };
    expect(r.content).toEqual([{ type: 'text', text: '応答: こんにちは' }]);
    expect(r.stop_reason).toBe('end_turn');
    const s = await (await fetch(`${api}/v1/messages`, { method: 'POST', body: JSON.stringify({ stream: true, max_tokens: 200, tools: [{ name: 'weather', input_schema: { type: 'object' } }], messages: [{ role: 'user', content: 'use the tool' }] }) })).text();
    const evs = s.split('\n\n').filter(Boolean).map((b) => JSON.parse(b.split('\n')[1]!.slice(6)) as Record<string, unknown>);
    expect(evs.map((e) => e.type)).toEqual(['message_start', 'content_block_start', 'content_block_delta', 'content_block_delta', 'content_block_stop', 'message_delta', 'message_stop']);
    expect((evs[1]!.content_block as { type: string; name: string })).toMatchObject({ type: 'tool_use', name: 'weather' });
    expect((evs[5]!.delta as { stop_reason: string }).stop_reason).toBe('tool_use');
    const n = (await (await fetch(`${api}/v1/messages/count_tokens`, { method: 'POST', body: JSON.stringify({ messages: [{ role: 'user', content: 'abc' }] }) })).json()) as { input_tokens: number };
    expect(n.input_tokens).toBeGreaterThan(0);
  });

  it('Anthropic extended thinking: DeepSeek reasoning comes back as signed thinking blocks (stream and non-stream)', async () => {
    const body = { max_tokens: 200, thinking: { type: 'enabled', budget_tokens: 1024 }, messages: [{ role: 'user', content: 'こんにちは' }] };
    const r = (await (await fetch(`${api}/v1/messages`, { method: 'POST', body: JSON.stringify(body) })).json()) as { content: { type: string; thinking?: string; signature?: string; text?: string }[] };
    expect(r.content.map((c) => c.type)).toEqual(['thinking', 'text']);
    expect(r.content[0]).toMatchObject({ thinking: '考え中…' });
    expect(r.content[0]!.signature).toMatch(/^neuromesh-/);
    expect(r.content[1]!.text).toBe('応答: こんにちは');

    const s = await (await fetch(`${api}/v1/messages`, { method: 'POST', body: JSON.stringify({ ...body, stream: true }) })).text();
    const evs = s.split('\n\n').filter(Boolean).map((b) => JSON.parse(b.split('\n')[1]!.slice(6)) as { type: string; index?: number; content_block?: { type: string }; delta?: { type: string; thinking?: string; text?: string } });
    expect(evs[1]).toMatchObject({ type: 'content_block_start', index: 0, content_block: { type: 'thinking' } });
    const deltas = (i: number) => evs.filter((e) => e.type === 'content_block_delta' && e.index === i).map((e) => e.delta!);
    expect(deltas(0).filter((d) => d.type === 'thinking_delta').map((d) => d.thinking).join('')).toBe('考え中…');
    // the signature closes the thinking block, right before its content_block_stop
    const stop0 = evs.findIndex((e) => e.type === 'content_block_stop' && e.index === 0);
    expect(evs[stop0 - 1]!.delta!.type).toBe('signature_delta');
    expect(evs.find((e) => e.type === 'content_block_start' && e.index === 1)!.content_block!.type).toBe('text');
    expect(deltas(1).map((d) => d.text).join('')).toBe('応答: こんにちは');

    // the next turn sends the thinking block back: accepted (and dropped), as with the Anthropic API
    const again = await fetch(`${api}/v1/messages`, { method: 'POST', body: JSON.stringify({ max_tokens: 50, messages: [...body.messages, { role: 'assistant', content: r.content }, { role: 'user', content: 'ありがとう' }] }) });
    expect(again.status).toBe(200);
    expect(((await again.json()) as { content: { type: string }[] }).content.map((c) => c.type)).toEqual(['text']);
  });

  it('UI chat: send, reroll, continue, edit & continue, reasoning, history, wipe', async () => {
    const page = await br.newPage({ locale: 'ja-JP' });
    page.on('dialog', (dlg) => void dlg.accept());
    await page.goto(BASE);
    const tok = await page.evaluate(() => localStorage.getItem('nm.credit-token')!);
    await grant(tok, 50); // priority lane (the free lane allows 3 jobs per minute)
    await page.waitForFunction(() => document.getElementById('pill-text')!.textContent!.includes('ワーカー 1'));
    const lastAi = () => page.locator('.msg-ai .msg-body').last();
    const settle = () => page.waitForFunction(() => !document.querySelector('.is-streaming') && document.getElementById('stop')!.hidden);
    await page.fill('#prompt', 'E2Eテスト');
    await page.press('#prompt', 'Enter');
    await page.waitForFunction(() => document.querySelector('.msg-ai .msg-body')?.textContent === '応答: E2Eテスト');
    await settle();
    const n0 = mock.requests.length;
    await page.locator('.msg-ai .act', { hasText: 'リロール' }).last().click();
    await settle();
    expect(mock.requests.length).toBe(n0 + 1);
    expect(await lastAi().textContent()).toBe('応答: E2Eテスト');
    await page.locator('.msg-ai .act', { hasText: '続きを生成' }).last().click();
    await settle();
    expect(await lastAi().textContent()).toBe('応答: E2Eテスト …続きです。');
    // edit the reply and continue from the edited text
    await page.locator('.msg-ai .act', { hasText: '編集' }).last().click();
    await page.fill('.edit-box', '編集済みの返答');
    await page.locator('button', { hasText: '保存して続きを生成' }).click();
    await settle();
    expect(await lastAi().textContent()).toBe('編集済みの返答 …続きです。');
    const req = mock.requests.at(-1) as { messages: { role: string; content: string }[] };
    expect(req.messages.at(-1)).toEqual({ role: 'assistant', content: '編集済みの返答' });
    expect(req.messages[0]!.role).toBe('system');
    // reasoning toggle in the preset
    await page.click('#open-settings');
    await page.check('#preset-reasoning');
    await page.click('#preset-save');
    await page.locator('#settings .icon-btn').click();
    await page.fill('#prompt', '考えて');
    await page.press('#prompt', 'Enter');
    // wait for the reply itself: settle() alone can pass before the request has even started streaming
    await page.waitForFunction(() => [...document.querySelectorAll('.msg-ai .msg-body')].at(-1)?.textContent === '応答: 考えて');
    await settle();
    // reasoning_content is folded: a closed "思考プロセス" pill, opened on click
    const fold = page.locator('.msg-ai .reasoning').last();
    await fold.waitFor({ state: 'visible' });
    expect(await fold.evaluate((e) => (e as HTMLDetailsElement).open)).toBe(false);
    expect(await fold.locator('summary').textContent()).toContain('思考プロセス');
    await fold.locator('summary').click();
    expect(await fold.locator('.thought').textContent()).toBe('考え中…');
    expect(await lastAi().textContent()).toBe('応答: 考えて');
    // history survives a reload (IndexedDB) and the one-click wipe erases it
    await page.reload();
    await page.waitForSelector('.conv-open');
    expect(await page.locator('.conv-open').count()).toBe(1);
    await page.locator('.conv-open').first().click();
    expect(await page.locator('.msg-user').count()).toBe(2);
    await page.click('#wipe');
    await page.waitForSelector('.conv-list .empty-note');
    await page.reload();
    await page.waitForSelector('.conv-list .empty-note');
    await page.close();
  });

  it('UI sync: QR link code from the PC, opened on a phone, shares the credits', async () => {
    const ctx = await br.newContext({ locale: 'ja-JP' });
    const pc = await ctx.newPage();
    await pc.goto(BASE);
    const pcTok = await pc.evaluate(() => localStorage.getItem('nm.credit-token')!);
    await grant(pcTok, 12.5);
    await pc.reload();
    await pc.locator('#credit-card button').click();
    await pc.click('#sync-make');
    await pc.waitForSelector('#sync-qr svg');
    const code = (await pc.textContent('#sync-code'))!;
    expect(code).toMatch(/^[A-Z2-9]{4}-[A-Z2-9]{4}$/);
    const phoneCtx = await br.newContext({ locale: 'ja-JP', viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true });
    const phone = await phoneCtx.newPage();
    phone.on('dialog', (dlg) => void dlg.accept());
    await phone.goto(`${BASE}/#link=${code}`);
    await phone.waitForFunction(() => document.getElementById('sync-msg')!.textContent!.includes('リンクしました'));
    expect(phone.url()).not.toContain('link='); // the code is dropped from the address bar
    const phoneTok = await phone.evaluate(() => localStorage.getItem('nm.credit-token')!);
    expect(phoneTok).not.toBe(pcTok);
    const bal = async (t: string) => ((await (await fetch(`${BASE}/api/credit`, { headers: { authorization: `Bearer ${t}` } })).json()) as { balance: number }).balance;
    expect(await bal(phoneTok)).toBeCloseTo(12.5, 1);
    expect(await phone.textContent('.cr-bal')).toBe('12.50');
    await phoneCtx.close();
    await ctx.close();
  });

  it('UI contribute page embeds this device token in OS commands', async () => {
    const page = await br.newPage({ locale: 'ja-JP' });
    await page.goto(BASE);
    const tok = await page.evaluate(() => localStorage.getItem('nm.credit-token')!);
    await page.click('#mode-contribute');
    const text = (await page.textContent('#contribute'))!;
    expect(text).toContain(`node neuromesh-worker.mjs start --server ${BASE} --token ${tok}`);
    expect(text).toContain(`${BASE}/neuromesh-worker.mjs`);
    expect(text).toContain('--rpc-peers');
    await page.close();
  });

  it('a worker that crashes mid-stream is replaced and the answer continues', async () => {
    kill(worker);
    await until(async () => (await stats()).workers === 0, 'old worker gone', 15_000);
    const crashy = await startMockLlama({ tokenDelayMs: 30, crashAfter: { chunks: 3, times: 1 } });
    const good = await startMockLlama({ tokenDelayMs: 10 });
    try {
      const w1 = cli(['start', '--server', BASE, '--token', token(), '--llama-url', crashy.url, '--slots', '1']);
      await until(() => w1.out.join('').includes('registered as'), 'crashy registered', 20_000);
      const w2 = cli(['start', '--server', BASE, '--token', token(), '--llama-url', good.url, '--slots', '1']);
      await until(() => w2.out.join('').includes('registered as'), 'good registered', 20_000);
      const r = (await (await fetch(`${api}/v1/chat/completions`, { method: 'POST', body: JSON.stringify({ messages: [{ role: 'user', content: 'ABCDEFG' }] }) })).json()) as { choices: { message: { content: string } }[] };
      // 3 chunks from the crashed worker ("応答", ": ", "A"), then a continuation of that prefix by a worker
      expect(r.choices[0]!.message.content).toBe('応答: A …続きです。');
      const resumed = [...crashy.requests, ...good.requests].map((q) => q as { messages: { role: string; content: string }[] }).find((q) => q.messages.at(-1)!.role === 'assistant');
      expect(resumed!.messages.at(-1)).toEqual({ role: 'assistant', content: '応答: A' });
      expect(w1.out.join('')).toContain('job failed: llama_stream');
    } finally {
      await crashy.close();
      await good.close();
    }
  });

  it('zero-log: the CLI processes never printed a prompt or an output', () => {
    const out = allOutput();
    for (const s of ['E2Eテスト', '富士山', '桜', 'こんにちは', '編集済み', '応答', '続き', 'ABCDEFG', wtok, apiTok]) expect(out).not.toContain(s);
    expect(out).toContain('job done');
  });
});

