/**
 * Web UI finishing touches in a real browser (Edge / Chrome via playwright-core) against the local workerd pool:
 * JA / EN (auto-detect + toggle + persistence), dark mode (system + manual), the BYOK fallback when the pool has no
 * workers (key never sent to the pool), the folded "Thinking…" view while a DeepSeek-style answer streams, JSON
 * backup export / import, and the OGP / favicon / PWA assets.
 */
import { readFileSync } from 'node:fs';
import { chromium, type Browser } from 'playwright-core';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { BASE, hasWorkerd, stats } from '../helpers/pool.js';
import { type MockLlama, startMockLlama } from '../helpers/mock-llama.js';

const d = hasWorkerd ? describe : describe.skip;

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

d('E2E: web UI — language, dark mode, BYOK + thinking fold, backup, OGP / PWA', () => {
  let br: Browser;
  let mock: MockLlama;

  beforeAll(async () => {
    await fetch(`${BASE}/api/__test/reset`, { method: 'POST' });
    mock = await startMockLlama({ tokenDelayMs: 150, inlineThink: true });
    br = await browser();
  });
  afterAll(async () => {
    await br?.close();
    await mock?.close();
  });

  it('language: English browser -> English UI; JA / EN toggle switches everything and is remembered', async () => {
    const ctx = await br.newContext({ locale: 'en-US' });
    const page = await ctx.newPage();
    await page.goto(BASE);
    await page.waitForFunction(() => document.getElementById('pill-text')!.textContent!.includes('workers'));
    expect(await page.getAttribute('html', 'lang')).toBe('en');
    expect(await page.textContent('.hero-sub')).toBe('A 748B model running on GPUs pooled by volunteers. No sign-up.');
    expect(await page.getAttribute('#prompt', 'placeholder')).toContain('Message DeepSeek');
    expect(await page.textContent('#mode-contribute')).toBe('Contribute');
    expect(await page.textContent('#new-chat')).toBe('＋ New chat');
    expect(await page.textContent('#lang-toggle .is-on')).toBe('EN');
    // no Japanese anywhere in the visible chat screen
    expect(await page.evaluate(() => document.body.innerText)).not.toMatch(/[぀-ヿ]/);

    await page.click('#lang-toggle');
    expect(await page.getAttribute('html', 'lang')).toBe('ja');
    expect(await page.textContent('.hero-sub')).toBe('ログイン不要でGPUを寄せ集めて748Bを動かすプロジェクト');
    expect(await page.textContent('#pill-text')).toMatch(/^ワーカー \d+ · 待機 \d+$/);
    expect(await page.textContent('#lang-toggle .is-on')).toBe('JA');
    await page.reload();
    await page.waitForFunction(() => document.getElementById('pill-text')!.textContent!.includes('ワーカー'));
    expect(await page.textContent('#new-chat')).toBe('＋ 新しい会話');
    // the Contribute page and the settings sheet follow too
    await page.click('#lang-toggle');
    await page.click('#mode-contribute');
    expect(await page.textContent('#contribute')).toContain('Get started in one click');
    await page.click('#mode-chat');
    await page.click('#open-settings');
    expect(await page.textContent('#settings-h')).toBe('Settings');
    expect(await page.textContent('#byok h3')).toBe('Bring your own API (fallback)');
    await ctx.close();

    const jaCtx = await br.newContext({ locale: 'ja-JP' });
    const ja = await jaCtx.newPage();
    await ja.goto(BASE);
    expect(await ja.getAttribute('html', 'lang')).toBe('ja');
    expect(await ja.textContent('#mode-contribute')).toBe('GPU を貸す');
    await jaCtx.close();
  });

  it('dark mode: follows the OS, manual Light / Dark wins and persists, "System" follows again', async () => {
    const ctx = await br.newContext({ locale: 'en-US', colorScheme: 'dark' });
    const page = await ctx.newPage();
    await page.goto(BASE);
    const theme = () => page.getAttribute('html', 'data-theme');
    const bg = () => page.evaluate(() => getComputedStyle(document.body).backgroundColor);
    expect(await theme()).toBe('dark');
    expect(await bg()).toBe('rgb(28, 28, 30)');
    expect(await page.getAttribute('meta[name="theme-color"]', 'content')).toBe('#1c1c1e');
    await page.click('#theme-toggle');
    expect(await theme()).toBe('light');
    expect(await bg()).toBe('rgb(245, 245, 247)');
    await page.reload();
    expect(await theme()).toBe('light'); // applied before first paint, from localStorage
    await page.click('#open-settings');
    await page.click('#theme-seg [data-theme-pref="system"]');
    expect(await theme()).toBe('dark');
    expect(await page.getAttribute('#theme-seg [data-theme-pref="system"]', 'aria-checked')).toBe('true');
    await page.emulateMedia({ colorScheme: 'light' });
    await page.waitForFunction(() => document.documentElement.dataset.theme === 'light');
    await ctx.close();
  });

  it('BYOK: with 0 workers the chat goes to your own API from the browser; "Thinking…" stays folded; the key never reaches the pool', async () => {
    expect((await stats()).workers).toBe(0);
    const KEY = 'sk-e2e-never-leaves-the-browser';
    const ctx = await br.newContext({ locale: 'ja-JP' });
    const page = await ctx.newPage();
    // everything this page sends to the pool: HTTP requests and WebSocket frames
    const toPool: string[] = [];
    page.on('request', (r) => {
      if (r.url().startsWith(BASE)) toPool.push(`${r.url()} ${JSON.stringify(r.headers())} ${r.postData() ?? ''}`);
    });
    page.on('websocket', (ws) => ws.on('framesent', (f) => toPool.push(String(f.payload))));
    await page.goto(BASE);
    await page.waitForFunction(() => document.getElementById('pill-text')!.textContent!.includes('ワーカー 0'));
    expect(await page.isVisible('#no-workers')).toBe(true);
    expect(await page.textContent('#nw-byok')).toContain('自分の OpenAI 互換 API');
    // the notice's two actions are laid out side by side with a gap, not run together
    const a = (await page.locator('.notice-actions [data-goto="contribute"]').boundingBox())!;
    const b = (await page.locator('#nw-settings').boundingBox())!;
    expect(b.x - (a.x + a.width)).toBeGreaterThanOrEqual(12);

    // the notice opens Settings at the BYOK section
    await page.click('#nw-settings');
    await page.fill('#byok-base', 'http://192.168.0.9:8080/v1');
    await page.click('#byok-save');
    expect(await page.textContent('#byok-msg')).toContain('https://');
    await page.fill('#byok-base', `${mock.url}/v1`);
    await page.fill('#byok-key', KEY);
    await page.fill('#byok-model', 'local-deepseek');
    await page.click('#byok-save');
    expect(await page.textContent('#byok-msg')).toContain('localStorage');
    await page.locator('#settings .sheet-head .icon-btn').click();
    expect(await page.textContent('#nw-byok')).toContain('自分の API が登録済み');

    await page.fill('#prompt', 'BYOKテスト');
    await page.press('#prompt', 'Enter');
    // while the <think> block streams: a compact, closed "思考中…" pill and no answer text yet
    const fold = page.locator('.msg-ai .reasoning').last();
    await page.waitForSelector('.msg-ai .reasoning.is-live');
    expect(await fold.locator('.think-label').textContent()).toBe('思考中…');
    expect(await fold.evaluate((e) => (e as HTMLDetailsElement).open)).toBe(false);
    expect(await page.locator('.msg-ai .msg-body').last().textContent()).toBe('');
    expect(await page.textContent('#status')).toContain('自分の API');
    // finished: the fold says "思考プロセス", opens on click, the answer has no <think> markup
    await page.waitForFunction(() => !document.querySelector('.is-streaming') && document.getElementById('stop')!.hidden, null, { timeout: 15_000 });
    expect(await fold.locator('.think-label').textContent()).toBe('思考プロセス');
    expect(await page.locator('.msg-ai .msg-body').last().textContent()).toBe('応答: BYOKテスト');
    expect(await page.locator('.msg-ai .msg-meta').last().textContent()).toContain('自分の API');
    await fold.locator('summary').click();
    expect(await fold.locator('.thought').textContent()).toBe('推論の途中');
    // the open state survives a re-render (switching chats and back)
    await page.click('#new-chat');
    await page.locator('.conv-open').first().click();
    expect(await page.locator('.msg-ai .reasoning').last().evaluate((e) => (e as HTMLDetailsElement).open)).toBe(true);

    // the request went straight to the user's endpoint with their key...
    expect(mock.auths).toContain(`Bearer ${KEY}`);
    const req = mock.requests.at(-1) as { model: string; messages: { role: string; content: string }[] };
    expect(req.model).toBe('local-deepseek');
    expect(req.messages.at(-1)).toEqual({ role: 'user', content: 'BYOKテスト' });
    // ...and nothing about it (key, base URL, prompt) was sent to the NeuroMesh pool
    expect(toPool.length).toBeGreaterThan(0);
    for (const x of toPool) {
      expect(x).not.toContain(KEY);
      expect(x).not.toContain(mock.url);
      expect(x).not.toContain('BYOKテスト');
    }
    // the next turn sends the visible answer back, never the reasoning
    await page.fill('#prompt', '続けて');
    await page.press('#prompt', 'Enter');
    await page.waitForFunction(() => !document.querySelector('.is-streaming') && document.getElementById('stop')!.hidden, null, { timeout: 15_000 });
    const req2 = mock.requests.at(-1) as { messages: { role: string; content: string }[] };
    expect(req2.messages.find((m) => m.role === 'assistant')!.content).toBe('応答: BYOKテスト');
    await ctx.close();
  });

  it('backup: export the history as JSON, wipe, import it back', async () => {
    const ctx = await br.newContext({ locale: 'en-US' });
    const page = await ctx.newPage();
    page.on('dialog', (dlg) => void dlg.accept());
    await page.goto(BASE);
    // seed one conversation straight into IndexedDB (the chat itself is covered above)
    await page.evaluate(async () => {
      const db = await new Promise<IDBDatabase>((res, rej) => {
        const r = indexedDB.open('neuromesh-v2');
        r.onsuccess = () => res(r.result);
        r.onerror = () => rej(r.error);
      });
      await new Promise<void>((res) => {
        const tx = db.transaction('conversations', 'readwrite');
        tx.objectStore('conversations').put({ id: 'bk1', title: 'Backup me', presetId: 'general', updatedAt: Date.now(), messages: [{ id: 'u1', role: 'user', content: 'hello' }, { id: 'a1', role: 'assistant', content: 'hi', reasoning: 'r' }] });
        tx.oncomplete = () => res();
      });
      db.close();
    });
    await page.reload();
    await page.waitForSelector('.conv-open');
    const [dl] = await Promise.all([page.waitForEvent('download'), page.click('#backup-export')]);
    expect(dl.suggestedFilename()).toMatch(/^neuromesh-chats-\d{4}-\d{2}-\d{2}\.json$/);
    const file = await dl.path();
    const json = JSON.parse(readFileSync(file, 'utf8')) as { app: string; conversations: { title: string }[] };
    expect(json.app).toBe('neuromesh');
    expect(json.conversations.map((c) => c.title)).toEqual(['Backup me']);
    await page.click('#wipe');
    await page.waitForSelector('.conv-list .empty-note');
    await page.setInputFiles('#backup-import', file);
    await page.waitForFunction(() => document.querySelector('.conv-open')?.textContent === 'Backup me');
    expect(await page.textContent('#status')).toBe('Imported 1 chats');
    // a file that is not a backup is refused
    await page.setInputFiles('#backup-import', { name: 'x.json', mimeType: 'application/json', buffer: Buffer.from('{"hello":1}') });
    await page.waitForFunction(() => document.getElementById('status')!.textContent!.includes('NeuroMesh backup'));
    await ctx.close();
  });

  it('OGP / Twitter Card / favicon / PWA manifest are served', async () => {
    const html = await (await fetch(BASE)).text();
    const meta = (attr: string, name: string) => new RegExp(`<meta ${attr}="${name}" content="([^"]+)"`).exec(html)?.[1];
    expect(meta('property', 'og:title')).toContain('NeuroMesh');
    expect(meta('property', 'og:image')).toBe('https://neuromesh-pool.q7xk.workers.dev/og.png');
    expect(meta('property', 'og:image:width')).toBe('1200');
    expect(meta('property', 'og:image:height')).toBe('630');
    expect(meta('name', 'twitter:card')).toBe('summary_large_image');
    expect(meta('name', 'twitter:image')).toBe('https://neuromesh-pool.q7xk.workers.dev/og.png');
    expect(html).toContain('<link rel="icon" href="/favicon.svg" type="image/svg+xml" />');
    expect(html).toContain('<link rel="manifest" href="/manifest.json" />');

    const og = await fetch(`${BASE}/og.png`);
    expect(og.status).toBe(200);
    expect(og.headers.get('content-type')).toBe('image/png');
    const png = Buffer.from(await og.arrayBuffer());
    expect([png.readUInt32BE(16), png.readUInt32BE(20)]).toEqual([1200, 630]); // IHDR width / height

    const fav = await fetch(`${BASE}/favicon.svg`);
    expect(fav.headers.get('content-type')).toContain('image/svg+xml');
    expect(await fav.text()).toContain('<svg');

    const man = await fetch(`${BASE}/manifest.json`);
    expect(man.status).toBe(200);
    const m = (await man.json()) as { name: string; display: string; start_url: string; icons: { src: string; sizes: string; purpose: string }[] };
    expect(m.display).toBe('standalone');
    expect(m.icons.some((i) => i.sizes === '512x512' && i.purpose === 'maskable')).toBe(true);
    for (const i of [...m.icons.map((x) => x.src), '/apple-touch-icon.png']) expect((await fetch(`${BASE}${i}`)).status, i).toBe(200);

    // the browser picks the manifest up (installable as an app)
    const page = await br.newPage({ locale: 'en-US' });
    await page.goto(BASE);
    const href = await page.evaluate(() => (document.querySelector('link[rel=manifest]') as HTMLLinkElement).href);
    expect(href).toBe(`${BASE}/manifest.json`);
    await page.close();
  });
});
