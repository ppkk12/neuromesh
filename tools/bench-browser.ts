/**
 * Browser decode speed: the real web app (dist/web) in headless Edge / Chrome with WebGPU, single device, greedy,
 * speculative decoding off. Serves dist/web (or --web <dir>, e.g. a build of an older commit) + models/ with the hub
 * (src/server/main.ts) on a free port.
 *
 * Usage: npx vite build --mode e2e && npx tsx tools/bench-browser.ts --models qwen3-0.6b-q4_0,nanbeige4.3-3b-q4_0 [--tokens 48] [--out results/x.md]
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { chromium, type Browser } from 'playwright-core';

const flag = (n: string, d: string) => {
  const i = process.argv.indexOf(`--${n}`);
  return i >= 0 ? process.argv[i + 1] : d;
};
const PROMPT = '日本の四季について、短く説明してください。';

async function launch(): Promise<Browser> {
  const args = ['--enable-unsafe-webgpu', '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows'];
  for (const channel of ['msedge', 'chrome']) {
    try {
      return await chromium.launch({ channel, headless: true, args });
    } catch {
      /* next */
    }
  }
  throw new Error('no Edge / Chrome');
}

async function main() {
  const models = flag('models', 'qwen3-0.6b-q4_0').split(',');
  const tokens = Number(flag('tokens', '48'));
  const runs = Number(flag('runs', '2'));
  const out = flag('out', '');
  const web = flag('web', 'dist/web');
  const port = 8600 + Math.floor(Math.random() * 300);
  const hub = spawn(process.execPath, ['--import', 'tsx', 'src/server/main.ts', '--web', web, '--models', 'models', '--port', String(port)], { stdio: ['ignore', 'pipe', 'inherit'] });
  await new Promise<void>((res, rej) => {
    let buf = '';
    hub.stdout!.on('data', (d: Buffer) => {
      buf += d.toString();
      if (/listening|http:\/\//i.test(buf)) res();
    });
    hub.once('exit', (c) => rej(new Error(`hub exited ${c}`)));
  });
  const rows: string[] = [];
  try {
    for (const model of models) {
      const browser = await launch();
      try {
        const p = await browser.newPage();
        p.on('console', (m) => {
          if (m.type() === 'error' || m.type() === 'warning') console.error(`[page ${m.type()}] ${m.text().slice(0, 300)}`);
        });
        p.on('crash', () => console.error('[page crashed]'));
        // progress every 30 s while waiting (load / generation), so a stall says where it is
        const tick = setInterval(() => {
          p.evaluate(() => ({ status: document.querySelector('[role=status]')?.textContent?.slice(0, 160), progress: (window as any).__nmProgress, state: (window as any).__nmState }))
            .then((v) => console.error(`[${model}] ${JSON.stringify(v).slice(0, 400)}`))
            .catch(() => {});
        }, 30_000);
        await p.goto(`http://127.0.0.1:${port}/?model=/models/${model}/manifest.json&greedy&spec=off`);
        // the start button only acts once the page has read the model manifest ("準備OK")
        await p.waitForFunction(() => /準備OK/.test(document.querySelector('[role=status]')?.textContent ?? ''), null, { timeout: 300_000, polling: 250 });
        await p.click('#start');
        await p.waitForFunction(() => (window as any).__nmState?.ready || /開始できません|失敗/.test(document.querySelector('[role=status]')?.textContent ?? ''), null, { timeout: 1_200_000, polling: 1000 });
        if (!(await p.evaluate(() => (window as any).__nmState?.ready))) throw new Error(`${model}: ${await p.evaluate(() => document.querySelector('[role=status]')?.textContent)}`);
        // settings live in a collapsed panel: set the value directly
        await p.evaluate((n) => void (((document.getElementById('max-new') as HTMLInputElement).value = String(n))), tokens);
        const speeds: number[] = [];
        let text = '';
        for (let r = 0; r < runs; r++) {
          await p.evaluate(() => void ((window as any).__nmLast = undefined));
          await p.fill('#prompt', PROMPT);
          await p.click('#send');
          await p.waitForFunction(() => (window as any).__nmLast, null, { timeout: 1_200_000, polling: 500 });
          const last = await p.evaluate(() => (window as any).__nmLast);
          speeds.push(last.decodeTokPerSec);
          text = String(last.tokens.length);
          await p.evaluate(() => (document.getElementById('new-chat') as HTMLButtonElement | null)?.click());
        }
        const best = Math.max(...speeds);
        rows.push(`| ${model} | ${speeds.map((s) => s.toFixed(2)).join(' / ')} | ${best.toFixed(2)} | ${text} |`);
        console.log(rows[rows.length - 1]);
        clearInterval(tick);
      } finally {
        await browser.close();
      }
    }
  } finally {
    hub.kill();
  }
  const md = ['| model | decode tok/s per run | best | tokens |', '|---|---|---:|---:|', ...rows].join('\n');
  console.log(md);
  if (out) {
    fs.mkdirSync(path.dirname(out), { recursive: true });
    fs.appendFileSync(out, md + '\n');
  }
  process.exit(0);
}

void main();
