/**
 * Real-browser end-to-end: the built web app in headless Edge/Chrome (real WebGPU on this machine's
 * GPU, real WebRTC DataChannels between tabs, real OPFS), Qwen3-0.6B Q8_0 served by the hub.
 *
 *  1. single node: an origin tab with no peers answers a prompt (greedy, no speculation) -> reference
 *     tokens; the same tab with n-gram speculative decoding (K=4) -> identical tokens.
 *  2. distributed: a new origin tab + 2 contributing tabs (invite link, one tap on "join") -> the plan
 *     uses both, links are WebRTC, the answer has exactly the reference tokens, without and with
 *     speculative decoding (tok/s, acceptance measured). UI screenshots at 1440 px and 390 px.
 *  3. failover: a new origin tab + 2 contributing tabs, speculative decoding on; while answering, the
 *     tab running Node 1 is closed (no goodbye). The origin heals and finishes with exactly the
 *     reference tokens. The contributing tabs load their layers from the OPFS cache filled in step 2.
 * Writes results/m3-browser-e2e.md and results/m3-ui-*.png.
 *
 * Needs: dist/web (built here), models/qwen3-0.6b-q8_0, Edge or Chrome. Skips otherwise unless
 * NEUROMESH_REQUIRE_BROWSER=1.
 */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { execSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { ROOT, modelPackage } from '../integration/helpers.js';
import { createStaticServer, type StaticServer } from '../../src/server/static.js';
import { createSignalingServer, type SignalingServer } from '../../src/server/signaling.js';

type PW = typeof import('playwright-core');
type Browser = import('playwright-core').Browser;
type Page = import('playwright-core').Page;

const MODEL = 'qwen3-0.6b-q8_0';
const PROMPT = '日本の四季について、短く説明してください。';
const MAX_NEW = 64;
const strict = process.env.NEUROMESH_REQUIRE_BROWSER === '1';

let pw: PW | null = null;
let browser: Browser | null = null;
let hub: StaticServer | null = null;
let sig: SignalingServer | null = null;
let base = '';
let skipReason = '';
const report: string[] = [];

interface Last {
  tokens: number[];
  prefillMs: number;
  decodeTokPerSec: number;
  recoveries: { step: number; ms: number; replayed: number; reason: string }[];
  plan: { nodeId: string; start: number; end: number }[];
  bytesSent: number;
  bytesReceived: number;
  spec: { verifySteps: number; plainSteps?: number; proposed: number; accepted: number; acceptRate: number; meanAccepted: number; discardedBatches: number } | null;
}
interface State {
  room: string;
  ready: boolean;
  plan: { nodeId: string; start: number; end: number }[];
  peers: { id: string; transport?: string; rttMs: number | null }[];
  signalingPeers: string[];
}

async function launch(p: PW): Promise<Browser> {
  const args = [
    '--enable-unsafe-webgpu',
    '--disable-background-timer-throttling',
    '--disable-renderer-backgrounding',
    '--disable-backgrounding-occluded-windows',
    // same-machine WebRTC with plain host candidates (no mDNS names, no STUN request)
    '--disable-features=WebRtcHideLocalIpsWithMdns',
  ];
  let last: unknown;
  for (const channel of ['msedge', 'chrome']) {
    try {
      return await p.chromium.launch({ channel, headless: true, args });
    } catch (e) {
      last = e;
    }
  }
  throw last;
}

beforeAll(async () => {
  const pkg = modelPackage(MODEL);
  if (!pkg) {
    skipReason = `model package models/${MODEL} missing`;
    if (strict) throw new Error(skipReason);
    return;
  }
  try {
    pw = await import('playwright-core');
    browser = await launch(pw);
  } catch (e) {
    skipReason = `no Edge/Chrome for Playwright: ${e instanceof Error ? e.message : String(e)}`;
    if (strict) throw new Error(skipReason);
    return;
  }
  // --mode e2e: never bake an operator's .env.production (signaling / model URLs) into the test build
  execSync('npx vite build --mode e2e', { cwd: ROOT, stdio: 'pipe' });
  hub = await createStaticServer({ root: path.join(ROOT, 'dist/web'), mounts: [{ prefix: '/models/', root: path.join(ROOT, 'models') }] });
  sig = await createSignalingServer({ server: hub.server, path: '/signal' });
  base = hub.url;
}, 600_000);

afterAll(async () => {
  await browser?.close();
  await sig?.close();
  await hub?.close();
  if (report.length) {
    fs.mkdirSync(path.join(ROOT, 'results'), { recursive: true });
    fs.writeFileSync(path.join(ROOT, 'results/m3-browser-e2e.md'), report.join('\n') + '\n');
  }
});

const ctxPromise = () => browser!.newContext({ viewport: { width: 1440, height: 1000 } });
let context: import('playwright-core').BrowserContext | null = null;
async function page(url: string): Promise<Page> {
  context ??= await ctxPromise();
  const p = await context.newPage();
  p.on('pageerror', (e) => console.error(`[pageerror ${url}] ${e.message}`));
  await p.goto(url);
  return p;
}
const statusOf = (p: Page) => p.locator('#status').textContent().then((t) => t ?? '');
async function waitStatus(p: Page, re: RegExp, timeoutMs = 300_000): Promise<string> {
  const t0 = Date.now();
  for (;;) {
    const s = await statusOf(p);
    if (re.test(s)) return s;
    if (/エラー|できません|失敗|error/i.test(s)) throw new Error(`page status: ${s}`);
    if (Date.now() - t0 > timeoutMs) throw new Error(`timeout waiting for ${re}: last status "${s}"`);
    await new Promise((r) => setTimeout(r, 200));
  }
}
const state = (p: Page) => p.evaluate(() => (window as unknown as { __nmState: State }).__nmState);

async function openOrigin(): Promise<{ page: Page; invite: string }> {
  const p = await page(`${base}/?greedy&ice=none&dev=1&model=/models/${MODEL}/manifest.json`);
  await waitStatus(p, /準備OK/, 60_000);
  await setField(p, 'max-new', String(MAX_NEW));
  const invite = await p.inputValue('#invite-link');
  return { page: p, invite };
}
/** settings live in a collapsed <details>: set them the way a change by the user would */
async function setField(p: Page, id: string, value: string): Promise<void> {
  await p.evaluate(
    ([i, v]) => {
      const e = document.getElementById(i) as HTMLInputElement | HTMLSelectElement;
      e.value = v;
      e.dispatchEvent(new Event('change', { bubbles: true }));
    },
    [id, value] as const,
  );
}
const setSpec = (p: Page, mode: 'off' | 'adaptive' | 'fixed') => setField(p, 'spec', mode === 'off' ? 'off' : mode === 'fixed' ? 'ngram-fixed' : 'ngram');
async function newChat(p: Page): Promise<void> {
  await p.click('#new-chat');
}
async function openJoin(invite: string): Promise<Page> {
  const p = await page(invite);
  // Contribute mode: one tap
  await p.click('#contribute-join');
  await waitStatus(p, /参加しました/, 60_000);
  return p;
}
async function startMesh(p: Page, peers: number): Promise<State> {
  const t0 = Date.now();
  while ((await state(p)).signalingPeers.length < peers) {
    if (Date.now() - t0 > 30_000) throw new Error('joined tabs not visible to the origin');
    await new Promise((r) => setTimeout(r, 200));
  }
  await p.click('#start');
  await waitStatus(p, /準備完了/);
  return state(p);
}
async function ask(p: Page, during?: (progress: number) => Promise<void>): Promise<Last> {
  await p.evaluate(() => void ((window as unknown as { __nmLast?: unknown }).__nmLast = undefined));
  await p.fill('#prompt', PROMPT);
  await p.click('#send');
  const t0 = Date.now();
  for (;;) {
    const r = await p.evaluate(() => {
      const w = window as unknown as { __nmLast?: Last; __nmProgress?: number };
      return { last: w.__nmLast, progress: w.__nmProgress ?? 0 };
    });
    if (r.last) return r.last;
    if (during) await during(r.progress);
    if (Date.now() - t0 > 600_000) throw new Error('generation timeout');
    await new Promise((r2) => setTimeout(r2, 50));
  }
}

const specCell = (r: Last) =>
  r.spec ? `${r.spec.meanAccepted.toFixed(2)} tok/verify, ${(r.spec.acceptRate * 100).toFixed(0)}% accepted, ${r.spec.verifySteps} verify${r.spec.plainSteps ? ` + ${r.spec.plainSteps} plain` : ''} steps` : '—';
/** speculative modes measured against plain decoding: always K=4 drafts, and the adaptive number of drafts */
const SPEC_MODES = [
  ['fixed', 'n-gram, fixed K=4'],
  ['adaptive', 'n-gram, adaptive K≤4'],
] as const;

describe('browser mesh (headless Edge/Chrome, WebGPU + WebRTC + OPFS)', () => {
  let reference: Last | null = null;

  it('single node in the browser answers (reference); speculative decoding gives identical tokens', async (ctx) => {
    if (!browser) return ctx.skip();
    const o = await openOrigin();
    const st = await startMesh(o.page, 0);
    expect(st.plan).toEqual([{ nodeId: 'origin', start: 0, end: 28 }]);
    await setSpec(o.page, 'off');
    reference = await ask(o.page);
    expect(reference.tokens.length).toBeGreaterThan(8);
    expect(reference.recoveries.length).toBe(0);
    expect(reference.spec).toBeNull();
    const specRuns: [string, Last][] = [];
    for (const [mode, label] of SPEC_MODES) {
      await newChat(o.page);
      await setSpec(o.page, mode);
      const sp = await ask(o.page);
      expect(sp.tokens).toEqual(reference.tokens);
      expect(sp.spec!.verifySteps + (sp.spec!.plainSteps ?? 0)).toBeGreaterThan(0);
      if (mode === 'fixed') expect(sp.spec!.plainSteps ?? 0).toBe(0);
      specRuns.push([label, sp]);
    }
    const ua = await o.page.evaluate(() => navigator.userAgent);
    const gpu = await o.page.evaluate(async () => {
      const a = await (navigator as Navigator & { gpu: GPU }).gpu.requestAdapter();
      return a ? `${a.info.vendor} ${a.info.architecture}` : 'none';
    });
    report.push('# Browser end-to-end (measured)', '', `browser: ${ua}`, `GPU: ${gpu} (WebGPU), model: ${MODEL}, prompt: "${PROMPT}", greedy, max ${MAX_NEW} new tokens`, '');
    report.push('| run | plan | transports | speculative | prefill ms | decode tok/s | tokens vs single | wire B/token (out/in) | recoveries |', '|---|---|---|---|---|---|---|---|---|');
    report.push(`| single tab | origin[0,28) | — | off | ${reference.prefillMs.toFixed(0)} | ${reference.decodeTokPerSec.toFixed(2)} | (reference, ${reference.tokens.length} tok) | — | 0 |`);
    for (const [label, sp] of specRuns)
      report.push(`| single tab | origin[0,28) | — | ${label}: ${specCell(sp)} | ${sp.prefillMs.toFixed(0)} | ${sp.decodeTokPerSec.toFixed(2)} (${(sp.decodeTokPerSec / reference.decodeTokPerSec).toFixed(2)}×) | identical | — | 0 |`);
    await o.page.close();
  });

  it('origin + 2 contributing tabs over WebRTC: identical tokens without and with speculative decoding; UI screenshots', async (ctx) => {
    if (!browser || !reference) return ctx.skip();
    const o = await openOrigin();
    const j1 = await openJoin(o.invite);
    const j2 = await openJoin(o.invite);
    const st = await startMesh(o.page, 2);
    const remote = st.plan.filter((s) => s.nodeId !== 'origin');
    expect(remote.length).toBe(2);
    expect(st.peers.map((p) => p.transport)).toEqual(['rtc', 'rtc']);
    const planOf = (r: Last) => r.plan.map((s) => `${s.nodeId === 'origin' ? 'origin' : 'tab' + (remote.findIndex((x) => x.nodeId === s.nodeId) + 1)}[${s.start},${s.end})`).join(' → ');
    await setSpec(o.page, 'off');
    const r = await ask(o.page);
    expect(r.tokens).toEqual(reference.tokens);
    const n = r.tokens.length;
    report.push(`| origin + 2 tabs | ${planOf(r)} | rtc, rtc | off | ${r.prefillMs.toFixed(0)} | ${r.decodeTokPerSec.toFixed(2)} | identical (${n} tok) | ${(r.bytesSent / n).toFixed(0)} / ${(r.bytesReceived / n).toFixed(0)} (incl. prefill) | 0 |`);
    for (const [mode, label] of SPEC_MODES) {
      await newChat(o.page);
      await setSpec(o.page, mode);
      const sp = await ask(o.page);
      expect(sp.tokens).toEqual(reference.tokens);
      if (mode === 'fixed') expect(sp.spec!.verifySteps).toBeLessThan(sp.tokens.length);
      report.push(
        `| origin + 2 tabs | ${planOf(sp)} | rtc, rtc | ${label}: ${specCell(sp)} | ${sp.prefillMs.toFixed(0)} | ${sp.decodeTokPerSec.toFixed(2)} (${(sp.decodeTokPerSec / r.decodeTokPerSec).toFixed(2)}×) | identical | ${(sp.bytesSent / n).toFixed(0)} / ${(sp.bytesReceived / n).toFixed(0)} (incl. prefill) | 0 |`,
      );
    }

    // screenshots (desktop 1440, mobile 390): chat, Mesh Inspector, Add Device, Contribute, drawer
    fs.mkdirSync(path.join(ROOT, 'results'), { recursive: true });
    // after a resize the mobile drawer slides out (CSS transition): shoot once every transition has ended
    const shot = async (p: Page, name: string) => {
      await p.waitForTimeout(50);
      await p.evaluate(() => Promise.all(document.getAnimations().filter((a) => a.effect?.getTiming().iterations !== Infinity).map((a) => a.finished.catch(() => {}))));
      await p.screenshot({ path: path.join(ROOT, `results/m3-ui-${name}.png`) });
    };
    await o.page.setViewportSize({ width: 1440, height: 900 });
    await shot(o.page, 'desktop-chat');
    await o.page.click('#mesh-pill');
    await o.page.waitForTimeout(300);
    await shot(o.page, 'desktop-inspector');
    await o.page.keyboard.press('Escape');
    await o.page.click('#add-device');
    await o.page.waitForTimeout(300);
    await shot(o.page, 'desktop-add-device');
    await o.page.keyboard.press('Escape');
    await o.page.evaluate(() => (document.activeElement as HTMLElement | null)?.blur());
    await j1.setViewportSize({ width: 1440, height: 900 });
    await shot(j1, 'desktop-contribute');
    await o.page.setViewportSize({ width: 390, height: 844 });
    await o.page.waitForTimeout(300);
    await shot(o.page, 'mobile-chat');
    await o.page.click('#menu');
    await o.page.waitForTimeout(400);
    await shot(o.page, 'mobile-drawer');
    await j1.setViewportSize({ width: 390, height: 844 });
    await shot(j1, 'mobile-contribute');
    for (const p of [o.page, j1, j2]) await p.close();
  });

  it('closing the tab of Node 1 mid-answer (speculative decoding on): the origin heals and the tokens stay identical; tabs reuse the OPFS cache', async (ctx) => {
    if (!browser || !reference) return ctx.skip();
    const o = await openOrigin();
    const j1 = await openJoin(o.invite);
    const j2 = await openJoin(o.invite);
    const st = await startMesh(o.page, 2);
    await setSpec(o.page, 'fixed'); // every step a verify batch: the kill lands on one in flight
    const node1 = st.plan.find((s) => s.nodeId !== 'origin')!.nodeId;
    const ids = await Promise.all([j1, j2].map((j) => j.evaluate(() => (window as unknown as { __nmNodeId?: string }).__nmNodeId ?? '')));
    expect(ids).toContain(node1);
    // the contributing tabs loaded their layers from the OPFS cache filled by the previous test
    const joinStatus = await Promise.all([j1, j2].map(statusOf));
    const cachedHits = joinStatus.filter((s) => /OPFS キャッシュ/.test(s)).length;
    const victim = ids[0] === node1 ? j1 : j2;
    let killedAt = -1;
    const r = await ask(o.page, async (progress) => {
      if (killedAt < 0 && progress >= 12) {
        killedAt = progress;
        await victim.close({ runBeforeUnload: false });
      }
    });
    expect(killedAt).toBeGreaterThan(0);
    expect(r.recoveries.length).toBeGreaterThanOrEqual(1);
    expect(r.tokens).toEqual(reference.tokens);
    expect(r.plan.some((s) => s.nodeId === node1)).toBe(false);
    const rec = r.recoveries.map((x) => `step ${x.step}: ${x.ms.toFixed(0)} ms, replayed ${x.replayed} tok`).join('; ');
    report.push(
      `| failover: Node 1 tab closed after ${killedAt} tokens | ${r.plan.map((s) => `${s.nodeId === 'origin' ? 'origin' : 'tab2'}[${s.start},${s.end})`).join(' → ')} (after heal) | rtc | n-gram, fixed K=4: ${specCell(r)}${r.spec?.discardedBatches ? `, ${r.spec.discardedBatches} in-flight batch discarded` : ''} | ${r.prefillMs.toFixed(0)} | ${r.decodeTokPerSec.toFixed(2)} | identical (${r.tokens.length} tok) | — | ${rec} |`,
    );
    report.push('', `OPFS: ${cachedHits}/2 contributing tabs reported shards served from the OPFS cache on the second session.`);
    await o.page.setViewportSize({ width: 1440, height: 900 });
    await o.page.screenshot({ path: path.join(ROOT, 'results/m3-ui-desktop-healed.png') });
    await o.page.close();
    for (const p of [j1, j2]) if (!p.isClosed()) await p.close();
  });
});
