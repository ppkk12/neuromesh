/**
 * The launcher (`neuromesh-worker` with no arguments, or the single-file app): everything a non-technical user needs.
 *   1. starts the local API bridge (OpenAI + Anthropic) and the dashboard on http://127.0.0.1:11435/ui
 *   2. device pairing: opens <pool>/?pair=<code>; one click in the browser hands this PC a token of that account
 *   3. checks the hardware and recommends solo / LAN RPC / use-only
 *   4. fetches the official llama.cpp build and the chosen GGUF (resumable, bandwidth cap)
 *   5. lends by policy (smart idle / schedule / manual): starts llama-server + the pool worker, and pauses them at
 *      the first keyboard / mouse input or full-screen game (running jobs move to another worker and continue)
 * Zero-log: prompts and outputs are never printed or written; the dashboard shows counts and speeds only.
 */
import { type ChildProcess, spawn } from 'node:child_process';
import { readFileSync, statSync } from 'node:fs';
import path from 'node:path';
import QRCode from 'qrcode';
import { MODEL_LABEL, RECOMMENDED_MODELS, modelById } from '../src/pool/constants.js';
import { poolWsUrl } from '../src/pool/client.js';
import { type LauncherConfig, Store, sanitizeConfig } from './config.js';
import { dashboardRoutes } from './dashboard.js';
import { Downloader, type DlProgress, hfUrl } from './download.js';
import { ggufLayers } from './gguf.js';
import { type Hardware, detectHardware, deviceLabel, diskFreeGiB } from './hw.js';
import { type Activity, type ActivityProbe, systemActivity } from './idle.js';
import { llamaArgs, llamaHealthy } from './llama.js';
import { type LlamaInstall, installLlama, installedLlama, latestPick } from './llamacpp.js';
import { type Decision, decide } from './policy.js';
import { type Recommendation, backendFor, nCpuMoeFor, recommend, vramFor } from './recommend.js';
import { type ServeHandle, startServe } from './serve.js';
import { type WorkerHandle, runWorker } from './worker.js';

export type LendState = 'off' | 'waiting' | 'loading' | 'on' | 'error';

export interface LauncherOptions {
  store: Store;
  server: string;
  port: number;
  /** open the browser (dashboard, pairing page) */
  open: boolean;
  version: string;
  log(s: string): void;
  /** tests: activity source (default: the OS probe, or NEUROMESH_FAKE_ACTIVITY file) */
  probe?: ActivityProbe;
  /** tests: hardware override */
  hardware?: Hardware;
  tickMs?: number;
  fetch?: typeof fetch;
}

export interface PairingState {
  status: 'pending' | 'approved' | 'expired' | 'error';
  code: string;
  url: string;
  expiresAt: number;
  error?: string;
}

/** open a URL in the default browser */
export function openUrl(url: string): void {
  if (!/^https?:\/\//.test(url)) return;
  const [cmd, args] =
    process.platform === 'win32' ? ['rundll32.exe', ['url.dll,FileProtocolHandler', url]]
    : process.platform === 'darwin' ? ['open', [url]]
    : ['xdg-open', [url]];
  try {
    spawn(cmd, args, { stdio: 'ignore', detached: true, windowsHide: true }).unref();
  } catch {
    /* no browser: the URL is printed too */
  }
}

/** NEUROMESH_FAKE_ACTIVITY=<json file> {"idleSeconds":n,"fullscreen":b} (tests, demos) */
class FileActivity implements ActivityProbe {
  readonly kind = 'file';
  constructor(private readonly file: string) {}
  async read(): Promise<Activity> {
    try {
      const j = JSON.parse(readFileSync(this.file, 'utf8')) as Partial<Activity>;
      return { idleSeconds: typeof j.idleSeconds === 'number' ? j.idleSeconds : null, fullscreen: j.fullscreen === true };
    } catch {
      return { idleSeconds: null, fullscreen: false };
    }
  }
  close(): void {}
}

export class Launcher {
  cfg: LauncherConfig;
  token: string;
  hw: Hardware | null = null;
  rec: Recommendation | null = null;
  llamaInst: LlamaInstall | undefined;
  readonly dashKey: string;
  bridge: ServeHandle | null = null;

  lend: { state: LendState; detail: string; since: number } = { state: 'off', detail: '準備中', since: Date.now() };
  decision: Decision = { lend: false, reason: '準備中' };
  activity: Activity = { idleSeconds: null, fullscreen: false };
  pairing: PairingState | null = null;
  credit: { balance: number; tierName: string; priority: boolean; linked: boolean } | null = null;
  poolStats: Record<string, unknown> | null = null;
  setup: { phase: 'llama' | 'model' | null; error?: string } = { phase: null };
  llamaError: string | undefined;

  private readonly probe: ActivityProbe;
  private readonly dl: Downloader;
  private readonly f: typeof fetch;
  private worker: WorkerHandle | null = null;
  private llama: { proc: ChildProcess | null; url: string; external: boolean } | null = null;
  private switching: Promise<void> | null = null;
  private loadAbort: AbortController | null = null;
  private timers: ReturnType<typeof setInterval>[] = [];
  private pollTimer: ReturnType<typeof setTimeout> | null = null;
  private stopped = false;

  constructor(readonly o: LauncherOptions) {
    this.cfg = o.store.loadConfig();
    this.token = o.store.token().token;
    this.f = o.fetch ?? fetch;
    const fake = process.env.NEUROMESH_FAKE_ACTIVITY;
    this.probe = o.probe ?? (fake ? new FileActivity(fake) : systemActivity());
    this.dl = new Downloader({ concurrency: 2, limitMBps: this.cfg.bandwidthMBps, fetch: this.f });
    this.dashKey = crypto.randomUUID();
    this.llamaInst = installedLlama(o.store.path('llama.cpp'));
  }

  get dashboardUrl(): string {
    return `http://127.0.0.1:${this.o.port}/ui`;
  }

  async start(): Promise<void> {
    this.bridge = await startServe({
      server: poolWsUrl(this.o.server, 'client'), token: this.token, host: '127.0.0.1', port: this.o.port, log: this.o.log,
      extra: dashboardRoutes(this),
    });
    this.o.log(`dashboard: ${this.dashboardUrl}  (close this window to stop)`);
    // the pairing dialog shows this PC's label: give the hardware check a few seconds first
    await Promise.race([this.detect(), new Promise((r) => setTimeout(r, 12_000))]);
    void this.refreshRemote();
    this.timers.push(setInterval(() => void this.tick(), this.o.tickMs ?? 2000));
    this.timers.push(setInterval(() => void this.refreshRemote(), 15_000));
    if (this.o.open) openUrl(this.dashboardUrl);
    if (!this.cfg.paired) await this.startPairing(this.o.open).catch((e: unknown) => this.o.log(`pairing: ${String(e)}`));
    await this.tick();
  }

  async detect(): Promise<void> {
    this.hw = this.o.hardware ?? (await detectHardware(this.o.store.dir).catch(() => null));
    if (!this.hw) return;
    this.hw.diskFreeGiB = diskFreeGiB(this.o.store.dir);
    this.rec = recommend(this.hw);
    // first run: preselect the recommendation (nothing is downloaded before the user clicks)
    if (!this.cfg.modelId && this.rec.modelId && !this.cfg.llamaUrl) this.cfg.modelId = this.rec.modelId;
  }

  // ---- config ------------------------------------------------------------------------------------------------------
  updateConfig(patch: unknown): LauncherConfig {
    const before = this.cfg;
    this.cfg = sanitizeConfig({ ...before, ...(typeof patch === 'object' && patch ? patch : {}) }, before);
    this.o.store.saveConfig(this.cfg);
    this.dl.setLimit(this.cfg.bandwidthMBps);
    // llama-server settings changed: reload on the next tick
    const reload = ['llamaUrl', 'rpcPeers', 'ctx', 'slots', 'modelId'].some((k) => JSON.stringify(before[k as keyof LauncherConfig]) !== JSON.stringify(this.cfg[k as keyof LauncherConfig]));
    if (reload && this.lend.state !== 'off' && this.lend.state !== 'waiting') void this.stopLending('設定を変更したので再起動します', true);
    void this.tick();
    return this.cfg;
  }

  // ---- remote state (credit, pool) ---------------------------------------------------------------------------------
  private async api(p: string, init: RequestInit = {}, auth = true): Promise<Response> {
    const headers = new Headers(init.headers);
    if (auth) headers.set('authorization', `Bearer ${this.token}`);
    if (init.body) headers.set('content-type', 'application/json');
    return this.f(`${this.o.server.replace(/\/+$/, '')}${p}`, { ...init, headers });
  }

  async refreshRemote(): Promise<void> {
    try {
      const [c, s] = await Promise.all([this.api('/api/credit'), this.api('/api/pool', {}, false)]);
      if (c.ok) this.credit = (await c.json()) as NonNullable<Launcher['credit']>;
      if (s.ok) this.poolStats = (await s.json()) as Record<string, unknown>;
    } catch {
      /* offline: keep the last values */
    }
  }

  /** one-time link code for a phone / browser (+ QR) */
  async linkCode(): Promise<{ code: string; url: string; qr: string; expiresAt: number }> {
    const r = await this.api('/api/link', { method: 'POST' });
    if (!r.ok) throw new Error(`link: HTTP ${r.status}`);
    const j = (await r.json()) as { code: string; expiresAt: number };
    const url = `${this.o.server.replace(/\/+$/, '')}/#link=${j.code}`;
    const qr = await QRCode.toString(url, { type: 'svg', margin: 1, errorCorrectionLevel: 'M', color: { dark: '#1d1d1f', light: '#ffffff' } });
    return { code: j.code, url, qr, expiresAt: j.expiresAt };
  }

  // ---- device pairing -----------------------------------------------------------------------------------------------
  async startPairing(open: boolean): Promise<PairingState> {
    if (this.pollTimer) clearTimeout(this.pollTimer);
    const device = this.hw ? deviceLabel(this.hw) : `${process.platform} PC`;
    const r = await this.api('/api/pair/start', { method: 'POST', body: JSON.stringify({ device }) }, false);
    if (!r.ok) throw new Error(`pair/start: HTTP ${r.status}`);
    const j = (await r.json()) as { code: string; secret: string; expiresAt: number };
    const url = `${this.o.server.replace(/\/+$/, '')}/?pair=${j.code}`;
    this.pairing = { status: 'pending', code: j.code, url, expiresAt: j.expiresAt };
    this.o.log(`pairing: approve this PC in the browser → ${url}`);
    if (open) openUrl(url);
    const secret = j.secret;
    const poll = async () => {
      if (this.stopped || !this.pairing || this.pairing.code !== j.code) return;
      try {
        const pr = await this.api('/api/pair/poll', { method: 'POST', body: JSON.stringify({ code: j.code, secret, token: this.token }) }, false);
        if (pr.status === 404) {
          this.pairing.status = 'expired';
          return;
        }
        const pj = (await pr.json()) as { status: string; token?: string };
        if (pj.status === 'approved' && pj.token) {
          await this.adoptToken(pj.token);
          this.pairing.status = 'approved';
          this.o.log('pairing: approved — this PC now earns credit for your browser account');
          return;
        }
      } catch {
        /* network blip: keep polling */
      }
      if (Date.now() < j.expiresAt) this.pollTimer = setTimeout(() => void poll(), 2000);
      else if (this.pairing) this.pairing.status = 'expired';
    };
    this.pollTimer = setTimeout(() => void poll(), 1500);
    return this.pairing;
  }

  private async adoptToken(t: string): Promise<void> {
    this.o.store.saveToken(t);
    this.token = t;
    this.cfg = { ...this.cfg, paired: true };
    this.o.store.saveConfig(this.cfg);
    this.bridge?.setToken(t);
    // a running worker re-registers under the new token
    if (this.worker) {
      this.worker.stop();
      this.worker = null;
      if (this.llama) this.startWorker(this.llama.url);
    }
    await this.refreshRemote();
  }

  // ---- model / llama.cpp setup ------------------------------------------------------------------------------------------
  modelDir(id: string): string {
    return this.o.store.path('models', id);
  }

  /** first shard path if every file of the model is complete */
  modelReady(id: string): string | undefined {
    const m = modelById(id);
    if (!m) return undefined;
    const dir = this.modelDir(id);
    for (const f of m.files) {
      const p = path.join(dir, f.saveAs ?? path.basename(f.path));
      try {
        if (statSync(p).size !== f.bytes) return undefined;
      } catch {
        return undefined;
      }
    }
    return path.join(dir, m.file);
  }

  downloadProgress(): (DlProgress & { phase: 'llama' | 'model' | null }) | null {
    const p = this.dl.progress();
    if (p.state === 'idle' && !this.setup.phase) return null;
    return { ...p, phase: this.setup.phase, ...(this.setup.error ? { error: this.setup.error } : {}) };
  }

  /** fetch llama.cpp (if missing) and the chosen model; resumes partial files */
  async runSetup(modelId: string): Promise<void> {
    const m = modelById(modelId);
    if (!m) throw new Error('unknown model');
    if (this.setup.phase) return;
    if (this.cfg.modelId !== modelId) this.updateConfig({ modelId });
    this.setup = { phase: null };
    try {
      if (!this.llamaInst) {
        if (!this.hw) await this.detect();
        if (!this.hw) throw new Error('hardware check failed');
        this.setup.phase = 'llama';
        const pick = await latestPick(this.hw, backendFor(this.hw), this.f);
        this.o.log(`llama.cpp: downloading ${pick.main.name}${pick.runtime ? ` + ${pick.runtime.name}` : ''}`);
        this.llamaInst = await installLlama(this.o.store.path('llama.cpp'), pick, this.dl);
        this.o.log(`llama.cpp ${pick.tag} (${pick.backend}) ready`);
      }
      const dir = this.modelDir(m.id);
      const items = m.files.map((f) => ({ name: f.saveAs ?? path.basename(f.path), url: hfUrl(m.repo, f.path, m.revision), dest: path.join(dir, f.saveAs ?? path.basename(f.path)), bytes: f.bytes }));
      const left = items.reduce((a, it) => {
        let have = 0;
        try { have = statSync(it.dest).size; } catch { try { have = statSync(`${it.dest}.part`).size; } catch { /* none */ } }
        return a + Math.max(0, it.bytes - have);
      }, 0);
      const free = diskFreeGiB(this.o.store.dir) * 1024 ** 3;
      if (left > free - 2 * 1024 ** 3) throw new Error(`空きディスクが足りません（あと ${Math.ceil(left / 1e9)} GB 必要 / 空き ${Math.floor(free / 1e9)} GB）`);
      this.setup.phase = 'model';
      this.o.log(`model: downloading ${m.repo} (${m.sizeGB} GB, resumable)`);
      await this.dl.start(items);
      this.o.log('model: download complete');
      this.setup.phase = null;
    } catch (e) {
      if (this.dl.progress().state === 'paused') return;
      this.setup.error = e instanceof Error ? e.message : String(e);
      this.setup.phase = null;
      this.o.log(`setup: ${this.setup.error}`);
    } finally {
      void this.tick();
    }
  }

  pauseDownload(): void {
    this.dl.pause();
  }

  resumeDownload(): void {
    if (this.cfg.modelId) {
      this.setup.phase = null;
      void this.runSetup(this.cfg.modelId);
    }
  }

  // ---- lending ------------------------------------------------------------------------------------------------------
  /** can lend right now: an external llama-server, or llama.cpp + a complete model */
  readiness(): { ok: boolean; why?: string } {
    if (this.cfg.llamaUrl) return { ok: true };
    if (!this.cfg.modelId) return { ok: false, why: 'モデルが選ばれていません' };
    if (!this.llamaInst) return { ok: false, why: 'llama.cpp がまだありません（「このモデルで始める」で自動取得）' };
    if (!this.modelReady(this.cfg.modelId)) return { ok: false, why: 'モデルをダウンロードしてください' };
    return { ok: true };
  }

  async tick(): Promise<void> {
    if (this.stopped) return;
    this.activity = await this.probe.read();
    this.decision = decide(this.cfg, this.activity, new Date());
    const ready = this.readiness();
    const want = this.decision.lend && ready.ok;
    if (this.switching) return;
    if (want && (this.lend.state === 'off' || this.lend.state === 'waiting' || this.lend.state === 'error')) {
      if (this.lend.state === 'error' && Date.now() - this.lend.since < 60_000) return;
      this.switching = this.startLending().finally(() => (this.switching = null));
    } else if (!want && (this.lend.state === 'on' || this.lend.state === 'loading')) {
      this.switching = this.stopLending(ready.ok ? this.decision.reason : ready.why ?? '').finally(() => (this.switching = null));
    } else if (!want) {
      this.setLend(this.decision.lend ? 'off' : 'waiting', ready.ok ? this.decision.reason : ready.why ?? '');
    }
  }

  private setLend(state: LendState, detail: string): void {
    if (this.lend.state !== state) this.lend = { state, detail, since: Date.now() };
    else this.lend.detail = detail;
  }

  private startWorker(llamaUrl: string): void {
    const backend = this.hw ? backendFor(this.hw) : 'cpu';
    this.worker = runWorker({
      server: poolWsUrl(this.o.server, 'worker'), token: this.token, llamaUrl,
      vramGiB: this.hw ? Math.round(vramFor(this.hw, backend)) : 0, ramGiB: this.hw ? Math.round(this.hw.ramGiB) : 0,
      ...(this.cfg.llamaUrl ? {} : { ctx: this.cfg.ctx, slots: this.cfg.slots }),
      rpcPeers: this.cfg.rpcPeers.length, version: this.o.version, verbose: false, log: this.o.log,
    });
  }

  private async startLending(): Promise<void> {
    this.llamaError = undefined;
    try {
      if (!this.llama) {
        if (this.cfg.llamaUrl) {
          this.llama = { proc: null, url: this.cfg.llamaUrl, external: true };
        } else {
          this.setLend('loading', 'llama-server でモデルを読み込み中（大きいモデルは数分かかります）');
          this.llama = await this.spawnManaged();
        }
      }
      if (!(await llamaHealthy(this.llama.url))) throw new Error('llama-server is not healthy');
      if (!this.worker) this.startWorker(this.llama.url);
      this.setLend('on', this.decision.reason);
      this.o.log(`lending: on (${this.decision.reason})`);
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      if (msg === 'aborted') return;
      this.llamaError = msg.slice(0, 2000);
      this.killLlama();
      this.setLend('error', 'llama-server を起動できませんでした（1 分後に再試行）');
      this.o.log(`lending: failed to start llama-server: ${msg.split('\n')[0]}`);
    }
  }

  /** pause: leave the pool (its running jobs are requeued and continue elsewhere), optionally free the memory */
  async stopLending(reason: string, forceUnload = false): Promise<void> {
    this.loadAbort?.abort();
    if (this.worker) {
      this.worker.stop();
      this.worker = null;
    }
    if (this.llama && !this.llama.external && (this.cfg.freeMemoryOnPause || forceUnload)) this.killLlama();
    if (this.llama?.external) this.llama = null;
    this.setLend(this.cfg.enabled ? 'waiting' : 'off', reason);
    this.o.log(`lending: paused (${reason})`);
  }

  private killLlama(): void {
    try {
      this.llama?.proc?.kill();
    } catch {
      /* gone */
    }
    this.llama = null;
  }

  /** start llama-server with --fit; if it fails to load, retry with more MoE experts kept in RAM */
  private async spawnManaged(): Promise<{ proc: ChildProcess; url: string; external: false }> {
    const m = modelById(this.cfg.modelId)!;
    const model = this.modelReady(m.id)!;
    const bin = this.llamaInst!.server;
    const backend = this.hw ? backendFor(this.hw) : 'cpu';
    const vram = this.hw ? vramFor(this.hw, backend) : 0;
    const layers = (await ggufLayers(model)) ?? 48;
    const ac = new AbortController();
    this.loadAbort = ac;
    const attempts: Array<number | undefined> = [undefined];
    const base = nCpuMoeFor((m.backboneGB * 1e9) / 1024 ** 3, vram, layers);
    for (const extra of [0, 6, 12]) attempts.push(Math.min(layers, base + extra));
    let last = '';
    for (const nCpuMoe of attempts) {
      if (ac.signal.aborted) throw new Error('aborted');
      const port = 18080 + Math.floor(Math.random() * 1000);
      const args = llamaArgs({
        bin, model, port, ctx: this.cfg.ctx, slots: this.cfg.slots, rpcPeers: this.cfg.rpcPeers, extra: [], showLog: false,
        ...(nCpuMoe === undefined ? { fit: true } : { ngl: 999, nCpuMoe }),
      });
      const proc = spawn(bin, args, { cwd: path.dirname(bin), stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
      const tail: string[] = [];
      const keep = (d: Buffer) => {
        for (const l of d.toString().split(/\r?\n/)) if (l) { tail.push(l); if (tail.length > 30) tail.shift(); }
      };
      proc.stdout?.on('data', keep);
      proc.stderr?.on('data', keep);
      const kill = () => { try { proc.kill(); } catch { /* gone */ } };
      process.once('exit', kill);
      const url = `http://127.0.0.1:${port}`;
      for (;;) {
        if (ac.signal.aborted) { kill(); throw new Error('aborted'); }
        if (proc.exitCode !== null || proc.signalCode !== null) break;
        if (await llamaHealthy(url)) return { proc, url, external: false };
        await new Promise((r) => setTimeout(r, 1000));
      }
      last = tail.slice(-12).join('\n');
      this.o.log(`llama-server exited while loading${nCpuMoe === undefined ? ' (--fit)' : ` (--n-cpu-moe ${nCpuMoe})`}; retrying with more experts in RAM`);
    }
    throw new Error(`llama-server could not load the model:\n${last}`);
  }

  // ---- dashboard state ------------------------------------------------------------------------------------------------
  snapshot(): Record<string, unknown> {
    const w = this.worker?.stats;
    const p = this.pairing;
    return {
      version: this.o.version,
      model: MODEL_LABEL,
      server: this.o.server,
      port: this.o.port,
      apiBase: `http://127.0.0.1:${this.o.port}/v1`,
      anthropicBase: `http://127.0.0.1:${this.o.port}`,
      config: this.cfg,
      decision: this.decision,
      activity: { ...this.activity, probe: this.probe.kind },
      lend: this.lend,
      readiness: this.readiness(),
      hw: this.hw,
      rec: this.rec,
      models: RECOMMENDED_MODELS.map((m) => ({ id: m.id, repo: m.repo, sizeGB: m.sizeGB, backboneGB: m.backboneGB, note: m.note, ready: Boolean(this.modelReady(m.id)) })),
      llamaCpp: this.llamaInst ? { tag: this.llamaInst.tag, backend: this.llamaInst.backend } : null,
      llamaServer: this.llama ? { status: this.llama.external ? 'external' : 'ready', url: this.llama.url } : { status: this.lend.state === 'loading' ? 'loading' : this.llamaError ? 'error' : 'stopped', ...(this.llamaError ? { error: this.llamaError } : {}) },
      download: this.downloadProgress(),
      worker: w ? { connected: w.connected, jobs: w.jobs, tokens: w.tokens, active: w.active, lastTps: w.lastTps, workerId: w.workerId } : null,
      pool: this.poolStats,
      credit: this.credit,
      bridge: this.bridge?.pool() ?? null,
      pairing: p ? { status: p.status, code: p.code, url: p.url, expiresAt: p.expiresAt } : null,
      paired: this.cfg.paired,
    };
  }

  async stop(): Promise<void> {
    this.stopped = true;
    for (const t of this.timers) clearInterval(t);
    if (this.pollTimer) clearTimeout(this.pollTimer);
    this.dl.pause();
    await this.stopLending('終了');
    this.killLlama();
    this.probe.close();
    this.bridge?.close();
  }
}

