/**
 * Resumable, parallel downloader for the split GGUF files and llama.cpp archives.
 *  - every file is written to `<dest>.part` and renamed when complete; a `.part` left by an earlier run (PC closed,
 *    network lost, launcher quit) is continued with an HTTP Range request, so nothing is fetched twice
 *  - a server that ignores Range (200 instead of 206) restarts that file from zero
 *  - several files at once (`concurrency`), one shared bandwidth cap in MB/s (0 = unlimited), live progress
 *  - pause() aborts the transfers and keeps the `.part` files; resume() continues them
 */
import { mkdir, open, rename, rm, stat } from 'node:fs/promises';
import path from 'node:path';

export interface DlItem {
  name: string;
  url: string;
  dest: string;
  /** expected size (verified at the end); learned from the server when absent */
  bytes?: number;
}

export type DlState = 'idle' | 'running' | 'paused' | 'done' | 'error';

export interface DlFileProgress {
  name: string;
  done: number;
  total: number;
  state: 'wait' | 'run' | 'done' | 'error';
}

export interface DlProgress {
  state: DlState;
  done: number;
  total: number;
  /** bytes per second (smoothed) */
  bps: number;
  etaSec: number | null;
  limitMBps: number;
  error?: string;
  files: DlFileProgress[];
}

export interface DownloaderOptions {
  concurrency?: number;
  /** MB/s, 0 = unlimited */
  limitMBps?: number;
  retries?: number;
  fetch?: typeof fetch;
  userAgent?: string;
  /** first retry delay (ms), doubled per attempt */
  retryBaseMs?: number;
}

class Limiter {
  private tokens = 0;
  private last = Date.now();
  private chain: Promise<void> = Promise.resolve();
  constructor(public bytesPerSec: number) {}

  take(n: number): Promise<void> {
    if (this.bytesPerSec <= 0) return Promise.resolve();
    this.chain = this.chain.then(async () => {
      const rate = this.bytesPerSec;
      if (rate <= 0) return;
      const now = Date.now();
      this.tokens = Math.min(rate / 2, this.tokens + ((now - this.last) / 1000) * rate);
      this.last = now;
      this.tokens -= n;
      if (this.tokens < 0) {
        await new Promise((r) => setTimeout(r, (-this.tokens / rate) * 1000));
        this.tokens = 0;
        this.last = Date.now();
      }
    });
    return this.chain;
  }
}

class Fatal extends Error {}
class Paused extends Error {}

const sleep = (ms: number, signal?: AbortSignal) =>
  new Promise<void>((resolve, reject) => {
    const t = setTimeout(resolve, ms);
    signal?.addEventListener('abort', () => {
      clearTimeout(t);
      reject(new Paused('paused'));
    }, { once: true });
  });

async function sizeOf(p: string): Promise<number> {
  try {
    return (await stat(p)).size;
  } catch {
    return -1;
  }
}

export class Downloader {
  private items: DlItem[] = [];
  private files: DlFileProgress[] = [];
  private state: DlState = 'idle';
  private error: string | undefined;
  private ac: AbortController | null = null;
  private readonly limiter: Limiter;
  private readonly fetch: typeof fetch;
  private bps = 0;
  private sampleAt = Date.now();
  private sampleBytes = 0;
  private running: Promise<void> | null = null;

  constructor(private readonly o: DownloaderOptions = {}) {
    this.limiter = new Limiter((o.limitMBps ?? 0) * 1e6);
    this.fetch = o.fetch ?? fetch;
  }

  setLimit(mbps: number): void {
    this.limiter.bytesPerSec = Math.max(0, mbps) * 1e6;
  }

  progress(): DlProgress {
    const done = this.files.reduce((a, f) => a + f.done, 0);
    const total = this.files.reduce((a, f) => a + f.total, 0);
    const now = Date.now();
    if (now - this.sampleAt > 5000) this.bps = 0;
    return {
      state: this.state,
      done,
      total,
      bps: Math.round(this.bps),
      etaSec: this.bps > 0 && total > done ? Math.round((total - done) / this.bps) : null,
      limitMBps: this.limiter.bytesPerSec / 1e6,
      ...(this.error ? { error: this.error } : {}),
      files: this.files.map((f) => ({ ...f })),
    };
  }

  /** download (or continue) every item; resolves when all are complete, rejects on a fatal error or pause */
  start(items: DlItem[]): Promise<void> {
    if (this.state === 'running' && this.running) return this.running;
    this.items = items;
    this.files = items.map((i) => ({ name: i.name, done: 0, total: i.bytes ?? 0, state: 'wait' }));
    return this.run();
  }

  pause(): void {
    if (this.state !== 'running') return;
    this.state = 'paused';
    this.ac?.abort();
  }

  resume(): Promise<void> {
    if (this.state === 'running' && this.running) return this.running;
    if (!this.items.length) return Promise.resolve();
    return this.run();
  }

  private run(): Promise<void> {
    this.state = 'running';
    this.error = undefined;
    const ac = new AbortController();
    this.ac = ac;
    const queue = this.items.map((it, i) => ({ it, f: this.files[i]! }));
    const n = Math.max(1, this.o.concurrency ?? 2);
    const worker = async () => {
      for (;;) {
        const next = queue.shift();
        if (!next) return;
        await this.one(next.it, next.f, ac.signal);
      }
    };
    this.running = (async () => {
      try {
        await Promise.all(Array.from({ length: n }, worker));
        this.state = 'done';
      } catch (e) {
        ac.abort();
        if (e instanceof Paused || this.state === 'paused') {
          this.state = 'paused';
          throw new Paused('paused');
        }
        this.state = 'error';
        this.error = e instanceof Error ? e.message : String(e);
        throw e;
      } finally {
        this.running = null;
      }
    })();
    this.running.catch(() => { /* surfaced through progress() / the caller */ });
    return this.running;
  }

  private count(n: number): void {
    const now = Date.now();
    this.sampleBytes += n;
    const dt = now - this.sampleAt;
    if (dt >= 1000) {
      const inst = (this.sampleBytes / dt) * 1000;
      this.bps = this.bps ? this.bps * 0.6 + inst * 0.4 : inst;
      this.sampleAt = now;
      this.sampleBytes = 0;
    }
  }

  private async one(it: DlItem, f: DlFileProgress, signal: AbortSignal): Promise<void> {
    await mkdir(path.dirname(it.dest), { recursive: true });
    const have = await sizeOf(it.dest);
    if (have >= 0 && (it.bytes === undefined || have === it.bytes)) {
      f.done = f.total = have;
      f.state = 'done';
      return;
    }
    const part = `${it.dest}.part`;
    const retries = this.o.retries ?? 8;
    for (let attempt = 0; ; attempt++) {
      if (signal.aborted) throw new Paused('paused');
      try {
        await this.transfer(it, f, part, signal);
        f.state = 'done';
        return;
      } catch (e) {
        if (signal.aborted || e instanceof Paused) throw new Paused('paused');
        if (e instanceof Fatal || attempt >= retries) {
          f.state = 'error';
          throw new Error(`${it.name}: ${e instanceof Error ? e.message : String(e)}`);
        }
        f.state = 'wait';
        await sleep(Math.min(30_000, (this.o.retryBaseMs ?? 1000) * 2 ** attempt), signal);
      }
    }
  }

  private async transfer(it: DlItem, f: DlFileProgress, part: string, signal: AbortSignal): Promise<void> {
    let have = Math.max(0, await sizeOf(part));
    if (it.bytes !== undefined && have > it.bytes) {
      await rm(part, { force: true });
      have = 0;
    }
    f.done = have;
    if (it.bytes !== undefined && have === it.bytes) return this.finish(it, f, part);
    f.state = 'run';
    const headers: Record<string, string> = { 'user-agent': this.o.userAgent ?? 'neuromesh-launcher' };
    if (have > 0) headers.range = `bytes=${have}-`;
    const res = await this.fetch(it.url, { headers, signal, redirect: 'follow' });
    if (res.status === 416 && have > 0) {
      // nothing past our end: complete if the size matches, otherwise start over
      const total = Number(/\/(\d+)$/.exec(res.headers.get('content-range') ?? '')?.[1] ?? it.bytes ?? -1);
      if (total === have) {
        f.total = total;
        return this.finish(it, f, part);
      }
      await rm(part, { force: true });
      throw new Error('range not satisfiable, restarting');
    }
    if (res.status >= 400 && res.status < 500 && res.status !== 408 && res.status !== 429) throw new Fatal(`HTTP ${res.status}`);
    if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);
    let append = false;
    if (res.status === 206) {
      const m = /bytes\s+(\d+)-\d+\/(\d+|\*)/i.exec(res.headers.get('content-range') ?? '');
      if (!m || Number(m[1]) !== have) throw new Error('unexpected content-range');
      if (m[2] !== '*') f.total = Number(m[2]);
      append = true;
    } else {
      // full body: the server ignored Range (or we asked from 0)
      have = 0;
      f.done = 0;
      const len = Number(res.headers.get('content-length') ?? NaN);
      if (Number.isFinite(len)) f.total = len;
    }
    if (it.bytes !== undefined && f.total && f.total !== it.bytes) throw new Fatal(`size on the server is ${f.total}, expected ${it.bytes}`);
    if (!f.total && it.bytes) f.total = it.bytes;
    const fh = await open(part, append ? 'a' : 'w');
    try {
      const reader = res.body.getReader();
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        await this.limiter.take(value.byteLength);
        await fh.write(value);
        f.done += value.byteLength;
        this.count(value.byteLength);
      }
    } finally {
      await fh.close();
    }
    if (f.total && f.done !== f.total) throw new Error(`incomplete (${f.done}/${f.total})`);
    return this.finish(it, f, part);
  }

  private async finish(it: DlItem, f: DlFileProgress, part: string): Promise<void> {
    const size = await sizeOf(part);
    if (it.bytes !== undefined && size !== it.bytes) {
      await rm(part, { force: true });
      throw new Error(`size mismatch (${size}/${it.bytes}), restarting`);
    }
    await rename(part, it.dest);
    f.done = f.total = size;
    f.state = 'done';
  }
}

/** Hugging Face file URL */
export const hfUrl = (repo: string, file: string, revision = 'main'): string =>
  `https://huggingface.co/${repo}/resolve/${revision}/${file.split('/').map(encodeURIComponent).join('/')}`;

