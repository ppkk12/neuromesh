/**
 * Resumable downloader against a local HTTP server with Range support: complete download, a connection dropped
 * mid-file (retried with Range), pause -> a NEW downloader (as after closing the PC) continues the .part file, a
 * server that ignores Range, a size mismatch, the bandwidth cap and several files in parallel.
 */
import { randomBytes } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { Downloader, hfUrl } from '../../cli/download.js';

interface Srv {
  url: string;
  ranges: string[];
  /** drop the connection after this many bytes (once) */
  dropAfter: number;
  ignoreRange: boolean;
  /** bytes per second sent by the server (0 = as fast as possible) */
  rate: number;
  close(): Promise<void>;
}

const FILES: Record<string, Buffer> = { a: randomBytes(3 * 1024 * 1024 + 123), b: randomBytes(700_000), c: randomBytes(900_000) };

async function server(): Promise<Srv> {
  const s: Srv = { url: '', ranges: [], dropAfter: 0, ignoreRange: false, rate: 0, close: async () => {} };
  const srv = http.createServer(async (req, res) => {
    const body = FILES[(req.url ?? '/').slice(1)];
    if (!body) return void res.writeHead(404).end();
    const range = req.headers.range;
    s.ranges.push(range ?? '');
    let start = 0;
    if (range && !s.ignoreRange) {
      const m = /bytes=(\d+)-/.exec(range);
      start = Number(m?.[1] ?? 0);
      if (start >= body.length) return void res.writeHead(416, { 'content-range': `bytes */${body.length}` }).end();
      res.writeHead(206, { 'content-length': body.length - start, 'content-range': `bytes ${start}-${body.length - 1}/${body.length}`, 'accept-ranges': 'bytes' });
    } else {
      res.writeHead(200, { 'content-length': body.length, 'accept-ranges': 'bytes' });
    }
    const drop = s.dropAfter;
    s.dropAfter = 0;
    let sent = 0;
    for (let o = start; o < body.length; o += 64 * 1024) {
      const chunk = body.subarray(o, Math.min(body.length, o + 64 * 1024));
      if (drop && sent + chunk.length > drop) {
        res.write(chunk.subarray(0, drop - sent));
        await new Promise((r) => setTimeout(r, 20));
        req.socket.destroy();
        return;
      }
      if (!res.write(chunk)) await new Promise((r) => res.once('drain', r));
      sent += chunk.length;
      if (s.rate) await new Promise((r) => setTimeout(r, (chunk.length / s.rate) * 1000));
      if (res.destroyed) return;
    }
    res.end();
  });
  await new Promise<void>((r) => srv.listen(0, '127.0.0.1', r));
  s.url = `http://127.0.0.1:${(srv.address() as AddressInfo).port}`;
  s.close = () => new Promise((r) => { srv.closeAllConnections(); srv.close(() => r()); });
  return s;
}

describe('resumable downloader', () => {
  let s: Srv;
  let dir: string;
  beforeAll(async () => {
    s = await server();
    dir = mkdtempSync(path.join(tmpdir(), 'nm-dl-'));
  });
  afterAll(async () => {
    await s.close();
    rmSync(dir, { recursive: true, force: true });
  });
  const reset = () => {
    s.ranges = [];
    s.dropAfter = 0;
    s.ignoreRange = false;
    s.rate = 0;
  };
  const item = (name: string, dest = path.join(dir, `${name}-${Math.random().toString(36).slice(2)}.bin`)) => ({ name, url: `${s.url}/${name}`, dest, bytes: FILES[name]!.length });

  it('downloads a file completely and renames the .part', async () => {
    reset();
    const it1 = item('a');
    const dl = new Downloader();
    await dl.start([it1]);
    expect(readFileSync(it1.dest).equals(FILES.a!)).toBe(true);
    expect(existsSync(`${it1.dest}.part`)).toBe(false);
    expect(dl.progress()).toMatchObject({ state: 'done', done: FILES.a!.length, total: FILES.a!.length });
  });

  it('a dropped connection is retried with Range from where it stopped', async () => {
    reset();
    s.dropAfter = 1024 * 1024;
    const it1 = item('a');
    await new Downloader({ retryBaseMs: 10 }).start([it1]);
    expect(readFileSync(it1.dest).equals(FILES.a!)).toBe(true);
    expect(s.ranges[0]).toBe('');
    expect(s.ranges[1]).toBe(`bytes=${1024 * 1024}-`);
  });

  it('pause, then a NEW downloader (PC closed and reopened) continues the .part file', async () => {
    reset();
    s.rate = 2 * 1024 * 1024;
    const it1 = item('a');
    const first = new Downloader();
    const p = first.start([it1]).catch((e: unknown) => e);
    await new Promise((r) => setTimeout(r, 500));
    first.pause();
    expect(String(await p)).toContain('paused');
    expect(first.progress().state).toBe('paused');
    const partSize = statSync(`${it1.dest}.part`).size;
    expect(partSize).toBeGreaterThan(64 * 1024);
    expect(partSize).toBeLessThan(FILES.a!.length);
    s.rate = 0;
    const second = new Downloader();
    await second.start([it1]);
    expect(readFileSync(it1.dest).equals(FILES.a!)).toBe(true);
    expect(s.ranges.at(-1)).toBe(`bytes=${partSize}-`);
  });

  it('resume() on the same downloader continues too', async () => {
    reset();
    s.rate = 2 * 1024 * 1024;
    const it1 = item('a');
    const dl = new Downloader();
    void dl.start([it1]).catch(() => {});
    await new Promise((r) => setTimeout(r, 400));
    dl.pause();
    await new Promise((r) => setTimeout(r, 100));
    s.rate = 0;
    await dl.resume();
    expect(readFileSync(it1.dest).equals(FILES.a!)).toBe(true);
    expect(s.ranges.at(-1)).toMatch(/^bytes=\d+-$/);
  });

  it('a server that ignores Range restarts the file from zero (no corrupt append)', async () => {
    reset();
    const it1 = item('b');
    writeFileSync(`${it1.dest}.part`, FILES.b!.subarray(0, 100_000));
    s.ignoreRange = true;
    await new Downloader().start([it1]);
    expect(readFileSync(it1.dest).equals(FILES.b!)).toBe(true);
    expect(s.ranges[0]).toBe('bytes=100000-');
  });

  it('a complete .part is just renamed; a finished file is skipped', async () => {
    reset();
    const it1 = item('b');
    writeFileSync(`${it1.dest}.part`, FILES.b!);
    await new Downloader().start([it1]);
    expect(readFileSync(it1.dest).equals(FILES.b!)).toBe(true);
    await new Downloader().start([it1]);
    expect(s.ranges).toEqual([]);
  });

  it('a size mismatch with the expected bytes is a fatal error', async () => {
    reset();
    const it1 = { ...item('b'), bytes: 12345 };
    const dl = new Downloader({ retryBaseMs: 10 });
    await expect(dl.start([it1])).rejects.toThrow(/expected 12345/);
    expect(dl.progress().state).toBe('error');
  });

  it('bandwidth cap (MB/s) and parallel files', async () => {
    reset();
    const items = [item('b'), item('c')];
    const t0 = Date.now();
    const dl = new Downloader({ limitMBps: 1, concurrency: 2 });
    await dl.start(items);
    const sec = (Date.now() - t0) / 1000;
    // 1.6 MB at 1 MB/s (half a second of burst allowed)
    expect(sec).toBeGreaterThan(0.9);
    for (const it1 of items) expect(readFileSync(it1.dest).equals(FILES[it1.name]!)).toBe(true);
    expect(dl.progress().files.map((f) => f.state)).toEqual(['done', 'done']);
  });

  it('Hugging Face URLs', () => {
    expect(hfUrl('huihui-ai/Repo-GGUF', 'UD-IQ1_S/a b.gguf')).toBe('https://huggingface.co/huihui-ai/Repo-GGUF/resolve/main/UD-IQ1_S/a%20b.gguf');
    expect(hfUrl('a/b', 'c.gguf', '4f0023f5')).toBe('https://huggingface.co/a/b/resolve/4f0023f5/c.gguf');
  });
});
