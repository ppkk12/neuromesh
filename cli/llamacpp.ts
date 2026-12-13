/**
 * Official llama.cpp binaries, fetched automatically: the newest `bNNNN` build on GitHub Releases
 * (ggml-org/llama.cpp) whose archive matches this OS, CPU and GPU backend, plus the CUDA runtime archive where one
 * is published. Extracted under `~/.neuromesh/llama.cpp/<tag>-<backend>/`; nothing to build or install by hand.
 */
import { execFile } from 'node:child_process';
import { chmodSync, copyFileSync, existsSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { mkdir, rm } from 'node:fs/promises';
import path from 'node:path';
import type { Downloader, DlItem } from './download.js';
import type { Hardware } from './hw.js';
import type { Backend } from './recommend.js';

export interface ReleaseAsset {
  name: string;
  size: number;
  browser_download_url: string;
}

export interface Release {
  tag_name: string;
  assets: ReleaseAsset[];
}

export interface LlamaPick {
  tag: string;
  backend: Backend;
  main: ReleaseAsset;
  /** CUDA runtime DLLs / libraries (Windows / Linux CUDA builds) */
  runtime?: ReleaseAsset;
}

export interface LlamaInstall {
  tag: string;
  backend: Backend;
  dir: string;
  server: string;
  rpc?: string;
}

export const RELEASES_API = 'https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=12';

const cmpVer = (a: string, b: string): number => {
  const pa = a.split('.').map(Number);
  const pb = b.split('.').map(Number);
  for (let i = 0; i < Math.max(pa.length, pb.length); i++) {
    const d = (pa[i] ?? 0) - (pb[i] ?? 0);
    if (d) return d;
  }
  return 0;
};

/** pick the archive(s) of one release for this machine (pure) */
export function pickAssets(r: Release, h: Pick<Hardware, 'os' | 'arch' | 'cuda'>, backend: Backend): LlamaPick | undefined {
  if (!/^b\d+$/.test(r.tag_name)) return undefined;
  const arch = h.arch === 'arm64' ? 'arm64' : 'x64';
  const tag = r.tag_name;
  const find = (re: RegExp) => r.assets.find((a) => re.test(a.name));
  const esc = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const plat = h.os === 'windows' ? 'win' : h.os === 'mac' ? 'macos' : 'ubuntu';
  const ext = h.os === 'windows' ? '\\.zip' : '\\.tar\\.gz';
  const base = `^llama-${esc(tag)}-bin-${plat}`;
  if (h.os === 'mac') {
    const main = find(new RegExp(`${base}-${arch}${ext}$`));
    return main ? { tag, backend: arch === 'arm64' ? 'metal' : 'cpu', main } : undefined;
  }
  if (backend === 'cuda') {
    // newest CUDA build the driver can run
    const builds = r.assets
      .map((a) => ({ a, v: new RegExp(`${base}-cuda-(\\d+\\.\\d+)-${arch}${ext}$`).exec(a.name)?.[1] }))
      .filter((x): x is { a: ReleaseAsset; v: string } => x.v !== undefined)
      .filter((x) => !h.cuda || cmpVer(x.v, h.cuda) <= 0)
      .sort((x, y) => cmpVer(y.v, x.v));
    const best = builds[0];
    if (best) {
      const runtime = find(new RegExp(`^cudart-llama-(${esc(tag)}-)?bin-${plat}-cuda-${esc(best.v)}-${arch}${ext}$`));
      return { tag, backend: 'cuda', main: best.a, ...(runtime ? { runtime } : {}) };
    }
    backend = 'vulkan';
  }
  if (backend === 'rocm') {
    const main = find(new RegExp(`${base}-rocm-[\\d.]+-${arch}${ext}$`));
    if (main) return { tag, backend, main };
    backend = 'vulkan';
  }
  if (backend === 'vulkan') {
    const main = find(new RegExp(`${base}-vulkan-${arch}${ext}$`));
    if (main) return { tag, backend, main };
  }
  const cpu = find(new RegExp(h.os === 'windows' ? `${base}-cpu-${arch}${ext}$` : `${base}-${arch}${ext}$`));
  return cpu ? { tag, backend: 'cpu', main: cpu } : undefined;
}

/** newest release that has a build for this machine */
export async function latestPick(h: Hardware, backend: Backend, f: typeof fetch = fetch): Promise<LlamaPick> {
  const res = await f(RELEASES_API, { headers: { 'user-agent': 'neuromesh-launcher', accept: 'application/vnd.github+json' } });
  if (!res.ok) throw new Error(`GitHub releases: HTTP ${res.status}`);
  const list = (await res.json()) as Release[];
  for (const r of list) {
    const p = pickAssets(r, h, backend);
    if (p) return p;
  }
  throw new Error('no llama.cpp build for this OS / GPU in the latest releases');
}

const exe = (name: string) => (process.platform === 'win32' ? `${name}.exe` : name);

/** find a binary anywhere under dir (archives nest it in build/bin or llama-<tag>-…/) */
export function findBinary(dir: string, name: string): string | undefined {
  const target = exe(name);
  const stack = [dir];
  while (stack.length) {
    const d = stack.pop()!;
    let entries: string[];
    try {
      entries = readdirSync(d);
    } catch {
      continue;
    }
    for (const e of entries) {
      const p = path.join(d, e);
      if (e === target) return p;
      try {
        if (statSync(p).isDirectory()) stack.push(p);
      } catch {
        /* skip */
      }
    }
  }
  return undefined;
}

/** extract a .zip / .tar.gz with the system tar (bsdtar on Windows 10+ and macOS reads zip too) */
export function extract(archive: string, dir: string): Promise<void> {
  return new Promise((resolve, reject) => {
    const tar = process.platform === 'win32' ? path.join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'tar.exe') : 'tar';
    execFile(tar, ['-xf', archive, '-C', dir], { windowsHide: true, timeout: 10 * 60_000 }, (e) => (e ? reject(new Error(`extract failed: ${e.message}`)) : resolve()));
  });
}

/** the installed build in root (newest by install time), if any */
export function installedLlama(root: string): LlamaInstall | undefined {
  try {
    const j = JSON.parse(readFileSync(path.join(root, 'installed.json'), 'utf8')) as LlamaInstall;
    if (j.server && existsSync(j.server)) return j;
  } catch {
    /* none */
  }
  return undefined;
}

/** download + extract one pick into root/<tag>-<backend> and record it */
export async function installLlama(root: string, pick: LlamaPick, dl: Downloader): Promise<LlamaInstall> {
  const dir = path.join(root, `${pick.tag}-${pick.backend}`);
  await mkdir(dir, { recursive: true });
  const items: DlItem[] = [pick.main, ...(pick.runtime ? [pick.runtime] : [])].map((a) => ({
    name: a.name, url: a.browser_download_url, dest: path.join(root, 'archives', a.name), bytes: a.size,
  }));
  await dl.start(items);
  for (const it of items) await extract(it.dest, dir);
  const server = findBinary(dir, 'llama-server');
  if (!server) throw new Error('llama-server not found in the archive');
  // the CUDA runtime DLLs must sit next to llama-server.exe
  if (pick.runtime && process.platform === 'win32') {
    const sdir = path.dirname(server);
    if (path.resolve(sdir) !== path.resolve(dir)) {
      for (const f of readdirSync(dir)) {
        if (/\.dll$/i.test(f) && !existsSync(path.join(sdir, f))) copyFileSync(path.join(dir, f), path.join(sdir, f));
      }
    }
  }
  const rpc = findBinary(dir, 'rpc-server') ?? findBinary(dir, 'ggml-rpc-server');
  if (process.platform !== 'win32') for (const b of [server, rpc]) if (b) chmodSync(b, 0o755);
  const inst: LlamaInstall = { tag: pick.tag, backend: pick.backend, dir, server, ...(rpc ? { rpc } : {}) };
  writeFileSync(path.join(root, 'installed.json'), JSON.stringify(inst, null, 2));
  for (const it of items) await rm(it.dest, { force: true });
  return inst;
}
