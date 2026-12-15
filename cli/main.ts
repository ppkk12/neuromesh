/**
 * neuromesh-worker: launcher, native worker and local API bridge for the NeuroMesh DeepSeek pool.
 *
 *   neuromesh-worker                    launcher + dashboard (http://127.0.0.1:11435/ui): pairing, hardware check,
 *                                       automatic llama.cpp + model download, smart idle lending
 *   neuromesh-worker start --token <credit token> [--llama-url http://127.0.0.1:8080 | --model <gguf> ...]
 *   neuromesh-worker serve --token <credit token> [--port 11435]
 *   neuromesh-worker rpc   [--bin rpc-server] [--host 0.0.0.0] [--port 50052]
 *   neuromesh-worker models
 */
import { spawn } from 'node:child_process';
import os from 'node:os';
import path from 'node:path';
import { MODEL_ID, MODEL_LABEL, RECOMMENDED_MODELS } from '../src/pool/constants.js';
import { poolWsUrl } from '../src/pool/client.js';
import { CREDIT_TOKEN_RE } from '../src/pool/protocol.js';
import { Store } from './config.js';
import { Launcher, openUrl } from './launcher.js';
import { installedLlama } from './llamacpp.js';
import { spawnLlama } from './llama.js';
import { startServe } from './serve.js';
import { detectVramGiB, ramGiB } from './sysinfo.js';
import { runWorker } from './worker.js';
import { type Flags, parseArgs } from './args.js';

export const VERSION = '2.1.0';
const DEFAULT_SERVER = process.env.NEUROMESH_SERVER ?? 'https://neuromesh-pool.q7xk.workers.dev';

const str = (f: Flags, k: string): string | undefined => (typeof f[k] === 'string' ? (f[k] as string) : undefined);
const int = (f: Flags, k: string): number | undefined => {
  const v = str(f, k);
  return v !== undefined && Number.isFinite(Number(v)) ? Math.floor(Number(v)) : undefined;
};
const log = (s: string) => console.log(`[${new Date().toLocaleTimeString()}] ${s}`);

/** --token, NEUROMESH_TOKEN, or the token saved by pairing / an earlier run (created on first use) */
function tokenOf(f: Flags): string {
  const t = str(f, 'token') ?? process.env.NEUROMESH_TOKEN;
  if (t) {
    if (!CREDIT_TOKEN_RE.test(t)) throw new Error('--token must be 32-64 characters of [A-Za-z0-9_-] (copy it from the Contribute page)');
    return t;
  }
  const store = new Store();
  const r = store.token();
  if (r.created) log(`no --token given: created a new credit token in ${store.path('token')} (pair it with "neuromesh-worker" or link it from the web UI)`);
  return r.token;
}

/** is a launcher already running on this port? */
async function launcherAt(port: number): Promise<boolean> {
  try {
    const r = await fetch(`http://127.0.0.1:${port}/health`, { signal: AbortSignal.timeout(1500) });
    const j = (await r.json()) as { model?: string };
    return j.model === MODEL_ID;
  } catch {
    return false;
  }
}

const HELP = `neuromesh-worker ${VERSION} — ${MODEL_LABEL} pool (llama.cpp)

Launcher (default — no command needed, e.g. double-click the app):
  neuromesh-worker [launch] [--port 11435] [--server <url>] [--no-open]
    opens the dashboard http://127.0.0.1:11435/ui: one-click pairing with your browser account, hardware check,
    automatic llama.cpp + model download (resumable), smart idle / schedule / manual lending, API bridge, phone QR

Worker (lend this PC, advanced):
  neuromesh-worker start --token <credit token> [options]
    --server <url>        pool URL (default ${DEFAULT_SERVER})
    --llama-url <url>     use a running llama-server (e.g. http://127.0.0.1:8080)
    --model <gguf>        or start llama-server here with this model (first shard of a split)
    --llama-bin <path>    llama-server binary (default: llama-server on PATH)
    --ctx <n>             context per slot (default 16384)     --slots <n>   parallel slots (default 1)
    --ngl <n>             GPU layers (default: --fit on)            --n-cpu-moe <n>  keep n layers' experts in RAM
    --rpc-peers h:p,...   span llama.cpp rpc-server peers (other PCs: run "neuromesh-worker rpc" there)
    --vram <GiB> --ram <GiB>   declared memory (default: detected)
    --llama-args "<...>"  extra llama-server arguments         --verbose   show llama-server's load log

API bridge (SillyTavern / Cline / Claude Code):
  neuromesh-worker serve --token <credit token> [--port 11435] [--host 127.0.0.1] [--api-key <key>]
    OpenAI:    base URL http://127.0.0.1:11435/v1   model deepseek-v4.1-flash-1214-uncensored
    Anthropic: ANTHROPIC_BASE_URL=http://127.0.0.1:11435

RPC helper (an extra PC that only lends memory to another PC's llama-server):
  neuromesh-worker rpc [--bin <rpc-server>] [--host 0.0.0.0] [--port 50052]   (default: the launcher's llama.cpp)

  neuromesh-worker models      recommended GGUF downloads

Zero-log: prompts and outputs are never printed or saved by this program.`;

function printModels(): void {
  console.log(`Recommended ${MODEL_LABEL} GGUF builds (mainline llama.cpp b12017+):\n`);
  for (const m of RECOMMENDED_MODELS) {
    console.log(`  ${m.repo}  (${m.sizeGB} GB download, ${m.backboneGB} GB in memory)\n    ${m.note}\n    hf download ${m.repo} --revision ${m.revision} --include "${m.file.replace(/-\d{5}-of-\d{5}\.gguf$/, '-*')}" --local-dir ./DeepSeek-V4.1-Flash-1214\n    llama-server -m ./DeepSeek-V4.1-Flash-1214/${m.file} --jinja --fit on\n`);
  }
}

async function main(argv: string[]): Promise<void> {
  const parsed = parseArgs(argv.length === 0 || argv[0]!.startsWith('--') ? ['launch', ...argv] : argv);
  const { cmd, flags } = parsed;
  if (cmd === 'help' || cmd === '--help' || cmd === '-h' || flags.help) return console.log(HELP);
  if (cmd === 'version' || cmd === '--version') return console.log(VERSION);
  if (cmd === 'models') return printModels();
  const serverBase = str(flags, 'server') ?? DEFAULT_SERVER;

  if (cmd === 'launch') {
    const port = int(flags, 'port') ?? 11435;
    const open = flags['no-open'] !== true && process.env.NEUROMESH_NO_OPEN !== '1';
    if (await launcherAt(port)) {
      log(`the launcher is already running: http://127.0.0.1:${port}/ui`);
      if (open) openUrl(`http://127.0.0.1:${port}/ui`);
      return;
    }
    console.log(`NeuroMesh ${VERSION} — ${MODEL_LABEL}\n`);
    const l = new Launcher({ store: new Store(), server: serverBase, port, open, version: VERSION, log });
    const bye = () => void l.stop().finally(() => process.exit(0));
    process.on('SIGINT', bye);
    process.on('SIGTERM', bye);
    await l.start();
    return;
  }

  if (cmd === 'start') {
    const token = tokenOf(flags);
    const rpcPeers = (str(flags, 'rpc-peers') ?? '').split(',').map((s) => s.trim()).filter(Boolean);
    let llamaUrl = str(flags, 'llama-url');
    const model = str(flags, 'model');
    const slots = int(flags, 'slots') ?? 1;
    if (!llamaUrl) {
      if (!model) throw new Error('give --llama-url <running llama-server> or --model <gguf> (see: neuromesh-worker models)');
      const port = int(flags, 'llama-port') ?? 18080 + Math.floor(Math.random() * 1000);
      log(`starting llama-server (${path.basename(model)}${rpcPeers.length ? ` + ${rpcPeers.length} RPC peer(s)` : ''}) — a large model can take minutes to load…`);
      const extra = (str(flags, 'llama-args') ?? '').split(/\s+/).filter(Boolean);
      const nCpuMoe = int(flags, 'n-cpu-moe');
      const sp = await spawnLlama({
        bin: str(flags, 'llama-bin') ?? 'llama-server', model, port, ctx: int(flags, 'ctx') ?? 16384, slots,
        ...(int(flags, 'ngl') !== undefined ? { ngl: int(flags, 'ngl')! } : { fit: true }), rpcPeers, extra, showLog: flags.verbose === true, ...(nCpuMoe !== undefined ? { nCpuMoe } : {}),
      }, (l) => console.log(`  llama | ${l}`));
      llamaUrl = sp.url;
      log(`llama-server ready on ${llamaUrl}`);
    } else if (rpcPeers.length) {
      log('note: with --llama-url, pass --rpc to that llama-server yourself (--rpc-peers is only counted here)');
    }
    const w = runWorker({
      server: poolWsUrl(serverBase, 'worker'), token, llamaUrl: llamaUrl.replace(/\/+$/, ''),
      vramGiB: Number(str(flags, 'vram') ?? detectVramGiB()), ramGiB: Number(str(flags, 'ram') ?? ramGiB()),
      ...(int(flags, 'ctx') !== undefined && flags['llama-url'] ? { ctx: int(flags, 'ctx')! } : {}),
      ...(flags['llama-url'] && int(flags, 'slots') !== undefined ? { slots } : {}),
      rpcPeers: rpcPeers.length, version: VERSION, verbose: flags.verbose === true, log,
    });
    const bye = () => { w.stop(); process.exit(0); };
    process.on('SIGINT', bye);
    process.on('SIGTERM', bye);
    return;
  }

  if (cmd === 'serve') {
    const token = tokenOf(flags);
    await startServe({
      server: poolWsUrl(serverBase, 'client'), token, host: str(flags, 'host') ?? '127.0.0.1', port: int(flags, 'port') ?? 11435,
      ...(str(flags, 'api-key') ? { apiKey: str(flags, 'api-key')! } : {}), log,
    });
    return;
  }

  if (cmd === 'rpc') {
    const bin = str(flags, 'bin') ?? installedLlama(new Store().path('llama.cpp'))?.rpc ?? 'rpc-server';
    const host = str(flags, 'host') ?? '0.0.0.0';
    const port = int(flags, 'port') ?? 50052;
    const args = ['-H', host, '-p', String(port), ...(str(flags, 'args') ?? '').split(/\s+/).filter(Boolean)];
    const lan = Object.values(os.networkInterfaces()).flat().filter((i) => i && i.family === 'IPv4' && !i.internal).map((i) => i!.address);
    log(`starting ${bin} ${args.join(' ')}`);
    log(`on the main PC add:  --rpc-peers ${lan.map((a) => `${a}:${port}`).join(',') || `<this-pc>:${port}`}`);
    log('warning: llama.cpp RPC has no authentication — use it on a trusted LAN only, never expose the port to the internet');
    const p = spawn(bin, args, { stdio: 'inherit', windowsHide: true });
    p.on('exit', (c) => process.exit(c ?? 0));
    return;
  }

  console.log(HELP);
  process.exitCode = 1;
}

main(process.argv.slice(2)).catch((e: unknown) => {
  console.error(`error: ${e instanceof Error ? e.message : String(e)}`);
  process.exit(1);
});
