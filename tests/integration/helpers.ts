/** Spawns real compute-node processes (separate OS processes, own WebGPU device, real sockets). */
import { spawn, type ChildProcess } from 'node:child_process';
import path from 'node:path';
import fs from 'node:fs';
import os from 'node:os';

export const ROOT = path.resolve(import.meta.dirname, '../..');

export interface SpawnedNode {
  id: string;
  url: string;
  proc: ChildProcess;
  logs: string[];
  /** stop the process (default SIGTERM = graceful; SIGKILL = abrupt loss, no goodbye) */
  kill(signal?: NodeJS.Signals): Promise<void>;
}

export async function spawnComputeNode(opts: {
  backend: 'webgpu' | 'cpu';
  signalingUrl?: string;
  room?: string;
  name?: string;
  relSpeed?: number;
  transport?: 'auto' | 'rtc' | 'relay' | 'ws';
  noListen?: boolean;
}): Promise<SpawnedNode> {
  const args = ['--import', 'tsx', path.join(ROOT, 'src/node/cli.ts'), 'compute', '--backend', opts.backend];
  if (opts.signalingUrl) args.push('--signal', opts.signalingUrl, '--room', opts.room ?? '');
  if (opts.transport) args.push('--transport', opts.transport);
  if (opts.noListen) args.push('--no-listen');
  if (opts.name) args.push('--name', opts.name);
  if (opts.relSpeed) args.push('--rel-speed', String(opts.relSpeed));
  const proc = spawn(process.execPath, args, { cwd: ROOT, stdio: ['pipe', 'pipe', 'pipe'] });
  const logs: string[] = [];
  return new Promise((resolve, reject) => {
    let buf = '';
    const timer = setTimeout(() => reject(new Error(`compute node did not start:\n${logs.join('')}`)), 60_000);
    const onData = (d: Buffer) => {
      const s = d.toString();
      logs.push(s);
      buf += s;
      const m = /NEUROMESH_NODE_READY (\{.*\})/.exec(buf);
      if (m) {
        clearTimeout(timer);
        const info = JSON.parse(m[1]) as { id: string; url: string };
        resolve({
          ...info,
          proc,
          logs,
          kill: (signal?: NodeJS.Signals) =>
            new Promise<void>((res) => {
              if (proc.exitCode !== null || proc.signalCode !== null) return res();
              proc.once('exit', () => res());
              proc.kill(signal);
            }),
        });
      }
    };
    proc.stdout!.on('data', onData);
    proc.stderr!.on('data', (d: Buffer) => logs.push(d.toString()));
    proc.once('exit', (code) => {
      clearTimeout(timer);
      // (after READY this rejection is a no-op)
      reject(new Error(`compute node exited (${code}):\n${logs.join('')}`));
    });
  });
}

export function tmpDir(prefix: string): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

/** Default location of the Qwen3-0.6B HF snapshot (override with NEUROMESH_QWEN3_DIR). */
export function qwen3Dir(): string | null {
  const env = process.env.NEUROMESH_QWEN3_DIR;
  if (env && fs.existsSync(env)) return env;
  const base = path.join(os.homedir(), '.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots');
  if (!fs.existsSync(base)) return null;
  for (const rev of fs.readdirSync(base)) {
    const d = path.join(base, rev);
    if (fs.existsSync(path.join(d, 'model.safetensors'))) return d;
  }
  return null;
}

export function modelPackage(name: string): string | null {
  const d = path.join(ROOT, 'models', name);
  return fs.existsSync(path.join(d, 'manifest.json')) ? d : null;
}
