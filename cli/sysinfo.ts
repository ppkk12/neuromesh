/** Declared memory of this machine: VRAM from nvidia-smi / rocm-smi (Apple Silicon: unified memory), RAM from the OS. */
import { execFileSync } from 'node:child_process';
import os from 'node:os';

const GiB = 1024 ** 3;

export function detectVramGiB(): number {
  try {
    const out = execFileSync('nvidia-smi', ['--query-gpu=memory.total', '--format=csv,noheader,nounits'], { encoding: 'utf8', timeout: 5000, windowsHide: true, stdio: ['ignore', 'pipe', 'ignore'] });
    const mib = out.split(/\r?\n/).map((l) => Number(l.trim())).filter((x) => x > 0);
    if (mib.length) return Math.round(mib.reduce((a, b) => a + b, 0) / 1024);
  } catch {
    /* no NVIDIA */
  }
  try {
    const out = execFileSync('rocm-smi', ['--showmeminfo', 'vram', '--csv'], { encoding: 'utf8', timeout: 5000, windowsHide: true, stdio: ['ignore', 'pipe', 'ignore'] });
    const bytes = [...out.matchAll(/,(\d{9,})/g)].map((m) => Number(m[1]));
    if (bytes.length) return Math.round(bytes.reduce((a, b) => a + b, 0) / GiB / 2); // total + used columns
  } catch {
    /* no AMD */
  }
  // Apple Silicon: GPU shares the unified memory (~75% usable by Metal)
  if (process.platform === 'darwin' && process.arch === 'arm64') return Math.round((os.totalmem() / GiB) * 0.75);
  return 0;
}

export const ramGiB = (): number => Math.round(os.totalmem() / GiB);
