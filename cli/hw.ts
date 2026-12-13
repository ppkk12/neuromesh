/**
 * Hardware check for the launcher: OS, CPU, GPUs (NVIDIA / AMD / Intel / Apple) with their memory, system RAM and
 * free disk. Each probe is a small external command with a timeout; the parsers are pure (tested in tests/unit).
 */
import { execFile } from 'node:child_process';
import { statfsSync } from 'node:fs';
import os from 'node:os';

export type OsName = 'windows' | 'mac' | 'linux';
export type GpuVendor = 'nvidia' | 'amd' | 'intel' | 'apple' | 'other';

export interface Gpu {
  vendor: GpuVendor;
  name: string;
  /** dedicated memory (0 = unknown or shared) */
  vramGiB: number;
}

export interface Hardware {
  os: OsName;
  arch: string;
  cpu: string;
  cores: number;
  ramGiB: number;
  gpus: Gpu[];
  /** highest CUDA version the NVIDIA driver supports ("13.0") */
  cuda?: string;
  /** ROCm userland present (rocm-smi answered) */
  rocm: boolean;
  /** Apple Silicon: the GPU uses unified memory */
  unified: boolean;
  diskFreeGiB: number;
}

const GiB = 1024 ** 3;
const round1 = (x: number): number => Math.round(x * 10) / 10;

export function vendorOf(name: string): GpuVendor {
  if (/nvidia|geforce|quadro|tesla|rtx|gtx/i.test(name)) return 'nvidia';
  if (/\bamd\b|radeon|ati\b|instinct/i.test(name)) return 'amd';
  if (/intel|arc\b|iris|uhd graphics/i.test(name)) return 'intel';
  if (/apple/i.test(name)) return 'apple';
  return 'other';
}

/** `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits` */
export function parseNvidiaSmi(out: string): Gpu[] {
  const gpus: Gpu[] = [];
  for (const line of out.split(/\r?\n/)) {
    const m = /^(.*),\s*(\d+)\s*$/.exec(line.trim());
    if (m) gpus.push({ vendor: 'nvidia', name: m[1]!.trim(), vramGiB: round1(Number(m[2]) / 1024) });
  }
  return gpus;
}

/** the "CUDA Version: 13.0" of plain `nvidia-smi` */
export function parseCudaVersion(out: string): string | undefined {
  return /CUDA Version:\s*(\d+\.\d+)/i.exec(out)?.[1];
}

/**
 * Windows display adapters: JSON from the registry class key (64-bit `HardwareInformation.qwMemorySize`, accurate
 * above 4 GB) or Win32_VideoController (`AdapterRAM`, capped at 4 GB). One object or an array.
 */
export function parseWinAdapters(json: string): Gpu[] {
  let v: unknown;
  try {
    v = JSON.parse(json);
  } catch {
    return [];
  }
  const list = (Array.isArray(v) ? v : [v]) as Array<Record<string, unknown>>;
  const out: Gpu[] = [];
  for (const a of list) {
    if (!a || typeof a !== 'object') continue;
    const name = String(a.Name ?? a.DriverDesc ?? '').trim();
    if (!name || /basic display|remote display|virtual|parsec|meta virtual/i.test(name)) continue;
    const raw = Number(a.Bytes ?? a.AdapterRAM ?? 0);
    const bytes = Number.isFinite(raw) && raw > 0 ? raw : 0;
    if (out.some((g) => g.name === name)) continue;
    out.push({ vendor: vendorOf(name), name, vramGiB: round1(bytes / GiB) });
  }
  return out;
}

/** macOS `system_profiler SPDisplaysDataType -json` */
export function parseMacDisplays(json: string): Gpu[] {
  try {
    const d = JSON.parse(json) as { SPDisplaysDataType?: Array<Record<string, unknown>> };
    return (d.SPDisplaysDataType ?? []).map((g) => {
      const name = String(g.sppci_model ?? g._name ?? 'GPU');
      const vram = String(g.spdisplays_vram ?? g.spdisplays_vram_shared ?? '');
      const m = /(\d+)\s*(GB|MB)/i.exec(vram);
      const gib = m ? (m[2]!.toUpperCase() === 'GB' ? Number(m[1]) : Number(m[1]) / 1024) : 0;
      return { vendor: vendorOf(name), name, vramGiB: round1(gib) };
    });
  } catch {
    return [];
  }
}

/** `rocm-smi --showproductname --showmeminfo vram --json` */
export function parseRocmSmi(json: string): Gpu[] {
  try {
    const d = JSON.parse(json) as Record<string, Record<string, string>>;
    return Object.entries(d)
      .filter(([k]) => /^card\d+/.test(k))
      .map(([, v]) => {
        const name = v['Card Series'] ?? v['Card series'] ?? v['Card model'] ?? 'AMD GPU';
        const total = Number(v['VRAM Total Memory (B)'] ?? 0);
        return { vendor: 'amd' as const, name, vramGiB: round1(total / GiB) };
      });
  } catch {
    return [];
  }
}

/** Linux `lspci` (names only: memory is unknown without a vendor tool) */
export function parseLspci(out: string): Gpu[] {
  return out
    .split(/\r?\n/)
    .filter((l) => /VGA compatible controller|3D controller|Display controller/i.test(l))
    .map((l) => {
      const name = l.replace(/^.*?(controller|Display controller):\s*/i, '').trim();
      return { vendor: vendorOf(name), name, vramGiB: 0 };
    });
}

function run(cmd: string, args: string[], timeout = 8000): Promise<string | null> {
  return new Promise((resolve) => {
    execFile(cmd, args, { encoding: 'utf8', timeout, windowsHide: true, maxBuffer: 4 * 1024 * 1024 }, (err, stdout) => {
      resolve(err ? null : stdout);
    });
  });
}

const WIN_ADAPTERS = `$ErrorActionPreference='SilentlyContinue'
$k = Get-ItemProperty 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0*'
$r = @($k | Where-Object { $_.DriverDesc } | ForEach-Object { [pscustomobject]@{ Name = $_.DriverDesc; Bytes = [uint64]($_.'HardwareInformation.qwMemorySize' | Select-Object -First 1) } })
if ($r.Count -eq 0) { $r = @(Get-CimInstance Win32_VideoController | ForEach-Object { [pscustomobject]@{ Name = $_.Name; Bytes = [uint64]$_.AdapterRAM } }) }
ConvertTo-Json -Compress -InputObject $r`;

export function diskFreeGiB(dir: string): number {
  try {
    const s = statfsSync(dir);
    return round1((Number(s.bavail) * Number(s.bsize)) / GiB);
  } catch {
    return 0;
  }
}

/** merge NVIDIA / ROCm results (exact memory) with the OS adapter list (every GPU, memory sometimes unknown) */
export function mergeGpus(exact: Gpu[], listed: Gpu[]): Gpu[] {
  const out = [...exact];
  for (const g of listed) {
    if (exact.some((e) => e.vendor === g.vendor)) continue;
    out.push(g);
  }
  return out;
}

export async function detectHardware(diskDir: string): Promise<Hardware> {
  const osName: OsName = process.platform === 'win32' ? 'windows' : process.platform === 'darwin' ? 'mac' : 'linux';
  const ramGiB = round1(os.totalmem() / GiB);
  const cpus = os.cpus();
  const [nv, nvPlain, rocm] = await Promise.all([
    run('nvidia-smi', ['--query-gpu=name,memory.total', '--format=csv,noheader,nounits']),
    run('nvidia-smi', []),
    osName === 'linux' ? run('rocm-smi', ['--showproductname', '--showmeminfo', 'vram', '--json']) : Promise.resolve(null),
  ]);
  const exact = [...(nv ? parseNvidiaSmi(nv) : []), ...(rocm ? parseRocmSmi(rocm) : [])];
  let listed: Gpu[] = [];
  if (osName === 'windows') {
    const j = await run('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', WIN_ADAPTERS], 15000);
    if (j) listed = parseWinAdapters(j);
  } else if (osName === 'mac') {
    const j = await run('system_profiler', ['SPDisplaysDataType', '-json'], 15000);
    if (j) listed = parseMacDisplays(j);
  } else {
    const l = await run('lspci', []);
    if (l) listed = parseLspci(l);
  }
  const unified = osName === 'mac' && process.arch === 'arm64';
  let gpus = mergeGpus(exact, listed);
  if (unified) gpus = gpus.map((g) => (g.vendor === 'apple' || /apple|m\d/i.test(g.name) ? { ...g, vendor: 'apple' as const, vramGiB: 0 } : g));
  const cuda = nvPlain ? parseCudaVersion(nvPlain) : undefined;
  return {
    os: osName,
    arch: process.arch,
    cpu: cpus[0]?.model.trim() ?? 'CPU',
    cores: cpus.length,
    ramGiB,
    gpus,
    ...(cuda ? { cuda } : {}),
    rocm: rocm !== null,
    unified,
    diskFreeGiB: diskFreeGiB(diskDir),
  };
}

/** short label for the pairing dialog ("Windows · NVIDIA GeForce RTX 4090 24 GB · RAM 64 GB") */
export function deviceLabel(h: Hardware): string {
  const osl = h.os === 'windows' ? 'Windows' : h.os === 'mac' ? 'macOS' : 'Linux';
  const g = h.gpus.find((x) => x.vramGiB > 0) ?? h.gpus[0];
  const gpu = g ? `${g.name}${g.vramGiB ? ` ${Math.round(g.vramGiB)} GB` : ''}` : 'CPU';
  return `${osl} · ${gpu} · RAM ${Math.round(h.ramGiB)} GB`;
}
