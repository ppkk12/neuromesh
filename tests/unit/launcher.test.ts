/**
 * Launcher pieces without the network: hardware parsers, the solo / RPC / use-only recommendation, llama.cpp build
 * choice, the lending policy (smart idle / schedule / manual), config sanitising, GGUF metadata, idle parsers, and
 * the Launcher's lend state machine driven by a fake activity source and a llama-server-compatible mock.
 */
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { MODEL_ALIASES, RECOMMENDED_MODELS } from '../../src/pool/constants.js';
import { DEFAULT_CONFIG, Store, sanitizeConfig } from '../../cli/config.js';
import { ggufLayers, ggufMetadata } from '../../cli/gguf.js';
import {
  type Hardware,
  deviceLabel,
  mergeGpus,
  parseCudaVersion,
  parseLspci,
  parseMacDisplays,
  parseNvidiaSmi,
  parseRocmSmi,
  parseWinAdapters,
  vendorOf,
} from '../../cli/hw.js';
import { FakeActivity, parseIoreg, parseMutter, parseWinLine } from '../../cli/idle.js';
import { Launcher } from '../../cli/launcher.js';
import { type Release, findBinary, pickAssets } from '../../cli/llamacpp.js';
import { decide, inWindow } from '../../cli/policy.js';
import { backendFor, nCpuMoeFor, recommend } from '../../cli/recommend.js';
import { IDENTITY_EN, IDENTITY_JA, BUILTIN_PRESETS } from '../../src/web/store.js';
import { launcherAssets, oneLiner } from '../../src/web/commands.js';
import { type MockLlama, startMockLlama } from '../helpers/mock-llama.js';

const hw = (p: Partial<Hardware>): Hardware => ({
  os: 'windows', arch: 'x64', cpu: 'CPU', cores: 16, ramGiB: 64, gpus: [], rocm: false, unified: false, diskFreeGiB: 2000, ...p,
});

describe('hardware parsers', () => {
  it('nvidia-smi, CUDA version, vendors', () => {
    expect(parseNvidiaSmi('NVIDIA GeForce RTX 4090, 24564\r\nNVIDIA RTX A6000, 49140\n')).toEqual([
      { vendor: 'nvidia', name: 'NVIDIA GeForce RTX 4090', vramGiB: 24 },
      { vendor: 'nvidia', name: 'NVIDIA RTX A6000', vramGiB: 48 },
    ]);
    expect(parseCudaVersion('| NVIDIA-SMI 580.10   Driver Version: 580.10   CUDA Version: 13.0 |')).toBe('13.0');
    expect(vendorOf('AMD Radeon RX 7900 XTX')).toBe('amd');
    expect(vendorOf('Intel(R) Arc(TM) A770 Graphics')).toBe('intel');
    expect(vendorOf('Apple M3 Max')).toBe('apple');
  });

  it('Windows adapters: 64-bit registry size, one object or an array, virtual adapters dropped', () => {
    const one = parseWinAdapters('{"Name":"AMD Radeon RX 7900 XTX","Bytes":25753026560}');
    expect(one).toEqual([{ vendor: 'amd', name: 'AMD Radeon RX 7900 XTX', vramGiB: 24 }]);
    const many = parseWinAdapters(JSON.stringify([
      { Name: 'Intel(R) Iris(R) Xe Graphics', Bytes: 0 },
      { Name: 'Microsoft Basic Display Adapter', Bytes: 0 },
      { Name: 'Intel(R) Iris(R) Xe Graphics', Bytes: 0 },
    ]));
    expect(many).toEqual([{ vendor: 'intel', name: 'Intel(R) Iris(R) Xe Graphics', vramGiB: 0 }]);
    expect(parseWinAdapters('not json')).toEqual([]);
  });

  it('macOS, ROCm, lspci, merge', () => {
    expect(parseMacDisplays(JSON.stringify({ SPDisplaysDataType: [{ sppci_model: 'Apple M3 Max', spdisplays_vram_shared: '' }, { sppci_model: 'AMD Radeon Pro 5500M', spdisplays_vram: '8 GB' }] }))).toEqual([
      { vendor: 'apple', name: 'Apple M3 Max', vramGiB: 0 },
      { vendor: 'amd', name: 'AMD Radeon Pro 5500M', vramGiB: 8 },
    ]);
    expect(parseRocmSmi(JSON.stringify({ card0: { 'Card Series': 'Radeon RX 7900 XTX', 'VRAM Total Memory (B)': '25753026560' }, system: {} }))).toEqual([
      { vendor: 'amd', name: 'Radeon RX 7900 XTX', vramGiB: 24 },
    ]);
    expect(parseLspci('00:02.0 VGA compatible controller: Intel Corporation Alder Lake-UP3 GT2 [Iris Xe Graphics]\n01:00.0 3D controller: NVIDIA Corporation AD102 [GeForce RTX 4090]\n')).toHaveLength(2);
    const merged = mergeGpus([{ vendor: 'nvidia', name: 'RTX 4090', vramGiB: 24 }], [{ vendor: 'nvidia', name: 'NVIDIA GeForce RTX 4090', vramGiB: 4 }, { vendor: 'intel', name: 'Intel UHD Graphics', vramGiB: 0 }]);
    expect(merged.map((g) => g.name)).toEqual(['RTX 4090', 'Intel UHD Graphics']);
    expect(deviceLabel(hw({ gpus: [{ vendor: 'nvidia', name: 'RTX 4090', vramGiB: 24 }], ramGiB: 191.7 }))).toBe('Windows · RTX 4090 24 GB · RAM 192 GB');
  });
});

describe('recommendation', () => {
  it('24 GB GPU + 192 GB RAM: solo with the recommended model, CUDA', () => {
    const r = recommend(hw({ gpus: [{ vendor: 'nvidia', name: 'RTX 4090', vramGiB: 24 }], ramGiB: 192 }));
    expect(r.plan).toBe('solo');
    expect(r.modelId).toBe('atomic-1214-iq2xxs');
    expect(r.backend).toBe('cuda');
    // the larger quant needs more than 24 + 192 GB
    expect(r.models.map((m) => m.fitsMemory)).toEqual([true, false]);
    expect(r.models.every((m) => m.fitsDisk)).toBe(true);
  });

  it('too little disk is a warning, not a different plan', () => {
    const r = recommend(hw({ gpus: [{ vendor: 'nvidia', name: 'RTX 3090', vramGiB: 24 }], ramGiB: 160, diskFreeGiB: 100 }));
    expect(r.plan).toBe('solo');
    expect(r.modelId).toBe('atomic-1214-iq2xxs');
    expect(r.notes.join()).toContain('空きディスク');
  });

  it('Apple Silicon: Metal on unified memory', () => {
    const r = recommend(hw({ os: 'mac', arch: 'arm64', unified: true, ramGiB: 512, gpus: [{ vendor: 'apple', name: 'Apple M3 Ultra', vramGiB: 0 }] }));
    expect(r.backend).toBe('metal');
    expect(r.plan).toBe('solo');
    expect(recommend(hw({ os: 'mac', arch: 'arm64', unified: true, ramGiB: 64 })).plan).toBe('rpc');
  });

  it('12 GB GPU + 64 GB RAM: LAN RPC with two more PCs; an 8 GB laptop: use-only', () => {
    const r = recommend(hw({ gpus: [{ vendor: 'nvidia', name: 'RTX 4070', vramGiB: 12 }], ramGiB: 64 }));
    expect(r.plan).toBe('rpc');
    expect(r.modelId).toBe('atomic-1214-iq2xxs');
    expect(r.models.find((m) => m.id === 'atomic-1214-iq2xxs')!.pcs).toBe(3);
    const laptop = recommend(hw({ ramGiB: 8, gpus: [{ vendor: 'intel', name: 'Intel Iris Xe', vramGiB: 0 }], diskFreeGiB: 12 }));
    expect(laptop.plan).toBe('use');
    expect(laptop.backend).toBe('cpu');
    expect(laptop.summary).toContain('使う専用');
  });

  it('backends: AMD ROCm on Linux, Vulkan elsewhere; Intel Arc Vulkan', () => {
    const amd = [{ vendor: 'amd' as const, name: 'RX 7900 XTX', vramGiB: 24 }];
    expect(backendFor(hw({ os: 'linux', rocm: true, gpus: amd }))).toBe('rocm');
    expect(backendFor(hw({ os: 'linux', rocm: false, gpus: amd }))).toBe('vulkan');
    expect(backendFor(hw({ os: 'windows', gpus: amd }))).toBe('vulkan');
    expect(backendFor(hw({ gpus: [{ vendor: 'intel', name: 'Arc A770', vramGiB: 16 }] }))).toBe('vulkan');
  });

  it('--n-cpu-moe estimate', () => {
    expect(nCpuMoeFor(129, 141, 43)).toBe(0);
    expect(nCpuMoeFor(129, 0, 43)).toBe(43);
    const n = nCpuMoeFor(129, 24, 43);
    expect(n).toBeGreaterThan(30);
    expect(n).toBeLessThanOrEqual(43);
  });
});

describe('model list', () => {
  it('1214 only, pinned, and the sizes shown match the files (shard 3 = Engram)', () => {
    for (const m of RECOMMENDED_MODELS) {
      const total = m.files.reduce((a, f) => a + f.bytes, 0);
      expect(m.sizeGB).toBeCloseTo(total / 1e9, 1);
      expect(m.backboneGB).toBeCloseTo((total - m.files[2]!.bytes) / 1e9, 1);
      expect(m.files[0]!.path).toBe(m.file);
      expect(m.files.map((f) => f.path)).toEqual(m.files.map((_, i) => m.file.replace('-00001-', `-0000${i + 1}-`)));
      expect(m.revision).toMatch(/^[0-9a-f]{40}$/);
      expect(MODEL_ALIASES.some((a) => m.file.toLowerCase().includes(a))).toBe(true);
    }
  });

  it('a model id saved by an older release is dropped', () => {
    expect(sanitizeConfig({ modelId: 'abiray-iq2xxs' }).modelId).toBe('');
    expect(sanitizeConfig({ modelId: 'atomic-1214-iq2xs' }).modelId).toBe('atomic-1214-iq2xs');
  });
});

describe('llama.cpp build choice', () => {
  const tag = 'b13171';
  const names = [
    `cudart-llama-${tag}-bin-ubuntu-cuda-12.8-x64.tar.gz`, `cudart-llama-${tag}-bin-ubuntu-cuda-13.5-x64.tar.gz`,
    'cudart-llama-bin-win-cuda-12.4-x64.zip', 'cudart-llama-bin-win-cuda-13.5-x64.zip',
    `llama-${tag}-bin-macos-arm64.tar.gz`, `llama-${tag}-bin-macos-x64.tar.gz`, `llama-${tag}-bin-ubuntu-arm64.tar.gz`,
    `llama-${tag}-bin-ubuntu-cuda-12.8-x64.tar.gz`, `llama-${tag}-bin-ubuntu-cuda-13.5-x64.tar.gz`, `llama-${tag}-bin-ubuntu-rocm-10.0-x64.tar.gz`,
    `llama-${tag}-bin-ubuntu-vulkan-x64.tar.gz`, `llama-${tag}-bin-ubuntu-x64.tar.gz`, `llama-${tag}-bin-win-cpu-x64.zip`,
    `llama-${tag}-bin-win-cuda-12.4-x64.zip`, `llama-${tag}-bin-win-cuda-13.5-x64.zip`, `llama-${tag}-bin-win-vulkan-x64.zip`,
    `llama-${tag}-bin-win-rocm-10.0-x64.zip`,
  ];
  const rel: Release = { tag_name: tag, assets: names.map((name) => ({ name, size: 1, browser_download_url: `https://x/${name}` })) };

  it('Windows CUDA: newest build the driver supports, with its runtime', () => {
    const old = pickAssets(rel, { os: 'windows', arch: 'x64', cuda: '13.0' }, 'cuda')!;
    expect(old.main.name).toBe(`llama-${tag}-bin-win-cuda-12.4-x64.zip`);
    expect(old.runtime!.name).toBe('cudart-llama-bin-win-cuda-12.4-x64.zip');
    const fresh = pickAssets(rel, { os: 'windows', arch: 'x64', cuda: '13.6' }, 'cuda')!;
    expect(fresh.main.name).toBe(`llama-${tag}-bin-win-cuda-13.5-x64.zip`);
    expect(fresh.runtime!.name).toBe('cudart-llama-bin-win-cuda-13.5-x64.zip');
  });

  it('Linux CUDA / ROCm / Vulkan / CPU, macOS Metal, non-build tags ignored', () => {
    const l = pickAssets(rel, { os: 'linux', arch: 'x64', cuda: '12.9' }, 'cuda')!;
    expect([l.main.name, l.runtime!.name]).toEqual([`llama-${tag}-bin-ubuntu-cuda-12.8-x64.tar.gz`, `cudart-llama-${tag}-bin-ubuntu-cuda-12.8-x64.tar.gz`]);
    expect(pickAssets(rel, { os: 'linux', arch: 'x64' }, 'rocm')!.main.name).toContain('rocm-10.0');
    expect(pickAssets(rel, { os: 'windows', arch: 'x64' }, 'vulkan')!.main.name).toBe(`llama-${tag}-bin-win-vulkan-x64.zip`);
    expect(pickAssets(rel, { os: 'windows', arch: 'x64' }, 'cpu')!.main.name).toBe(`llama-${tag}-bin-win-cpu-x64.zip`);
    expect(pickAssets(rel, { os: 'linux', arch: 'arm64' }, 'cpu')!.main.name).toBe(`llama-${tag}-bin-ubuntu-arm64.tar.gz`);
    const mac = pickAssets(rel, { os: 'mac', arch: 'arm64' }, 'metal')!;
    expect([mac.main.name, mac.backend]).toEqual([`llama-${tag}-bin-macos-arm64.tar.gz`, 'metal']);
    expect(pickAssets({ tag_name: 'v1.1.1', assets: rel.assets }, { os: 'windows', arch: 'x64' }, 'cpu')).toBeUndefined();
  });

  it('finds the server binary in nested folders', () => {
    const dir = mkdtempSync(path.join(tmpdir(), 'nm-bin-'));
    try {
      const nested = path.join(dir, 'llama-b1-bin', 'build', 'bin');
      mkdirSync(nested, { recursive: true });
      const exe = process.platform === 'win32' ? 'llama-server.exe' : 'llama-server';
      writeFileSync(path.join(nested, exe), '');
      expect(findBinary(dir, 'llama-server')).toBe(path.join(nested, exe));
      expect(findBinary(dir, 'rpc-server')).toBeUndefined();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('lending policy', () => {
  const at = (h: number, m = 0) => new Date(2026, 11, 13, h, m);
  const cfg = { ...DEFAULT_CONFIG, idleMinutes: 5 };

  it('smart idle: away N minutes -> lend; any input -> stop; full screen -> stop', () => {
    expect(decide(cfg, { idleSeconds: 30, fullscreen: false }, at(12)).lend).toBe(false);
    expect(decide(cfg, { idleSeconds: 30, fullscreen: false }, at(12)).startsInSec).toBe(270);
    expect(decide(cfg, { idleSeconds: 300, fullscreen: false }, at(12)).lend).toBe(true);
    expect(decide(cfg, { idleSeconds: 0.5, fullscreen: false }, at(12)).lend).toBe(false);
    expect(decide(cfg, { idleSeconds: 9999, fullscreen: true }, at(12))).toMatchObject({ lend: false, reason: expect.stringContaining('全画面') });
    expect(decide({ ...cfg, pauseOnFullscreen: false }, { idleSeconds: 9999, fullscreen: true }, at(12)).lend).toBe(true);
    expect(decide(cfg, { idleSeconds: null, fullscreen: false }, at(12)).lend).toBe(false);
  });

  it('schedule windows (also across midnight), manual, and the master switch', () => {
    expect(inWindow(at(1), '01:00', '08:00')).toBe(true);
    expect(inWindow(at(8), '01:00', '08:00')).toBe(false);
    expect(inWindow(at(23, 30), '22:00', '06:00')).toBe(true);
    expect(inWindow(at(5, 59), '22:00', '06:00')).toBe(true);
    expect(inWindow(at(12), '22:00', '06:00')).toBe(false);
    const sch = { ...cfg, mode: 'schedule' as const, schedule: { from: '01:00', to: '08:00' } };
    expect(decide(sch, { idleSeconds: 0, fullscreen: false }, at(3)).lend).toBe(true);
    expect(decide(sch, { idleSeconds: 9999, fullscreen: false }, at(9))).toMatchObject({ lend: false, reason: expect.stringContaining('01:00') });
    expect(decide({ ...cfg, mode: 'manual' }, { idleSeconds: 0, fullscreen: true }, at(12)).lend).toBe(true);
    expect(decide({ ...cfg, mode: 'manual', enabled: false }, { idleSeconds: 0, fullscreen: false }, at(12)).lend).toBe(false);
  });
});

describe('config, GGUF, idle parsers, presets, Contribute commands', () => {
  it('sanitizeConfig keeps only valid values', () => {
    const c = sanitizeConfig({ mode: 'bogus', idleMinutes: 0, schedule: { from: '25:00', to: '07:30' }, rpcPeers: ['10.0.0.2:50052', 'bad peer', 3], bandwidthMBps: 50, llamaUrl: 'javascript:alert(1)', extra: 1 });
    expect(c.mode).toBe('smart');
    expect(c.idleMinutes).toBe(5);
    expect(c.schedule).toEqual({ from: '01:00', to: '07:30' });
    expect(c.rpcPeers).toEqual(['10.0.0.2:50052']);
    expect(c.bandwidthMBps).toBe(50);
    expect(c.llamaUrl).toBe('');
    expect('extra' in c).toBe(false);
  });

  it('Store: config round trip and a private token file', () => {
    const dir = mkdtempSync(path.join(tmpdir(), 'nm-store-'));
    try {
      const s = new Store(dir);
      const t = s.token();
      expect(t.created).toBe(true);
      expect(s.token()).toEqual({ token: t.token, created: false });
      s.saveConfig({ ...s.loadConfig(), mode: 'schedule' });
      expect(s.loadConfig().mode).toBe('schedule');
      expect(() => s.saveToken('short')).toThrow();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('GGUF metadata: architecture and block count (arrays skipped)', async () => {
    const parts: Buffer[] = [];
    const u32 = (n: number) => { const b = Buffer.alloc(4); b.writeUInt32LE(n); return b; };
    const u64 = (n: number) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(n)); return b; };
    const str = (s: string) => Buffer.concat([u64(Buffer.byteLength(s)), Buffer.from(s)]);
    parts.push(Buffer.from('GGUF'), u32(3), u64(0), u64(3));
    parts.push(str('general.architecture'), u32(8), str('deepseek4'));
    parts.push(str('tokenizer.ggml.tokens'), u32(9), u32(8), u64(2), str('a'), str('bc'));
    parts.push(str('deepseek4.block_count'), u32(4), u32(43));
    const buf = Buffer.concat(parts);
    expect(ggufMetadata(buf)).toMatchObject({ 'general.architecture': 'deepseek4', 'deepseek4.block_count': 43 });
    const dir = mkdtempSync(path.join(tmpdir(), 'nm-gguf-'));
    try {
      writeFileSync(path.join(dir, 'm.gguf'), buf);
      expect(await ggufLayers(path.join(dir, 'm.gguf'))).toBe(43);
      writeFileSync(path.join(dir, 'x.gguf'), 'nope');
      expect(await ggufLayers(path.join(dir, 'x.gguf'))).toBeUndefined();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('idle helpers: Windows line, macOS ioreg, GNOME Mutter', () => {
    expect(parseWinLine('125000 5')).toEqual({ idleSeconds: 125, fullscreen: false });
    expect(parseWinLine('0 3')).toEqual({ idleSeconds: 0, fullscreen: true });
    expect(parseWinLine('garbage')).toBeUndefined();
    expect(parseIoreg('    |   "HIDIdleTime" = 4200000000\n')).toBe(4.2);
    expect(parseMutter('(uint64 61000,)')).toBe(61);
  });

  it('built-in presets say who the model is and never claim another vendor', () => {
    for (const p of BUILTIN_PRESETS) {
      expect(p.system.startsWith(IDENTITY_JA) || p.system.startsWith(IDENTITY_EN)).toBe(true);
      expect(p.system).toContain('DeepSeek-V4.1-Flash-1214 Uncensored');
    }
    expect(IDENTITY_JA).toContain('GPT-4o');
  });

  it('one-line installers and launcher downloads per OS', () => {
    expect(oneLiner('windows', 'https://pool.example/')).toBe('irm https://pool.example/install.ps1 | iex');
    expect(oneLiner('mac', 'https://pool.example')).toBe('curl -fsSL https://pool.example/install.sh | sh');
    expect(launcherAssets('windows')[0]!.file).toBe('neuromesh-win-x64.exe');
    expect(launcherAssets('mac').map((a) => a.file)).toEqual(['neuromesh-darwin-arm64', 'neuromesh-darwin-x64']);
    expect(RECOMMENDED_MODELS.every((m) => m.files[0]!.path.endsWith(m.file))).toBe(true);
  });
});

describe('Launcher: smart idle state machine (fake activity, mock llama-server, no pool)', () => {
  let dir = '';
  let mock: MockLlama | null = null;
  let l: Launcher | null = null;
  afterEach(async () => {
    await l?.stop();
    await mock?.close();
    rmSync(dir, { recursive: true, force: true });
  });

  it('waiting -> on after N idle minutes -> paused at the first input / full-screen game -> on again', async () => {
    dir = mkdtempSync(path.join(tmpdir(), 'nm-launch-'));
    mock = await startMockLlama({ tokenDelayMs: 1 });
    const store = new Store(dir);
    store.saveConfig({ ...DEFAULT_CONFIG, mode: 'smart', idleMinutes: 2, llamaUrl: mock.url });
    const probe = new FakeActivity({ idleSeconds: 10, fullscreen: false });
    const logs: string[] = [];
    l = new Launcher({
      store, server: 'http://127.0.0.1:9', port: 0, open: false, version: 'test', log: (s) => logs.push(s), probe,
      hardware: hw({ ramGiB: 16 }), tickMs: 60_000,
    });
    const settle = async () => {
      await l!.tick();
      for (let i = 0; i < 50 && (l as unknown as { switching: unknown }).switching; i++) await new Promise((r) => setTimeout(r, 20));
    };
    await settle();
    expect(l.lend.state).toBe('waiting');
    expect(l.decision.startsInSec).toBe(110);
    probe.value = { idleSeconds: 121, fullscreen: false };
    await settle();
    expect(l.lend.state).toBe('on');
    expect(l.snapshot().worker).not.toBeNull();
    probe.value = { idleSeconds: 0.3, fullscreen: false };
    await settle();
    expect(l.lend.state).toBe('waiting');
    expect(l.snapshot().worker).toBeNull();
    probe.value = { idleSeconds: 999, fullscreen: true };
    await settle();
    expect(l.lend.state).toBe('waiting');
    expect(l.decision.reason).toContain('全画面');
    probe.value = { idleSeconds: 999, fullscreen: false };
    await settle();
    expect(l.lend.state).toBe('on');
    l.updateConfig({ enabled: false });
    await settle();
    expect(l.lend.state).toBe('off');
    expect(JSON.parse(readFileSync(path.join(dir, 'config.json'), 'utf8')).enabled).toBe(false);
    expect(logs.some((s) => s.includes('lending: on'))).toBe(true);
    expect(logs.some((s) => s.includes('lending: paused'))).toBe(true);
  });
});
