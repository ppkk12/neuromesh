/**
 * What this PC should do, from its hardware (pure: tested in tests/unit).
 *   solo  the model fits in VRAM + RAM here: lend this PC alone (best model that fits)
 *   rpc   not enough alone, but worth combining with other PCs on the LAN (llama.cpp rpc-server)
 *   use   too small to host the model: use the pool only (API bridge, phone sync)
 * The Engram lookup table is memory-mapped and read on demand, so only the backbone has to fit in memory; the whole
 * download has to fit on disk.
 */
import { RECOMMENDED_MODELS, type RecommendedModel } from '../src/pool/constants.js';
import type { Hardware } from './hw.js';

export type Backend = 'cuda' | 'rocm' | 'vulkan' | 'metal' | 'cpu';
export type Plan = 'solo' | 'rpc' | 'use';

export interface ModelFit {
  id: string;
  repo: string;
  backboneGiB: number;
  downloadGiB: number;
  /** backbone + working memory fits in usable VRAM + RAM */
  fitsMemory: boolean;
  fitsDisk: boolean;
  /** PCs like this one needed over RPC (1 = alone) */
  pcs: number;
  /** share of the backbone that sits in GPU memory (speed hint) */
  gpuShare: number;
}

export interface Recommendation {
  plan: Plan;
  modelId?: string;
  backend: Backend;
  /** memory the model may use here (GiB) */
  usableGiB: number;
  vramGiB: number;
  models: ModelFit[];
  /** Japanese one-liners for the dashboard */
  summary: string;
  notes: string[];
}

const GB = 1e9;
const GiB = 1024 ** 3;
/** KV cache (8k context), compute buffers and the OS's own share */
export const WORK_GiB = 10;
/** below this a PC is not worth an RPC slot */
const RPC_MIN_GiB = 24;

export function backendFor(h: Hardware): Backend {
  if (h.os === 'mac') return h.arch === 'arm64' ? 'metal' : 'cpu';
  if (h.gpus.some((g) => g.vendor === 'nvidia')) return 'cuda';
  const amd = h.gpus.some((g) => g.vendor === 'amd');
  if (amd && h.os === 'linux' && h.rocm) return 'rocm';
  if (amd || h.gpus.some((g) => g.vendor === 'intel' && g.vramGiB >= 4)) return 'vulkan';
  return 'cpu';
}

/** dedicated GPU memory the backend can use */
export function vramFor(h: Hardware, b: Backend): number {
  if (b === 'cpu' || b === 'metal') return 0;
  const vendor = b === 'cuda' ? 'nvidia' : b === 'rocm' ? 'amd' : undefined;
  return h.gpus.filter((g) => (vendor ? g.vendor === vendor : g.vendor !== 'other')).reduce((a, g) => a + g.vramGiB, 0);
}

export function usableMemoryGiB(h: Hardware, b: Backend): number {
  // Apple Silicon: Metal may wire ~75% of the unified memory; elsewhere leave ~20% of RAM to the OS
  if (b === 'metal') return Math.max(0, h.ramGiB * 0.75);
  return Math.max(0, vramFor(h, b) + h.ramGiB * 0.8);
}

export function fitOf(m: RecommendedModel, h: Hardware, b: Backend): ModelFit {
  const backboneGiB = (m.backboneGB * GB) / GiB;
  const downloadGiB = (m.sizeGB * GB) / GiB;
  const need = backboneGiB + WORK_GiB;
  const usable = usableMemoryGiB(h, b);
  const vram = b === 'metal' ? usable : vramFor(h, b);
  return {
    id: m.id,
    repo: m.repo,
    backboneGiB: Math.round(backboneGiB * 10) / 10,
    downloadGiB: Math.round(downloadGiB * 10) / 10,
    fitsMemory: usable >= need,
    fitsDisk: h.diskFreeGiB >= downloadGiB + 5,
    pcs: usable > 0 ? Math.max(1, Math.ceil(need / usable)) : Infinity,
    gpuShare: Math.max(0, Math.min(1, vram / need)),
  };
}

export function recommend(h: Hardware): Recommendation {
  const backend = backendFor(h);
  const usableGiB = Math.round(usableMemoryGiB(h, backend) * 10) / 10;
  const vramGiB = Math.round(vramFor(h, backend) * 10) / 10;
  const models = RECOMMENDED_MODELS.map((m) => fitOf(m, h, backend));
  const notes: string[] = [];
  const solo = models.find((m) => m.fitsMemory && m.fitsDisk) ?? models.find((m) => m.fitsMemory);
  if (solo) {
    if (!solo.fitsDisk) notes.push(`空きディスクが足りません（必要 約 ${Math.ceil(solo.downloadGiB + 5)} GB / 空き ${Math.floor(h.diskFreeGiB)} GB）。容量を空けてからダウンロードしてください。`);
    if (solo.gpuShare < 0.5) notes.push('モデルの大半が RAM に載るため速度は控えめです（GPU メモリが多いほど速くなります）。');
    if (backend === 'cpu') notes.push('対応 GPU が見つからないため CPU で動かします。');
    return {
      plan: 'solo', modelId: solo.id, backend, usableGiB, vramGiB, models, notes,
      summary: `この PC 1 台で ${solo.id === RECOMMENDED_MODELS[0]!.id ? '最高品質の' : '軽量版の'}モデルを動かせます。`,
    };
  }
  const light = models.reduce((a, m) => (m.backboneGiB < a.backboneGiB ? m : a));
  if (usableGiB >= RPC_MIN_GiB) {
    notes.push(`同じくらいの PC があと ${light.pcs - 1} 台あれば、LAN 内 RPC 合体モードで動かせます（他の PC で「neuromesh-worker rpc」を実行）。`);
    notes.push('llama.cpp の RPC には認証がありません。信頼できる LAN の中だけで使ってください。');
    return {
      plan: 'rpc', modelId: light.id, backend, usableGiB, vramGiB, models, notes,
      summary: `この PC だけではメモリが足りません（使える ${Math.floor(usableGiB)} GB / 必要 約 ${Math.ceil(light.backboneGiB + WORK_GiB)} GB）。LAN 内の PC と合体させるか、使う専用モードで使えます。`,
    };
  }
  notes.push('チャット・SillyTavern・Claude Code からプールを使う「使う専用（API ブリッジ）モード」がおすすめです。');
  return {
    plan: 'use', backend, usableGiB, vramGiB, models, notes,
    summary: `この PC はモデルを載せるにはメモリが小さめです（使える ${Math.floor(usableGiB)} GB）。使う専用モードで快適に使えます。`,
  };
}

/**
 * llama.cpp `--n-cpu-moe`: how many layers keep their MoE experts in RAM so the rest fits in VRAM.
 * 0 = everything on the GPU. Rough: the experts are most of the backbone.
 */
export function nCpuMoeFor(backboneGiB: number, vramGiB: number, layers: number): number {
  if (vramGiB <= 0) return layers;
  const room = vramGiB - WORK_GiB;
  if (room >= backboneGiB) return 0;
  const onCpu = (backboneGiB - Math.max(0, room)) / backboneGiB;
  return Math.max(0, Math.min(layers, Math.ceil(onCpu * layers) + 1));
}
