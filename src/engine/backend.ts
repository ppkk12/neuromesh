/** Backend selection: build Layer/Head executors on the CPU reference or on WebGPU. */
import type { BackendKind, HeadExecutor, LayerExecutor, LayerRange } from '../core/executor.js';
import type { ModelWeights } from '../model/weights.js';
import { CpuHeadExecutor, CpuLayerExecutor } from '../cpu/executor.js';
import type { PhysWeightCache } from '../core/phys-cache.js';
import { physicalLayersOf } from '../model/config.js';

export type ComputeBackend = Exclude<BackendKind, 'native'>;

/** Options for layer executors (GPU only; the CPU executor only references the shared host weight arrays). */
export interface LayerExecutorOptions {
  /**
   * Looped models: executors of one model created with the same cache upload each physical layer once between them.
   */
  physCache?: PhysWeightCache;
  /** after each physical layer's upload: lets the caller drop the host copy */
  onPhysicalUploaded?: (physicalLayer: number) => void;
  /** streaming load: awaited before a physical layer's weights are read (WebGPU only; the CPU reference needs them all up front) */
  awaitPhysical?: (physicalLayer: number) => Promise<void>;
}

export async function createLayerExecutor(backend: ComputeBackend, w: ModelWeights, range: LayerRange, maxSeq: number, opts: LayerExecutorOptions = {}): Promise<LayerExecutor> {
  if (backend === 'cpu') {
    if (opts.awaitPhysical) for (const p of new Set(physicalLayersOf(w.config, range.start, range.end))) await opts.awaitPhysical(p);
    return new CpuLayerExecutor(w, range, maxSeq);
  }
  const { getGpuContext } = await import('../gpu/device.js');
  const { GpuLayerExecutor } = await import('../gpu/executor.js');
  return GpuLayerExecutor.create(await getGpuContext(), w, range, maxSeq, {
    physCache: opts.physCache,
    onPhysicalUploaded: opts.onPhysicalUploaded,
    awaitPhysical: opts.awaitPhysical,
  });
}

export async function createHeadExecutor(backend: ComputeBackend, w: ModelWeights): Promise<HeadExecutor> {
  if (backend === 'cpu') return new CpuHeadExecutor(w);
  const { getGpuContext } = await import('../gpu/device.js');
  const { GpuHeadExecutor } = await import('../gpu/executor.js');
  return GpuHeadExecutor.create(await getGpuContext(), w);
}
