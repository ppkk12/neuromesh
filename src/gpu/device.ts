/**
 * WebGPU device acquisition (singleton per JS realm).
 *
 *  - Browser: `navigator.gpu`.
 *  - Node: the npm `webgpu` package (Dawn; D3D12 on Windows). It is loaded with a dynamic import whose
 *    specifier is held in a variable so browser bundlers never try to resolve it, and its `globals`
 *    (GPUBufferUsage, GPUMapMode, GPUShaderStage, …) are copied onto globalThis so the same code runs
 *    in both environments.
 *
 * Limits: WebGPU devices get conservative default limits (e.g. 128 MiB max storage binding) unless the
 * larger adapter limits are requested explicitly. We request the adapter's maxStorageBufferBindingSize,
 * maxBufferSize and maxComputeWorkgroupStorageSize so big matrices (LM head) need fewer row-splits.
 * No optional feature is required (in particular not `shader-f16`): every kernel is plain f32/u32 WGSL.
 *
 * Node caveat: calling getMappedRange() twice on the same mapped range throws OperationError, so the
 * executors map once and copy out.
 */

export interface GpuAdapterSummary {
  vendor: string;
  architecture: string;
  device: string;
  description: string;
}

export interface GpuLimits {
  maxStorageBufferBindingSize: number;
  maxBufferSize: number;
  maxComputeWorkgroupStorageSize: number;
  maxComputeWorkgroupsPerDimension: number;
  maxStorageBuffersPerShaderStage: number;
  minUniformBufferOffsetAlignment: number;
}

export interface GpuContext {
  device: GPUDevice;
  adapterInfo: GpuAdapterSummary;
  limits: GpuLimits;
  features: string[];
  /** 'browser' (navigator.gpu) or 'node' (npm webgpu / Dawn). */
  runtime: 'browser' | 'node';
  /** Set once the device is lost; executors refuse to run afterwards. */
  lost: GPUDeviceLostInfo | null;
}

let pending: Promise<GpuContext> | null = null;
/** Keeps the Node GPU instance reachable for the lifetime of the process (Dawn tears down when collected). */
let nodeGpuInstance: GPU | null = null;

async function getGpuApi(): Promise<{ gpu: GPU; runtime: 'browser' | 'node' }> {
  const nav = (globalThis as { navigator?: { gpu?: GPU } }).navigator;
  if (nav && nav.gpu) return { gpu: nav.gpu, runtime: 'browser' };
  const isNode = typeof process !== 'undefined' && !!(process as { versions?: { node?: string } }).versions?.node;
  if (!isNode) throw new Error('WebGPU is not available in this environment (navigator.gpu missing)');
  const spec = 'webgpu';
  const mod = (await import(/* @vite-ignore */ spec)) as { create: (o: string[]) => GPU; globals: object };
  Object.assign(globalThis, mod.globals);
  nodeGpuInstance = mod.create([]);
  return { gpu: nodeGpuInstance, runtime: 'node' };
}

async function init(): Promise<GpuContext> {
  const { gpu, runtime } = await getGpuApi();
  const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('WebGPU: no adapter');
  const al = adapter.limits;
  const requiredLimits: Record<string, number> = {
    maxStorageBufferBindingSize: al.maxStorageBufferBindingSize,
    maxBufferSize: al.maxBufferSize,
    maxComputeWorkgroupStorageSize: al.maxComputeWorkgroupStorageSize,
  };
  // optional features: timestamp-query (profiling), shader-f16 / subgroups (fast kernels, chosen per device)
  const requiredFeatures = (['timestamp-query', 'shader-f16', 'subgroups'] as const).filter((f) => adapter.features.has(f)) as GPUFeatureName[];
  const device = await adapter.requestDevice({ requiredLimits, requiredFeatures });
  const info = (adapter as { info?: GPUAdapterInfo }).info;
  const ctx: GpuContext = {
    device,
    adapterInfo: {
      vendor: info?.vendor ?? '',
      architecture: info?.architecture ?? '',
      device: info?.device ?? '',
      description: info?.description ?? '',
    },
    limits: {
      maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
      maxBufferSize: device.limits.maxBufferSize,
      maxComputeWorkgroupStorageSize: device.limits.maxComputeWorkgroupStorageSize,
      maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
      maxStorageBuffersPerShaderStage: device.limits.maxStorageBuffersPerShaderStage,
      minUniformBufferOffsetAlignment: device.limits.minUniformBufferOffsetAlignment,
    },
    features: [...device.features].map(String),
    runtime,
    lost: null,
  };
  device.lost.then((li) => {
    ctx.lost = li;
    if (pending) pending = null; // a later getGpuContext() call creates a fresh device
    console.warn(`[neuromesh/gpu] device lost (${li.reason}): ${li.message}`);
  });
  device.onuncapturederror = (ev: GPUUncapturedErrorEvent) => {
    console.error(`[neuromesh/gpu] uncaptured ${ev.error.constructor?.name ?? 'GPUError'}: ${ev.error.message}`);
  };
  return ctx;
}

/** Shared device for this realm. A lost device is replaced on the next call. */
export function getGpuContext(): Promise<GpuContext> {
  if (!pending) {
    pending = init().catch((e) => {
      pending = null;
      throw e;
    });
  }
  return pending;
}

/** Run `fn` inside validation + out-of-memory error scopes and throw the first captured error. */
export async function withErrorScopes<T>(device: GPUDevice, what: string, fn: () => T | Promise<T>): Promise<T> {
  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('validation');
  let result: T;
  try {
    result = await fn();
  } finally {
    const v = await device.popErrorScope();
    const m = await device.popErrorScope();
    const err = v ?? m;
    if (err) throw new Error(`WebGPU error during ${what}: ${err.message}`);
  }
  return result;
}

/** Node-only keep-alive reference (exported for diagnostics). */
export function nodeGpu(): GPU | null {
  return nodeGpuInstance;
}
