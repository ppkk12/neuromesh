/** Shared view-model types for the NeuroMesh browser UI. Every value shown on screen comes from these inputs. */

export type NodeStatus = 'connecting' | 'loading' | 'ready' | 'computing' | 'lost';
export type DeviceKind = 'desktop' | 'laptop' | 'phone';

export interface LayerSpan {
  start: number;
  end: number;
}

export interface DeviceView {
  id: string;
  name: string;
  /** host = this tab's origin (Node 0) */
  role: 'host' | 'peer';
  kind: DeviceKind;
  /** half-open layer ranges held by this device */
  layers: LayerSpan[];
  status: NodeStatus;
  gpu?: string;
  transport?: 'local' | 'rtc' | 'relay' | 'ws';
  rttMs?: number;
  /** bytes per decoded token on this device's link (origin's view), measured */
  outPerTok?: number;
  inPerTok?: number;
}

export interface MeshSummary {
  devices: number;
  tokPerSec: number | null;
  phase: 'off' | 'idle' | 'prefill' | 'decode' | 'healing';
  /** speculative decoding: mean accepted drafts per verify step and acceptance rate, when used */
  spec?: { meanAccepted: number; acceptRate: number; steps: number } | null;
}
