/**
 * Two-lane job queue: credit holders (priority lane) first, everybody else (free lane) in the capacity left over.
 * Anti-starvation: after `burst` consecutive priority dispatches a free job that has waited longer than
 * `freeMaxWaitMs` is served next. FIFO within a lane; a requeued job (its worker vanished) goes to the head of its lane.
 * Pure and synchronous (the Durable Object owns the clock and the sockets).
 */
import type { Lane } from './protocol.js';

export interface Queued {
  id: string;
  lane: Lane;
  enqueuedAt: number;
}

export interface SchedulerOptions {
  burst?: number;
  freeMaxWaitMs?: number;
}

export class Scheduler<J extends Queued> {
  private readonly lanes: Record<Lane, J[]> = { priority: [], free: [] };
  private streak = 0;
  private readonly burst: number;
  private readonly freeMaxWaitMs: number;

  constructor(o: SchedulerOptions = {}) {
    this.burst = o.burst ?? 4;
    this.freeMaxWaitMs = o.freeMaxWaitMs ?? 60_000;
  }

  get size(): number {
    return this.lanes.priority.length + this.lanes.free.length;
  }
  count(lane: Lane): number {
    return this.lanes[lane].length;
  }

  enqueue(j: J): void {
    this.lanes[j.lane].push(j);
  }

  /** put a job back at the head of its lane (worker lost mid-generation) */
  requeueFront(j: J): void {
    this.lanes[j.lane].unshift(j);
  }

  remove(id: string): J | undefined {
    for (const lane of ['priority', 'free'] as const) {
      const q = this.lanes[lane];
      const i = q.findIndex((j) => j.id === id);
      if (i >= 0) return q.splice(i, 1)[0];
    }
    return undefined;
  }

  /** next job to dispatch for which `fits` holds (a worker with enough context), or undefined */
  next(now: number, fits: (j: J) => boolean = () => true): J | undefined {
    const p = this.lanes.priority;
    const f = this.lanes.free;
    const fi = f.findIndex(fits);
    const starving = fi >= 0 && this.streak >= this.burst && now - f[fi]!.enqueuedAt >= this.freeMaxWaitMs;
    const pi = starving ? -1 : p.findIndex(fits);
    if (pi >= 0) {
      this.streak++;
      return p.splice(pi, 1)[0];
    }
    if (fi >= 0) {
      this.streak = 0;
      return f.splice(fi, 1)[0];
    }
    return undefined;
  }

  /** 1-based position of every queued job in dispatch order (priority lane first) */
  positions(): Map<string, number> {
    const m = new Map<string, number>();
    let i = 0;
    for (const j of this.lanes.priority) m.set(j.id, ++i);
    for (const j of this.lanes.free) m.set(j.id, ++i);
    return m;
  }

  /** drop jobs older than ttl; returns them */
  expire(now: number, ttlMs: number): J[] {
    const out: J[] = [];
    for (const lane of ['priority', 'free'] as const) {
      const keep: J[] = [];
      for (const j of this.lanes[lane]) (now - j.enqueuedAt > ttlMs ? out : keep).push(j);
      this.lanes[lane] = keep;
    }
    return out;
  }

  all(): J[] {
    return [...this.lanes.priority, ...this.lanes.free];
  }
}

/** token bucket (free-lane rate limit): returns the new level, or -1 when empty */
export function takeToken(level: number, lastMs: number, now: number, burst: number, perMinute: number): { level: number; ok: boolean } {
  const refilled = Math.min(burst, level + ((now - lastMs) / 60_000) * perMinute);
  if (refilled < 1) return { level: refilled, ok: false };
  return { level: refilled - 1, ok: true };
}
