/**
 * Fair priority queue of a compute node that serves several origins at once (mutual-aid mode).
 *
 * The node's executor (one GPU / one CPU) runs one job at a time. Jobs are grouped by flow (one flow per
 * origin pipeline, plus control flows); each flow is FIFO, so a pipeline's FORWARD / TRUNCATE / KV frames
 * keep their order. Between flows the next job is the head job with the earliest effective arrival
 *
 *   effective arrival = time the job became the head of its flow − (weight(flow) − 1) · headStartMs
 *
 * i.e. first-come-first-served, where a contributor's job (weight up to 4, see ledger.ts) counts as having
 * arrived up to 3 · headStartMs (default 250 ms each) earlier. Origin pipelines are lockstep — an origin has
 * at most one job in a node's queue and sends the next only after the answer — so the head start decides
 * every contended pick in the contributor's favour, while a weight-1 job never waits more than
 * 3 · headStartMs longer than under plain FCFS (no starvation, bounded unfairness). Ties: the earlier job.
 */
export interface SchedulerDecision {
  flow: string;
  /** flows that had a job waiting when this one was picked (contention) */
  waiting: string[];
  cost: number;
}

interface Job {
  flow: string;
  cost: number;
  seq: number;
  run: () => Promise<void>;
}

interface Flow {
  jobs: Job[];
  /** when the current head job became the head (ms) */
  headSince: number;
}

export class FairScheduler {
  private readonly flows = new Map<string, Flow>();
  private seq = 0;
  private busy = false;
  private idleWaiters: (() => void)[] = [];
  /** recent decisions made under contention (bounded), for tests and the UI */
  readonly decisions: SchedulerDecision[] = [];
  /** work served per flow (sum of job costs) */
  readonly served = new Map<string, number>();

  constructor(
    private readonly weight: (flow: string) => number = () => 1,
    private readonly onError: (e: unknown) => void = () => {},
    private readonly now: () => number = () => performance.now(),
    /** head start per unit of weight above 1 (ms of the `now` clock) */
    readonly headStartMs = 250,
  ) {}

  /** Queue a job. `cost` is its size (e.g. tokens × layers), used for accounting. */
  push(flow: string, cost: number, run: () => Promise<void>): void {
    let f = this.flows.get(flow);
    if (!f) this.flows.set(flow, (f = { jobs: [], headSince: 0 }));
    if (f.jobs.length === 0) f.headSince = this.now();
    f.jobs.push({ flow, cost, seq: this.seq++, run });
    if (!this.busy) void this.pump();
  }

  /** Jobs waiting (not counting the one running). */
  get pending(): number {
    let n = 0;
    for (const f of this.flows.values()) n += f.jobs.length;
    return n;
  }

  /** Resolves when nothing is queued or running. */
  idle(): Promise<void> {
    if (!this.busy && this.pending === 0) return Promise.resolve();
    return new Promise((r) => this.idleWaiters.push(r));
  }

  /** Drop a finished flow's bookkeeping (its queued jobs, if any, still run). */
  forget(flow: string): void {
    if (!this.flows.get(flow)?.jobs.length) {
      this.flows.delete(flow);
      this.served.delete(flow);
    }
  }

  /** Queue `fn` as a job of `flow` and resolve with its result (after the flow's earlier jobs). */
  run<T>(flow: string, cost: number, fn: () => Promise<T>): Promise<T> {
    return new Promise<T>((resolve, reject) =>
      this.push(flow, cost, async () => {
        try {
          resolve(await fn());
        } catch (e) {
          reject(e);
        }
      }),
    );
  }

  private next(): Job | null {
    let best: Job | null = null;
    let bestT = Infinity;
    for (const [name, f] of this.flows) {
      const j = f.jobs[0];
      if (!j) continue;
      const t = f.headSince - (Math.max(1, this.weight(name)) - 1) * this.headStartMs;
      if (t < bestT || (t === bestT && best && j.seq < best.seq)) {
        best = j;
        bestT = t;
      }
    }
    return best;
  }

  private async pump(): Promise<void> {
    this.busy = true;
    try {
      for (;;) {
        const j = this.next();
        if (!j) break;
        const waiting = [...this.flows].filter(([, f]) => f.jobs.length > 0).map(([n]) => n);
        if (waiting.length > 1) {
          this.decisions.push({ flow: j.flow, waiting, cost: j.cost });
          if (this.decisions.length > 4096) this.decisions.splice(0, 1024);
        }
        const f = this.flows.get(j.flow)!;
        f.jobs.shift();
        f.headSince = this.now();
        this.served.set(j.flow, (this.served.get(j.flow) ?? 0) + j.cost);
        try {
          await j.run();
        } catch (e) {
          this.onError(e);
        }
      }
    } finally {
      this.busy = false;
      const w = this.idleWaiters;
      this.idleWaiters = [];
      for (const r of w) r();
    }
  }
}
