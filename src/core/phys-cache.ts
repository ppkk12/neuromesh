/**
 * Ref-counted cache of the weights of PHYSICAL layers, shared by the executors of one model on one device.
 *
 * A looped model (ModelConfig.loop) maps several logical layers to one physical layer's weights. Inside one executor they are
 * uploaded once, but a stage made of several executors (a CompositeExecutor after a range expansion, an origin holding
 * [0,1)+[43,44)) would upload a physical layer once per executor. Executors given the same cache take a reference to an
 * existing entry instead; the entry's resources are freed (`free`) when the last executor holding it is disposed.
 *
 * A cache belongs to ONE model (same weights) and one device: the owner creates it per stage / per session.
 * Executors created through `run` are serialized, so a second create never sees a half-uploaded entry.
 */
export class PhysWeightCache {
  private readonly entries = new Map<number, { value: unknown; refs: number; free: () => void }>();
  private tail: Promise<unknown> = Promise.resolve();
  /** how many entries were freed so far (tests) */
  freed = 0;

  /** Take a reference to the entry of physical layer `li`, or undefined. */
  acquire<T>(li: number): T | undefined {
    const e = this.entries.get(li);
    if (!e) return undefined;
    e.refs++;
    return e.value as T;
  }

  /** Register a new entry (one reference, held by the caller). */
  add(li: number, value: unknown, free: () => void): void {
    if (this.entries.has(li)) throw new Error(`PhysWeightCache: physical layer ${li} is already cached`);
    this.entries.set(li, { value, refs: 1, free });
  }

  release(li: number): void {
    const e = this.entries.get(li);
    if (!e) return;
    if (--e.refs > 0) return;
    this.entries.delete(li);
    this.freed++;
    e.free();
  }

  /** physical layers currently cached */
  get layers(): number[] {
    return [...this.entries.keys()].sort((a, b) => a - b);
  }

  /** total references held (tests) */
  get refs(): number {
    let n = 0;
    for (const e of this.entries.values()) n += e.refs;
    return n;
  }

  /** run `fn` after every earlier run finished (executor creation that fills / reads this cache) */
  run<T>(fn: () => Promise<T>): Promise<T> {
    const p = this.tail.then(fn, fn);
    this.tail = p.catch(() => {});
    return p;
  }
}
