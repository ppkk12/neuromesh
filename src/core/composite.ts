/**
 * A LayerExecutor made of consecutive executors: [a, b) + [b, c) + ... behaves as [a, end).
 * Used when a stage grows (failover re-plan): the layers it already holds keep their uploaded weights
 * and only the new layers are loaded. Numerically identical to one executor over the whole range
 * (each layer's arithmetic does not depend on which executor runs it; activations pass between parts
 * as f32, exactly as between layers inside one executor).
 */
import type { KvSnapshot, LayerExecutor, LayerRange } from './executor.js';

export class CompositeExecutor implements LayerExecutor {
  readonly range: LayerRange;
  readonly maxSeq: number;
  constructor(readonly parts: LayerExecutor[]) {
    if (parts.length === 0) throw new Error('CompositeExecutor: no parts');
    for (let i = 1; i < parts.length; i++) {
      if (parts[i].range.start !== parts[i - 1].range.end) throw new Error('CompositeExecutor: parts are not consecutive');
    }
    this.range = { start: parts[0].range.start, end: parts[parts.length - 1].range.end };
    this.maxSeq = Math.min(...parts.map((p) => p.maxSeq));
  }

  /** flatten nested composites into their leaf executors */
  static leaves(e: LayerExecutor): LayerExecutor[] {
    return e instanceof CompositeExecutor ? e.parts.flatMap((p) => CompositeExecutor.leaves(p)) : [e];
  }

  get length(): number {
    return this.parts[0].length;
  }

  get setTokenIds(): ((ids: ArrayLike<number>, pos0: number) => void) | undefined {
    const ps = this.parts.filter((p) => p.setTokenIds);
    return ps.length ? (ids, pos0) => ps.forEach((p) => p.setTokenIds!(ids, pos0)) : undefined;
  }

  async forward(x: Float32Array, nTok: number, pos0: number): Promise<Float32Array> {
    // roll back every part first (all or nothing), then run them
    if (pos0 < this.length) this.truncate(pos0);
    let y = x;
    for (const p of this.parts) y = await p.forward(y, nTok, pos0);
    return y;
  }

  /**
   * All parts or none: if a part cannot restore `len` (NonRestorableError, e.g. DeltaNet state outside the
   * rollback window) after earlier parts already did, every part is emptied (length 0, always restorable)
   * so the parts never disagree; the error is rethrown and the caller replays from 0.
   */
  truncate(len: number): void {
    try {
      for (const p of this.parts) if (len < p.length) p.truncate(len);
    } catch (e) {
      for (const p of this.parts) if (p.length > 0) p.truncate(0);
      throw e;
    }
  }

  async exportKV(): Promise<KvSnapshot> {
    const snaps = [];
    for (const p of this.parts) snaps.push(await p.exportKV());
    return {
      range: { ...this.range },
      length: snaps[0].length,
      numKvHeads: snaps[0].numKvHeads,
      headDim: snaps[0].headDim,
      k: snaps.flatMap((s) => s.k),
      v: snaps.flatMap((s) => s.v),
      ...(snaps.some((s) => s.states) ? { states: snaps.flatMap((s) => s.states ?? s.k.map(() => null)) } : {}),
    };
  }

  async importKV(s: KvSnapshot): Promise<void> {
    if (s.range.start !== this.range.start || s.range.end !== this.range.end) throw new Error('importKV: range mismatch');
    let off = 0;
    for (const p of this.parts) {
      const n = p.range.end - p.range.start;
      await p.importKV({ ...s, range: { ...p.range }, k: s.k.slice(off, off + n), v: s.v.slice(off, off + n), states: s.states?.slice(off, off + n) });
      off += n;
    }
  }

  dispose(): void {
    for (const p of this.parts) p.dispose();
  }
}
