/**
 * Stop-string matching on streamed text. Stop strings can straddle token boundaries, so the filter
 * withholds only the longest tail of the text seen so far that could still grow into a stop string
 * (a proper prefix of some stop), and never emits anything at or past a completed stop string.
 */
export class StopFilter {
  private buf = '';
  private done = false;
  private readonly stops: string[];

  constructor(stops: readonly string[] | undefined) {
    this.stops = (stops ?? []).filter((s) => s.length > 0);
  }

  get hit(): boolean {
    return this.done;
  }

  /** Feed decoded text. `emit` is safe to send to the client; `hit` = a stop string completed (nothing more may be sent). */
  push(text: string): { emit: string; hit: boolean } {
    if (this.done) return { emit: '', hit: true };
    if (this.stops.length === 0) return { emit: text, hit: false };
    this.buf += text;
    let at = -1;
    for (const s of this.stops) {
      const i = this.buf.indexOf(s);
      if (i >= 0 && (at < 0 || i < at)) at = i;
    }
    if (at >= 0) {
      const emit = this.buf.slice(0, at);
      this.buf = '';
      this.done = true;
      return { emit, hit: true };
    }
    // longest suffix of buf that is a proper prefix of some stop string stays withheld
    let keep = 0;
    for (const s of this.stops) {
      const max = Math.min(s.length - 1, this.buf.length);
      for (let k = max; k > keep; k--) {
        if (this.buf.endsWith(s.slice(0, k))) {
          keep = k;
          break;
        }
      }
    }
    const emit = this.buf.slice(0, this.buf.length - keep);
    this.buf = this.buf.slice(this.buf.length - keep);
    return { emit, hit: false };
  }

  /** End of generation without a stop hit: release the withheld tail (it never completed a stop string). */
  flush(): string {
    if (this.done) return '';
    const r = this.buf;
    this.buf = '';
    return r;
  }
}
