/**
 * Latency / bandwidth emulation wrapper (real timers, no fake numbers): every frame sent through the
 * wrapper is held for `oneWayMs` (plus serialization time bytes/bandwidth on a single FIFO "wire") before
 * it is handed to the wrapped link. Ordering is preserved by a single delivery queue. Wrap BOTH ends of
 * a connection to emulate a symmetric link (RTT = 2 * oneWayMs). Receive side is pass-through.
 * close() flushes frames already queued (so a trailing BYE is delivered) and then closes.
 */
import type { Link, LinkStats } from './link.js';

export function withLatency(link: Link, oneWayMs: number, bandwidthBytesPerSec?: number): Link {
  if (!(oneWayMs >= 0) || !Number.isFinite(oneWayMs)) throw new Error('oneWayMs must be >= 0');
  if (bandwidthBytesPerSec !== undefined && !(bandwidthBytesPerSec > 0)) throw new Error('bandwidth must be > 0');
  const queue: { due: number; frame: Uint8Array }[] = [];
  let wireFreeAt = 0;
  let timer: ReturnType<typeof setTimeout> | null = null;
  let closing = false;
  let dead = false;

  const finishClose = () => {
    if (!dead) {
      dead = true;
      link.close();
    }
  };
  const pump = () => {
    timer = null;
    const now = performance.now();
    while (queue.length && queue[0].due <= now + 0.05) {
      const { frame } = queue.shift()!;
      if (link.open) link.send(frame);
    }
    if (queue.length) timer = setTimeout(pump, Math.max(0, queue[0].due - performance.now()));
    else if (closing) finishClose();
  };

  const w: Link = {
    get peerId() {
      return link.peerId;
    },
    get open() {
      return link.open && !closing;
    },
    get stats(): LinkStats {
      return link.stats;
    },
    get onFrame() {
      return link.onFrame;
    },
    set onFrame(v) {
      link.onFrame = v;
    },
    get onClose() {
      return link.onClose;
    },
    set onClose(v) {
      link.onClose = (r) => {
        queue.length = 0;
        if (timer) clearTimeout(timer);
        timer = null;
        v?.(r);
      };
    },
    send(frame: Uint8Array) {
      if (closing || !link.open) throw new Error('link closed');
      const now = performance.now();
      let depart = now;
      if (bandwidthBytesPerSec !== undefined) {
        wireFreeAt = Math.max(wireFreeAt, now) + (frame.length / bandwidthBytesPerSec) * 1000;
        depart = wireFreeAt;
      }
      queue.push({ due: depart + oneWayMs, frame });
      if (!timer) timer = setTimeout(pump, Math.max(0, queue[0].due - now));
    },
    close() {
      if (closing) return;
      closing = true;
      if (!queue.length) finishClose();
    },
  };
  return w;
}
