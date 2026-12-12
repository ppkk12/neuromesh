/**
 * RTCPeerConnection constructor lookup.
 *
 * Browsers: globalThis.RTCPeerConnection. Node: the 'node-datachannel/polyfill' package (libdatachannel
 * binding, browser-compatible API). The import is dynamic with a non-literal specifier so bundlers (vite)
 * never try to pull the native module into a browser bundle; in a browser the global is always used first.
 * Returns null when WebRTC is unavailable (old browser, polyfill not installed / native build missing).
 */
export type RtcPeerConnectionCtor = typeof RTCPeerConnection;

let cached: Promise<RtcPeerConnectionCtor | null> | null = null;

export function getRtcPeerConnection(): Promise<RtcPeerConnectionCtor | null> {
  const g = (globalThis as { RTCPeerConnection?: RtcPeerConnectionCtor }).RTCPeerConnection;
  if (typeof g === 'function') return Promise.resolve(g);
  cached ??= (async () => {
    try {
      const spec = 'node-datachannel/polyfill';
      const mod = (await import(/* @vite-ignore */ spec)) as { RTCPeerConnection?: unknown; default?: { RTCPeerConnection?: unknown } };
      const ctor = mod.RTCPeerConnection ?? mod.default?.RTCPeerConnection;
      return typeof ctor === 'function' ? (ctor as RtcPeerConnectionCtor) : null;
    } catch {
      return null;
    }
  })();
  return cached;
}
