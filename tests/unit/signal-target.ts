/**
 * Signaling server under test: the in-process Node server (default) or an already running Cloudflare Worker
 * (`wrangler dev`, see `npm run test:cf-signaling`) when NEUROMESH_SIGNAL_URL is set, e.g. ws://127.0.0.1:8787/signal.
 * The Worker must run with `--var ALLOW_LIMIT_OVERRIDE:1` so tests can ask for small limits via `?limits=<json>`
 * (a production Worker ignores that parameter).
 */
import { createSignalingServer, type SignalingOptions } from '../../src/server/signaling.js';
import type { RelayLimits } from '../../src/net/signaling-types.js';

export const REMOTE_SIGNAL_URL: string | undefined = process.env.NEUROMESH_SIGNAL_URL || undefined;

export interface SignalTarget {
  url: string;
  relay: RelayLimits | null;
  stats(): Promise<{ rooms: number; peers: number }>;
  relayStats(): Promise<{ messages: number; bytes: number; dropped: number }>;
  close(): Promise<void>;
}

export async function startSignaling(opts: SignalingOptions = {}): Promise<SignalTarget> {
  if (!REMOTE_SIGNAL_URL) {
    const s = await createSignalingServer(opts);
    return { url: s.url, relay: s.relay, stats: async () => s.stats(), relayStats: async () => s.relayStats(), close: () => s.close() };
  }
  const { port: _p, host: _h, server: _s, path: _path, ...limits } = opts;
  const u = new URL(REMOTE_SIGNAL_URL);
  // a unique limit set per call (own Durable Object, no state shared between tests)
  const uniq = { ...limits } as Record<string, unknown>;
  u.searchParams.set('limits', JSON.stringify(uniq));
  u.searchParams.set('t', Math.random().toString(36).slice(2)); // distinct object per start (ignored by the Worker)
  const http = new URL(u.href.replace(/^ws/, 'http'));
  const q = http.searchParams.get('limits')!;
  const base = new URL('/__stats', http);
  base.searchParams.set('limits', q);
  base.searchParams.set('t', http.searchParams.get('t')!);
  const fetchStats = async () => (await (await fetch(base)).json()) as { rooms: number; peers: number; relay: { messages: number; bytes: number; dropped: number } };
  const probe = await fetch(base);
  if (!probe.ok) throw new Error(`Worker at ${REMOTE_SIGNAL_URL} does not expose /__stats: start it with --var ALLOW_LIMIT_OVERRIDE:1`);
  return {
    url: u.href,
    relay: opts.relayMaxMessageBytes === 0 ? null : { maxMessageBytes: opts.relayMaxMessageBytes ?? 262144, burstBytes: opts.relayBurstBytes ?? 64 << 20, bytesPerSec: opts.relayBytesPerSec ?? 32 << 20, burstMessages: opts.relayBurstMessages ?? 4096, messagesPerSec: opts.relayMessagesPerSec ?? 2048 },
    stats: async () => {
      const s = await fetchStats();
      return { rooms: s.rooms, peers: s.peers };
    },
    relayStats: async () => (await fetchStats()).relay,
    close: async () => {},
  };
}
