/**
 * NeuroMesh v2 Worker: serves the web UI (static assets) and routes the pool API to ONE Durable Object
 * (`PoolDO`, name = POOL_ID). Users and workers only ever talk to Cloudflare: neither learns the other's address.
 *
 *   GET  /api/health                      ok
 *   GET  /api/pool                        online workers, slots, queue lengths (no auth)
 *   GET  /api/credit        Bearer token  balance of the token's account
 *   POST /api/link          Bearer token  one-time link code (5 min) for another device
 *   POST /api/link/redeem   Bearer token  {code}: bind this token to the issuer's account
 *   POST /api/link/unlink   Bearer token  give this token its own (empty) account again
 *   GET  /ws/client                       WSS: chat jobs (hello -> chat/cancel, streamed deltas)
 *   GET  /ws/worker                       WSS: native worker CLI (register -> jobs, deltas, heartbeats)
 *
 * Zero-log: nothing here or in the Durable Object writes prompts, outputs or tokens to logs or storage
 * (`observability` is off in wrangler.toml; the DO stores only token hashes, balances and link codes).
 */
import { POOL_ID } from '../../src/pool/constants.js';
import { PoolDO } from './pool-do.js';

export { PoolDO };

export interface Env {
  POOL: DurableObjectNamespace<PoolDO>;
  ASSETS?: Fetcher;
  /** "1": enables /api/__test/* (local tests only; never set in production) */
  TEST_MODE?: string;
  HB_TIMEOUT_MS?: string;
  FREE_BURST?: string;
  FREE_PER_MIN?: string;
  /** per client address (several accounts behind one address); default 2x the account limits */
  FREE_IP_BURST?: string;
  FREE_IP_PER_MIN?: string;
  LINK_TTL_MS?: string;
  STALL_MS?: string;
}

const SECURITY_HEADERS: Record<string, string> = {
  'x-content-type-options': 'nosniff',
  'referrer-policy': 'no-referrer',
  'cache-control': 'no-store',
};

export default {
  async fetch(req: Request, env: Env): Promise<Response> {
    const url = new URL(req.url);
    const p = url.pathname;
    if (p === '/api/health') return new Response('ok', { headers: { 'content-type': 'text/plain', ...SECURITY_HEADERS } });
    if (p.startsWith('/api/') || p === '/ws/client' || p === '/ws/worker') {
      if (p.startsWith('/api/__test/') && env.TEST_MODE !== '1') return new Response('not found', { status: 404 });
      const stub = env.POOL.get(env.POOL.idFromName(POOL_ID));
      const fwd = new Request(`https://pool${p}`, req);
      // client address for the free-lane rate limit only (kept in memory, never stored)
      fwd.headers.set('x-nm-ip', req.headers.get('cf-connecting-ip') ?? 'local');
      const r = await stub.fetch(fwd);
      if (r.webSocket) return r;
      const h = new Headers(r.headers);
      for (const [k, v] of Object.entries(SECURITY_HEADERS)) h.set(k, v);
      return new Response(r.body, { status: r.status, headers: h });
    }
    if (env.ASSETS) return env.ASSETS.fetch(req);
    return new Response('not found', { status: 404 });
  },
} satisfies ExportedHandler<Env>;
