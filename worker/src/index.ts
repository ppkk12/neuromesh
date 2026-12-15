/**
 * NeuroMesh v2 Worker: serves the web UI (static assets) and routes the pool API to ONE Durable Object
 * (`PoolDO`, name = POOL_OBJECT). Users and workers only ever talk to Cloudflare: neither learns the other's address.
 *
 *   GET  /api/health                      ok
 *   GET  /api/pool                        online workers, slots, queue lengths (no auth)
 *   GET  /api/credit        Bearer token  balance of the token's account
 *   POST /api/link          Bearer token  one-time link code (5 min) for another device
 *   POST /api/link/redeem   Bearer token  {code}: bind this token to the issuer's account
 *   POST /api/link/unlink   Bearer token  give this token its own (empty) account again
 *   POST /api/pair/start                  launcher: {device} -> pairing code + poll secret (5 min)
 *   GET  /api/pair/info?code=             browser: device label of a pairing (approval dialog)
 *   POST /api/pair/approve  Bearer token  browser: {code}: pair that launcher with this account
 *   POST /api/pair/poll                   launcher: {code, secret} -> pending | approved + its new token
 *   GET  /install.ps1, /install.sh        one-line installers (the launcher, with this origin filled in)
 *   GET  /download/<file>                 launcher app: redirect to the latest GitHub Release asset (RELEASE_REPO)
 *   GET  /ws/client                       WSS: chat jobs (hello -> chat/cancel, streamed deltas)
 *   GET  /ws/worker                       WSS: native worker CLI (register -> jobs, deltas, heartbeats)
 *
 * Zero-log: nothing here or in the Durable Object writes prompts, outputs or tokens to logs or storage
 * (`observability` is off in wrangler.toml; the DO stores only token hashes, balances and link codes).
 */
import { POOL_OBJECT } from '../../src/pool/constants.js';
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
  PAIR_TTL_MS?: string;
  /** "owner/repo" whose GitHub Releases carry the launcher binaries (.github/workflows/release.yml) */
  RELEASE_REPO?: string;
  STALL_MS?: string;
  /** connection probe deadline after a worker registers (ms) */
  PROBE_TIMEOUT_MS?: string;
  /** flow control towards acknowledging clients (bytes) */
  FLOW_WINDOW_BYTES?: string;
  FLOW_STALL_MS?: string;
}

const SECURITY_HEADERS: Record<string, string> = {
  'x-content-type-options': 'nosniff',
  'referrer-policy': 'no-referrer',
  'cache-control': 'no-store',
};

const NO_RELEASE_HTML = `<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NeuroMesh ランチャー</title><body style="font:15px/1.6 -apple-system,'Hiragino Sans','Segoe UI',sans-serif;background:#f5f5f7;color:#1d1d1f;display:grid;place-items:center;min-height:100vh;margin:0">
<div style="background:#fff;border-radius:16px;padding:24px 28px;max-width:520px;box-shadow:0 4px 16px rgba(0,0,0,.06)"><h1 style="font-size:18px;margin:0 0 8px">このビルドはまだ公開されていません</h1>
<p>ランチャーの実行ファイルは準備中です。代わりに「GPU を貸す」ページの <b>1 行コピペ</b> で、同じランチャーをすぐに起動できます。</p><p><a href="/" style="color:#007aff">← 戻る</a></p></div></body></html>`;

export default {
  async fetch(req: Request, env: Env): Promise<Response> {
    const url = new URL(req.url);
    const p = url.pathname;
    if (p === '/api/health') return new Response('ok', { headers: { 'content-type': 'text/plain', ...SECURITY_HEADERS } });
    if (p.startsWith('/api/') || p === '/ws/client' || p === '/ws/worker') {
      if (p.startsWith('/api/__test/') && env.TEST_MODE !== '1') return new Response('not found', { status: 404 });
      const stub = env.POOL.get(env.POOL.idFromName(POOL_OBJECT));
      const fwd = new Request(`https://pool${p}${url.search}`, req);
      // client address for the free-lane rate limit only (kept in memory, never stored)
      fwd.headers.set('x-nm-ip', req.headers.get('cf-connecting-ip') ?? 'local');
      const r = await stub.fetch(fwd);
      if (r.webSocket) return r;
      const h = new Headers(r.headers);
      for (const [k, v] of Object.entries(SECURITY_HEADERS)) h.set(k, v);
      return new Response(r.body, { status: r.status, headers: h });
    }
    const dl = /^\/download\/(neuromesh-(?:win-x64\.exe|darwin-arm64|darwin-x64|linux-x64))$/.exec(p);
    if (dl) {
      const repo = env.RELEASE_REPO ?? '';
      const target = /^[\w.-]+\/[\w.-]+$/.test(repo) ? `https://github.com/${repo}/releases/latest/download/${dl[1]}` : '';
      // only redirect to a build that exists; otherwise point to the one-line installer
      const exists = target ? await fetch(target, { method: 'HEAD', redirect: 'manual' }).then((r) => r.status === 302 || r.status === 200, () => false) : false;
      if (exists) return Response.redirect(target, 302);
      return new Response(NO_RELEASE_HTML, { status: 404, headers: { 'content-type': 'text/html; charset=utf-8', ...SECURITY_HEADERS } });
    }
    if ((p === '/install.ps1' || p === '/install.sh') && env.ASSETS) {
      // the installers are static files with a placeholder: fill in this deployment's origin
      const r = await env.ASSETS.fetch(new Request(url.toString(), { method: 'GET' }));
      if (!r.ok) return r;
      let body = (await r.text()).replaceAll('__NEUROMESH_ORIGIN__', url.origin);
      // a shell script must keep LF line endings whatever the checkout did
      if (p === '/install.sh') body = body.replace(/\r\n/g, '\n');
      return new Response(body, { headers: { 'content-type': 'text/plain; charset=utf-8', ...SECURITY_HEADERS } });
    }
    if (env.ASSETS) return env.ASSETS.fetch(req);
    return new Response('not found', { status: 404 });
  },
} satisfies ExportedHandler<Env>;
