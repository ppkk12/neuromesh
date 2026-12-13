/**
 * Local dashboard routes on the bridge's port (http://127.0.0.1:11435/ui).
 * Safety: the dashboard controls this PC, so
 *  - only Host 127.0.0.1 / localhost / [::1] on our port is served (DNS-rebinding guard)
 *  - every /ui/api call needs the per-run key embedded in the page (`x-nm-ui`), and /ui/* sends no CORS headers,
 *    so other web pages can neither read the page nor call the API
 */
import http from 'node:http';
import { MODEL_ID } from '../src/pool/constants.js';
import { dashboardHtml } from './dashboard-html.js';
import type { Launcher } from './launcher.js';

const MAX_BODY = 64 * 1024;

function readJson(req: http.IncomingMessage): Promise<unknown> {
  return new Promise((resolve) => {
    let n = 0;
    const chunks: Buffer[] = [];
    req.on('data', (c: Buffer) => {
      n += c.length;
      if (n > MAX_BODY) req.destroy();
      else chunks.push(c);
    });
    req.on('end', () => {
      try {
        resolve(chunks.length ? JSON.parse(Buffer.concat(chunks).toString('utf8')) : {});
      } catch {
        resolve({});
      }
    });
    req.on('error', () => resolve({}));
  });
}

const send = (res: http.ServerResponse, status: number, body: unknown, type = 'application/json; charset=utf-8') => {
  res.writeHead(status, { 'content-type': type, 'cache-control': 'no-store', 'x-content-type-options': 'nosniff', 'referrer-policy': 'no-referrer' });
  res.end(typeof body === 'string' ? body : JSON.stringify(body));
};

export function hostAllowed(host: string | undefined, port: number): boolean {
  return host === `127.0.0.1:${port}` || host === `localhost:${port}` || host === `[::1]:${port}`;
}

export function dashboardRoutes(l: Launcher) {
  return async (req: http.IncomingMessage, res: http.ServerResponse, url: URL): Promise<boolean> => {
    const p = url.pathname;
    if (p !== '/ui' && !p.startsWith('/ui/')) return false;
    if (!hostAllowed(req.headers.host, l.o.port)) {
      send(res, 403, { error: 'forbidden host' });
      return true;
    }
    if ((p === '/ui' || p === '/ui/') && req.method === 'GET') {
      res.setHeader('content-security-policy', "default-src 'self'; img-src 'self' data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'");
      send(res, 200, dashboardHtml(l.dashKey), 'text/html; charset=utf-8');
      return true;
    }
    if (!p.startsWith('/ui/api/')) {
      send(res, 404, { error: 'not found' });
      return true;
    }
    if (req.headers['x-nm-ui'] !== l.dashKey) {
      send(res, 401, { error: 'missing dashboard key' });
      return true;
    }
    const action = p.slice('/ui/api/'.length);
    try {
      if (action === 'state' && req.method === 'GET') {
        send(res, 200, l.snapshot());
        return true;
      }
      if (req.method !== 'POST') {
        send(res, 405, { error: 'POST only' });
        return true;
      }
      const body = (await readJson(req)) as Record<string, unknown>;
      switch (action) {
        case 'config':
          send(res, 200, { config: l.updateConfig(body) });
          return true;
        case 'setup': {
          const id = typeof body.modelId === 'string' ? body.modelId : l.cfg.modelId;
          void l.runSetup(id);
          send(res, 200, { ok: true });
          return true;
        }
        case 'download/pause':
          l.pauseDownload();
          send(res, 200, { ok: true });
          return true;
        case 'download/resume':
          l.resumeDownload();
          send(res, 200, { ok: true });
          return true;
        case 'pair':
          send(res, 200, await l.startPairing(body.open === true));
          return true;
        case 'link':
          send(res, 200, await l.linkCode());
          return true;
        case 'detect':
          await l.detect();
          send(res, 200, { hw: l.hw, rec: l.rec });
          return true;
        case 'test': {
          // what SillyTavern / Claude Code will see: the local OpenAI endpoint and the pool behind it
          const r = await fetch(`http://127.0.0.1:${l.o.port}/v1/models`).then((x) => x.json() as Promise<{ data?: Array<{ id: string }> }>).catch(() => null);
          await l.refreshRemote();
          const bridge = l.bridge?.pool();
          const workers = Number((l.poolStats as { workers?: number } | null)?.workers ?? 0);
          const ok = Boolean(r?.data?.some((m) => m.id === MODEL_ID)) && l.poolStats !== null;
          send(res, 200, { ok, model: r?.data?.[0]?.id ?? null, poolReachable: l.poolStats !== null, bridgeConnected: bridge?.connected ?? false, workers });
          return true;
        }
        case 'quit':
          send(res, 200, { ok: true });
          setTimeout(() => void l.stop().finally(() => process.exit(0)), 200);
          return true;
        default:
          send(res, 404, { error: 'unknown action' });
          return true;
      }
    } catch (e) {
      send(res, 500, { error: e instanceof Error ? e.message : String(e) });
      return true;
    }
  };
}
