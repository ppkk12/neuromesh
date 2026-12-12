/**
 * Minimal static file server for model packages / the web app (node:http).
 * GET/HEAD only (OPTIONS answers CORS preflight with 204; everything else 405). CORS `*` + exposed range headers,
 * `Accept-Ranges: bytes`, single-range requests (206 / 416), exact Content-Length, streaming reads.
 * Path traversal protection: the URL path is decoded, NUL bytes rejected, resolved under `root`, and the real path
 * (symlinks resolved) must stay inside the real root, otherwise 403. Missing files / directories without index.html -> 404.
 */
import http from 'node:http';
import https from 'node:https';
import fs from 'node:fs';
import path from 'node:path';

const MIME: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.txt': 'text/plain; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.ico': 'image/x-icon',
  '.webmanifest': 'application/manifest+json',
};

export interface StaticOptions {
  root: string;
  /** extra roots served under URL prefixes, e.g. { prefix: '/models/', root: './models' } (longest prefix wins) */
  mounts?: { prefix: string; root: string }[];
  port?: number;
  host?: string;
  /** serve HTTPS (needed for WebGPU / WebCrypto / OPFS on phones reaching this machine by LAN IP) */
  tls?: { cert: string | Buffer; key: string | Buffer };
}
export interface StaticServer {
  url: string;
  port: number;
  server: http.Server;
  /** extra GET handlers by exact path, checked before the files (e.g. the signaling server's /pools) */
  routes: Map<string, (req: http.IncomingMessage, res: http.ServerResponse) => void>;
  close(): Promise<void>;
}

const CORS: Record<string, string> = {
  'access-control-allow-origin': '*',
  'access-control-allow-methods': 'GET, HEAD, OPTIONS',
  'access-control-allow-headers': 'Range, If-None-Match, Content-Type',
  'access-control-expose-headers': 'Content-Length, Content-Range, Accept-Ranges, ETag',
  'cross-origin-resource-policy': 'cross-origin',
};

function plain(res: http.ServerResponse, status: number, msg: string, extra: Record<string, string> = {}): void {
  res.writeHead(status, { ...CORS, ...extra, 'content-type': 'text/plain; charset=utf-8', 'content-length': Buffer.byteLength(msg) });
  res.end(msg);
}

/** Parse a single `bytes=` range. Returns null for "no/ignorable range", 'unsat' if unsatisfiable. */
export function parseRange(h: string | undefined, size: number): { start: number; end: number } | 'unsat' | null {
  if (!h) return null;
  const m = /^bytes=(\d*)-(\d*)$/.exec(h.trim());
  if (!m || (m[1] === '' && m[2] === '')) return null; // malformed or multi-range: ignore, serve full
  let start: number;
  let end: number;
  if (m[1] === '') {
    const n = Number(m[2]);
    if (n === 0) return 'unsat';
    start = Math.max(0, size - n);
    end = size - 1;
  } else {
    start = Number(m[1]);
    end = m[2] === '' ? size - 1 : Math.min(Number(m[2]), size - 1);
    if (m[2] !== '' && Number(m[2]) < start) return null;
  }
  if (start >= size) return 'unsat';
  return { start, end };
}

export async function createStaticServer(opts: StaticOptions): Promise<StaticServer> {
  const host = opts.host ?? '127.0.0.1';
  const roots: { prefix: string; real: string }[] = [{ prefix: '/', real: await fs.promises.realpath(path.resolve(opts.root)) }];
  for (const m of opts.mounts ?? []) {
    if (!/^\/[A-Za-z0-9._-]+\/$/.test(m.prefix)) throw new Error(`static: bad mount prefix ${m.prefix}`);
    roots.push({ prefix: m.prefix, real: await fs.promises.realpath(path.resolve(m.root)) });
  }
  roots.sort((a, b) => b.prefix.length - a.prefix.length);

  const routes = new Map<string, (req: http.IncomingMessage, res: http.ServerResponse) => void>();
  const handler = async (req: http.IncomingMessage, res: http.ServerResponse) => {
    try {
      const route = routes.get((req.url ?? '/').split('?')[0]);
      if (route) return route(req, res);
      if (req.method === 'OPTIONS') {
        res.writeHead(204, { ...CORS, 'access-control-max-age': '600', 'content-length': '0' });
        return void res.end();
      }
      if (req.method !== 'GET' && req.method !== 'HEAD') return plain(res, 405, 'method not allowed', { allow: 'GET, HEAD, OPTIONS' });
      let rel: string;
      try {
        rel = decodeURIComponent((req.url ?? '/').split('?')[0].split('#')[0]);
      } catch {
        return plain(res, 400, 'bad url');
      }
      if (rel.includes('\0')) return plain(res, 400, 'bad url');
      const mount = roots.find((r) => rel.startsWith(r.prefix) || rel + '/' === r.prefix)!;
      const realRoot = mount.real;
      const inside = (p: string) => p === realRoot || p.startsWith(realRoot + path.sep);
      rel = '/' + rel.slice(Math.min(rel.length, mount.prefix.length));
      const target = path.resolve(realRoot, '.' + path.posix.normalize('/' + rel.replace(/\\/g, '/')));
      if (!inside(target)) return plain(res, 403, 'forbidden');
      if (rel.split(/[\\/]/).includes('..')) return plain(res, 403, 'forbidden');
      let real: string;
      try {
        real = await fs.promises.realpath(target);
      } catch {
        return plain(res, 404, 'not found');
      }
      if (!inside(real)) return plain(res, 403, 'forbidden');
      let st = await fs.promises.stat(real);
      let file = real;
      if (st.isDirectory()) {
        file = path.join(real, 'index.html');
        try {
          st = await fs.promises.stat(file);
        } catch {
          return plain(res, 404, 'not found');
        }
      }
      if (!st.isFile()) return plain(res, 404, 'not found');
      const size = st.size;
      const etag = `"${size.toString(16)}-${Math.floor(st.mtimeMs).toString(16)}"`;
      const headers: Record<string, string | number> = {
        ...CORS,
        'content-type': MIME[path.extname(file).toLowerCase()] ?? 'application/octet-stream',
        'accept-ranges': 'bytes',
        etag,
        'cache-control': 'no-cache',
      };
      const range = parseRange(req.headers.range, size);
      if (range === 'unsat') {
        res.writeHead(416, { ...headers, 'content-range': `bytes */${size}`, 'content-length': 0 });
        return void res.end();
      }
      if (range === null && req.headers['if-none-match'] === etag) {
        res.writeHead(304, headers);
        return void res.end();
      }
      const [start, end] = range ? [range.start, range.end] : [0, size - 1];
      const len = size === 0 ? 0 : end - start + 1;
      if (range) headers['content-range'] = `bytes ${start}-${end}/${size}`;
      headers['content-length'] = len;
      res.writeHead(range ? 206 : 200, headers);
      if (req.method === 'HEAD' || len === 0) return void res.end();
      const stream = fs.createReadStream(file, { start, end });
      stream.on('error', () => res.destroy());
      res.on('close', () => stream.destroy());
      stream.pipe(res);
    } catch {
      if (!res.headersSent) plain(res, 500, 'internal error');
      else res.destroy();
    }
  };
  const server: http.Server = opts.tls ? https.createServer({ cert: opts.tls.cert, key: opts.tls.key }, handler) : http.createServer(handler);
  // Node's default 5 s keep-alive races with clients that reuse an idle socket between shard downloads (a node
  // hashing / uploading a 500 MB shard): the server closes it as the next GET goes out -> "fetch failed" (seen on
  // Modal, 2 of 4 runs). Keep idle sockets longer than any client (undici keeps them 4 s by default, but honours
  // the server's Keep-Alive hint).
  server.keepAliveTimeout = 65_000;
  server.headersTimeout = 66_000;

  await new Promise<void>((res, rej) => {
    server.once('error', rej);
    server.listen(opts.port ?? 0, host, () => res());
  });
  const addr = server.address();
  const port = typeof addr === 'object' && addr ? addr.port : 0;
  const urlHost = host.includes(':') ? `[${host}]` : host;
  return {
    url: `${opts.tls ? 'https' : 'http'}://${urlHost}:${port}`,
    port,
    server,
    routes,
    close: () =>
      new Promise<void>((res) => {
        server.close(() => res());
        server.closeAllConnections?.();
      }),
  };
}
