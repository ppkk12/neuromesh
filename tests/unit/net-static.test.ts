import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { createStaticServer, parseRange } from '../../src/server/static.js';

let dir: string;
let srv: Awaited<ReturnType<typeof createStaticServer>>;
const data = Buffer.from(Array.from({ length: 1000 }, (_, i) => i % 251));

/** raw request (no URL normalisation) */
function raw(method: string, p: string, headers: Record<string, string> = {}): Promise<{ status: number; headers: http.IncomingHttpHeaders; body: Buffer }> {
  return new Promise((resolve, reject) => {
    const req = http.request({ host: '127.0.0.1', port: srv.port, method, path: p, headers }, (res) => {
      const chunks: Buffer[] = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () => resolve({ status: res.statusCode!, headers: res.headers, body: Buffer.concat(chunks) }));
    });
    req.on('error', reject);
    req.end();
  });
}

beforeAll(async () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), 'nm-static-'));
  dir = path.join(base, 'root');
  fs.mkdirSync(path.join(dir, 'sub'), { recursive: true });
  fs.writeFileSync(path.join(dir, 'blob.nmw'), data);
  fs.writeFileSync(path.join(dir, 'manifest.json'), '{"a":1}');
  fs.writeFileSync(path.join(dir, 'sub', 'index.html'), '<h1>hi</h1>');
  fs.writeFileSync(path.join(base, 'secret.txt'), 'TOP SECRET');
  fs.writeFileSync(path.join(dir, 'empty.bin'), '');
  srv = await createStaticServer({ root: dir });
});
afterAll(async () => {
  await srv.close();
  fs.rmSync(path.dirname(dir), { recursive: true, force: true });
});

describe('static server', () => {
  it('serves files with exact content-length, mime, CORS, accept-ranges', async () => {
    const r = await raw('GET', '/blob.nmw');
    expect(r.status).toBe(200);
    expect(r.body.equals(data)).toBe(true);
    expect(r.headers['content-length']).toBe('1000');
    expect(r.headers['accept-ranges']).toBe('bytes');
    expect(r.headers['access-control-allow-origin']).toBe('*');
    expect(r.headers['content-type']).toBe('application/octet-stream');
    expect((await raw('GET', '/manifest.json')).headers['content-type']).toContain('application/json');
    expect((await raw('GET', '/sub/')).body.toString()).toBe('<h1>hi</h1>');
    const e = await raw('GET', '/empty.bin');
    expect([e.status, e.body.length, e.headers['content-length']]).toEqual([200, 0, '0']);
  });
  it('HEAD has headers but no body', async () => {
    const r = await raw('HEAD', '/blob.nmw');
    expect(r.status).toBe(200);
    expect(r.headers['content-length']).toBe('1000');
    expect(r.body.length).toBe(0);
  });
  it('range requests', async () => {
    let r = await raw('GET', '/blob.nmw', { Range: 'bytes=10-19' });
    expect(r.status).toBe(206);
    expect(r.headers['content-range']).toBe('bytes 10-19/1000');
    expect(r.headers['content-length']).toBe('10');
    expect(r.body.equals(data.subarray(10, 20))).toBe(true);
    r = await raw('GET', '/blob.nmw', { Range: 'bytes=990-' });
    expect(r.body.equals(data.subarray(990))).toBe(true);
    r = await raw('GET', '/blob.nmw', { Range: 'bytes=-5' });
    expect(r.body.equals(data.subarray(995))).toBe(true);
    r = await raw('GET', '/blob.nmw', { Range: 'bytes=990-5000' });
    expect([r.status, r.headers['content-range']]).toEqual([206, 'bytes 990-999/1000']);
    r = await raw('GET', '/blob.nmw', { Range: 'bytes=1000-1010' });
    expect([r.status, r.headers['content-range']]).toEqual([416, 'bytes */1000']);
    r = await raw('GET', '/blob.nmw', { Range: 'bytes=0-1,5-6' });
    expect([r.status, r.body.length]).toEqual([200, 1000]);
    expect(parseRange('bytes=5-2', 100)).toBeNull();
  });
  it('blocks path traversal', async () => {
    for (const p of ['/../secret.txt', '/%2e%2e/secret.txt', '/sub/../../secret.txt', '/..%2fsecret.txt', '/%2e%2e%5csecret.txt', '/%00', '/a%00b']) {
      const r = await raw('GET', p);
      expect([400, 403, 404]).toContain(r.status);
      expect(r.body.toString()).not.toContain('TOP SECRET');
    }
    expect((await raw('GET', '/../secret.txt')).status).toBe(403);
    expect((await raw('GET', '/nope.bin')).status).toBe(404);
    expect((await raw('GET', '/sub')).status).toBe(200);
    expect((await raw('GET', '/%zz')).status).toBe(400);
  });
  it('only GET/HEAD (OPTIONS = CORS preflight)', async () => {
    for (const m of ['POST', 'PUT', 'DELETE', 'PATCH']) expect((await raw(m, '/blob.nmw')).status).toBe(405);
    const o = await raw('OPTIONS', '/blob.nmw');
    expect(o.status).toBe(204);
    expect(o.headers['access-control-allow-methods']).toContain('GET');
  });
  it('304 on matching etag', async () => {
    const r = await raw('GET', '/manifest.json');
    const r2 = await raw('GET', '/manifest.json', { 'If-None-Match': r.headers.etag! });
    expect(r2.status).toBe(304);
  });
});
