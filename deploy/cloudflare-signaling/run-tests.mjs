// Starts `wrangler dev` (local workerd, no Cloudflare account), runs the signaling tests against it, stops it.
// usage: node deploy/cloudflare-signaling/run-tests.mjs [vitest files...]
import { spawn, spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const port = Number(process.env.NEUROMESH_CF_PORT ?? 8787);
const files = process.argv.slice(2);
const persist = mkdtempSync(path.join(tmpdir(), 'nm-wrangler-'));
const win = process.platform === 'win32';
const wrangler = spawn(
  process.execPath,
  [path.join(root, 'node_modules/wrangler/bin/wrangler.js'), 'dev', '-c', 'deploy/cloudflare-signaling/wrangler.toml', '--local', '--ip', '127.0.0.1', '--port', String(port), '--persist-to', persist, '--var', 'ALLOW_LIMIT_OVERRIDE:1'],
  { cwd: root, stdio: ['ignore', 'pipe', 'pipe'], env: { ...process.env, WRANGLER_SEND_METRICS: 'false', CI: '1' } },
);
let log = '';
wrangler.stdout.on('data', (d) => (log += d));
wrangler.stderr.on('data', (d) => (log += d));
const stop = () => {
  if (wrangler.exitCode === null) {
    if (win) spawnSync('taskkill', ['/pid', String(wrangler.pid), '/T', '/F']);
    else wrangler.kill('SIGTERM');
  }
  try { rmSync(persist, { recursive: true, force: true }); } catch {}
};
process.on('SIGINT', () => (stop(), process.exit(130)));
let code = 1;
try {
  const t0 = Date.now();
  for (;;) {
    if (wrangler.exitCode !== null) throw new Error(`wrangler dev exited early:\n${log}`);
    try {
      if ((await fetch(`http://127.0.0.1:${port}/health`)).ok) break;
    } catch {}
    if (Date.now() - t0 > 120_000) throw new Error(`wrangler dev did not become ready:\n${log}`);
    await new Promise((r) => setTimeout(r, 300));
  }
  console.log(`wrangler dev ready on :${port}`);
  const targets = files.length ? files : ['tests/unit/net-signaling.test.ts', 'tests/unit/net-mesh.test.ts', 'tests/integration/cloudflare-signaling.test.ts'];
  const r = spawnSync(process.execPath, [path.join(root, 'node_modules/vitest/vitest.mjs'), 'run', ...targets], {
    cwd: root,
    stdio: 'inherit',
    env: { ...process.env, NEUROMESH_SIGNAL_URL: `ws://127.0.0.1:${port}/signal` },
  });
  code = r.status ?? 1;
} catch (e) {
  console.error(String(e instanceof Error ? e.message : e));
} finally {
  stop();
}
process.exit(code);
