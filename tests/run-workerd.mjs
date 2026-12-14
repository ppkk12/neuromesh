// Starts `wrangler dev` for worker/ (local workerd, no Cloudflare account) with test-only settings, runs vitest on
// the given test files/dirs against it (env NM_BASE), then stops it. wrangler's own output is captured to a file
// (env NM_WORKERD_LOG) so the zero-log tests can check that no prompt or output ever reached the console.
// usage: node tests/run-workerd.mjs tests/worker [more...]
import { spawn, spawnSync } from 'node:child_process';
import { appendFileSync, existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const port = Number(process.env.NM_PORT ?? 8799);
const targets = process.argv.slice(2);
const tmp = mkdtempSync(path.join(tmpdir(), 'nm-workerd-'));
const logFile = path.join(tmp, 'wrangler.log');
const win = process.platform === 'win32';
if (!existsSync(path.join(root, 'dist/web/index.html'))) {
  console.error('dist/web is missing: run `npm run build` first');
  process.exit(1);
}
const vars = { TEST_MODE: '1', HB_TIMEOUT_MS: '3000', STALL_MS: '8000', FREE_BURST: '3', FREE_PER_MIN: '1', FREE_IP_BURST: '1000', FREE_IP_PER_MIN: '1000', LINK_TTL_MS: '4000', PAIR_TTL_MS: '4000', RELEASE_REPO: '', PROBE_TIMEOUT_MS: '3000', FLOW_WINDOW_BYTES: '4096', FLOW_STALL_MS: '1500' };
const wrangler = spawn(
  process.execPath,
  [path.join(root, 'node_modules/wrangler/bin/wrangler.js'), 'dev', '-c', 'worker/wrangler.toml', '--local', '--ip', '127.0.0.1', '--port', String(port), '--persist-to', path.join(tmp, 'state'),
    ...Object.entries(vars).flatMap(([k, v]) => ['--var', `${k}:${v}`])],
  { cwd: root, stdio: ['ignore', 'pipe', 'pipe'], env: { ...process.env, WRANGLER_SEND_METRICS: 'false', CI: '1' } },
);
let log = '';
writeFileSync(logFile, '');
const onLog = (d) => {
  log += d;
  appendFileSync(logFile, d);
};
wrangler.stdout.on('data', onLog);
wrangler.stderr.on('data', onLog);
const stop = () => {
  if (wrangler.exitCode === null) {
    if (win) spawnSync('taskkill', ['/pid', String(wrangler.pid), '/T', '/F']);
    else wrangler.kill('SIGTERM');
  }
};
process.on('SIGINT', () => (stop(), process.exit(130)));
let code = 1;
try {
  const t0 = Date.now();
  for (;;) {
    if (wrangler.exitCode !== null) throw new Error(`wrangler dev exited early:\n${log}`);
    try {
      if ((await fetch(`http://127.0.0.1:${port}/api/health`)).ok) break;
    } catch {}
    if (Date.now() - t0 > 120_000) throw new Error(`wrangler dev did not become ready:\n${log}`);
    await new Promise((r) => setTimeout(r, 300));
  }
  console.log(`wrangler dev (workerd) ready on :${port}`);
  // async: wrangler's output keeps being drained into the log file while the tests run
  const vt = spawn(process.execPath, [path.join(root, 'node_modules/vitest/vitest.mjs'), 'run', ...targets], {
    cwd: root,
    stdio: 'inherit',
    env: { ...process.env, NM_BASE: `http://127.0.0.1:${port}`, NM_WORKERD_LOG: logFile },
  });
  code = await new Promise((r) => vt.on('exit', (c) => r(c ?? 1)));
} catch (e) {
  console.error(String(e instanceof Error ? e.message : e));
} finally {
  stop();
  setTimeout(() => {
    try { rmSync(tmp, { recursive: true, force: true }); } catch {}
    process.exit(code);
  }, 500);
}
