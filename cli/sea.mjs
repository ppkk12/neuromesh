// Builds the launcher as ONE dependency-free executable for the current OS / CPU with Node's Single Executable
// Applications: bundle (CommonJS) -> SEA blob -> copy of this node binary with the blob injected (postject).
//   node cli/sea.mjs            -> dist/sea/neuromesh-<win-x64.exe | darwin-arm64 | darwin-x64 | linux-x64>
// Run it on each target OS (GitHub Actions does: .github/workflows/release.yml). Needs Node >= 22.
import { execFileSync } from 'node:child_process';
import { copyFileSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { inject } from 'postject';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const out = path.join(root, 'dist/sea');
rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });

const plat = process.platform === 'win32' ? 'win' : process.platform;
const name = `neuromesh-${plat}-${process.arch}${process.platform === 'win32' ? '.exe' : ''}`;
const bundle = path.join(out, 'launcher.cjs');
const blob = path.join(out, 'sea-prep.blob');
const exe = path.join(out, name);

await build({
  entryPoints: [path.join(root, 'cli/main.ts')],
  outfile: bundle,
  bundle: true,
  platform: 'node',
  format: 'cjs',
  target: 'node22',
  legalComments: 'none',
  logLevel: 'warning',
});

const seaConfig = path.join(out, 'sea-config.json');
writeFileSync(seaConfig, JSON.stringify({ main: bundle, output: blob, disableExperimentalSEAWarning: true, useSnapshot: false, useCodeCache: false }));
execFileSync(process.execPath, ['--experimental-sea-config', seaConfig], { stdio: 'inherit' });

copyFileSync(process.execPath, exe);
if (process.platform === 'darwin') execFileSync('codesign', ['--remove-signature', exe], { stdio: 'inherit' });
await inject(exe, 'NODE_SEA_BLOB', readFileSync(blob), {
  sentinelFuse: 'NODE_SEA_FUSE_fce680ab2cc467b6e072b8b5df1996b2',
  ...(process.platform === 'darwin' ? { machoSegmentName: 'NODE_SEA' } : {}),
});
// macOS refuses to run an unsigned arm64 binary: ad-hoc sign it again
if (process.platform === 'darwin') execFileSync('codesign', ['--sign', '-', exe], { stdio: 'inherit' });

const v = execFileSync(exe, ['version'], { encoding: 'utf8' }).trim();
rmSync(blob, { force: true });
rmSync(seaConfig, { force: true });
console.log(`built ${path.relative(root, exe)} (${v}, ${(readFileSync(exe).length / 1e6).toFixed(1)} MB)`);
