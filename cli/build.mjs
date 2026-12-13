// Bundles the worker CLI into ONE dependency-free file (Node >= 22): dist/cli/neuromesh-worker.mjs,
// and copies it next to the web UI (dist/web/neuromesh-worker.mjs) so the Contribute page can link it.
import { build } from 'esbuild';
import { copyFileSync, existsSync, mkdirSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const out = path.join(root, 'dist/cli/neuromesh-worker.mjs');
await build({
  entryPoints: [path.join(root, 'cli/main.ts')],
  outfile: out,
  bundle: true,
  platform: 'node',
  format: 'esm',
  target: 'node22',
  legalComments: 'none',
  // CommonJS dependencies (qrcode) call require() for Node built-ins: give the ESM bundle a real one
  banner: { js: "#!/usr/bin/env node\nimport { createRequire as __nmCreateRequire } from 'node:module';\nconst require = __nmCreateRequire(import.meta.url);" },
  logLevel: 'warning',
});
if (existsSync(path.join(root, 'dist/web'))) {
  mkdirSync(path.join(root, 'dist/web'), { recursive: true });
  copyFileSync(out, path.join(root, 'dist/web/neuromesh-worker.mjs'));
}
console.log(`built ${path.relative(root, out)}`);
