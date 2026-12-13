import { defineConfig } from 'vite';

// Web UI (src/web) -> dist/web, served by the Worker's static assets (worker/wrangler.toml).
// In `vite` dev mode the API is proxied to a local `wrangler dev` (npm run cf:dev, port 8787).
export default defineConfig({
  root: 'src/web',
  envDir: '../..',
  build: { outDir: '../../dist/web', emptyOutDir: true, target: 'es2022' },
  server: {
    port: 5173,
    proxy: { '/api': 'http://127.0.0.1:8787', '/ws': { target: 'ws://127.0.0.1:8787', ws: true } },
  },
});
