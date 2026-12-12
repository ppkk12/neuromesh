import { defineConfig } from 'vite';

import { cloudflare } from "@cloudflare/vite-plugin";

// Browser build: the WebGPU compute node / private chat page (src/web).
// VITE_* variables (signaling URL, TURN, model manifest URLs) are read from the environment or from
// neuromesh/.env* (envDir: the project root, not src/web).
export default defineConfig({
  root: 'src/web',
  envDir: '../..',

  build: {
    outDir: '../../dist/web',
    emptyOutDir: true,
    target: 'es2022',
  },

  server: { port: 5173 },
  plugins: [cloudflare()]
});
