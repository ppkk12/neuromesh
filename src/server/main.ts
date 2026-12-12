/**
 * CLI: signaling server, optionally with the static model / web-app server on the SAME port.
 *   tsx src/server/main.ts [--port 8787] [--host 127.0.0.1] [--models <dir>] [--web <dir>] [--tls-cert f --tls-key f]
 * - signaling only (no --models/--web): ws://host:port
 * - --models only: files under <dir> at http://host:port/, signaling at ws://host:port/signal
 * - --web (the "hub" for browsers): the built web app (dist/web) at /, model packages (--models) at /models/,
 *   signaling at /signal. Open http(s)://host:port/ — the invite link / QR point other devices here.
 * Browsers expose WebGPU, WebCrypto and OPFS only in a secure context: localhost works over http, other
 * devices on the LAN need https (--tls-cert/--tls-key, e.g. a mkcert certificate) or a tunnel.
 */
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';
import { createSignalingServer } from './signaling.js';
import { createStaticServer } from './static.js';

export interface MainArgs {
  port: number;
  host: string;
  models?: string;
  web?: string;
  tlsCert?: string;
  tlsKey?: string;
}

export function parseArgs(argv: string[]): MainArgs {
  const out: MainArgs = { port: 8787, host: '127.0.0.1' };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const val = () => {
      const v = argv[++i];
      if (v === undefined) throw new Error(`missing value for ${a}`);
      return v;
    };
    if (a === '--port') {
      out.port = Number(val());
      if (!Number.isInteger(out.port) || out.port < 0 || out.port > 65535) throw new Error('bad --port');
    } else if (a === '--host') out.host = val();
    else if (a === '--models') out.models = val();
    else if (a === '--web') out.web = val();
    else if (a === '--tls-cert') out.tlsCert = val();
    else if (a === '--tls-key') out.tlsKey = val();
    else throw new Error(`unknown argument ${a}`);
  }
  if (!!out.tlsCert !== !!out.tlsKey) throw new Error('--tls-cert and --tls-key go together');
  return out;
}

export async function main(argv: string[]): Promise<{ close(): Promise<void>; url: string }> {
  const { port, host, models, web, tlsCert, tlsKey } = parseArgs(argv);
  const tls = tlsCert && tlsKey ? { cert: fs.readFileSync(tlsCert), key: fs.readFileSync(tlsKey) } : undefined;
  if (web || models) {
    const st = web
      ? await createStaticServer({ root: web, mounts: models ? [{ prefix: '/models/', root: models }] : [], port, host, tls })
      : await createStaticServer({ root: models!, port, host, tls });
    const sig = await createSignalingServer({ server: st.server, path: '/signal', host });
    st.routes.set('/pools', sig.handlePools);
    const wsUrl = st.url.replace(/^http/, 'ws') + '/signal';
    if (web) console.log(`hub      ${st.url}/   (web app: ${web}${models ? `, models: ${st.url}/models/ <- ${models}` : ''})`);
    else console.log(`static   ${st.url}/  (root: ${models})`);
    console.log(`signaling ${wsUrl}`);
    return { url: st.url, close: async () => (await sig.close(), await st.close()) };
  }
  const sig = await createSignalingServer({ port, host });
  console.log(`signaling ${sig.url}`);
  return sig;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main(process.argv.slice(2)).catch((e) => {
    console.error(String(e instanceof Error ? e.message : e));
    process.exit(1);
  });
}
