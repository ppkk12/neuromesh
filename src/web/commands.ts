/** OS-specific copy-paste commands of the Contribute page (pure: tested in tests/unit). */
import { RECOMMENDED_MODELS } from '../pool/constants.js';

export type Os = 'windows' | 'mac' | 'linux';

export interface Commands {
  download: string;
  model: string;
  start: string;
  startExisting: string;
  serve: string;
  rpc: string;
}

const M = RECOMMENDED_MODELS[0]!;
const DIR = 'DeepSeek-V4.1-Flash-1214-Uncensored';
/** only this quant: the repo holds several (over 1 TB in total) */
const SHARDS = M.file.replace(/-\d{5}-of-\d{5}\.gguf$/, '-*');

export function commandsFor(os: Os, origin: string, token: string): Commands {
  const base = origin.replace(/\/+$/, '');
  const cli = 'neuromesh-worker.mjs';
  const common = `--server ${base} --token ${token}`;
  if (os === 'windows') {
    const model = `$HOME\\models\\${DIR}\\${M.file}`;
    return {
      download: `iwr ${base}/${cli} -OutFile ${cli}`,
      model: `hf download ${M.repo} --revision ${M.revision} --include "${SHARDS}" --local-dir "$HOME\\models\\${DIR}"`,
      start: `node ${cli} start ${common} --model "${model}"`,
      startExisting: `node ${cli} start ${common} --llama-url http://127.0.0.1:8080`,
      serve: `node ${cli} serve ${common} --port 11435`,
      rpc: `node ${cli} rpc --bin rpc-server.exe --port 50052`,
    };
  }
  const model = `~/models/${DIR}/${M.file}`;
  return {
    download: `curl -fsSLo ${cli} ${base}/${cli}`,
    model: `hf download ${M.repo} --revision ${M.revision} --include "${SHARDS}" --local-dir ~/models/${DIR}`,
    start: `node ${cli} start ${common} --model ${model}`,
    startExisting: `node ${cli} start ${common} --llama-url http://127.0.0.1:8080`,
    serve: `node ${cli} serve ${common} --port 11435`,
    rpc: `node ${cli} rpc --bin rpc-server --port 50052`,
  };
}

/** one-line installers (served by the Worker with its origin filled in): no download warning, nothing to unzip */
export function oneLiner(os: Os, origin: string): string {
  const base = origin.replace(/\/+$/, '');
  return os === 'windows' ? `irm ${base}/install.ps1 | iex` : `curl -fsSL ${base}/install.sh | sh`;
}

export interface LauncherAsset {
  label: string;
  /** file name on GitHub Releases (built by .github/workflows/release.yml) */
  file: string;
}

/** launcher downloads for an OS, most likely first (browsers do not reveal Apple Silicon vs Intel reliably) */
export function launcherAssets(os: Os): LauncherAsset[] {
  if (os === 'windows') return [{ label: 'Windows (x64)', file: 'neuromesh-win-x64.exe' }];
  if (os === 'mac') return [{ label: 'macOS (Apple Silicon)', file: 'neuromesh-darwin-arm64' }, { label: 'macOS (Intel)', file: 'neuromesh-darwin-x64' }];
  return [{ label: 'Linux (x64)', file: 'neuromesh-linux-x64' }];
}

export function detectOs(ua: string): Os {
  if (/Windows/i.test(ua)) return 'windows';
  if (/Mac OS X|Macintosh/i.test(ua) && !/iPhone|iPad/i.test(ua)) return 'mac';
  return 'linux';
}
