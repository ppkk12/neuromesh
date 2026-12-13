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
const DIR = 'DeepSeek-V4.1-Uncensored';
const ENGRAM = 'DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf';
const SHARD6 = 'DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00006-of-00006.gguf';

export function commandsFor(os: Os, origin: string, token: string): Commands {
  const base = origin.replace(/\/+$/, '');
  const cli = 'neuromesh-worker.mjs';
  const common = `--server ${base} --token ${token}`;
  if (os === 'windows') {
    const model = `$HOME\\models\\${DIR}\\${M.file}`;
    return {
      download: `iwr ${base}/${cli} -OutFile ${cli}`,
      model: [
        `hf download ${M.repo} --local-dir $HOME\\models\\${DIR}`,
        `cmd /c mklink /H "$HOME\\models\\${DIR}\\${SHARD6}" "$HOME\\models\\${DIR}\\${ENGRAM}"`,
      ].join('\n'),
      start: `node ${cli} start ${common} --model "${model}"`,
      startExisting: `node ${cli} start ${common} --llama-url http://127.0.0.1:8080`,
      serve: `node ${cli} serve ${common} --port 11435`,
      rpc: `node ${cli} rpc --bin rpc-server.exe --port 50052`,
    };
  }
  const model = `~/models/${DIR}/${M.file}`;
  return {
    download: `curl -fsSLo ${cli} ${base}/${cli}`,
    model: [
      `hf download ${M.repo} --local-dir ~/models/${DIR}`,
      `ln -s ${ENGRAM} ~/models/${DIR}/${SHARD6}`,
    ].join('\n'),
    start: `node ${cli} start ${common} --model ${model}`,
    startExisting: `node ${cli} start ${common} --llama-url http://127.0.0.1:8080`,
    serve: `node ${cli} serve ${common} --port 11435`,
    rpc: `node ${cli} rpc --bin rpc-server --port 50052`,
  };
}

export function detectOs(ua: string): Os {
  if (/Windows/i.test(ua)) return 'windows';
  if (/Mac OS X|Macintosh/i.test(ua) && !/iPhone|iPad/i.test(ua)) return 'mac';
  return 'linux';
}
