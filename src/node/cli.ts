/**
 * NeuroMesh node CLI (Node.js).
 *
 *   compute  --backend webgpu|cpu [--port 0] [--host 127.0.0.1] [--no-listen] [--signal ws://.. --room R [--transport auto|rtc|relay|ws]]
 *            [--name N] [--rel-speed 1] [--mem-mb N (default 60% of RAM)]
 *   origin   --model <package dir> --backend webgpu|cpu (--peers ws://a,ws://b | --signal ws://.. --room R --remotes N [--transport auto|rtc|relay|ws])
 *            [--prompt "..."] [--max-new 64] [--codec q8o|f16|f32 (default: q8o; f32 for hyper-connection models)] [--head-local 1] [--tail-local round(L/7)] [--temp 0] [--think]
 *            [--manifest-url http://../manifest.json  (default: serve --model over a local static server)]
 *   local    --model <package dir> --backend webgpu|cpu [--prompt "..."] [--max-new 64]   (single node, no network)
 *
 *   origin / local options:
 *            [--spec ngram|off]  speculative decoding: an n-gram draft proposes up to 4 tokens (--draft-k), one FORWARD
 *                 batch verifies them; the number of drafts adapts to measured acceptance and step cost (--fixed-k: always K)
 *            [--serve [--api-port 8080] [--api-key K]]  instead of one --prompt: OpenAI-compatible API
 *                 (GET /v1/models, POST /v1/chat/completions with SSE) on 127.0.0.1 only.
 *                 API 受付ホスト（127.0.0.1）にはプロンプト平文が渡る (only activations leave the device).
 *
 * `compute` prints `NEUROMESH_NODE_READY {"id":..,"url":..}` once it accepts links.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { ComputeNode } from './compute-node.js';
import { Origin, type RemotePeer } from './origin.js';
import type { TransportPref } from './compute-node.js';
import type { Dialer } from '../net/link.js';
import { fsSource, loadShards, readManifest, shardIdsFor, type PackageSource } from '../model/package.js';
import { createStaticServer } from '../server/static.js';
import { SignalingClient } from '../net/signaling-client.js';
import { tokenizerFromJson, type Tokenizer } from '../tokenizer/index.js';
import { chatTemplateFor, encodeChat } from '../tokenizer/chat.js';
import { createHeadExecutor, createLayerExecutor, type ComputeBackend } from '../engine/backend.js';
import { LocalSegment, Pipeline } from '../engine/pipeline.js';
import type { ActCodec } from '../protocol/activation.js';
import type { GenerateOptions, GenerateResult } from '../engine/pipeline.js';
import { NgramDrafter } from '../engine/draft.js';
import { startOpenAiServer } from '../api/openai.js';
import { originChatBackend } from '../api/origin-backend.js';
import type { ModelConfig } from '../model/config.js';

const PLAINTEXT_NOTICE = 'API 受付ホスト（127.0.0.1）にはプロンプト平文が渡る（他端末へ送るのは中間活性値のみ）';

/** --spec ngram: a fresh n-gram drafter per generation */
function specOptions(flags: Map<string, string>): Partial<GenerateOptions> {
  const spec = flags.get('spec') ?? 'off';
  if (spec === 'off') return {};
  if (spec !== 'ngram') throw new Error(`--spec must be ngram|off (got ${spec})`);
  return { draft: new NgramDrafter(), draftK: Number(flags.get('draft-k') ?? 4), draftAdaptive: !flags.has('fixed-k') };
}

/** --serve: run the OpenAI-compatible API until SIGINT / SIGTERM */
async function serveApi(
  flags: Map<string, string>,
  target: { generate(ids: number[], o: GenerateOptions): Promise<GenerateResult>; reset(): Promise<void> },
  tok: Tokenizer,
  config: ModelConfig,
  modelId: string,
  maxSeq: number,
): Promise<void> {
  const api = await startOpenAiServer({
    backend: originChatBackend({
      generate: (ids, o) => target.generate(ids, { ...o, ...specOptions(flags) }),
      reset: () => target.reset(),
      tokenizer: tok,
      config,
      modelId,
      maxSeq,
    }),
    port: flags.has('api-port') ? Number(flags.get('api-port')) : 8080,
    apiKey: flags.get('api-key'),
    log: (m) => console.error(m),
  });
  console.error(`[api] ${api.url} — 注意: ${PLAINTEXT_NOTICE}`);
  console.log(`NEUROMESH_API_READY ${JSON.stringify({ url: api.url })}`);
  await new Promise<void>((resolve) => {
    process.once('SIGINT', resolve);
    process.once('SIGTERM', resolve);
  });
  await api.close();
}

function args(argv: string[]): { cmd: string; flags: Map<string, string> } {
  const [cmd, ...rest] = argv;
  const flags = new Map<string, string>();
  for (let i = 0; i < rest.length; i++) {
    const a = rest[i];
    if (!a.startsWith('--')) continue;
    const next = rest[i + 1];
    if (next === undefined || next.startsWith('--')) flags.set(a.slice(2), 'true');
    else {
      flags.set(a.slice(2), next);
      i++;
    }
  }
  return { cmd: cmd ?? '', flags };
}

async function loadTokenizer(src: PackageSource): Promise<Tokenizer> {
  const bytes = await src.readFile('tokenizer.json');
  return tokenizerFromJson(JSON.parse(new TextDecoder().decode(bytes)));
}

async function chatGenerate(
  pipeline: Pipeline | Origin,
  tok: Tokenizer,
  prompt: string,
  maxNew: number,
  temp: number,
  think: boolean,
  model: { eosTokenIds: number[]; arch: string },
  extra: Partial<GenerateOptions> = {},
) {
  const eos = model.eosTokenIds;
  const ids = encodeChat(tok, [{ role: 'user', content: prompt }], { addGenerationPrompt: true, enableThinking: think, template: chatTemplateFor(model.arch) });
  const dec = tok.createStreamDecoder({ skipSpecial: true });
  const res = await pipeline.generate(ids, {
    maxNewTokens: maxNew,
    temperature: temp,
    topK: 40,
    topP: 0.95,
    seed: 1,
    stopTokens: eos,
    ...extra,
    onToken: (id) => process.stdout.write(dec.push(id)),
  });
  process.stdout.write(dec.flush() + '\n');
  console.error(
    `\n[prompt ${ids.length} tok, prefill ${res.prefillMs.toFixed(0)} ms | ${res.tokens.length} tok generated, decode ${res.decodeTokPerSec.toFixed(2)} tok/s` +
      (res.spec ? ` | spec: ${res.spec.verifySteps} verify steps, mean accepted ${res.spec.meanAccepted.toFixed(2)}, acceptance ${(res.spec.acceptRate * 100).toFixed(0)}%` : '') +
      ']',
  );
  for (const r of res.recoveries) console.error(`[healed at step ${r.step} in ${r.ms.toFixed(0)} ms, replayed ${r.replayed} tokens: ${r.reason}]`);
  return res;
}

async function main(): Promise<void> {
  const { cmd, flags } = args(process.argv.slice(2));
  const backend = (flags.get('backend') ?? 'webgpu') as ComputeBackend;

  if (cmd === 'compute') {
    const node = await ComputeNode.start({
      backend,
      name: flags.get('name'),
      host: flags.get('host'),
      port: flags.has('port') ? Number(flags.get('port')) : 0,
      signalingUrl: flags.get('signal'),
      room: flags.get('room'),
      transport: (flags.get('transport') ?? 'auto') as TransportPref,
      listen: !flags.has('no-listen'),
      relSpeed: flags.has('rel-speed') ? Number(flags.get('rel-speed')) : 1,
      // always a budget (weights + KV of every origin served): 60% of RAM unless given
      memBudgetBytes: flags.has('mem-mb') ? Number(flags.get('mem-mb')) * 1024 * 1024 : Math.floor(os.totalmem() * 0.6),
      log: (m) => console.error(`[${new Date().toISOString()}] ${m}`),
    });
    console.log(`NEUROMESH_NODE_READY ${JSON.stringify({ id: node.id, url: node.url })}`);
    const stop = async () => {
      await node.close();
      process.exit(0);
    };
    process.on('SIGTERM', stop);
    process.on('SIGINT', stop);
    return;
  }

  const modelDir = flags.get('model');
  if (!modelDir || !fs.existsSync(path.join(modelDir, 'manifest.json'))) throw new Error('--model <package dir with manifest.json> is required');
  const source = fsSource(modelDir);
  const manifest = await readManifest(source);
  const tok = await loadTokenizer(source);
  const prompt = flags.get('prompt') ?? '日本の四季について、短く説明してください。';
  const maxNew = Number(flags.get('max-new') ?? 64);
  const temp = Number(flags.get('temp') ?? 0);
  const think = flags.get('think') === 'true';
  const maxSeq = Number(flags.get('max-seq') ?? 1024);

  if (cmd === 'local') {
    const w = await loadShards(source, manifest, shardIdsFor(manifest, { embed: true, head: true, layers: { start: 0, end: manifest.config.numLayers } }));
    const exec = await createLayerExecutor(backend, w, { start: 0, end: manifest.config.numLayers }, maxSeq);
    const p = new Pipeline(w, [new LocalSegment(exec)], await createHeadExecutor(backend, w));
    if (flags.has('serve')) await serveApi(flags, p, tok, manifest.config, manifest.modelId, maxSeq);
    else await chatGenerate(p, tok, prompt, maxNew, temp, think, manifest.config, specOptions(flags));
    await p.dispose();
    process.exit(0);
  }

  if (cmd === 'origin') {
    // serve this package to the compute nodes (they fetch only their own shards)
    const stat = flags.has('manifest-url') ? null : await createStaticServer({ root: path.resolve(modelDir), host: flags.get('host') ?? '127.0.0.1', port: 0 });
    const manifestUrl = flags.get('manifest-url') ?? `${stat!.url.replace(/\/$/, '')}/manifest.json`;
    if (flags.has('signal') && !flags.has('manifest-url'))
      console.error('note: browser compute nodes only fetch models from the hub that served their page; pass --manifest-url <hub>/models/<id>/manifest.json when browsers join');
    let peers: RemotePeer[] = [];
    let sig: SignalingClient | null = null;
    let dialer: (Dialer & { close(): void }) | undefined;
    if (flags.has('peers')) peers = flags.get('peers')!.split(',').map((url) => ({ url }));
    else if (flags.has('signal')) {
      const want = Number(flags.get('remotes') ?? 1);
      sig = await SignalingClient.connect(flags.get('signal')!, { room: flags.get('room') ?? '', role: 'origin', meta: {} });
      const { MeshConnector } = await import('../net/mesh.js');
      dialer = await MeshConnector.create({ signaling: sig, transport: (flags.get('transport') ?? 'auto') as TransportPref, log: (m: string) => console.error(m) });
      const t0 = Date.now();
      for (;;) {
        const compute = sig.peers().filter((p) => p.role === 'compute');
        if (compute.length >= want) {
          peers = compute.slice(0, want).map((p) => ({ id: p.peerId }));
          break;
        }
        if (Date.now() - t0 > 120_000) throw new Error(`only ${compute.length}/${want} compute nodes joined`);
        await new Promise((r) => setTimeout(r, 250));
      }
    }
    const origin = await Origin.create({
      source,
      manifestUrl,
      backend,
      peers,
      dialer,
      signaling: sig ?? undefined,
      id: sig?.peerId,
      onEvent: (e) => {
        if (e.type !== 'rtt') console.error(`[event] ${JSON.stringify(e)}`);
      },
      headLocal: Number(flags.get('head-local') ?? 1),
      tailLocal: flags.has('tail-local') ? Number(flags.get('tail-local')) : undefined,
      codec: flags.get('codec') as ActCodec | undefined, // default: per model (origin.ts defaultCodec)
      maxSeq,
      log: (m) => console.error(m),
    });
    for (const p of origin.peers()) console.error(`[peer] ${p.id} ${p.name} ${p.backend} via ${p.transport ?? '?'}`);
    if (flags.has('serve')) await serveApi(flags, origin, tok, manifest.config, manifest.modelId, maxSeq);
    else await chatGenerate(origin, tok, prompt, maxNew, temp, think, manifest.config, specOptions(flags));
    const s = origin.stats();
    console.error(`[wire: sent ${s.bytesSent} B in ${s.framesSent} frames, received ${s.bytesReceived} B in ${s.framesReceived} frames]`);
    await origin.close();
    dialer?.close();
    sig?.close();
    await stat?.close();
    process.exit(0);
  }

  throw new Error(`unknown command "${cmd}" (compute | origin | local)`);
}

main().catch((e) => {
  console.error(e instanceof Error ? e.stack : e);
  process.exit(1);
});
