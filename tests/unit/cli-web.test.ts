import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { parseArgs } from '../../cli/args.js';
import { LlamaError, llamaArgs, llamaChat, llamaHealthy, llamaInfo } from '../../cli/llama.js';
import { BRIDGE_BUFFER_HIGH, BRIDGE_BUFFER_MAX, ToolAcc, fromAnthropic, streamGuard } from '../../cli/serve.js';
import { cardSystemPrompt, parseCharCard, pngTextChunks } from '../../src/web/charcard.js';
import { commandsFor, detectOs } from '../../src/web/commands.js';
import { type MockLlama, startMockLlama } from '../helpers/mock-llama.js';

describe('cli args', () => {
  it('parses commands and flags', () => {
    expect(parseArgs(['start', '--token', 'abc', '--ctx=4096', '--verbose', '--rpc-peers', 'a:1,b:2'])).toEqual({
      cmd: 'start', flags: { token: 'abc', ctx: '4096', verbose: true, 'rpc-peers': 'a:1,b:2' },
    });
    expect(parseArgs([]).cmd).toBe('help');
  });

  it('builds llama-server arguments with RPC peers', () => {
    const a = llamaArgs({ bin: 'llama-server', model: 'm.gguf', port: 9000, ctx: 8192, slots: 2, ngl: 99, rpcPeers: ['10.0.0.2:50052', '10.0.0.3:50052'], nCpuMoe: 10, extra: ['-fa', 'on'], showLog: false });
    expect(a.join(' ')).toBe('-m m.gguf --jinja -c 16384 --parallel 2 --host 127.0.0.1 --port 9000 --no-webui -ngl 99 --rpc 10.0.0.2:50052,10.0.0.3:50052 --n-cpu-moe 10 -fa on');
    const fit = llamaArgs({ bin: 'llama-server', model: 'm.gguf', port: 9000, ctx: 8192, slots: 1, fit: true, rpcPeers: [], extra: [], showLog: false });
    expect(fit.join(' ')).toBe('-m m.gguf --jinja -c 8192 --parallel 1 --host 127.0.0.1 --port 9000 --no-webui --fit on');
  });
});

describe('llama-server adapter (against a compatible mock)', () => {
  let m: MockLlama;
  beforeAll(async () => {
    m = await startMockLlama({ ctx: 4096, slots: 3 });
  });
  afterAll(() => m.close());

  it('reads health, model and context', async () => {
    expect(await llamaHealthy(m.url)).toBe(true);
    expect(await llamaInfo(m.url)).toEqual({ model: 'DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00001-of-00007.gguf', ctx: 4096, slots: 3, build: 'b13171-mock' });
  });

  it('streams content, reasoning and usage', async () => {
    const parts: string[] = [];
    const r = await llamaChat(m.url, [{ role: 'user', content: 'やあ' }], { max_tokens: 50, reasoning: true }, false, { onDelta: (c, rr) => parts.push(c || `<${rr}>`) }, new AbortController().signal);
    expect(parts.join('')).toBe('<考え><中…>応答: やあ');
    expect(r).toMatchObject({ finish: 'stop', usage: { completion_tokens: 4 }, genTps: 123.4 });
    expect(m.requests.at(-1)).toMatchObject({ stream: true, chat_template_kwargs: { thinking: true, enable_thinking: true } });
  });

  it('streams tool calls', async () => {
    const acc = new ToolAcc();
    const r = await llamaChat(m.url, [{ role: 'user', content: 'use the tool' }], { tools: [{ type: 'function', function: { name: 'weather', parameters: {} } }] }, false, { onDelta: (_c, _r, tc) => tc && acc.add(tc) }, new AbortController().signal);
    expect(r.finish).toBe('tool_calls');
    expect(acc.list()).toEqual([{ id: 'call_1', type: 'function', function: { name: 'weather', arguments: '{"city":"Tokyo"}' } }]);
  });

  it('reports context overflow and cancellation', async () => {
    await expect(llamaChat(m.url, [{ role: 'user', content: 'x'.repeat(40_000) }], {}, false, { onDelta() {} }, new AbortController().signal)).rejects.toMatchObject({ code: 'too_long' });
    const ac = new AbortController();
    const p = llamaChat(m.url, [{ role: 'user', content: 'a long question here' }], {}, false, { onDelta: () => ac.abort() }, ac.signal);
    await expect(p).rejects.toBeInstanceOf(LlamaError);
    await expect(p).rejects.toMatchObject({ code: 'cancelled' });
  });
});

describe('Anthropic -> pool conversion', () => {
  it('maps system, text, tool_use / tool_result, tools and tool_choice', () => {
    const a = fromAnthropic({
      system: [{ type: 'text', text: 'sys' }],
      max_tokens: 100,
      stop_sequences: ['END'],
      thinking: { type: 'enabled', budget_tokens: 1000 },
      tools: [{ name: 'read', description: 'read a file', input_schema: { type: 'object' } }],
      tool_choice: { type: 'any' },
      messages: [
        { role: 'user', content: 'hello' },
        { role: 'assistant', content: [{ type: 'text', text: 'let me look' }, { type: 'tool_use', id: 'tu1', name: 'read', input: { path: 'a' } }] },
        { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'tu1', content: [{ type: 'text', text: 'file body' }] }, { type: 'text', text: 'and?' }] },
      ],
    });
    expect(a.messages).toEqual([
      { role: 'system', content: 'sys' },
      { role: 'user', content: 'hello' },
      { role: 'assistant', content: 'let me look', tool_calls: [{ id: 'tu1', type: 'function', function: { name: 'read', arguments: '{"path":"a"}' } }] },
      { role: 'tool', tool_call_id: 'tu1', content: 'file body' },
      { role: 'user', content: 'and?' },
    ]);
    expect(a.params).toEqual({
      max_tokens: 100, stop: ['END'], reasoning: true, tool_choice: 'required',
      tools: [{ type: 'function', function: { name: 'read', description: 'read a file', parameters: { type: 'object' } } }],
    });
  });
});

/** a PNG with one tEXt chunk (CRC is not checked by the parser) */
function pngWithText(key: string, text: string): Uint8Array {
  const sig = [137, 80, 78, 71, 13, 10, 26, 10];
  const chunk = (type: string, data: number[]) => {
    const len = data.length;
    return [len >>> 24, (len >>> 16) & 255, (len >>> 8) & 255, len & 255, ...Array.from(type, (c) => c.charCodeAt(0)), ...data, 0, 0, 0, 0];
  };
  const data = [...Array.from(key, (c) => c.charCodeAt(0)), 0, ...Array.from(text, (c) => c.charCodeAt(0))];
  return new Uint8Array([...sig, ...chunk('IHDR', new Array(13).fill(0)), ...chunk('tEXt', data), ...chunk('IEND', [])]);
}

describe('Anthropic extended thinking and bridge backpressure', () => {
  it('turns thinking on for enabled / adaptive, off for disabled, and leaves it to the model otherwise', () => {
    const m = [{ role: 'user', content: 'x' }];
    expect(fromAnthropic({ messages: m, thinking: { type: 'enabled', budget_tokens: 2048 } })).toMatchObject({ thinking: true, params: { reasoning: true } });
    expect(fromAnthropic({ messages: m, thinking: { type: 'adaptive' } })).toMatchObject({ thinking: true, params: { reasoning: true } });
    expect(fromAnthropic({ messages: m, thinking: { type: 'disabled' } })).toMatchObject({ thinking: false, params: { reasoning: false } });
    const none = fromAnthropic({ messages: m });
    expect(none.thinking).toBe(false);
    expect(none.params.reasoning).toBeUndefined();
    // earlier thinking blocks are dropped from the history
    const h = fromAnthropic({ messages: [...m, { role: 'assistant', content: [{ type: 'thinking', thinking: 'secret', signature: 's' }, { type: 'text', text: 'hi' }] }] });
    expect(h.messages[1]).toEqual({ role: 'assistant', content: 'hi' });
  });

  it('stops acknowledging while the HTTP response is backed up and cuts it off past the maximum', () => {
    const res = { writableLength: 0, destroyed: false, destroy() { this.destroyed = true; } };
    let cancelled = 0;
    const g = streamGuard(res, () => cancelled++);
    expect(g.canAck()).toBe(true);
    res.writableLength = BRIDGE_BUFFER_HIGH;
    expect(g.canAck()).toBe(false);
    expect(g.check()).toBe(true);
    res.writableLength = BRIDGE_BUFFER_MAX + 1;
    expect(g.check()).toBe(false);
    expect(g.check()).toBe(false);
    expect(cancelled).toBe(1);
    expect(res.destroyed).toBe(true);
  });
});

describe('character cards', () => {
  const card = { spec: 'chara_card_v2', data: { name: 'ミク', description: '{{char}} is cheerful. {{user}} is a friend.', personality: 'kind', scenario: 'cafe', first_mes: 'こんにちは、{{user}}！', mes_example: '' } };
  const b64 = Buffer.from(JSON.stringify(card), 'utf8').toString('base64');

  it('reads a SillyTavern PNG card (tEXt chara)', () => {
    const png = pngWithText('chara', b64);
    expect(pngTextChunks(png).get('chara')).toBe(b64);
    const c = parseCharCard(png);
    expect(c).toMatchObject({ name: 'ミク', personality: 'kind', scenario: 'cafe', firstMes: 'こんにちは、{{user}}！' });
    const sys = cardSystemPrompt(c, 'User');
    expect(sys).toContain('ミク is cheerful. User is a friend.');
    expect(sys).toContain('[Scenario]\ncafe');
  });

  it('reads V3 (ccv3) and bare JSON cards, rejects other files', () => {
    expect(parseCharCard(pngWithText('ccv3', b64)).name).toBe('ミク');
    expect(parseCharCard(new TextEncoder().encode(JSON.stringify({ name: 'Flat', description: 'd' }))).name).toBe('Flat');
    expect(() => parseCharCard(pngWithText('Comment', 'x'))).toThrow();
    expect(() => parseCharCard(new Uint8Array([1, 2, 3]))).toThrow();
  });
});

describe('contribute commands', () => {
  it('embeds the origin and token per OS', () => {
    const w = commandsFor('windows', 'https://pool.example/', 'TOKEN123');
    expect(w.download).toBe('iwr https://pool.example/neuromesh-worker.mjs -OutFile neuromesh-worker.mjs');
    expect(w.start).toContain('node neuromesh-worker.mjs start --server https://pool.example --token TOKEN123 --model');
    // only the recommended quant, at the pinned commit (the repo holds over 1 TB of others)
    expect(w.model).toMatch(/^hf download AtomicChat\/\S+ --revision [0-9a-f]{40} --include "DeepSeek-V4\.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-\*" --local-dir "\$HOME\\models\\[\w.-]+"$/);
    const l = commandsFor('linux', 'https://pool.example', 'T');
    expect(l.download).toBe('curl -fsSLo neuromesh-worker.mjs https://pool.example/neuromesh-worker.mjs');
    expect(l.model).toContain('--local-dir ~/models/DeepSeek-V4.1-Flash-1214-Uncensored');
    expect(l.start).toContain('--model ~/models/DeepSeek-V4.1-Flash-1214-Uncensored/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00001-of-00007.gguf');
    expect(l.serve).toBe('node neuromesh-worker.mjs serve --server https://pool.example --token T --port 11435');
    expect(detectOs('Mozilla/5.0 (Windows NT 10.0; Win64; x64)')).toBe('windows');
    expect(detectOs('Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0)')).toBe('mac');
    expect(detectOs('Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)')).toBe('linux');
  });
});
