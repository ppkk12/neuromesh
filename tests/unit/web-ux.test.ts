/**
 * Web UI finishing pieces, without a browser: ja/en dictionaries and detection, <think> folding, theme resolution,
 * chat backup validation, the BYOK fallback (decision, URL checks, SSE streaming against the mock llama-server),
 * and the launcher dashboard's English versions of the launcher's own status texts.
 */
import { readFileSync } from 'node:fs';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { DEFAULT_CONFIG } from '../../cli/config.js';
import { dashboardHtml } from '../../cli/dashboard-html.js';
import { decide } from '../../cli/policy.js';
import { recommend } from '../../cli/recommend.js';
import type { Hardware } from '../../cli/hw.js';
import { BackupError, backupFileName, makeBackup, parseBackup } from '../../src/web/backup.js';
import { ByokError, byokChat, chatUrl, readSse, useByok, validBase } from '../../src/web/byok.js';
import { DICT, type Key, detectLang, t } from '../../src/web/i18n.js';
import { IDENTITY_EN, IDENTITY_JA, builtinPresets } from '../../src/web/store.js';
import type { Conversation } from '../../src/web/store.js';
import { resolveTheme } from '../../src/web/theme.js';
import { displayParts, splitThink } from '../../src/web/think.js';
import { type MockLlama, startMockLlama } from '../helpers/mock-llama.js';

describe('i18n', () => {
  it('ja and en define the same keys, none empty, with the same {placeholders}', () => {
    const ja = Object.keys(DICT.ja).sort();
    expect(Object.keys(DICT.en).sort()).toEqual(ja);
    const vars = (s: string) => [...s.matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort();
    for (const k of ja as Key[]) {
      expect(DICT.ja[k].trim(), k).not.toBe('');
      expect(DICT.en[k].trim(), k).not.toBe('');
      expect(vars(DICT.en[k]), k).toEqual(vars(DICT.ja[k]));
    }
  });

  it('the English strings contain no Japanese (except the switch-to-Japanese label)', () => {
    for (const [k, v] of Object.entries(DICT.en)) if (k !== 'lang.toggle') expect(v, k).not.toMatch(/[぀-ヿ一-鿿]/);
  });

  it('first visit: any Japanese language -> ja, anything else -> en', () => {
    expect(detectLang(['ja'])).toBe('ja');
    expect(detectLang(['en-US', 'ja-JP'])).toBe('ja');
    expect(detectLang(['en-US', 'en'])).toBe('en');
    expect(detectLang(['de-DE'])).toBe('en');
    expect(detectLang(['jav'])).toBe('en'); // Javanese is not Japanese
    expect(detectLang([])).toBe('en');
    expect(detectLang(undefined)).toBe('en');
  });

  it('placeholders and explicit language', () => {
    expect(t('pill.text', { w: 3, q: 1 }, 'en')).toBe('3 workers · 1 queued');
    expect(t('pill.text', { w: 3, q: 1 }, 'ja')).toBe('ワーカー 3 · 待機 1');
    expect(t('sync.left', { t: '4:59' }, 'en')).toContain('4:59 left');
    expect(t('history.delete', {}, 'en')).toBe('Delete "{title}"'); // a missing variable stays visible
  });

  it('built-in presets follow the UI language and keep the identity prompt', () => {
    const ja = builtinPresets('ja');
    const en = builtinPresets('en');
    expect(ja.map((p) => p.id)).toEqual(en.map((p) => p.id));
    expect(ja.find((p) => p.id === 'general')!.name).toBe('汎用アシスタント');
    expect(en.find((p) => p.id === 'general')!.name).toBe('General assistant');
    expect(ja.find((p) => p.id === 'general')!.system.startsWith(IDENTITY_JA)).toBe(true);
    expect(en.find((p) => p.id === 'general')!.system.startsWith(IDENTITY_EN)).toBe(true);
    for (const p of en) expect(p.name).not.toMatch(/[぀-ヿ一-鿿]/);
  });
});

describe('<think> folding', () => {
  it('a complete block becomes reasoning + answer', () => {
    expect(splitThink('<think>\nstep 1\nstep 2\n</think>\n\nAnswer.')).toEqual({ reasoning: 'step 1\nstep 2', content: 'Answer.', thinking: false });
    expect(splitThink('  <think>x</think>y')).toEqual({ reasoning: 'x', content: 'y', thinking: false });
  });

  it('while streaming: an open block is "thinking", nothing is shown as the answer yet', () => {
    expect(splitThink('<think>\nhalf a tho')).toEqual({ reasoning: 'half a tho', content: '', thinking: true });
    expect(splitThink('<think>')).toEqual({ reasoning: '', content: '', thinking: true });
  });

  it('template-opened tag (only </think> in the output) and plain answers', () => {
    expect(splitThink('reasoning here</think>The answer')).toEqual({ reasoning: 'reasoning here', content: 'The answer', thinking: false });
    expect(splitThink('Just an answer')).toEqual({ reasoning: '', content: 'Just an answer', thinking: false });
    // a literal tag in the middle of an answer is left alone
    expect(splitThink('Use <think> tags like <think>this</think>.').content).toBe('Use <think> tags like <think>this</think>.');
  });

  it('displayParts merges reasoning_content with inline reasoning and knows when it is still thinking', () => {
    expect(displayParts('', 'pondering', true)).toEqual({ reasoning: 'pondering', content: '', thinking: true });
    expect(displayParts('Done.', 'pondering', true)).toEqual({ reasoning: 'pondering', content: 'Done.', thinking: false });
    expect(displayParts('', 'pondering', false).thinking).toBe(false);
    expect(displayParts('<think>a</think>b', 'r', false)).toEqual({ reasoning: 'r\n\na', content: 'b', thinking: false });
  });
});

describe('theme', () => {
  it('System follows the OS, Light / Dark are fixed', () => {
    expect(resolveTheme('system', true)).toBe('dark');
    expect(resolveTheme('system', false)).toBe('light');
    expect(resolveTheme('light', true)).toBe('light');
    expect(resolveTheme('dark', false)).toBe('dark');
  });
});

describe('chat backup (JSON export / import)', () => {
  const conv: Conversation = {
    id: 'c1', title: 'Hello', presetId: 'general', updatedAt: 1_700_000_000_000,
    messages: [{ id: 'm1', role: 'user', content: 'hi' }, { id: 'm2', role: 'assistant', content: 'yo', reasoning: 'think', partial: true }],
  };

  it('round trip keeps conversations and custom presets only', () => {
    const presets = [...builtinPresets('en'), { id: 'mine', name: 'Mine', system: 's', temperature: 0.5, maxTokens: 512, reasoning: true }];
    const b = makeBackup([conv], presets, new Date('2026-12-14T00:00:00Z'));
    expect(b.presets.map((p) => p.id)).toEqual(['mine']);
    expect(parseBackup(JSON.stringify(b))).toEqual({ conversations: [conv], presets: [presets.at(-1)] });
    expect(backupFileName(new Date('2026-12-14T09:00:00Z'))).toBe('neuromesh-chats-2026-12-14.json');
  });

  it('rejects other files', () => {
    expect(() => parseBackup('not json')).toThrow(BackupError);
    expect(() => parseBackup('{"app":"other","conversations":[]}')).toThrow(BackupError);
    expect(() => parseBackup('[1,2,3]')).toThrow(BackupError);
  });

  it('drops malformed entries and clamps untrusted values', () => {
    const evil = {
      app: 'neuromesh', kind: 'chat-backup', version: 1,
      conversations: [
        conv,
        { id: '../../etc', title: 'x', messages: [] },
        { id: 'c2', title: 'T'.repeat(500), messages: [{ id: 'a', role: 'system', content: 'no' }, { id: 'b', role: 'user', content: 'ok' }, 'junk'] },
      ],
      presets: [
        { id: 'p1', name: 'P', system: 's', temperature: 99, maxTokens: 1e9, avatar: 'javascript:alert(1)' },
        { id: 'p2', name: 'Q', system: 's', avatar: 'data:image/png;base64,AAAA' },
        { name: 'no id' },
      ],
    };
    const r = parseBackup(JSON.stringify(evil));
    expect(r.conversations.map((c) => c.id)).toEqual(['c1', 'c2']);
    const c2 = r.conversations[1]!;
    expect(c2.title.length).toBe(200);
    expect(c2.messages).toEqual([{ id: 'b', role: 'user', content: 'ok' }]);
    expect(r.presets[0]).toMatchObject({ temperature: 2, maxTokens: 8192 });
    expect(r.presets[0]!.avatar).toBeUndefined();
    expect(r.presets[1]!.avatar).toBe('data:image/png;base64,AAAA');
    expect(r.presets).toHaveLength(2);
  });
});

describe('BYOK fallback', () => {
  const cfg = { base: 'https://api.example.com/v1', key: 'sk-test', model: 'm', mode: 'auto' as const };

  it('used only when configured, valid and (in auto mode) the pool has no workers', () => {
    expect(useByok(cfg, 0)).toBe(true);
    expect(useByok(cfg, 3)).toBe(false);
    expect(useByok(cfg, null)).toBe(false); // pool state unknown: try the pool first
    expect(useByok({ ...cfg, mode: 'always' }, 3)).toBe(true);
    expect(useByok({ ...cfg, mode: 'off' }, 0)).toBe(false);
    expect(useByok({ ...cfg, key: '' }, 0)).toBe(false);
    expect(useByok({ ...cfg, base: 'http://evil.example/v1' }, 0)).toBe(false);
    expect(useByok(null, 0)).toBe(false);
  });

  it('https anywhere, plain http only to this machine, no credentials in the URL', () => {
    expect(validBase('https://api.openai.com/v1')).toBe(true);
    expect(validBase('http://127.0.0.1:8080/v1')).toBe(true);
    expect(validBase('http://localhost:8080')).toBe(true);
    expect(validBase('http://192.168.1.5:8080')).toBe(false);
    expect(validBase('https://user:pw@api.example.com')).toBe(false);
    expect(validBase('javascript:alert(1)')).toBe(false);
    expect(validBase('')).toBe(false);
  });

  it('chat URL from a base URL or a full endpoint', () => {
    expect(chatUrl('https://api.openai.com/v1')).toBe('https://api.openai.com/v1/chat/completions');
    expect(chatUrl('https://openrouter.ai/api/v1/')).toBe('https://openrouter.ai/api/v1/chat/completions');
    expect(chatUrl('http://127.0.0.1:8080/v1/chat/completions')).toBe('http://127.0.0.1:8080/v1/chat/completions');
  });

  it('SSE reader: split lines, CRLF, keep-alives, [DONE]', async () => {
    const enc = new TextEncoder();
    const chunks = ['data: {"a":1}\r\n\r\n: keep-alive\n\ndata: {"a"', ':2}\n\ndata: [DONE]\n\ndata: {"a":3}\n\n'];
    const body = new ReadableStream<Uint8Array>({ start(c) { for (const x of chunks) c.enqueue(enc.encode(x)); c.close(); } });
    const got: unknown[] = [];
    await readSse(body, (d) => got.push(d));
    expect(got).toEqual([{ a: 1 }, { a: 2 }]);
  });

  describe('against an OpenAI-compatible server', () => {
    let mock: MockLlama;
    beforeAll(async () => {
      mock = await startMockLlama({ tokenDelayMs: 1, inlineThink: true });
    });
    afterAll(() => mock.close());

    it('streams content (inline <think> included), sends the key as a Bearer token, reports usage', async () => {
      let content = '';
      const r = await byokChat({ base: `${mock.url}/v1`, key: 'sk-local-123', model: 'my-model', mode: 'auto' }, [{ role: 'user', content: 'こんにちは' }], { temperature: 0.3, max_tokens: 100 }, (c) => (content += c), new AbortController().signal);
      expect(splitThink(content)).toEqual({ reasoning: '推論の途中', content: '応答: こんにちは', thinking: false });
      expect(r.finish).toBe('stop');
      expect(r.completionTokens).toBeGreaterThan(0);
      expect(mock.auths.at(-1)).toBe('Bearer sk-local-123');
      expect(mock.requests.at(-1)).toMatchObject({ model: 'my-model', stream: true, temperature: 0.3, max_tokens: 100 });
    });

    it('max_tokens -> "length"; HTTP errors -> ByokError; abort -> "cancelled"', async () => {
      const r = await byokChat({ ...cfg, base: `${mock.url}/v1`, key: 'k' }, [{ role: 'user', content: 'x' }], { max_tokens: 2 }, () => {}, new AbortController().signal);
      expect(r.finish).toBe('length');
      await expect(byokChat({ ...cfg, base: `${mock.url}/nope`, key: 'k' }, [{ role: 'user', content: 'x' }], {}, () => {}, new AbortController().signal)).rejects.toThrow(ByokError);
      const ac = new AbortController();
      ac.abort();
      expect((await byokChat({ ...cfg, base: `${mock.url}/v1`, key: 'k' }, [{ role: 'user', content: 'x' }], {}, () => {}, ac.signal)).finish).toBe('cancelled');
    });
  });
});

describe('launcher dashboard (ja / en)', () => {
  const html = dashboardHtml('k');
  const block = /var SRV_EN = (\[[\s\S]*?\n {2}\]);/.exec(html)![1]!;
  const SRV_EN = new Function(`return ${block}`)() as [RegExp, string][];
  const english = (s: string) => SRV_EN.find(([re]) => re.test(s));

  it('every policy reason and recommendation text has an English version', () => {
    const at = new Date(2026, 11, 13, 12);
    const cfg = { ...DEFAULT_CONFIG, idleMinutes: 5 };
    const reasons = [
      decide({ ...cfg, enabled: false }, { idleSeconds: 0, fullscreen: false }, at),
      decide({ ...cfg, mode: 'manual' }, { idleSeconds: 0, fullscreen: false }, at),
      decide({ ...cfg, mode: 'schedule', schedule: { from: '11:00', to: '13:00' } }, { idleSeconds: 0, fullscreen: false }, at),
      decide({ ...cfg, mode: 'schedule', schedule: { from: '01:00', to: '08:00' } }, { idleSeconds: 0, fullscreen: false }, at),
      decide(cfg, { idleSeconds: 9999, fullscreen: true }, at),
      decide(cfg, { idleSeconds: null, fullscreen: false }, at),
      decide(cfg, { idleSeconds: 900, fullscreen: false }, at),
      decide(cfg, { idleSeconds: 30, fullscreen: false }, at),
    ].map((d) => d.reason);
    const hw = (p: Partial<Hardware>): Hardware => ({ os: 'windows', arch: 'x64', cpu: 'CPU', cores: 16, ramGiB: 64, gpus: [], rocm: false, unified: false, diskFreeGiB: 2000, ...p });
    const recs = [
      recommend(hw({ gpus: [{ vendor: 'nvidia', name: 'RTX 4090', vramGiB: 24 }], ramGiB: 192 })),
      recommend(hw({ gpus: [{ vendor: 'nvidia', name: 'RTX 3090', vramGiB: 24 }], ramGiB: 128, diskFreeGiB: 100 })),
      recommend(hw({ gpus: [{ vendor: 'nvidia', name: 'RTX 4070', vramGiB: 12 }], ramGiB: 64 })),
      recommend(hw({ ramGiB: 8, diskFreeGiB: 12 })),
      recommend(hw({ ramGiB: 256 })),
    ];
    const texts = [...reasons, ...recs.flatMap((r) => [r.summary, ...r.notes])];
    for (const s of texts) expect(english(s), s).toBeTruthy();
    // the launcher's own lending / readiness messages
    const launcher = readFileSync('cli/launcher.ts', 'utf8');
    for (const m of launcher.matchAll(/(?:setLend\('\w+', |stopLending\(|why: |detail: )'([^']*[぀-ヿ一-鿿][^']*)'/g)) expect(english(m[1]!), m[1]).toBeTruthy();
  });

  it('the English versions fill in the numbers', () => {
    const tr = (s: string) => { const e = english(s)!; return s.replace(e[0], e[1]); };
    expect(tr('無操作 12 分のため貸出中')).toBe('Lending: idle for 12 min');
    expect(tr('スケジュール外（次は 01:00 から）')).toBe('Outside schedule (next at 01:00)');
  });

  it('ships a JA / EN toggle and follows the browser language', () => {
    expect(html).toContain('id="lang"');
    expect(html).toContain("localStorage.getItem('nm.lang')");
    expect(html).toContain('prefers-color-scheme: dark');
    expect(html).not.toContain('${');
  });
});
