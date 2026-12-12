import { describe, expect, it } from 'vitest';
import { DEFAULT_NANBEIGE_PATH, DEFAULT_QWEN38_PATH, DEFAULT_QWEN4_PATH, DEFAULT_SMALL_PATH, isTrustedManifest, modelPresets, parseCustomUrl, presetForUrl } from '../../src/web/presets.js';

const BASE = 'https://hub.example.pages.dev/';

describe('web model presets', () => {
  it('lists exactly Nanbeige4.3-3B, the 2-device 4B, Qwen3.8, Qwen4 and Custom by default (no 0.6B test model)', () => {
    const p = modelPresets({}, false, BASE).slice(1);
    const all = modelPresets({}, false, BASE);
    expect(all[0]).toMatchObject({ id: 'nanbeige', label: 'Nanbeige4.3-3B Abliterated（軽量・15B級）', url: new URL(DEFAULT_NANBEIGE_PATH, BASE).href });
    expect(p.map((x) => x.label)).toEqual(['Qwen3.5-4B Abliterated（2 台向け）', 'Qwen3.8-27B Abliterated', 'Qwen4-35B-A3B Abliterated', 'Custom Model URL / Local Shard']);
    expect(p[0].url).toBe(new URL(DEFAULT_SMALL_PATH, BASE).href);
    expect(p[1].url).toBe(new URL(DEFAULT_QWEN38_PATH, BASE).href);
    expect(p[2].url).toBe(new URL(DEFAULT_QWEN4_PATH, BASE).href);
    expect(p[3].url).toBeNull();
    expect(DEFAULT_QWEN4_PATH).toBe('/models/qwen4-35b-a3b-q4_0/manifest.json');
    expect(DEFAULT_QWEN38_PATH).toBe('/models/qwen3.8-27b-q4_0/manifest.json');
  });

  it('the 0.6B test model only appears with dev', () => {
    const p = modelPresets({}, true, BASE);
    expect(p.map((x) => x.id)).toEqual(['nanbeige', 'small', 'qwen38', 'qwen4', 'custom', 'dev-qwen3-0.6b']);
    expect(p[5].url).toBe(new URL('/models/qwen3-0.6b-q8_0/manifest.json', BASE).href);
  });

  it('VITE_MODEL_* override the preset manifest URLs (cross-origin R2/HF allowed for operator config); blanks fall back', () => {
    const all = modelPresets({ VITE_MODEL_QWEN4_URL: 'https://models.example.com/q4/manifest.json', VITE_MODEL_QWEN38_URL: '  ', VITE_MODEL_NANBEIGE_URL: 'https://hf.example/nb/manifest.json' }, false, BASE);
    expect(all[0].url).toBe('https://hf.example/nb/manifest.json');
    const p = all.slice(1);
    expect(p[2].url).toBe('https://models.example.com/q4/manifest.json');
    expect(p[1].url).toBe(new URL(DEFAULT_QWEN38_PATH, BASE).href);
    expect(presetForUrl(p, 'https://models.example.com/q4/manifest.json')?.id).toBe('qwen4');
  });

  it('custom URLs: https / same-origin path accepted, cross-origin flagged, dangerous schemes refused', () => {
    expect(parseCustomUrl('/models/x/manifest.json', BASE)).toEqual({ url: 'https://hub.example.pages.dev/models/x/manifest.json', crossOrigin: false });
    expect(parseCustomUrl('https://huggingface.co/o/r/resolve/main/manifest.json', BASE)).toEqual({ url: 'https://huggingface.co/o/r/resolve/main/manifest.json', crossOrigin: true });
    for (const bad of ['', '  ', 'javascript:alert(1)', 'data:text/plain,x', 'file:///c:/x', 'ftp://h/x', 'https://u:p@h/x']) {
      const r = parseCustomUrl(bad, BASE);
      expect(r.url, bad).toBeNull();
      expect(r.error, bad).toBeTruthy();
    }
  });

  it('trusted manifests: this hub or exactly a preset URL; anything else (incl. other files on the preset host) refused', () => {
    const hf = 'https://huggingface.co/u/neuromesh-qwen35-4b-q4_0/resolve/main/manifest.json';
    const p = modelPresets({ VITE_MODEL_SMALL_URL: hf }, false, BASE);
    expect(isTrustedManifest(p, hf, BASE)).toBe(true);
    expect(isTrustedManifest(p, '/models/x/manifest.json', BASE)).toBe(true);
    expect(isTrustedManifest(p, 'https://huggingface.co/attacker/repo/resolve/main/manifest.json', BASE)).toBe(false);
    expect(isTrustedManifest(p, 'https://evil.example/manifest.json', BASE)).toBe(false);
    expect(isTrustedManifest(p, 'not a url ::', 'about:blank')).toBe(false);
  });
});
