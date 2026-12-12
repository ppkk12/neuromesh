import { describe, expect, it } from 'vitest';
import { hopCodec } from '../../src/net/hop-codec.js';
import { defaultCodec } from '../../src/node/origin.js';

const classic = {};
const hyper = { hyper: { count: 4 } };

describe('hopCodec', () => {
  it('classic models: q8o between stages, f16 back into the origin', () => {
    expect(hopCodec(classic, { toOrigin: false })).toBe('q8o');
    expect(hopCodec(classic, { toOrigin: true })).toBe('f16');
  });
  it('hyper-connection models: f32 between stages, f16 only on the return hop', () => {
    expect(hopCodec(hyper, { toOrigin: false })).toBe('f32');
    expect(hopCodec(hyper, { toOrigin: true })).toBe('f16');
    expect(hopCodec(hyper, { toOrigin: false })).toBe(defaultCodec(hyper));
  });
  it('an explicit codec forces every hop; f32 keeps the return hop lossless', () => {
    for (const cfg of [classic, hyper]) {
      expect(hopCodec(cfg, { toOrigin: false, codec: 'f32' })).toBe('f32');
      expect(hopCodec(cfg, { toOrigin: true, codec: 'f32' })).toBe('f32');
      expect(hopCodec(cfg, { toOrigin: false, codec: 'q8o' })).toBe('q8o');
      expect(hopCodec(cfg, { toOrigin: true, codec: 'q8o' })).toBe('f16');
    }
  });
  it('returnCodec overrides the return hop only', () => {
    expect(hopCodec(hyper, { toOrigin: true, returnCodec: 'f32' })).toBe('f32');
    expect(hopCodec(hyper, { toOrigin: false, returnCodec: 'f32', codec: 'f16' })).toBe('f16');
  });
});
