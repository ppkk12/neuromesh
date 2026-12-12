import { describe, expect, it } from 'vitest';
import { GOOGLE_STUN, buildTimeServers, parseIceServers, resolveIce, turnCredentialsUrl } from '../../src/web/ice.js';

describe('web ICE configuration', () => {
  it('defaults to Google STUN only', () => {
    expect(resolveIce({ iceParam: null, env: {}, userJson: '' })).toEqual({ servers: [GOOGLE_STUN], warnings: [] });
  });

  it('?ice=none gives no servers at all, whatever TURN is configured', () => {
    const r = resolveIce({ iceParam: 'none', env: { VITE_TURN_URL: 'turn:t.example.com', VITE_TURN_USERNAME: 'u', VITE_TURN_CREDENTIAL: 'c' }, userJson: '[{"urls":"stun:x"}]', minted: { iceServers: [{ urls: 'stun:y' }] } });
    expect(r.servers).toEqual([]);
  });

  it('adds build-time TURN from VITE_ICE_SERVERS and VITE_TURN_*, then the user field, then minted credentials', () => {
    const r = resolveIce({
      iceParam: null,
      env: { VITE_ICE_SERVERS: '[{"urls":["turn:a.example.com:3478","turns:a.example.com:5349"],"username":"u1","credential":"c1"}]', VITE_TURN_URL: 'turn:b.example.com:3478, turn:b.example.com:80?transport=tcp', VITE_TURN_USERNAME: 'u2', VITE_TURN_CREDENTIAL: 'c2' },
      userJson: '{"urls":"turn:c.example.com","username":"u3","credential":"c3"}',
      minted: { iceServers: [{ urls: ['stun:stun.cloudflare.com:3478', 'turn:turn.cloudflare.com:3478?transport=udp'], username: 'mu', credential: 'mc' }] },
    });
    expect(r.warnings).toEqual([]);
    expect(r.servers.map((s) => s.username)).toEqual([undefined, 'u1', 'u2', 'u3', 'mu']);
    expect(r.servers[0]).toEqual(GOOGLE_STUN);
    expect(r.servers[2].urls).toEqual(['turn:b.example.com:3478', 'turn:b.example.com:80?transport=tcp']);
  });

  it('VITE_ICE_DEFAULT_STUN=0 drops the Google default', () => {
    expect(resolveIce({ iceParam: null, env: { VITE_ICE_DEFAULT_STUN: '0' }, userJson: '' }).servers).toEqual([]);
  });

  it('rejects malformed entries with warnings instead of half-applying them', () => {
    const bad = ['not json', '[{"urls":"http://evil"}]', '[{"urls":"turn:x"}]', '[{"urls":"turn:x","username":1,"credential":"c"}]', '[5]', '[{"urls":[]}]'];
    for (const b of bad) {
      const p = parseIceServers(b, 'x');
      expect(p.servers, b).toEqual([]);
      expect(p.warnings.length, b).toBeGreaterThan(0);
    }
    expect(buildTimeServers({ VITE_TURN_URL: 'turn:x.example.com' }).warnings.length).toBe(1); // no credentials
    // minted entries are validated too
    expect(resolveIce({ iceParam: null, env: {}, userJson: '', minted: { iceServers: [{ urls: 'javascript:1' }] } }).servers).toEqual([GOOGLE_STUN]);
  });

  it('/turn-credentials URL: explicit, else derived from the Worker signaling URL, else none', () => {
    expect(turnCredentialsUrl({})).toBeNull();
    expect(turnCredentialsUrl({ VITE_SIGNALING_URL: 'wss://sig.example.workers.dev/signal' })).toBe('https://sig.example.workers.dev/turn-credentials');
    expect(turnCredentialsUrl({ VITE_SIGNALING_URL: 'ws://127.0.0.1:8787/signal?x=1' })).toBe('http://127.0.0.1:8787/turn-credentials');
    expect(turnCredentialsUrl({ VITE_SIGNALING_URL: 'wss://a/signal', VITE_TURN_CREDENTIALS_URL: 'https://b/turn' })).toBe('https://b/turn');
  });
});
