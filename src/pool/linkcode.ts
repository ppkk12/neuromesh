/**
 * One-time PC <-> phone link codes: 8 symbols from a 31-letter alphabet without look-alikes (0/O, 1/I/L),
 * shown as XXXX-XXXX and carried in a QR code as `<origin>/#link=XXXX-XXXX` (a fragment: never sent in a URL).
 * Redeeming binds the redeeming device's token to the issuer's account; the issuer's token never leaves its device.
 */
export const LINK_ALPHABET = '23456789ABCDEFGHJKMNPQRSTUVWXYZ';
export const LINK_LEN = 8;

export function newLinkCode(): string {
  const out: string[] = [];
  // rejection sampling: no modulo bias
  while (out.length < LINK_LEN) {
    for (const x of crypto.getRandomValues(new Uint8Array(16))) {
      if (x < 248 && out.length < LINK_LEN) out.push(LINK_ALPHABET[x % 31]!);
    }
  }
  return out.join('');
}

/** user input -> canonical code (upper case, spaces and dashes dropped), or null */
export function normalizeLinkCode(s: unknown): string | null {
  if (typeof s !== 'string') return null;
  const c = s.toUpperCase().replace(/[\s-]/g, '');
  if (c.length !== LINK_LEN) return null;
  for (const ch of c) if (!LINK_ALPHABET.includes(ch)) return null;
  return c;
}

export const formatLinkCode = (c: string): string => `${c.slice(0, 4)}-${c.slice(4)}`;

/** the code from a link URL fragment (`#link=XXXX-XXXX`) */
export function linkCodeFromHash(hash: string): string | null {
  const m = /(?:^#|&)link=([A-Za-z0-9-]{8,12})/.exec(hash);
  return m ? normalizeLinkCode(m[1]) : null;
}
