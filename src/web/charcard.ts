/**
 * SillyTavern / TavernAI character cards: a PNG whose `tEXt` (or `iTXt`) chunk `chara` (V2) or `ccv3` (V3) holds
 * base64 JSON. Also accepts the bare JSON file. Parsed locally; the card never leaves the browser.
 */
export interface CharCard {
  name: string;
  description: string;
  personality: string;
  scenario: string;
  firstMes: string;
  mesExample: string;
  systemPrompt: string;
  postHistory: string;
}

const SIG = [137, 80, 78, 71, 13, 10, 26, 10];

/** text chunks of a PNG: keyword -> text */
export function pngTextChunks(buf: Uint8Array): Map<string, string> {
  const out = new Map<string, string>();
  if (buf.length < 8 || !SIG.every((b, i) => buf[i] === b)) throw new Error('PNG ではありません');
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const latin1 = (a: Uint8Array) => { let s = ''; for (const x of a) s += String.fromCharCode(x); return s; };
  let p = 8;
  while (p + 12 <= buf.length) {
    const len = dv.getUint32(p);
    const type = latin1(buf.subarray(p + 4, p + 8));
    const data = buf.subarray(p + 8, p + 8 + len);
    if (type === 'tEXt') {
      const z = data.indexOf(0);
      if (z > 0) out.set(latin1(data.subarray(0, z)), latin1(data.subarray(z + 1)));
    } else if (type === 'iTXt') {
      // keyword \0 compressionFlag compressionMethod languageTag \0 translatedKeyword \0 text (uncompressed only)
      const z = data.indexOf(0);
      if (z > 0 && data[z + 1] === 0) {
        let q = z + 3;
        q = data.indexOf(0, q) + 1;
        q = data.indexOf(0, q) + 1;
        if (q > 0) out.set(latin1(data.subarray(0, z)), new TextDecoder().decode(data.subarray(q)));
      }
    } else if (type === 'IEND') break;
    p += 12 + len;
  }
  return out;
}

function b64ToUtf8(s: string): string {
  const bin = atob(s.trim());
  const b = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) b[i] = bin.charCodeAt(i);
  return new TextDecoder().decode(b);
}

function fromJson(j: unknown): CharCard {
  const o = (typeof j === 'object' && j !== null ? j : {}) as Record<string, unknown>;
  // V2/V3: { spec, data: {...} }; V1: flat
  const d = (typeof o.data === 'object' && o.data !== null ? o.data : o) as Record<string, unknown>;
  const s = (k: string) => (typeof d[k] === 'string' ? (d[k] as string) : '');
  const name = s('name') || s('char_name');
  if (!name) throw new Error('キャラクター名がありません');
  return {
    name,
    description: s('description') || s('char_persona'),
    personality: s('personality'),
    scenario: s('scenario') || s('world_scenario'),
    firstMes: s('first_mes') || s('char_greeting'),
    mesExample: s('mes_example') || s('example_dialogue'),
    systemPrompt: s('system_prompt'),
    postHistory: s('post_history_instructions'),
  };
}

export function parseCharCard(buf: Uint8Array): CharCard {
  if (buf[0] === 0x7b /* { */) return fromJson(JSON.parse(new TextDecoder().decode(buf)));
  const t = pngTextChunks(buf);
  const raw = t.get('ccv3') ?? t.get('chara');
  if (!raw) throw new Error('この PNG にはキャラクターカード（chara / ccv3）が含まれていません');
  return fromJson(JSON.parse(b64ToUtf8(raw)));
}

/** the system prompt of a card ({{char}} / {{user}} macros replaced) */
export function cardSystemPrompt(c: CharCard, user = 'User'): string {
  const parts = [
    c.systemPrompt || `You are ${c.name}. Write ${c.name}'s next reply in a fictional chat with ${user}. Stay in character.`,
    c.description && `[${c.name}'s description]\n${c.description}`,
    c.personality && `[Personality]\n${c.personality}`,
    c.scenario && `[Scenario]\n${c.scenario}`,
    c.mesExample && `[Example dialogue]\n${c.mesExample}`,
    c.postHistory,
  ].filter(Boolean) as string[];
  return macros(parts.join('\n\n'), c.name, user);
}

export const macros = (s: string, char: string, user: string): string =>
  s.replace(/\{\{char\}\}|<BOT>/gi, char).replace(/\{\{user\}\}|<USER>/gi, user);
