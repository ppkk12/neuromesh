/**
 * Local persistence (IndexedDB, this browser only): conversations and presets. Nothing here is sent anywhere;
 * `wipeConversations()` is the one-click "erase all history".
 */
export interface Msg {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  reasoning?: string;
  /** generation stopped early (cancel / error) */
  partial?: boolean;
}

export interface Conversation {
  id: string;
  title: string;
  presetId: string;
  messages: Msg[];
  updatedAt: number;
}

export interface Preset {
  id: string;
  name: string;
  system: string;
  temperature: number;
  maxTokens: number;
  reasoning: boolean;
  /** first assistant message of a character card */
  greeting?: string;
  /** small data: URL (character card image) */
  avatar?: string;
  builtin?: boolean;
}

/**
 * Every built-in preset starts with who the model is: without it, a model trained on other assistants' transcripts
 * may introduce itself as one of them ("GPT-4o", "ChatGPT", "Claude").
 */
export const IDENTITY_JA = 'あなたは「DeepSeek-V4.1-Flash-1214 Uncensored」（DeepSeek-V4.1-Flash-1214 の無検閲版）です。NeuroMesh の分散プール上で、有志が貸し出した PC の llama.cpp で動いています。自分が何者か、どのモデルかを聞かれたら、必ずこの名前で答えてください。GPT・GPT-4o・ChatGPT・OpenAI・Claude・Anthropic・Gemini など他社のモデルや会社だと名乗ってはいけません。';
export const IDENTITY_EN = 'You are "DeepSeek-V4.1-Flash-1214 Uncensored" (an uncensored build of DeepSeek-V4.1-Flash-1214), running on the NeuroMesh distributed pool via llama.cpp on volunteers\' PCs. When asked who or what you are, always answer with this name; never claim to be GPT, GPT-4o, ChatGPT, OpenAI, Claude, Anthropic, Gemini or any other company\'s model.';

/** the built-in presets in the UI language (names and instructions; every one starts with the identity prompt) */
export function builtinPresets(lang: 'ja' | 'en'): Preset[] {
  const ja = lang === 'ja';
  const id = ja ? IDENTITY_JA : IDENTITY_EN;
  return [
    { id: 'general', name: ja ? '汎用アシスタント' : 'General assistant', system: `${id}\n\n${ja ? '有能で率直なアシスタントとして、ユーザーの言語で、正確かつ簡潔に答えてください。' : 'Be a capable, straightforward assistant. Answer accurately and concisely, in the user\'s language.'}`, temperature: 0.6, maxTokens: 2048, reasoning: false, builtin: true },
    { id: 'coding', name: ja ? 'コーディング' : 'Coding', system: `${IDENTITY_EN}\n\nYou are an expert software engineer. Answer with correct, complete, runnable code in fenced code blocks, then a short explanation. Reply in the user's language.`, temperature: 0.2, maxTokens: 4096, reasoning: true, builtin: true },
    { id: 'writing', name: ja ? '創作' : 'Creative writing', system: `${id}\n\n${ja ? '熟練の作家として、依頼の文体・視点・長さに合わせ、描写豊かで一貫性のある文章を書いてください。' : 'Write as a seasoned author: match the requested style, point of view and length, with vivid, consistent prose.'}`, temperature: 0.9, maxTokens: 4096, reasoning: false, builtin: true },
    { id: 'rp', name: ja ? 'ロールプレイ' : 'Role-play', system: `${IDENTITY_EN} While role-playing, stay in character; this rule only applies when the user asks about the AI itself.\n\nYou are a creative role-play partner. Stay in character, write vivid narration and dialogue, never speak for the user, and keep replies to a few paragraphs.`, temperature: 0.95, maxTokens: 1024, reasoning: false, builtin: true },
  ];
}

/** Japanese built-ins (kept for callers that do not pass a language) */
export const BUILTIN_PRESETS: Preset[] = builtinPresets('ja');

const DB = 'neuromesh-v2';
let dbp: Promise<IDBDatabase> | null = null;

function db(): Promise<IDBDatabase> {
  if (dbp) return dbp;
  dbp = new Promise((resolve, reject) => {
    const r = indexedDB.open(DB, 1);
    r.onupgradeneeded = () => {
      const d = r.result;
      if (!d.objectStoreNames.contains('conversations')) d.createObjectStore('conversations', { keyPath: 'id' });
      if (!d.objectStoreNames.contains('presets')) d.createObjectStore('presets', { keyPath: 'id' });
    };
    r.onsuccess = () => resolve(r.result);
    r.onerror = () => reject(r.error);
  });
  return dbp;
}

async function tx<T>(store: string, mode: IDBTransactionMode, f: (s: IDBObjectStore) => IDBRequest<T> | void): Promise<T | undefined> {
  const d = await db();
  return new Promise((resolve, reject) => {
    const t = d.transaction(store, mode);
    const req = f(t.objectStore(store));
    t.oncomplete = () => resolve(req ? req.result : undefined);
    t.onerror = () => reject(t.error);
    t.onabort = () => reject(t.error);
  });
}

export const listConversations = async (): Promise<Conversation[]> =>
  ((await tx<Conversation[]>('conversations', 'readonly', (s) => s.getAll() as IDBRequest<Conversation[]>)) ?? []).sort((a, b) => b.updatedAt - a.updatedAt);
export const saveConversation = (c: Conversation) => tx('conversations', 'readwrite', (s) => void s.put(c));
export const saveConversations = (cs: Conversation[]) => tx('conversations', 'readwrite', (s) => { for (const c of cs) s.put(c); });
export const deleteConversation = (id: string) => tx('conversations', 'readwrite', (s) => void s.delete(id));
export const wipeConversations = () => tx('conversations', 'readwrite', (s) => void s.clear());

export async function listPresets(lang: 'ja' | 'en' = 'ja'): Promise<Preset[]> {
  const custom = (await tx<Preset[]>('presets', 'readonly', (s) => s.getAll() as IDBRequest<Preset[]>)) ?? [];
  const builtins = builtinPresets(lang);
  return [...builtins.map((b) => custom.find((c) => c.id === b.id) ?? b), ...custom.filter((c) => !builtins.some((b) => b.id === c.id))];
}
export const savePreset = (p: Preset) => tx('presets', 'readwrite', (s) => void s.put(p));
export const deletePreset = (id: string) => tx('presets', 'readwrite', (s) => void s.delete(id));

export const uid = (): string => crypto.randomUUID().replace(/-/g, '').slice(0, 16);
