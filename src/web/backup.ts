/**
 * Export / import of the local chat history (and custom presets) as one JSON file. Import validates and clamps every
 * field: a backup file is untrusted input (it may come from another device or another person).
 */
import type { Conversation, Msg, Preset } from './store.js';

export interface Backup {
  app: 'neuromesh';
  kind: 'chat-backup';
  version: 1;
  exportedAt: string;
  conversations: Conversation[];
  presets: Preset[];
}

export const makeBackup = (conversations: Conversation[], presets: Preset[], now = new Date()): Backup => ({
  app: 'neuromesh',
  kind: 'chat-backup',
  version: 1,
  exportedAt: now.toISOString(),
  conversations,
  presets: presets.filter((p) => !p.builtin),
});

export class BackupError extends Error {}

const LIMITS = { conversations: 5000, messages: 2000, text: 1_000_000, title: 200, id: 64, avatar: 200_000 };
const str = (v: unknown, max: number): string | undefined => (typeof v === 'string' ? v.slice(0, max) : undefined);
const idOf = (v: unknown): string | undefined => (typeof v === 'string' && /^[\w-]{1,64}$/.test(v) ? v : undefined);
const isObj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);

function msgOf(v: unknown): Msg | null {
  if (!isObj(v) || (v.role !== 'user' && v.role !== 'assistant')) return null;
  const id = idOf(v.id);
  const content = str(v.content, LIMITS.text);
  if (!id || content === undefined) return null;
  const m: Msg = { id, role: v.role, content };
  const r = str(v.reasoning, LIMITS.text);
  if (r) m.reasoning = r;
  if (v.partial === true) m.partial = true;
  return m;
}

function convOf(v: unknown): Conversation | null {
  if (!isObj(v) || !Array.isArray(v.messages)) return null;
  const id = idOf(v.id);
  if (!id) return null;
  const messages = v.messages.slice(0, LIMITS.messages).map(msgOf).filter((m): m is Msg => m !== null);
  const updatedAt = typeof v.updatedAt === 'number' && Number.isFinite(v.updatedAt) ? v.updatedAt : Date.now();
  return { id, title: str(v.title, LIMITS.title) || 'Chat', presetId: idOf(v.presetId) ?? 'general', messages, updatedAt };
}

function presetOf(v: unknown): Preset | null {
  if (!isObj(v)) return null;
  const id = idOf(v.id);
  const name = str(v.name, 60);
  const system = str(v.system, LIMITS.text);
  if (!id || !name || system === undefined) return null;
  const num = (x: unknown, lo: number, hi: number, d: number) => (typeof x === 'number' && Number.isFinite(x) ? Math.min(hi, Math.max(lo, x)) : d);
  const p: Preset = { id, name, system, temperature: num(v.temperature, 0, 2, 0.7), maxTokens: Math.floor(num(v.maxTokens, 16, 8192, 1024)), reasoning: v.reasoning === true };
  const g = str(v.greeting, LIMITS.text);
  if (g) p.greeting = g;
  const a = str(v.avatar, LIMITS.avatar);
  if (a && /^data:image\/(png|jpeg|webp);base64,[A-Za-z0-9+/=]+$/.test(a)) p.avatar = a;
  return p;
}

/** parse a backup file; throws BackupError when it is not one */
export function parseBackup(text: string): { conversations: Conversation[]; presets: Preset[] } {
  let v: unknown;
  try {
    v = JSON.parse(text);
  } catch {
    throw new BackupError('not JSON');
  }
  if (!isObj(v) || v.app !== 'neuromesh' || v.kind !== 'chat-backup' || !Array.isArray(v.conversations)) throw new BackupError('not a NeuroMesh backup');
  const conversations = v.conversations.slice(0, LIMITS.conversations).map(convOf).filter((c): c is Conversation => c !== null);
  const presets = (Array.isArray(v.presets) ? v.presets : []).slice(0, 500).map(presetOf).filter((p): p is Preset => p !== null);
  return { conversations, presets };
}

export const backupFileName = (now = new Date()): string => `neuromesh-chats-${now.toISOString().slice(0, 10)}.json`;
