/**
 * Rooms: the rooms this browser created or joined, kept in localStorage (ids only). Switching a room
 * reloads the page with ?room=<id> (the signaling session, the mesh and the chat belong to one room).
 */
import { el } from './format.js';

export interface RoomEntry {
  id: string;
  name: string;
  /** ms since epoch, last opened */
  at: number;
}

const KEY = 'neuromesh.rooms';
const MAX = 12;
const ID_RE = /^[A-Za-z0-9_-]{8,64}$/;

export function loadRooms(): RoomEntry[] {
  try {
    const v = JSON.parse(localStorage.getItem(KEY) ?? '[]') as unknown;
    if (!Array.isArray(v)) return [];
    return v
      .filter((r): r is RoomEntry => !!r && typeof r.id === 'string' && ID_RE.test(r.id) && typeof r.name === 'string' && typeof r.at === 'number')
      .map((r) => ({ id: r.id, name: r.name.slice(0, 40), at: r.at }))
      .slice(0, MAX);
  } catch {
    return [];
  }
}

/** Remember `id` as the most recent room; returns its entry (named "ルーム N" the first time). */
export function touchRoom(id: string): RoomEntry {
  const rooms = loadRooms();
  let r = rooms.find((x) => x.id === id);
  if (!r) {
    const used = new Set(rooms.map((x) => x.name));
    let n = 1;
    while (used.has(`ルーム ${n}`)) n++;
    r = { id, name: `ルーム ${n}`, at: Date.now() };
  }
  r.at = Date.now();
  const next = [r, ...rooms.filter((x) => x.id !== id)].slice(0, MAX);
  try {
    localStorage.setItem(KEY, JSON.stringify(next));
  } catch {
    /* storage disabled: the list just is not remembered */
  }
  return r;
}

export function isRoomId(s: string | null): s is string {
  return !!s && ID_RE.test(s);
}

export function renderRooms(root: HTMLElement, current: string, onPick: (id: string) => void): void {
  const rooms = loadRooms();
  root.replaceChildren(
    ...rooms.map((r) => {
      const li = el('li');
      const b = el('button', 'room-item');
      b.type = 'button';
      if (r.id === current) b.setAttribute('aria-current', 'true');
      b.innerHTML = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M2.5 6.5 8 2.5l5.5 4v7h-11z" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linejoin="round"/></svg>';
      b.append(el('span', '', r.name), el('span', 'room-sub mono', r.id.slice(0, 4)));
      b.addEventListener('click', () => onPick(r.id));
      li.append(b);
      return li;
    }),
  );
}
