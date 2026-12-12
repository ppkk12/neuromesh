import { describe, expect, it } from 'vitest';
import { planShards, type PlanInput } from '../../src/net/planner.js';

const mk = (L: number, nodes: PlanInput['nodes'], h = 2, t = 2, bytes?: number[], originMem?: number): PlanInput => ({
  numLayers: L,
  layerBytes: bytes ?? Array(L).fill(100),
  headLocal: h,
  tailLocal: t,
  nodes,
  originMemBytes: originMem,
});
const N = (id: string, mem: number, s: number) => ({ id, memBudgetBytes: mem, relSpeed: s });

function check(inp: PlanInput) {
  const { stages } = planShards(inp);
  let pos = 0;
  for (const s of stages) {
    expect(s.start).toBe(pos);
    expect(s.end).toBeGreaterThan(s.start);
    pos = s.end;
  }
  expect(pos).toBe(inp.numLayers);
  if (inp.headLocal > 0) expect(stages[0]).toMatchObject({ nodeId: 'origin', start: 0 });
  if (inp.tailLocal > 0) expect(stages.at(-1)).toMatchObject({ nodeId: 'origin', end: inp.numLayers });
  for (const n of inp.nodes) {
    const bytes = stages
      .filter((s) => s.nodeId === n.id)
      .reduce((a, s) => a + inp.layerBytes.slice(s.start, s.end).reduce((x, y) => x + y, 0), 0);
    expect(bytes).toBeLessThanOrEqual(n.memBudgetBytes);
  }
  return stages;
}
const span = (st: { nodeId: string; start: number; end: number }[], id: string) => {
  const s = st.find((x) => x.nodeId === id)!;
  return s.end - s.start;
};

describe('planShards', () => {
  it('no remote nodes -> origin runs everything', () => {
    expect(planShards(mk(28, [])).stages).toEqual([{ nodeId: 'origin', start: 0, end: 28 }]);
  });
  it('single remote node gets the whole middle; origin keeps head and tail', () => {
    expect(planShards(mk(28, [N('a', 1e9, 1)])).stages).toEqual([
      { nodeId: 'origin', start: 0, end: 2 },
      { nodeId: 'a', start: 2, end: 26 },
      { nodeId: 'origin', start: 26, end: 28 },
    ]);
  });
  it('splits proportionally to relSpeed', () => {
    const st = check(mk(34, [N('a', 1e9, 1), N('b', 1e9, 3)])); // middle = 30 layers
    expect(span(st, 'a')).toBe(8); // round(7.5)
    expect(span(st, 'b')).toBe(22);
    const eq = check(mk(26, [N('a', 1e9, 1), N('b', 1e9, 1), N('c', 1e9, 1)]));
    const sizes = eq.filter((s) => s.nodeId !== 'origin').map((s) => s.end - s.start);
    expect(Math.max(...sizes) - Math.min(...sizes)).toBeLessThanOrEqual(1);
    expect(sizes.reduce((x, y) => x + y, 0)).toBe(22);
  });
  it('respects memory budgets and redistributes overflow', () => {
    const st = check(mk(34, [N('a', 500, 10), N('b', 1e9, 1), N('c', 1e9, 1)]));
    expect(span(st, 'a')).toBe(5);
    const o = [span(st, 'b'), span(st, 'c')];
    expect(o[0] + o[1]).toBe(25);
    expect(Math.abs(o[0] - o[1])).toBeLessThanOrEqual(1);
  });
  it('a small LAST node forces earlier nodes to take more', () => {
    const st = check(mk(34, [N('a', 1e9, 1), N('b', 300, 100)]));
    expect(span(st, 'b')).toBe(3);
  });
  it('varying layer sizes are honoured', () => {
    const bytes = Array.from({ length: 20 }, (_, i) => 10 + i * 5);
    check(mk(20, [N('a', 600, 1), N('b', 700, 1), N('c', 900, 2)], 1, 1, bytes));
  });
  it('omits nodes with 0 layers or zero speed; preserves node order', () => {
    const st = planShards(mk(6, [N('a', 1e9, 1), N('z', 1e9, 0), N('b', 1e9, 1), N('c', 1e9, 1)], 1, 1)).stages;
    expect(st.some((s) => s.nodeId === 'z')).toBe(false);
    expect(st.filter((s) => s.nodeId !== 'origin').map((s) => s.nodeId)).toEqual(['a', 'b', 'c'].slice(0, st.filter((s) => s.nodeId !== 'origin').length));
    const two = check(mk(4, [N('a', 1e9, 1), N('b', 1e9, 1), N('c', 1e9, 1)], 1, 1)); // middle = 2 layers, 3 nodes
    expect(two.filter((s) => s.nodeId !== 'origin').length).toBe(2);
  });
  it('merges origin stages when there is no middle; supports head/tail = 0', () => {
    expect(planShards(mk(4, [N('a', 1e9, 1)], 2, 2)).stages).toEqual([{ nodeId: 'origin', start: 0, end: 4 }]);
    expect(planShards(mk(10, [N('a', 1e9, 1)], 0, 0)).stages).toEqual([{ nodeId: 'a', start: 0, end: 10 }]);
    expect(planShards(mk(10, [N('a', 1e9, 1)], 1, 0)).stages).toEqual([
      { nodeId: 'origin', start: 0, end: 1 },
      { nodeId: 'a', start: 1, end: 10 },
    ]);
  });
  it('throws when memory is insufficient or input invalid', () => {
    expect(() => planShards(mk(34, [N('a', 1000, 1), N('b', 1000, 1)]))).toThrow(/insufficient memory/);
    expect(() => planShards(mk(34, [N('a', 1e9, 1)], 2, 2, undefined, 300))).toThrow(/origin/);
    expect(() => planShards(mk(10, [], 2, 2, undefined, 500))).toThrow(/insufficient/);
    expect(() => planShards(mk(10, [N('origin', 1e9, 1)]))).toThrow();
    expect(() => planShards(mk(10, [N('a', 1e9, 1), N('a', 1e9, 1)]))).toThrow(/duplicate/);
    expect(() => planShards({ ...mk(10, []), layerBytes: [1] })).toThrow();
    expect(() => planShards(mk(10, [], 6, 6))).toThrow();
  });
  it('is deterministic and holds invariants on random inputs', () => {
    let seed = 12345;
    const r = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32);
    let ok = 0;
    for (let iter = 0; iter < 300; iter++) {
      const L = 4 + Math.floor(r() * 60);
      const bytes = Array.from({ length: L }, () => 50 + Math.floor(r() * 200));
      const h = Math.floor(r() * 3);
      const t = Math.floor(r() * 3);
      const nodes = Array.from({ length: Math.floor(r() * 5) }, (_, i) => N(`n${i}`, 300 + Math.floor(r() * 3000), r() * 4));
      const inp: PlanInput = { numLayers: L, layerBytes: bytes, headLocal: h, tailLocal: t, nodes };
      let a;
      try {
        a = planShards(inp);
      } catch (e) {
        expect(String(e)).toMatch(/insufficient/);
        continue;
      }
      ok++;
      expect(planShards(inp)).toEqual(a);
      check(inp);
    }
    expect(ok).toBeGreaterThan(100);
  });

  it('rangeBytes (looped model): a stage holding both loops of a physical layer counts its weights once', () => {
    // 3 physical layers x 2 loops = 6 logical layers, 100 B of weights per physical layer, no state
    const phys = (i: number) => i % 3;
    const rangeBytes = (a: number, b: number) => new Set(Array.from({ length: b - a }, (_, k) => phys(a + k))).size * 100;
    const base = { numLayers: 6, layerBytes: [100, 100, 100, 100, 100, 100], headLocal: 1, tailLocal: 1 };
    // one node with 300 B: the 4 middle layers (1,2,0,1) are 3 unique physical layers
    const nodes = [{ id: 'a', memBudgetBytes: 300, relSpeed: 1 }];
    expect(() => planShards({ ...base, nodes })).toThrow(/insufficient memory/);
    expect(planShards({ ...base, nodes, rangeBytes }).stages).toEqual([
      { nodeId: 'origin', start: 0, end: 1 },
      { nodeId: 'a', start: 1, end: 5 },
      { nodeId: 'origin', start: 5, end: 6 },
    ]);
  });
});
