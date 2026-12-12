/**
 * Shard planner. The origin always keeps [0, headLocal) and [L - tailLocal, L). The middle range
 * M = [headLocal, L - tailLocal) is split into contiguous pieces for the remote nodes in the given order
 * (= pipeline order), proportional to relSpeed, subject to each node's memBudgetBytes.
 *
 * Algorithm (deterministic, no randomness): boundaries are placed left to right. For node i starting at b:
 *   ideal end = b + round((M_end - b) * w_i / sum(w_j, j >= i))   -- re-normalised each step, so overflow
 *                                                                    clipped from one node is spread over all later nodes
 *   hi = largest end such that bytes[b, end) <= budget_i            (memory)
 *   lo = smallest end such that the remaining nodes can still hold [end, M_end)   (suffix feasibility, computed
 *        backwards once; a greedy back-to-front packing is optimal for a fixed node order)
 *   end = clamp(ideal, lo, hi)
 * Nodes with relSpeed <= 0 are never used. Nodes that end up with 0 layers are omitted. If the remote nodes cannot hold
 * the middle range (sum of budgets too small or no contiguous packing exists) planShards throws. With no usable remote
 * node the origin holds everything (and throws if originMemBytes is given and too small). Origin stages are merged when
 * adjacent (no remote stage between them). The origin id in the result is the literal 'origin'.
 */
export interface PlanInput {
  numLayers: number;
  layerBytes: number[];
  headLocal: number;
  tailLocal: number;
  originMemBytes?: number;
  /**
   * exact bytes of a stage holding [a, b) when they are not the sum of layerBytes (a looped model shares one
   * physical layer between loops: a stage holding both copies loads its weights once). Must be monotone in the range.
   */
  rangeBytes?: (a: number, b: number) => number;
  nodes: { id: string; memBudgetBytes: number; relSpeed: number }[];
}
export interface PlanStage {
  nodeId: string;
  start: number;
  end: number;
}
export interface Plan {
  stages: PlanStage[];
}

export const ORIGIN_ID = 'origin';

export function planShards(input: PlanInput): Plan {
  const { numLayers: L, layerBytes, headLocal: h, tailLocal: t } = input;
  if (!Number.isInteger(L) || L <= 0) throw new Error('numLayers must be a positive integer');
  if (layerBytes.length !== L || layerBytes.some((b) => !Number.isFinite(b) || b < 0)) throw new Error('layerBytes must have numLayers non-negative entries');
  if (!Number.isInteger(h) || !Number.isInteger(t) || h < 0 || t < 0 || h + t > L) throw new Error('invalid headLocal/tailLocal');
  const seen = new Set<string>();
  for (const n of input.nodes) {
    if (n.id === ORIGIN_ID) throw new Error(`node id "${ORIGIN_ID}" is reserved`);
    if (seen.has(n.id)) throw new Error(`duplicate node id ${n.id}`);
    seen.add(n.id);
    if (!Number.isFinite(n.relSpeed) || n.relSpeed < 0 || !(n.memBudgetBytes >= 0)) throw new Error(`invalid node ${n.id}`);
  }
  const prefix = new Float64Array(L + 1);
  for (let i = 0; i < L; i++) prefix[i + 1] = prefix[i] + layerBytes[i];
  const bytes = input.rangeBytes ?? ((a: number, b: number) => prefix[b] - prefix[a]);

  const mStart = h;
  const mEnd = L - t;
  const nodes = input.nodes.filter((n) => n.relSpeed > 0);

  const originAll = (): Plan => {
    if (input.originMemBytes !== undefined && bytes(0, L) > input.originMemBytes) {
      throw new Error(`insufficient memory: model needs ${bytes(0, L)} B, origin has ${input.originMemBytes} B and no usable remote node`);
    }
    return { stages: [{ nodeId: ORIGIN_ID, start: 0, end: L }] };
  };
  if (mStart >= mEnd || nodes.length === 0) {
    if (mStart >= mEnd) {
      if (input.originMemBytes !== undefined && bytes(0, h) + bytes(mEnd, L) > input.originMemBytes) throw new Error('insufficient origin memory');
      return { stages: [{ nodeId: ORIGIN_ID, start: 0, end: L }] };
    }
    return originAll();
  }
  if (input.originMemBytes !== undefined && bytes(0, h) + bytes(mEnd, L) > input.originMemBytes) {
    throw new Error('insufficient origin memory for head/tail layers');
  }

  const n = nodes.length;
  // st[i]: smallest start s >= mStart such that nodes i..n-1 can hold [s, mEnd) (greedy from the back).
  const st = new Array<number>(n + 1);
  st[n] = mEnd;
  for (let i = n - 1; i >= 0; i--) {
    let s = st[i + 1];
    while (s > mStart && bytes(s - 1, st[i + 1]) <= nodes[i].memBudgetBytes) s--;
    st[i] = s;
  }
  if (st[0] > mStart) {
    const need = bytes(mStart, mEnd);
    const have = nodes.reduce((a, x) => a + x.memBudgetBytes, 0);
    throw new Error(`insufficient memory: middle layers need ${need} B, remote nodes offer ${have} B (contiguous packing impossible beyond layer ${st[0]})`);
  }

  const stages: PlanStage[] = [];
  if (h > 0) stages.push({ nodeId: ORIGIN_ID, start: 0, end: h });
  let b = mStart;
  let wRest = nodes.reduce((a, x) => a + x.relSpeed, 0);
  for (let i = 0; i < n; i++) {
    let end: number;
    if (i === n - 1) end = mEnd;
    else {
      const ideal = b + Math.round(((mEnd - b) * nodes[i].relSpeed) / wRest);
      let hi = b;
      while (hi < mEnd && bytes(b, hi + 1) <= nodes[i].memBudgetBytes) hi++;
      const lo = Math.max(b, st[i + 1]);
      end = Math.min(hi, Math.max(lo, ideal));
    }
    if (end > b) stages.push({ nodeId: nodes[i].id, start: b, end });
    wRest -= nodes[i].relSpeed;
    b = end;
  }
  if (t > 0) stages.push({ nodeId: ORIGIN_ID, start: mEnd, end: L });
  return { stages };
}
