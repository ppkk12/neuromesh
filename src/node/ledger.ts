/**
 * Contribution ledger of one device (mutual-aid mode): how much layer compute this device received from
 * each other device and how much it gave. Unit: layer-tokens (tokens × layers computed).
 *
 *   received[computePeerId]  measured by this device's origin: the stages of its own pipelines
 *   given[originPeerId]      measured by this device's compute node: FORWARDs it ran for an origin
 *
 * Nothing in it is self-reported by other peers: every number is counted by this device for work that
 * actually went through it. A device's origin and compute node have different signaling ids; the
 * signaling server pairs them (`pair` with a shared secret token, stamped as PeerInfo.paired), so an
 * origin's credit is what its paired compute node gave us, minus what we already gave that origin.
 *
 *   credit(o) = received[paired(o)] - given[o]            (layer-tokens; <= 0 when we are even)
 *   weight(o) = 1 + 3 · clamp(credit(o) / CREDIT_UNIT, 0, 1)   in [1, 4]
 *
 * The bounded weight keeps the queue starvation-free (scheduler.ts) while serving contributors first.
 * Each origin's pipeline is lockstep (one job in a node's queue at a time), so the order only matters
 * when three or more origins compete for one node: then a contributor's job jumps ahead of the others.
 */
export const CREDIT_UNIT = 20_000;
export const MAX_WEIGHT = 4;

export class ContributionLedger {
  readonly received = new Map<string, number>();
  readonly given = new Map<string, number>();

  constructor(
    /** compute peer paired with an origin peer (server-stamped), or undefined */
    public pairedOf: (originPeerId: string) => string | undefined = () => undefined,
    /** credit (layer-tokens) that earns the maximum weight */
    readonly creditUnit = CREDIT_UNIT,
  ) {}

  /** called for every addReceived (e.g. to report the work to the signaling server's credit book) */
  onReceived: ((computePeerId: string, layerTokens: number) => void) | null = null;

  addReceived(computePeerId: string, layerTokens: number): void {
    if (!(layerTokens > 0)) return;
    this.received.set(computePeerId, (this.received.get(computePeerId) ?? 0) + layerTokens);
    try {
      this.onReceived?.(computePeerId, layerTokens);
    } catch {
      /* a reporting hook must not break the pipeline */
    }
  }

  addGiven(originPeerId: string, layerTokens: number): void {
    if (layerTokens > 0) this.given.set(originPeerId, (this.given.get(originPeerId) ?? 0) + layerTokens);
  }

  /** layer-tokens this device computed for others (the "contribution score" shown in the UI) */
  get totalGiven(): number {
    let s = 0;
    for (const v of this.given.values()) s += v;
    return s;
  }

  get totalReceived(): number {
    let s = 0;
    for (const v of this.received.values()) s += v;
    return s;
  }

  credit(originPeerId: string): number {
    const c = this.pairedOf(originPeerId);
    return (c ? this.received.get(c) ?? 0 : 0) - (this.given.get(originPeerId) ?? 0);
  }

  weight(originPeerId: string): number {
    const x = Math.min(1, Math.max(0, this.credit(originPeerId) / this.creditUnit));
    return 1 + (MAX_WEIGHT - 1) * x;
  }
}
