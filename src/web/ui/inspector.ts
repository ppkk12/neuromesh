/**
 * Mesh Inspector (popover from the status pill): layer assignment bar, per-device RTT and traffic per
 * decoded token, speculative decoding numbers and the mesh event log. All values are measured.
 */
import { el, formatInt, formatLayerRanges, formatMs, formatNum, TRANSPORT_LABEL } from './format.js';
import type { DeviceView, MeshSummary } from './types.js';
import { EventLog } from './event-log.js';

/** Fixed per-device colours (solid, no gradients); the host is always blue. */
const COLORS = ['#007AFF', '#34C759', '#FF9500', '#FF2D55', '#5856D6', '#A2845E', '#30B0C7', '#8E8E93'];

export class MeshInspector {
  readonly log: EventLog;
  private readonly top: HTMLElement;
  private readonly logBox: HTMLElement;

  constructor(private readonly root: HTMLElement) {
    this.top = el('div');
    this.top.style.display = 'grid';
    this.top.style.gap = '16px';
    const logSec = el('section');
    logSec.append(el('h3', 'insp-sec-h', 'Events'));
    this.logBox = el('div');
    logSec.append(this.logBox);
    this.log = new EventLog(this.logBox);
    root.replaceChildren(this.top, logSec);
  }

  update(devices: DeviceView[], totalLayers: number, s: MeshSummary): void {
    const secs: HTMLElement[] = [];
    // numbers
    const kv = el('dl', 'insp-kv');
    const cell = (k: string, v: string) => {
      const d = el('div');
      d.append(el('dt', '', k), el('dd', '', v));
      kv.append(d);
    };
    cell('Devices', String(s.devices));
    cell('tok/s', formatNum(s.tokPerSec, 1));
    cell('受理長 / 検証', s.spec && s.spec.steps ? formatNum(s.spec.meanAccepted, 2) : '—');
    cell('受理率', s.spec && s.spec.steps ? `${formatNum(s.spec.acceptRate * 100, 0)}%` : '—');
    secs.push(kv);

    // layer bar
    const lay = el('section');
    lay.append(el('h3', 'insp-sec-h', 'Layer assignment'));
    const bar = el('div', 'layer-bar');
    const spans = devices
      .flatMap((d, i) => d.layers.map((r) => ({ ...r, d, color: COLORS[i % COLORS.length] })))
      .sort((a, b) => a.start - b.start);
    if (totalLayers > 0) {
      for (const sp of spans) {
        const seg = el('div', 'layer-seg', sp.end - sp.start >= 3 ? `${sp.start}–${sp.end - 1}` : '');
        seg.style.flex = `${sp.end - sp.start} 0 0`;
        seg.style.background = sp.color;
        seg.title = `${sp.d.name}: L${sp.start}–${sp.end - 1}`;
        bar.append(seg);
      }
    }
    const axis = el('div', 'layer-axis');
    axis.append(el('span', '', 'L0'), el('span', '', totalLayers ? `L${totalLayers - 1}` : ''));
    const legend = el('div', 'layer-legend');
    devices.forEach((d, i) => {
      if (!d.layers.length) return;
      const s2 = el('span');
      const sw = el('i');
      sw.style.background = COLORS[i % COLORS.length];
      s2.append(sw, document.createTextNode(`${d.name} ${formatLayerRanges(d.layers)}`));
      legend.append(s2);
    });
    lay.append(bar, axis, legend);
    secs.push(lay);

    // devices table
    const tsec = el('section');
    tsec.append(el('h3', 'insp-sec-h', 'Devices'));
    const t = el('table', 'insp-table');
    const head = el('tr');
    for (const [h, n] of [['Device', false], ['Link', false], ['RTT', true], ['out B/tok', true], ['in B/tok', true]] as const) head.append(el('th', n ? 'n' : '', h));
    t.append(head);
    for (const d of devices) {
      const tr = el('tr');
      tr.append(
        el('td', '', d.name),
        el('td', '', d.transport ? TRANSPORT_LABEL[d.transport] : '—'),
        el('td', 'n', d.role === 'host' ? '—' : formatMs(d.rttMs)),
        el('td', 'n', d.role === 'host' ? '—' : formatInt(d.outPerTok)),
        el('td', 'n', d.role === 'host' ? '—' : formatInt(d.inPerTok)),
      );
      t.append(tr);
    }
    tsec.append(t);
    secs.push(tsec);
    this.top.replaceChildren(...secs);
  }
}
