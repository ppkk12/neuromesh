/** Sidebar device list: icon, name, live dot, layer ranges (L0–L5, L24–L27). Text only via textContent. */
import { el, formatLayerRanges, STATUS_LABEL } from './format.js';
import type { DeviceKind, DeviceView } from './types.js';

const SVG_NS = 'http://www.w3.org/2000/svg';
const ICON: Record<DeviceKind, string> = {
  desktop: 'M3 4.5h14v9H3zM8 16.5h4M10 13.5v3',
  laptop: 'M4.5 5h11v7.5h-11zM2.5 15h15',
  phone: 'M6.5 2.5h7v15h-7zM9.2 15h1.6',
};

export function deviceIcon(kind: DeviceKind): SVGSVGElement {
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('viewBox', '0 0 20 20');
  svg.setAttribute('aria-hidden', 'true');
  const p = document.createElementNS(SVG_NS, 'path');
  p.setAttribute('d', ICON[kind]);
  p.setAttribute('fill', 'none');
  p.setAttribute('stroke', 'currentColor');
  p.setAttribute('stroke-width', '1.4');
  p.setAttribute('stroke-linecap', 'round');
  p.setAttribute('stroke-linejoin', 'round');
  svg.append(p);
  return svg;
}

/** Guess the form factor from a peer-chosen name / user agent (display only). */
export function kindOf(name: string, ua?: string): DeviceKind {
  const s = `${name} ${ua ?? ''}`;
  if (/スマホ|phone|Mobi|Android|iPhone|iPad/i.test(s)) return 'phone';
  if (/node|server|native|desktop/i.test(s)) return 'desktop';
  return 'laptop';
}

export function dotClass(status: DeviceView['status']): string {
  switch (status) {
    case 'ready':
      return 'sdot is-live';
    case 'computing':
      return 'sdot is-busy';
    case 'loading':
    case 'connecting':
      return 'sdot is-warn';
    case 'lost':
      return 'sdot is-error';
  }
}

export function renderDevices(root: HTMLElement, devices: DeviceView[]): void {
  if (!devices.length) {
    root.replaceChildren(el('li', 'empty-note', 'まだデバイスがありません'));
    return;
  }
  root.replaceChildren(
    ...devices.map((d) => {
      const li = el('li', `device${d.status === 'lost' ? ' is-lost' : ''}`);
      li.dataset.id = d.id;
      const icon = el('span', 'device-icon');
      icon.append(deviceIcon(d.kind));
      const main = el('div', 'device-main');
      const name = el('div', 'device-name');
      name.append(el('span', '', d.name));
      if (d.role === 'host') name.append(el('span', 'device-tag', 'Host'));
      const layers = formatLayerRanges(d.layers);
      main.append(name, el('div', 'device-sub', layers || STATUS_LABEL[d.status]));
      const dot = el('span', dotClass(d.status));
      dot.title = STATUS_LABEL[d.status];
      li.append(icon, main, dot);
      return li;
    }),
  );
}
