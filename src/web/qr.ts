/**
 * QR code renderer: one crisp SVG <path> (scales to any size without blur), black on white, 4-module quiet zone,
 * error correction level M. The text is encoded verbatim; nothing else is added.
 */
import QRCode from 'qrcode';

const SVG_NS = 'http://www.w3.org/2000/svg';
const QUIET = 4;

export async function renderQr(container: HTMLElement, text: string, label = 'QR コード'): Promise<void> {
  const qr = QRCode.create(text, { errorCorrectionLevel: 'M' });
  const n = qr.modules.size;
  const data = qr.modules.data;
  const total = n + QUIET * 2;
  // One rectangle per horizontal run of dark modules keeps the path short.
  let d = '';
  for (let y = 0; y < n; y++) {
    let x = 0;
    while (x < n) {
      if (!data[y * n + x]) {
        x++;
        continue;
      }
      const x0 = x;
      while (x < n && data[y * n + x]) x++;
      d += `M${x0 + QUIET} ${y + QUIET}h${x - x0}v1h${x0 - x}z`;
    }
  }
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${total} ${total}`);
  svg.setAttribute('shape-rendering', 'crispEdges');
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', label);
  svg.classList.add('qr-svg');
  const bg = document.createElementNS(SVG_NS, 'rect');
  bg.setAttribute('width', String(total));
  bg.setAttribute('height', String(total));
  bg.setAttribute('fill', '#ffffff');
  const path = document.createElementNS(SVG_NS, 'path');
  path.setAttribute('d', d);
  path.setAttribute('fill', '#05060c');
  svg.append(bg, path);
  container.replaceChildren(svg);
  container.dataset.qr = 'ready';
}
