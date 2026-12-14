// The NeuroMesh mark: three rings woven over and under one another (Borromean). Take any one away and the
// other two fall apart, the way a sharded model needs every machine in the pool.
// Geometry is computed here once; tools/brand/render.mjs writes the static assets and `node tools/brand/mark.mjs`
// prints the inline SVG used by src/web/index.html and cli/dashboard-html.ts.

const SIZE = 128; // tile
const PAD = 14; // ring art sits in a 100-unit box inside the tile
const O = [50, 52]; // optical centre of the three rings
const D = 15; // ring centre distance from O
const R = 25; // ring radius
const W = 9.5; // ring stroke
const GAP = 2.5; // clear space on each side where a ring passes under
const SPAN = 0.46; // half-angle (rad) of the over-pass redrawn at each crossing

const f = (n) => Number(n.toFixed(2));
const centres = [-90, 30, 150].map((a) => [O[0] + D * Math.cos((a * Math.PI) / 180), O[1] + D * Math.sin((a * Math.PI) / 180)]);

/** one arc of ring k around angle t */
const arc = (k, t, span = SPAN) => {
  const [cx, cy] = centres[k];
  const p = (a) => [f(cx + R * Math.cos(a)), f(cy + R * Math.sin(a))];
  const [ax, ay] = p(t - span);
  const [bx, by] = p(t + span);
  return `M${ax} ${ay}A${R} ${R} 0 0 1 ${bx} ${by}`;
};

const halos = [];
const overs = [];
for (let i = 0; i < 3; i++) {
  const j = (i + 1) % 3;
  const [ci, cj] = [centres[i], centres[j]];
  const m = [(ci[0] + cj[0]) / 2, (ci[1] + cj[1]) / 2];
  const dx = cj[0] - ci[0];
  const dy = cj[1] - ci[1];
  const L = Math.hypot(dx, dy);
  const a = Math.sqrt(R * R - (L / 2) ** 2);
  // Borromean: ring i lies over ring i+1 at both of their crossings, so no two rings are linked on their own
  for (const p of [
    [m[0] - (a * dy) / L, m[1] + (a * dx) / L],
    [m[0] + (a * dy) / L, m[1] - (a * dx) / L],
  ]) {
    const t = Math.atan2(p[1] - ci[1], p[0] - ci[0]);
    halos.push(arc(i, t));
    overs.push(arc(i, t, SPAN + 0.06)); // a little longer than the halo so no seam shows at its ends
  }
}

const rings = centres.map(([cx, cy]) => `M${f(cx - R)} ${f(cy)}a${R} ${R} 0 1 0 ${R * 2} 0a${R} ${R} 0 1 0 ${-R * 2} 0`).join('');
const halo = halos.join('');
const over = overs.join('');

/**
 * The mark as an SVG string.
 * bg / fg: colours (any CSS colour, or e.g. 'var(--logo-bg)' with style: true)
 * rx: tile corner radius in 128-unit space (0 = square, for maskable / apple-touch)
 * tile: false draws only the rings (the halo still uses bg so it must match what sits behind)
 * attrs: extra attributes for the <svg> element
 */
export function markSvg({ bg = '#0B0B0C', fg = '#FFFFFF', rx = 28, tile = true, attrs = '', style = false } = {}) {
  const fill = (c) => (style ? `style="fill:${c}"` : `fill="${c}"`);
  const stroke = (c, w) => (style ? `fill="none" stroke-width="${w}" style="stroke:${c}"` : `fill="none" stroke="${c}" stroke-width="${w}"`);
  return (
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${SIZE} ${SIZE}"${attrs ? ` ${attrs}` : ''}>` +
    (tile ? `<rect width="${SIZE}" height="${SIZE}" rx="${rx}" ${fill(bg)}/>` : '') +
    `<g transform="translate(${PAD} ${PAD})">` +
    `<path d="${rings}" ${stroke(fg, W)}/>` +
    `<path d="${halo}" ${stroke(bg, W + GAP * 2)}/>` +
    `<path d="${over}" ${stroke(fg, W)}/>` +
    `</g></svg>`
  );
}

if (/mark\.mjs$/.test(process.argv[1] ?? '')) {
  // inline version for the web UI and the dashboard: colours come from --logo-bg / --logo-fg
  console.log(markSvg({ bg: 'var(--logo-bg)', fg: 'var(--logo-fg)', style: true, attrs: 'aria-hidden="true" class="logo-mark"' }));
}
