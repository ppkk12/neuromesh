// Renders the static brand assets in src/web/public from the logo SVG with a local Edge / Chrome (playwright-core):
//   favicon.svg, icon-192.png, icon-512.png, icon-maskable-512.png, apple-touch-icon.png (180), og.png (1200x630).
// Run: node tools/brand/render.mjs   (the outputs are committed; rerun only when the logo or tagline changes)
import { writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const OUT = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'src', 'web', 'public');

import { markSvg } from './mark.mjs';

const INK = '#0B0B0C';
const mark = (rounded = true) => markSvg({ bg: INK, fg: '#FFFFFF', rx: rounded ? 28 : 0 });

/** maskable: full-bleed ink, the mark scaled into the 80 % safe zone */
const maskable = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 160"><rect width="160" height="160" fill="${INK}"/><g transform="translate(16 16)">${mark(false).replace(/^<svg[^>]*>/, '').replace(/<\/svg>$/, '')}</g></svg>`;

/** the rings alone, large and faint, for the right side of the OG card */
const bigRings = markSvg({ bg: INK, fg: '#FFFFFF', tile: false, attrs: 'class="rings"' });

const OG = `<!doctype html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box;margin:0}
body{width:1200px;height:630px;overflow:hidden;font-family:-apple-system,'SF Pro Display','Segoe UI Variable Display','Segoe UI','Hiragino Sans','Yu Gothic UI',sans-serif;color:#F5F5F7;background:${INK}}
.wrap{position:relative;height:100%;padding:72px 80px;display:flex;flex-direction:column}
.brand{display:flex;align-items:center;gap:20px}
.brand svg{width:76px;height:76px;border-radius:17px;box-shadow:0 0 0 1px rgba(255,255,255,.14)}
.name{font-size:42px;font-weight:700;letter-spacing:-.02em}
h1{margin-top:60px;font-size:70px;line-height:1.04;font-weight:800;letter-spacing:-.035em;max-width:860px}
h1 em{font-style:normal;color:#fff}
h1 span{color:#8E8E93}
p{margin-top:22px;font-size:29px;color:#AEAEB2;letter-spacing:-.01em}
.chips{margin-top:auto;display:flex;gap:14px}
.chip{padding:10px 20px;border-radius:999px;border:1px solid rgba(255,255,255,.18);font-size:22px;color:#E5E5EA}
.rings{position:absolute;right:-110px;top:40px;width:640px;height:640px;opacity:.13}
</style></head><body>
${bigRings}
<div class="wrap">
<div class="brand">${mark()}<span class="name">NeuroMesh</span></div>
<h1><span>Run a</span> <em>748B</em> <span>DeepSeek on</span> pooled volunteer GPUs</h1>
<p>Free chat · no sign-up · OpenAI &amp; Anthropic-compatible API</p>
<div class="chips"><span class="chip">DeepSeek V4.1 Flash 1214</span><span class="chip">llama.cpp</span><span class="chip">Lend your GPU, earn priority</span></div>
</div></body></html>`;

async function launch() {
  for (const channel of ['msedge', 'chrome']) {
    try {
      return await chromium.launch({ channel, headless: true });
    } catch {
      /* try the next one */
    }
  }
  throw new Error('needs Microsoft Edge or Google Chrome');
}

const br = await launch();
const shot = async (html, w, h, file) => {
  const page = await br.newPage({ viewport: { width: w, height: h }, deviceScaleFactor: 1 });
  await page.setContent(html, { waitUntil: 'load' });
  await page.evaluate(() => document.fonts.ready);
  writeFileSync(join(OUT, file), await page.screenshot({ type: 'png', omitBackground: true }));
  await page.close();
};
const svgPage = (svg, size) => `<!doctype html><html><body style="margin:0;background:transparent">${svg.replace('<svg ', `<svg width="${size}" height="${size}" `)}</body></html>`;

writeFileSync(join(OUT, 'favicon.svg'), `${mark()}\n`);
await shot(svgPage(mark(), 192), 192, 192, 'icon-192.png');
await shot(svgPage(mark(), 512), 512, 512, 'icon-512.png');
await shot(svgPage(maskable, 512), 512, 512, 'icon-maskable-512.png');
await shot(svgPage(mark(false), 180), 180, 180, 'apple-touch-icon.png');
await shot(OG, 1200, 630, 'og.png');
await br.close();
console.log('brand assets written to', OUT);
