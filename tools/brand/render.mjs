// Renders the static brand assets in src/web/public from the logo SVG with a local Edge / Chrome (playwright-core):
//   favicon.svg, icon-192.png, icon-512.png, icon-maskable-512.png, apple-touch-icon.png (180), og.png (1200x630).
// Run: node tools/brand/render.mjs   (the outputs are committed; rerun only when the logo or tagline changes)
import { writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const OUT = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'src', 'web', 'public');

/** the mesh-core mark: dark navy tile, six nodes around a cyan -> violet -> pink core */
const mark = (id = 'a', rounded = true) => `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><defs><linearGradient id="${id}b" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#1E1B4B"/><stop offset="1" stop-color="#0B1026"/></linearGradient><linearGradient id="${id}c" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#22D3EE"/><stop offset=".55" stop-color="#8B5CF6"/><stop offset="1" stop-color="#F472B6"/></linearGradient></defs><rect width="32" height="32" rx="${rounded ? 8 : 0}" fill="url(#${id}b)"/><path d="M16 6.4 L24.31 11.2 L24.31 20.8 L16 25.6 L7.69 20.8 L7.69 11.2Z" fill="none" stroke="#A5B4FC" stroke-opacity=".35" stroke-width="1"/><path d="M16 16L16 6.4M16 16L24.31 11.2M16 16L24.31 20.8M16 16L16 25.6M16 16L7.69 20.8M16 16L7.69 11.2" stroke="url(#${id}c)" stroke-width="1.3" stroke-linecap="round"/><g fill="#E0E7FF"><circle cx="16" cy="6.4" r="2"/><circle cx="24.31" cy="11.2" r="2"/><circle cx="24.31" cy="20.8" r="2"/><circle cx="16" cy="25.6" r="2"/><circle cx="7.69" cy="20.8" r="2"/><circle cx="7.69" cy="11.2" r="2"/></g><circle cx="16" cy="16" r="6.2" fill="url(#${id}c)" opacity=".28"/><circle cx="16" cy="16" r="4.3" fill="url(#${id}c)"/><circle cx="16" cy="16" r="1.6" fill="#fff"/></svg>`;

/** maskable: full-bleed background, the mark scaled into the 80 % safe zone */
const maskable = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40"><defs><linearGradient id="mb" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#1E1B4B"/><stop offset="1" stop-color="#0B1026"/></linearGradient></defs><rect width="40" height="40" fill="url(#mb)"/><g transform="translate(4 4)">${mark('m', false).replace(/^<svg[^>]*>/, '').replace(/<\/svg>$/, '')}</g></svg>`;

const OG = `<!doctype html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box;margin:0}
body{width:1200px;height:630px;overflow:hidden;font-family:-apple-system,'SF Pro Display','Segoe UI Variable Display','Segoe UI','Hiragino Sans','Yu Gothic UI',sans-serif;color:#F5F5F7;
background:radial-gradient(900px 520px at 88% 12%,rgba(139,92,246,.35),transparent 60%),radial-gradient(700px 480px at 6% 100%,rgba(34,211,238,.22),transparent 60%),linear-gradient(135deg,#14123A 0%,#0B1026 55%,#080B1C 100%)}
.grid{position:absolute;inset:0;background-image:linear-gradient(rgba(165,180,252,.06) 1px,transparent 1px),linear-gradient(90deg,rgba(165,180,252,.06) 1px,transparent 1px);background-size:48px 48px;mask-image:linear-gradient(180deg,rgba(0,0,0,.9),transparent 85%)}
.wrap{position:relative;height:100%;padding:72px 80px;display:flex;flex-direction:column}
.brand{display:flex;align-items:center;gap:20px}
.brand svg{width:84px;height:84px;filter:drop-shadow(0 12px 32px rgba(139,92,246,.45))}
.name{font-size:44px;font-weight:700;letter-spacing:-.02em}
h1{margin-top:58px;font-size:70px;line-height:1.04;font-weight:800;letter-spacing:-.035em;max-width:900px}
h1 em{font-style:normal;background:linear-gradient(90deg,#22D3EE,#8B5CF6 55%,#F472B6);-webkit-background-clip:text;background-clip:text;color:transparent}
p{margin-top:22px;font-size:29px;color:#C7C9E8;letter-spacing:-.01em}
.chips{margin-top:auto;display:flex;gap:14px}
.chip{padding:10px 20px;border-radius:999px;background:rgba(255,255,255,.07);border:1px solid rgba(165,180,252,.22);font-size:22px;color:#E0E7FF}
.mesh{position:absolute;right:-40px;top:120px;width:520px;height:520px;opacity:.9}
</style></head><body><div class="grid"></div>
<svg class="mesh" viewBox="0 0 32 32"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#22D3EE"/><stop offset=".55" stop-color="#8B5CF6"/><stop offset="1" stop-color="#F472B6"/></linearGradient></defs><path d="M16 6.4 L24.31 11.2 L24.31 20.8 L16 25.6 L7.69 20.8 L7.69 11.2Z" fill="none" stroke="#A5B4FC" stroke-opacity=".22" stroke-width=".35"/><path d="M16 16L16 6.4M16 16L24.31 11.2M16 16L24.31 20.8M16 16L16 25.6M16 16L7.69 20.8M16 16L7.69 11.2" stroke="url(#g)" stroke-opacity=".55" stroke-width=".45" stroke-linecap="round"/><g fill="#E0E7FF" fill-opacity=".75"><circle cx="16" cy="6.4" r=".9"/><circle cx="24.31" cy="11.2" r=".9"/><circle cx="24.31" cy="20.8" r=".9"/><circle cx="16" cy="25.6" r=".9"/><circle cx="7.69" cy="20.8" r=".9"/><circle cx="7.69" cy="11.2" r=".9"/></g><circle cx="16" cy="16" r="4.6" fill="url(#g)" opacity=".18"/><circle cx="16" cy="16" r="2.6" fill="url(#g)" opacity=".85"/></svg>
<div class="wrap">
<div class="brand">${mark('o')}<span class="name">NeuroMesh</span></div>
<h1>Run a <em>748B</em> DeepSeek on pooled volunteer GPUs</h1>
<p>Free chat · no sign-up · OpenAI &amp; Anthropic-compatible API</p>
<div class="chips"><span class="chip">DeepSeek V4.1 Flash</span><span class="chip">llama.cpp</span><span class="chip">Lend your GPU, earn priority</span></div>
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
await shot(svgPage(mark('t', false), 180), 180, 180, 'apple-touch-icon.png');
await shot(OG, 1200, 630, 'og.png');
await br.close();
console.log('brand assets written to', OUT);
