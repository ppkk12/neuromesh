/**
 * The launcher's local dashboard (Apple soft-light, same palette as the web UI; dark when the OS is). One self-contained
 * page: no external requests, polls /ui/api/state. The per-run key is filled in at serve time.
 * Japanese / English: follows navigator.languages on first open, JA / EN toggle in the header (localStorage nm.lang).
 * The launcher's own status texts are Japanese; the page maps them to English (SRV_EN) when English is on.
 * (Plain JS inside: no template literals, so this file can stay one String.raw literal.)
 */
const PAGE = String.raw`<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="nm-key" content="__KEY__">
<meta name="color-scheme" content="light dark">
<title>NeuroMesh Launcher</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Cdefs%3E%3ClinearGradient id='nmb' x1='0' y1='0' x2='1' y2='1'%3E%3Cstop offset='0' stop-color='%231E1B4B'/%3E%3Cstop offset='1' stop-color='%230B1026'/%3E%3C/linearGradient%3E%3ClinearGradient id='nmc' x1='0' y1='0' x2='1' y2='1'%3E%3Cstop offset='0' stop-color='%2322D3EE'/%3E%3Cstop offset='.55' stop-color='%238B5CF6'/%3E%3Cstop offset='1' stop-color='%23F472B6'/%3E%3C/linearGradient%3E%3C/defs%3E%3Crect width='32' height='32' rx='8' fill='url%28%23nmb%29'/%3E%3Cpath d='M16 6.4 L24.31 11.2 L24.31 20.8 L16 25.6 L7.69 20.8 L7.69 11.2Z' fill='none' stroke='%23A5B4FC' stroke-opacity='.35' stroke-width='1'/%3E%3Cpath d='M16 16L16 6.4M16 16L24.31 11.2M16 16L24.31 20.8M16 16L16 25.6M16 16L7.69 20.8M16 16L7.69 11.2' stroke='url%28%23nmc%29' stroke-width='1.3' stroke-linecap='round'/%3E%3Cg fill='%23E0E7FF'%3E%3Ccircle cx='16' cy='6.4' r='2'/%3E%3Ccircle cx='24.31' cy='11.2' r='2'/%3E%3Ccircle cx='24.31' cy='20.8' r='2'/%3E%3Ccircle cx='16' cy='25.6' r='2'/%3E%3Ccircle cx='7.69' cy='20.8' r='2'/%3E%3Ccircle cx='7.69' cy='11.2' r='2'/%3E%3C/g%3E%3Ccircle cx='16' cy='16' r='6.2' fill='url%28%23nmc%29' opacity='.28'/%3E%3Ccircle cx='16' cy='16' r='4.3' fill='url%28%23nmc%29'/%3E%3Ccircle cx='16' cy='16' r='1.6' fill='%23fff'/%3E%3C/svg%3E">
<style>
:root { --bg:#f5f5f7; --card:#fff; --line:rgba(0,0,0,.08); --text:#1d1d1f; --text-2:#6e6e73; --text-3:#86868b; --accent:#007aff; --accent-soft:rgba(0,122,255,.1); --live:#34c759; --warn:#ff9500; --error:#ff3b30; --fill:rgba(118,118,128,.12); --fill-2:rgba(118,118,128,.08); --shadow:0 4px 16px rgba(0,0,0,.06),0 1px 3px rgba(0,0,0,.05); --font:-apple-system,BlinkMacSystemFont,'SF Pro Text','Hiragino Sans','Segoe UI',sans-serif; --mono:ui-monospace,'SF Mono',Menlo,Consolas,monospace; --header:rgba(255,255,255,.85); --input:#fff; --switch-off:#e3e3e8; --seg-on:#fff; --ok:#1f7a37; --ng:#b3261e; --warn-fg:#8a5300; color-scheme:light; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#1c1c1e; --card:#2c2c2e; --line:rgba(255,255,255,.1); --text:#f5f5f7; --text-2:#aeaeb2; --text-3:#8e8e93; --accent:#0a84ff; --accent-soft:rgba(10,132,255,.18); --live:#30d158; --warn:#ff9f0a; --error:#ff453a; --fill:rgba(118,118,128,.24); --fill-2:rgba(118,118,128,.14); --shadow:0 4px 16px rgba(0,0,0,.35); --header:rgba(30,30,32,.82); --input:#1c1c1e; --switch-off:#3a3a3c; --seg-on:#636366; --ok:#5fe08a; --ng:#ff8a80; --warn-fg:#ffd28a; color-scheme:dark; }
}
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text); font:14px/1.5 var(--font); -webkit-font-smoothing:antialiased; }
button, input, select { font:inherit; color:inherit; }
[hidden] { display:none !important; }
header { position:sticky; top:0; z-index:5; display:flex; align-items:center; gap:12px; padding:12px 24px; background:var(--header); backdrop-filter:saturate(180%) blur(20px); -webkit-backdrop-filter:saturate(180%) blur(20px); border-bottom:1px solid var(--line); }
.logo { display:flex; align-items:center; gap:9px; font-weight:600; font-size:15px; }
.pill { display:inline-flex; align-items:center; gap:6px; padding:3px 10px; border-radius:999px; background:var(--fill-2); font-size:12px; color:var(--text-2); }
.dot { width:8px; height:8px; border-radius:50%; background:var(--text-3); }
.dot.live { background:var(--live); box-shadow:0 0 0 3px rgba(52,199,89,.18); }
.dot.warn { background:var(--warn); } .dot.err { background:var(--error); }
.spacer { flex:1; }
main { max-width:1040px; margin:0 auto; padding:24px; display:grid; gap:16px; grid-template-columns:repeat(2,minmax(0,1fr)); }
.card { background:var(--card); border-radius:16px; box-shadow:var(--shadow); padding:20px; min-width:0; }
.wide { grid-column:1 / -1; }
h2 { margin:0 0 4px; font-size:17px; letter-spacing:-.01em; }
h3 { margin:14px 0 6px; font-size:13px; color:var(--text-2); font-weight:600; }
.sub { margin:0 0 14px; color:var(--text-2); font-size:13px; }
.hero { display:grid; grid-template-columns:auto 1fr auto; gap:24px; align-items:center; }
.switch { position:relative; width:84px; height:50px; border-radius:999px; border:0; background:var(--switch-off); cursor:pointer; transition:background .2s; }
.switch::after { content:''; position:absolute; top:4px; left:4px; width:42px; height:42px; border-radius:50%; background:#fff; box-shadow:0 2px 6px rgba(0,0,0,.2); transition:transform .2s; }
.switch[aria-checked='true'] { background:var(--live); }
.switch[aria-checked='true']::after { transform:translateX(34px); }
.state { font-size:22px; font-weight:600; letter-spacing:-.01em; }
.detail { color:var(--text-2); }
.credit { text-align:right; }
.credit .v { font-size:30px; font-weight:600; font-variant-numeric:tabular-nums; letter-spacing:-.02em; }
.credit .l { color:var(--text-3); font-size:12px; }
.stats { display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin-top:16px; }
.stat { background:var(--fill-2); border-radius:12px; padding:10px 12px; }
.stat .v { font-size:18px; font-weight:600; font-variant-numeric:tabular-nums; }
.stat .l { font-size:12px; color:var(--text-3); }
.segment { display:grid; grid-template-columns:repeat(3,1fr); padding:2px; border-radius:9px; background:var(--fill); margin-bottom:12px; }
.seg { border:0; background:transparent; border-radius:7px; padding:6px 8px; font-size:13px; font-weight:500; cursor:pointer; }
.seg[aria-selected='true'] { background:var(--seg-on); box-shadow:0 1px 3px rgba(0,0,0,.1); }
.row { display:flex; align-items:center; gap:10px; flex-wrap:wrap; margin:8px 0; }
.row label { color:var(--text-2); }
input[type=number], input[type=time], input[type=text] { border:1px solid var(--line); border-radius:8px; padding:6px 9px; background:var(--input); min-width:0; }
input[type=number] { width:80px; }
.btn { border:0; border-radius:10px; padding:8px 14px; background:var(--fill); font-weight:500; cursor:pointer; }
.btn:hover { background:rgba(118,118,128,.18); }
.btn.primary { background:var(--accent); color:#fff; }
.btn.primary:hover { background:#0066d6; }
.btn:disabled { opacity:.5; cursor:default; }
.kv { display:grid; grid-template-columns:110px 1fr; gap:4px 12px; font-size:13px; }
.kv dt { color:var(--text-3); } .kv dd { margin:0; overflow-wrap:anywhere; }
.models { display:grid; gap:8px; }
.model { display:flex; gap:10px; align-items:flex-start; border:1px solid var(--line); border-radius:12px; padding:10px 12px; cursor:pointer; }
.model[aria-checked='true'] { border-color:var(--accent); background:var(--accent-soft); }
.model .n { font-weight:600; }
.model .s { font-size:12px; color:var(--text-2); }
.tag { display:inline-block; font-size:11px; border-radius:6px; padding:1px 6px; background:var(--fill); color:var(--text-2); margin-left:6px; }
.tag.ok { background:rgba(52,199,89,.15); color:var(--ok); } .tag.ng { background:rgba(255,59,48,.12); color:var(--ng); }
.bar { height:8px; border-radius:99px; background:var(--fill); overflow:hidden; margin:8px 0 4px; }
.bar i { display:block; height:100%; background:var(--accent); width:0; transition:width .4s; }
.note { font-size:13px; color:var(--text-2); margin:6px 0 0; }
.warnbox { background:rgba(255,149,0,.1); color:var(--warn-fg); border-radius:10px; padding:8px 12px; font-size:13px; margin-top:8px; }
.errbox { background:rgba(255,59,48,.08); color:var(--ng); border-radius:10px; padding:8px 12px; font-size:12px; white-space:pre-wrap; font-family:var(--mono); max-height:160px; overflow:auto; }
.code { display:flex; gap:8px; align-items:center; background:var(--fill-2); border-radius:10px; padding:8px 10px; font-family:var(--mono); font-size:12.5px; }
.code span { flex:1; overflow-wrap:anywhere; }
.qr { display:flex; gap:16px; align-items:center; }
.qr .box { width:168px; height:168px; border-radius:12px; background:#fff; border:1px solid var(--line); display:grid; place-items:center; overflow:hidden; }
.qr .box svg { width:100%; height:100%; }
.big { font-family:var(--mono); font-size:22px; letter-spacing:.08em; font-weight:600; }
.ok { color:var(--ok); } .ng { color:var(--ng); }
.lang { display:inline-flex; padding:2px; border:0; border-radius:7px; background:var(--fill); cursor:pointer; font-size:11px; font-weight:600; letter-spacing:.04em; }
.lang span { padding:2px 6px; border-radius:5px; color:var(--text-3); }
.lang span.on { background:var(--seg-on); color:var(--text); box-shadow:0 1px 2px rgba(0,0,0,.12); }
footer { max-width:1040px; margin:0 auto; padding:0 24px 32px; color:var(--text-3); font-size:12px; display:flex; gap:12px; align-items:center; }
.hwgrid { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1.3fr); gap:20px; }
@media (max-width:760px) { .hwgrid { grid-template-columns:1fr; } main { grid-template-columns:1fr; padding:14px; } .hero { grid-template-columns:auto 1fr; } .credit { grid-column:1 / -1; text-align:left; } .stats { grid-template-columns:repeat(2,1fr); } }
</style>
</head>
<body>
<header>
  <div class="logo"><svg viewBox="0 0 32 32" width="24" height="24" aria-hidden="true" style="flex:none"><defs><linearGradient id="nmlogob" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#1E1B4B"/><stop offset="1" stop-color="#0B1026"/></linearGradient><linearGradient id="nmlogoc" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#22D3EE"/><stop offset=".55" stop-color="#8B5CF6"/><stop offset="1" stop-color="#F472B6"/></linearGradient></defs><rect width="32" height="32" rx="8" fill="url(#nmlogob)"/><path d="M16 6.4 L24.31 11.2 L24.31 20.8 L16 25.6 L7.69 20.8 L7.69 11.2Z" fill="none" stroke="#A5B4FC" stroke-opacity=".35" stroke-width="1"/><path d="M16 16L16 6.4M16 16L24.31 11.2M16 16L24.31 20.8M16 16L16 25.6M16 16L7.69 20.8M16 16L7.69 11.2" stroke="url(#nmlogoc)" stroke-width="1.3" stroke-linecap="round"/><g fill="#E0E7FF"><circle cx="16" cy="6.4" r="2"/><circle cx="24.31" cy="11.2" r="2"/><circle cx="24.31" cy="20.8" r="2"/><circle cx="16" cy="25.6" r="2"/><circle cx="7.69" cy="20.8" r="2"/><circle cx="7.69" cy="11.2" r="2"/></g><circle cx="16" cy="16" r="6.2" fill="url(#nmlogoc)" opacity=".28"/><circle cx="16" cy="16" r="4.3" fill="url(#nmlogoc)"/><circle cx="16" cy="16" r="1.6" fill="#fff"/></svg><span data-i18n="title">NeuroMesh ランチャー</span></div>
  <span class="pill" id="model-pill">DeepSeek V4.1 Flash Uncensored</span>
  <span class="spacer"></span>
  <span class="pill"><span class="dot" id="pool-dot"></span><span id="pool-text" data-i18n="pool.connecting">プールに接続中…</span></span>
  <button class="lang" id="lang" type="button" data-i18n-aria="lang.toggle"><span data-l="ja">JA</span><span data-l="en">EN</span></button>
</header>
<main>
  <section class="card wide" aria-labelledby="lend-h">
    <div class="hero">
      <button class="switch" id="lend-switch" role="switch" aria-checked="false" aria-label="貸出 ON / OFF" data-i18n-aria="lend.aria"></button>
      <div>
        <div class="state" id="lend-state" data-i18n="st.preparing">準備中</div>
        <div class="detail" id="lend-detail"></div>
      </div>
      <div class="credit"><div class="v" id="credit">—</div><div class="l" id="credit-tier" data-i18n="credit">クレジット</div></div>
    </div>
    <div class="stats">
      <div class="stat"><div class="v" id="st-jobs">0</div><div class="l" data-i18n="stat.jobs">処理したジョブ</div></div>
      <div class="stat"><div class="v" id="st-tokens">0</div><div class="l" data-i18n="stat.tokens">生成トークン</div></div>
      <div class="stat"><div class="v" id="st-tps">—</div><div class="l" data-i18n="stat.tps">直近の速度 (tok/s)</div></div>
      <div class="stat"><div class="v" id="st-pool">—</div><div class="l" data-i18n="stat.pool">プールの稼働 PC / 待ち</div></div>
    </div>
  </section>

  <section class="card" aria-labelledby="mode-h">
    <h2 id="mode-h" data-i18n="mode.h">稼働モード</h2>
    <p class="sub" data-i18n="mode.sub">いつこの PC を貸すかを選びます。</p>
    <div class="segment" role="tablist">
      <button class="seg" data-mode="smart" role="tab" data-i18n="mode.smart">スマートアイドル</button>
      <button class="seg" data-mode="schedule" role="tab" data-i18n="mode.schedule">スケジュール</button>
      <button class="seg" data-mode="manual" role="tab" data-i18n="mode.manual">手動</button>
    </div>
    <div id="mode-smart">
      <div class="row"><label for="idle-min" data-i18n="idle.a">無操作</label><input type="number" id="idle-min" min="1" max="240"><span data-i18n="idle.b">分で自動的に貸出、操作したら即停止</span></div>
      <div class="row"><input type="checkbox" id="fullscreen"><label for="fullscreen" data-i18n="fullscreen">全画面アプリ・ゲーム中は貸さない</label></div>
      <p class="note" id="idle-now"></p>
    </div>
    <div id="mode-schedule" hidden>
      <div class="row"><input type="time" id="sch-from"><span data-i18n="sch.a">〜</span><input type="time" id="sch-to"><span data-i18n="sch.b">の間だけ貸す</span></div>
    </div>
    <div id="mode-manual" hidden><p class="note" data-i18n="manual.note">上の大きなスイッチがオンの間はずっと貸します。</p></div>
    <div class="row"><input type="checkbox" id="free-mem"><label for="free-mem" data-i18n="freemem">停止中はモデルをメモリから降ろす（ゲーム用に VRAM を空ける）</label></div>
  </section>

  <section class="card" aria-labelledby="pair-h">
    <h2 id="pair-h" data-i18n="pair.h">アカウント連携</h2>
    <p class="sub" id="pair-sub">ブラウザでワンクリック承認すると、この PC の稼ぎがあなたのクレジットになります。</p>
    <div id="pair-box">
      <div class="row"><span class="big" id="pair-code">—</span><span class="pill" id="pair-status"></span></div>
      <div class="row"><button class="btn primary" id="pair-open" data-i18n="pair.open">ブラウザで承認する</button><button class="btn" id="pair-new" data-i18n="pair.new">新しいコード</button></div>
    </div>
    <p class="note ok" id="paired-ok" data-i18n="pair.ok" hidden>✓ ブラウザのアカウントと連携済みです。</p>
  </section>

  <section class="card wide" aria-labelledby="hw-h">
    <h2 id="hw-h" data-i18n="hw.h">この PC の診断とおすすめ</h2>
    <p class="sub" id="rec-summary" data-i18n="hw.checking">ハードウェアを調べています…</p>
    <div class="hwgrid">
      <dl class="kv" id="hw-kv"></dl>
      <div>
        <div class="models" id="models" role="radiogroup" aria-label="モデル" data-i18n-aria="models"></div>
        <div id="rec-notes"></div>
        <div class="row" style="margin-top:12px"><button class="btn primary" id="setup">このモデルで始める（自動ダウンロード）</button><span class="note" id="llama-cpp"></span></div>
        <div id="dl" hidden>
          <div class="bar"><i id="dl-bar"></i></div>
          <div class="row" style="justify-content:space-between"><span class="note" id="dl-text"></span>
            <span class="row" style="margin:0"><label for="bw" data-i18n="bw">上限</label><input type="number" id="bw" min="0" max="10000" step="1"><span class="note" data-i18n="bw.unit">MB/s（0 = 無制限）</span><button class="btn" id="dl-toggle" data-i18n="dl.pause">一時停止</button></span></div>
        </div>
        <div class="warnbox" id="setup-err" hidden></div>
      </div>
    </div>
    <details style="margin-top:14px"><summary data-i18n="adv">詳細設定（既存の llama-server・LAN 内 RPC 合体）</summary>
      <div class="row"><label for="llama-url" data-i18n="adv.llama">既存の llama-server</label><input type="text" id="llama-url" placeholder="http://127.0.0.1:8080" style="flex:1"></div>
      <div class="row"><label for="rpc-peers" data-i18n="adv.rpc">RPC ピア</label><input type="text" id="rpc-peers" placeholder="192.168.1.20:50052, 192.168.1.21:50052" style="flex:1"></div>
      <p class="note" data-i18n-html="adv.note">RPC 合体: 他の PC で <code>neuromesh-worker rpc</code> を起動し、表示されたアドレスを入れます。RPC には認証がないので信頼できる LAN の中だけで使ってください。</p>
      <div class="row"><button class="btn" id="adv-save" data-i18n="save">保存</button></div>
    </details>
    <div id="llama-err" hidden><h3 data-i18n="llama.err">llama-server のエラー</h3><div class="errbox" id="llama-err-text"></div></div>
  </section>

  <section class="card" aria-labelledby="qr-h">
    <h2 id="qr-h" data-i18n="qr.h">スマホ同期</h2>
    <p class="sub" data-i18n="qr.sub">スマホで読み取ると、同じクレジットでベッドから優先キューを使えます。</p>
    <div class="qr"><div class="box" id="qr-box"><button class="btn" id="qr-make" data-i18n="qr.make">QR を表示</button></div>
      <div><div class="big" id="qr-code"></div><p class="note" id="qr-exp"></p></div></div>
  </section>

  <section class="card" aria-labelledby="int-h">
    <h2 id="int-h" data-i18n="int.h">ワンクリック連携</h2>
    <h3 data-i18n="int.chat">ブラウザでチャット</h3>
    <div class="row"><button class="btn primary" id="open-chat" data-i18n="int.open">チャットを開く（クレジット連携済み）</button></div>
    <h3 data-i18n="int.st">SillyTavern に繋ぐ</h3>
    <div class="code"><span id="st-url"></span><button class="btn" data-copy="st-url" data-i18n="copy">コピー</button></div>
    <p class="note" data-i18n-html="int.stNote">API: Chat Completion → Custom (OpenAI-compatible)、Model: <code>deepseek-v4.1-flash-uncensored</code></p>
    <div class="row"><button class="btn" id="test" data-i18n="int.test">接続テスト</button><span class="note" id="test-out"></span></div>
    <h3 data-i18n="int.cc">Claude Code に繋ぐ</h3>
    <div class="code"><span id="cc-cmd"></span><button class="btn" data-copy="cc-cmd" data-i18n="copy">コピー</button></div>
  </section>
</main>
<footer><span id="ver"></span><span class="spacer"></span><button class="btn" id="quit" data-i18n="quit">ランチャーを終了</button></footer>
<script>
(function () {
  var KEY = document.querySelector('meta[name=nm-key]').content;
  var S = null;
  var $ = function (id) { return document.getElementById(id); };
  var D = {
    ja: {
      'title': 'NeuroMesh ランチャー', 'pool.connecting': 'プールに接続中…', 'lang.toggle': 'English に切り替え', 'lend.aria': '貸出 ON / OFF',
      'st.preparing': '準備中', 'credit': 'クレジット', 'stat.jobs': '処理したジョブ', 'stat.tokens': '生成トークン', 'stat.tps': '直近の速度 (tok/s)', 'stat.pool': 'プールの稼働 PC / 待ち',
      'mode.h': '稼働モード', 'mode.sub': 'いつこの PC を貸すかを選びます。', 'mode.smart': 'スマートアイドル', 'mode.schedule': 'スケジュール', 'mode.manual': '手動',
      'idle.a': '無操作', 'idle.b': '分で自動的に貸出、操作したら即停止', 'fullscreen': '全画面アプリ・ゲーム中は貸さない', 'sch.a': '〜', 'sch.b': 'の間だけ貸す',
      'manual.note': '上の大きなスイッチがオンの間はずっと貸します。', 'freemem': '停止中はモデルをメモリから降ろす（ゲーム用に VRAM を空ける）',
      'pair.h': 'アカウント連携', 'pair.open': 'ブラウザで承認する', 'pair.new': '新しいコード', 'pair.ok': '✓ ブラウザのアカウントと連携済みです。',
      'pair.subOk': 'この PC の稼ぎはあなたのクレジットに入ります。', 'pair.sub': 'ブラウザでワンクリック承認すると、この PC の稼ぎがあなたのクレジットになります（トークンのコピペは不要）。',
      'pair.pending': '承認待ち', 'pair.approved': '承認済み', 'pair.expired': '期限切れ', 'pair.error': 'エラー',
      'hw.h': 'この PC の診断とおすすめ', 'hw.checking': 'ハードウェアを調べています…', 'models': 'モデル', 'bw': '上限', 'bw.unit': 'MB/s（0 = 無制限）',
      'dl.pause': '一時停止', 'dl.resume': '再開', 'dl.done': '完了', 'dl.paused': '一時停止中 · ', 'dl.error': 'エラー · ', 'dl.model': 'モデル',
      'adv': '詳細設定（既存の llama-server・LAN 内 RPC 合体）', 'adv.llama': '既存の llama-server', 'adv.rpc': 'RPC ピア',
      'adv.note': 'RPC 合体: 他の PC で <code>neuromesh-worker rpc</code> を起動し、表示されたアドレスを入れます。RPC には認証がないので信頼できる LAN の中だけで使ってください。',
      'save': '保存', 'llama.err': 'llama-server のエラー', 'qr.h': 'スマホ同期', 'qr.sub': 'スマホで読み取ると、同じクレジットでベッドから優先キューを使えます。', 'qr.make': 'QR を表示',
      'qr.exp': '5 分間・1 回だけ有効です。スマホのカメラで読み取ってください。',
      'int.h': 'ワンクリック連携', 'int.chat': 'ブラウザでチャット', 'int.open': 'チャットを開く（クレジット連携済み）', 'int.st': 'SillyTavern に繋ぐ',
      'int.stNote': 'API: Chat Completion → Custom (OpenAI-compatible)、Model: <code>deepseek-v4.1-flash-uncensored</code>', 'int.test': '接続テスト', 'int.cc': 'Claude Code に繋ぐ',
      'copy': 'コピー', 'copied': 'コピー済み', 'quit': 'ランチャーを終了', 'quit.confirm': 'ランチャーを終了しますか？（貸出も API ブリッジも止まります）',
      'state.off': 'オフ', 'state.waiting': '待機中', 'state.loading': '読み込み中', 'state.on': '貸出中', 'state.error': 'エラー',
      'useOnly': '使う専用モード', 'setupWait': 'セットアップ待ち', 'useOnly.detail': 'この PC はモデルを載せるには小さめです。下の「ワンクリック連携」からプールを使えます。',
      'tier.priority': ' · 優先キュー', 'tier.free': ' · 無料レーン', 'pool.down': 'プールに接続できません', 'pool.lending': '貸出中 · ', 'pool.busy': '処理中', 'pool.idle': '待機', 'pool.ok': 'プール接続 OK',
      'launcher.down': 'ランチャーが停止しています', 'idle.na': 'この環境では無操作時間を取得できません（スケジュール / 手動をおすすめします）',
      'idle.now': '現在の無操作時間: {m} 分 {s} 秒', 'idle.fs': ' · 全画面アプリを検出中', 'none': 'なし', 'threads': ' スレッド',
      'hw.disk': '空きディスク', 'hw.backend': 'バックエンド', 'hw.usable': '使えるメモリ',
      'm.best': 'Abiray IQ2_XXS（最高品質）', 'm.light': 'huihui UD-IQ1_S（軽量）', 'tag.ready': 'ダウンロード済み', 'tag.memOk': 'メモリ OK', 'tag.memRpc': 'メモリ不足（RPC で可）', 'tag.memNg': 'メモリ不足',
      'tag.diskOk': 'ディスク OK', 'tag.diskNg': 'ディスク不足', 'm.sub': '{repo} · ダウンロード {dl} GB · メモリに載る部分 {mem} GB',
      'llama.ok': 'llama.cpp {tag}（{backend}）導入済み', 'llama.auto': 'llama.cpp は自動で取得します',
      'setup.anyway': 'それでもダウンロードする', 'setup.go': 'このモデルで始める（自動ダウンロード）',
      'eta.s': '残り約 {n} 秒', 'eta.m': '残り約 {n} 分', 'eta.h': '残り約 {n} 時間', 'testing': 'テスト中…',
      'test.ok': '✓ 接続 OK（{model}・プールの稼働 PC {n} 台）', 'test.local': 'ローカル API に問題があります', 'test.pool': 'プールに接続できません'
    },
    en: {
      'title': 'NeuroMesh Launcher', 'pool.connecting': 'Connecting to the pool…', 'lang.toggle': '日本語に切り替え', 'lend.aria': 'Lending on / off',
      'st.preparing': 'Starting', 'credit': 'Credits', 'stat.jobs': 'Jobs served', 'stat.tokens': 'Tokens generated', 'stat.tps': 'Recent speed (tok/s)', 'stat.pool': 'Pool PCs / queued',
      'mode.h': 'When to lend', 'mode.sub': 'Choose when this PC serves the pool.', 'mode.smart': 'Smart idle', 'mode.schedule': 'Schedule', 'mode.manual': 'Manual',
      'idle.a': 'Lend after', 'idle.b': 'idle minutes; stop the moment you touch the PC', 'fullscreen': 'Don\'t lend while a full-screen app or game is running', 'sch.a': 'to', 'sch.b': 'only',
      'manual.note': 'Lends whenever the big switch above is on.', 'freemem': 'Unload the model while paused (frees VRAM for games)',
      'pair.h': 'Account', 'pair.open': 'Approve in browser', 'pair.new': 'New code', 'pair.ok': '✓ Linked to your browser account.',
      'pair.subOk': 'What this PC earns goes to your credits.', 'pair.sub': 'Approve once in the browser and this PC earns credits for you. No token to copy.',
      'pair.pending': 'Waiting for approval', 'pair.approved': 'Approved', 'pair.expired': 'Expired', 'pair.error': 'Error',
      'hw.h': 'This PC & recommendation', 'hw.checking': 'Checking your hardware…', 'models': 'Model', 'bw': 'Limit', 'bw.unit': 'MB/s (0 = unlimited)',
      'dl.pause': 'Pause', 'dl.resume': 'Resume', 'dl.done': 'Done', 'dl.paused': 'Paused · ', 'dl.error': 'Error · ', 'dl.model': 'Model',
      'adv': 'Advanced (existing llama-server, LAN RPC split)', 'adv.llama': 'Existing llama-server', 'adv.rpc': 'RPC peers',
      'adv.note': 'RPC split: run <code>neuromesh-worker rpc</code> on the other PCs and paste the addresses they print. llama.cpp RPC has no auth, so only use it on a LAN you trust.',
      'save': 'Save', 'llama.err': 'llama-server error', 'qr.h': 'Phone sync', 'qr.sub': 'Scan with your phone to use the same credits (and the priority queue) from bed.', 'qr.make': 'Show QR',
      'qr.exp': 'Single use, valid for 5 minutes. Scan it with your phone camera.',
      'int.h': 'One-click integrations', 'int.chat': 'Chat in the browser', 'int.open': 'Open chat (credits linked)', 'int.st': 'Connect SillyTavern',
      'int.stNote': 'API: Chat Completion → Custom (OpenAI-compatible), Model: <code>deepseek-v4.1-flash-uncensored</code>', 'int.test': 'Test connection', 'int.cc': 'Connect Claude Code',
      'copy': 'Copy', 'copied': 'Copied', 'quit': 'Quit launcher', 'quit.confirm': 'Quit the launcher? Lending and the local API bridge both stop.',
      'state.off': 'Off', 'state.waiting': 'Waiting', 'state.loading': 'Loading', 'state.on': 'Lending', 'state.error': 'Error',
      'useOnly': 'Use-only mode', 'setupWait': 'Needs setup', 'useOnly.detail': 'This PC is a bit small to host the model. You can still use the pool via the integrations below.',
      'tier.priority': ' · priority queue', 'tier.free': ' · free lane', 'pool.down': 'Can\'t reach the pool', 'pool.lending': 'Lending · ', 'pool.busy': 'busy', 'pool.idle': 'idle', 'pool.ok': 'Pool connected',
      'launcher.down': 'The launcher has stopped', 'idle.na': 'Idle time isn\'t available here (use Schedule or Manual)',
      'idle.now': 'Idle for {m} min {s} s', 'idle.fs': ' · full-screen app detected', 'none': 'none', 'threads': ' threads',
      'hw.disk': 'Free disk', 'hw.backend': 'Backend', 'hw.usable': 'Usable memory',
      'm.best': 'Abiray IQ2_XXS (best quality)', 'm.light': 'huihui UD-IQ1_S (lighter)', 'tag.ready': 'Downloaded', 'tag.memOk': 'Fits memory', 'tag.memRpc': 'Too big (OK over RPC)', 'tag.memNg': 'Too big',
      'tag.diskOk': 'Disk OK', 'tag.diskNg': 'Not enough disk', 'm.sub': '{repo} · {dl} GB download · {mem} GB in memory',
      'llama.ok': 'llama.cpp {tag} ({backend}) installed', 'llama.auto': 'llama.cpp is downloaded automatically',
      'setup.anyway': 'Download anyway', 'setup.go': 'Start with this model (auto download)',
      'eta.s': '~{n} s left', 'eta.m': '~{n} min left', 'eta.h': '~{n} h left', 'testing': 'Testing…',
      'test.ok': '✓ Connected ({model} · {n} PCs in the pool)', 'test.local': 'Problem with the local API', 'test.pool': 'Can\'t reach the pool'
    }
  };
  // the launcher's own status texts (cli/policy.ts, cli/recommend.ts, cli/launcher.ts) are Japanese: English versions
  var SRV_EN = [
    [/^準備中$/, 'Starting'],
    [/^貸出スイッチがオフです$/, 'The lending switch is off'],
    [/^手動でオンにしています$/, 'Switched on manually'],
    [/^スケジュール中（(.+)〜(.+)）$/, 'Within schedule ($1–$2)'],
    [/^スケジュール外（次は (.+) から）$/, 'Outside schedule (next at $1)'],
    [/^全画面アプリ・ゲームを検出したので一時停止中$/, 'Paused: full-screen app or game detected'],
    [/^この環境では無操作時間を取得できません。スケジュールか手動を使ってください$/, 'Idle time isn\'t available here. Use Schedule or Manual'],
    [/^無操作 (\d+) 分のため貸出中$/, 'Lending: idle for $1 min'],
    [/^PC を使用中（あと (\d+) 分操作がなければ貸出）$/, 'PC in use (lends after $1 more idle min)'],
    [/^設定を変更したので再起動します$/, 'Restarting to apply new settings'],
    [/^llama-server でモデルを読み込み中（大きいモデルは数分かかります）$/, 'Loading the model in llama-server (large models take a few minutes)'],
    [/^llama-server を起動できませんでした（1 分後に再試行）$/, 'Couldn\'t start llama-server (retrying in 1 min)'],
    [/^終了$/, 'Quit'],
    [/^モデルが選ばれていません$/, 'No model selected'],
    [/^llama\.cpp がまだありません（「このモデルで始める」で自動取得）$/, 'llama.cpp isn\'t installed yet ("Start with this model" fetches it)'],
    [/^モデルをダウンロードしてください$/, 'Download the model first'],
    [/^この PC 1 台で ?最高品質の ?モデルを動かせます。$/, 'This PC can run the best-quality model on its own.'],
    [/^この PC 1 台で ?軽量版の ?モデルを動かせます。$/, 'This PC can run the lighter model on its own.'],
    [/^この PC だけではメモリが足りません（使える (\d+) GB \/ 必要 約 (\d+) GB）。LAN 内の PC と合体させるか、使う専用モードで使えます。$/, 'Not enough memory on this PC alone ($1 GB usable / ~$2 GB needed). Combine it with other PCs on your LAN, or use the pool in use-only mode.'],
    [/^この PC はモデルを載せるにはメモリが小さめです（使える (\d+) GB）。使う専用モードで快適に使えます。$/, 'This PC has too little memory to host the model ($1 GB usable). Use-only mode works great.'],
    [/^空きディスクが足りません（必要 約 (\d+) GB \/ 空き (\d+) GB）。容量を空けてからダウンロードしてください。$/, 'Not enough free disk (~$1 GB needed / $2 GB free). Free up space before downloading.'],
    [/^モデルの大半が RAM に載るため速度は控えめです（GPU メモリが多いほど速くなります）。$/, 'Most of the model sits in RAM, so expect modest speed (more VRAM = faster).'],
    [/^対応 GPU が見つからないため CPU で動かします。$/, 'No supported GPU found, so it runs on the CPU.'],
    [/^同じくらいの PC があと (\d+) 台あれば、LAN 内 RPC 合体モードで動かせます（他の PC で「neuromesh-worker rpc」を実行）。$/, 'With $1 more PCs like this one you can run it as a LAN RPC split (run "neuromesh-worker rpc" on the others).'],
    [/^llama\.cpp の RPC には認証がありません。信頼できる LAN の中だけで使ってください。$/, 'llama.cpp RPC has no authentication. Only use it on a LAN you trust.'],
    [/^チャット・SillyTavern・Claude Code からプールを使う「使う専用（API ブリッジ）モード」がおすすめです。$/, 'We recommend use-only (API bridge) mode: use the pool from chat, SillyTavern or Claude Code.']
  ];
  var LANG = (function () {
    try { var v = localStorage.getItem('nm.lang'); if (v === 'ja' || v === 'en') return v; } catch (e) {}
    return (navigator.languages || [navigator.language]).some(function (l) { return /^ja\b/i.test(l); }) ? 'ja' : 'en';
  })();
  function T(k, vars) {
    var s = D[LANG][k]; if (s == null) s = D.ja[k]; if (s == null) s = k;
    if (vars) s = s.replace(/\{(\w+)\}/g, function (m, n) { return n in vars ? String(vars[n]) : m; });
    return s;
  }
  function srv(text) {
    if (LANG !== 'en' || !text) return text;
    for (var i = 0; i < SRV_EN.length; i++) if (SRV_EN[i][0].test(text)) return text.replace(SRV_EN[i][0], SRV_EN[i][1]);
    return text;
  }
  function applyLang() {
    document.documentElement.lang = LANG;
    document.title = T('title');
    var q = document.querySelectorAll('[data-i18n]');
    for (var i = 0; i < q.length; i++) q[i].textContent = T(q[i].dataset.i18n);
    q = document.querySelectorAll('[data-i18n-html]');
    for (i = 0; i < q.length; i++) q[i].innerHTML = T(q[i].dataset.i18nHtml);
    q = document.querySelectorAll('[data-i18n-aria]');
    for (i = 0; i < q.length; i++) q[i].setAttribute('aria-label', T(q[i].dataset.i18nAria));
    q = document.querySelectorAll('#lang [data-l]');
    for (i = 0; i < q.length; i++) q[i].className = q[i].dataset.l === LANG ? 'on' : '';
    render();
  }
  function api(path, body) {
    return fetch('/ui/api/' + path, { method: body === undefined ? 'GET' : 'POST', headers: { 'x-nm-ui': KEY, 'content-type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) })
      .then(function (r) { return r.json(); });
  }
  function setCfg(patch) { return api('config', patch).then(refresh); }
  function fmtBytes(b) { if (!b) return '0 GB'; return b >= 1e9 ? (b / 1e9).toFixed(1) + ' GB' : (b / 1e6).toFixed(0) + ' MB'; }
  function fmtEta(s) { if (s == null) return ''; if (s < 90) return T('eta.s', { n: s }); if (s < 5400) return T('eta.m', { n: Math.round(s / 60) }); return T('eta.h', { n: (s / 3600).toFixed(1) }); }
  var selected = null;

  function render() {
    var s = S; if (!s) return;
    var c = s.config;
    $('lend-switch').setAttribute('aria-checked', String(c.enabled));
    var notReady = c.enabled && !s.readiness.ok && s.lend.state !== 'on' && s.lend.state !== 'loading';
    var useOnly0 = notReady && s.rec && s.rec.plan === 'use' && !c.llamaUrl;
    $('lend-state').textContent = notReady ? (useOnly0 ? T('useOnly') : T('setupWait')) : (D[LANG]['state.' + s.lend.state] ? T('state.' + s.lend.state) : s.lend.state);
    $('lend-state').className = 'state ' + (s.lend.state === 'on' ? 'ok' : s.lend.state === 'error' ? 'ng' : '');
    $('lend-detail').textContent = useOnly0 ? T('useOnly.detail') : srv(s.lend.detail || s.decision.reason);
    $('credit').textContent = s.credit ? s.credit.balance.toFixed(2) : '—';
    $('credit-tier').textContent = s.credit ? T('credit') + ' · ' + s.credit.tierName + (s.credit.priority ? T('tier.priority') : T('tier.free')) : T('credit');
    var w = s.worker;
    $('st-jobs').textContent = w ? w.jobs : 0;
    $('st-tokens').textContent = w ? w.tokens.toLocaleString() : 0;
    $('st-tps').textContent = w && w.lastTps ? w.lastTps.toFixed(1) : '—';
    $('st-pool').textContent = s.pool ? s.pool.workers + ' / ' + (((s.pool.queue || {}).priority || 0) + ((s.pool.queue || {}).free || 0)) : '—';
    var up = s.pool !== null;
    $('pool-dot').className = 'dot ' + (s.lend.state === 'on' && w && w.connected ? 'live' : up ? '' : 'err');
    $('pool-text').textContent = !up ? T('pool.down') : s.lend.state === 'on' && w && w.connected ? T('pool.lending') + (w.active ? T('pool.busy') : T('pool.idle')) : T('pool.ok');
    // mode
    var segs = document.querySelectorAll('.seg');
    for (var i = 0; i < segs.length; i++) segs[i].setAttribute('aria-selected', String(segs[i].dataset.mode === c.mode));
    $('mode-smart').hidden = c.mode !== 'smart'; $('mode-schedule').hidden = c.mode !== 'schedule'; $('mode-manual').hidden = c.mode !== 'manual';
    if (document.activeElement !== $('idle-min')) $('idle-min').value = c.idleMinutes;
    $('fullscreen').checked = c.pauseOnFullscreen;
    $('free-mem').checked = c.freeMemoryOnPause;
    if (document.activeElement !== $('sch-from')) $('sch-from').value = c.schedule.from;
    if (document.activeElement !== $('sch-to')) $('sch-to').value = c.schedule.to;
    var a = s.activity;
    $('idle-now').textContent = a.idleSeconds == null ? T('idle.na') : T('idle.now', { m: Math.floor(a.idleSeconds / 60), s: Math.floor(a.idleSeconds % 60) }) + (a.fullscreen ? T('idle.fs') : '');
    // pairing
    var p = s.pairing;
    $('pair-box').hidden = s.paired && (!p || p.status === 'approved');
    $('paired-ok').hidden = !s.paired;
    $('pair-sub').textContent = s.paired ? T('pair.subOk') : T('pair.sub');
    $('pair-code').textContent = p ? p.code : '—';
    $('pair-status').textContent = !p ? '' : p.status === 'pending' ? T('pair.pending') : p.status === 'approved' ? T('pair.approved') : p.status === 'expired' ? T('pair.expired') : T('pair.error');
    // hardware
    var kv = $('hw-kv'); kv.textContent = '';
    if (s.hw) {
      var gpus = s.hw.gpus.length ? s.hw.gpus.map(function (g) { return g.name + (g.vramGiB ? ' (' + g.vramGiB + ' GB)' : ''); }).join(', ') : T('none');
      var rows = [['OS', ({ windows: 'Windows', mac: 'macOS', linux: 'Linux' })[s.hw.os] + ' ' + s.hw.arch], ['CPU', s.hw.cpu + ' · ' + s.hw.cores + T('threads')], ['GPU', gpus], ['RAM', s.hw.ramGiB + ' GB'], [T('hw.disk'), s.hw.diskFreeGiB + ' GB'], [T('hw.backend'), s.rec ? s.rec.backend.toUpperCase() : '—'], [T('hw.usable'), s.rec ? s.rec.usableGiB + ' GB' : '—']];
      rows.forEach(function (r) { var dt = document.createElement('dt'); dt.textContent = r[0]; var dd = document.createElement('dd'); dd.textContent = r[1]; kv.appendChild(dt); kv.appendChild(dd); });
    }
    $('rec-summary').textContent = s.rec ? srv(s.rec.summary) : T('hw.checking');
    var notes = $('rec-notes'); notes.textContent = '';
    (s.rec ? s.rec.notes : []).forEach(function (n) { var d = document.createElement('div'); d.className = 'warnbox'; d.textContent = srv(n); notes.appendChild(d); });
    if (selected === null) selected = c.modelId || (s.rec && s.rec.modelId) || (s.models[0] && s.models[0].id);
    var ml = $('models'); ml.textContent = '';
    s.models.forEach(function (m) {
      var fit = s.rec ? s.rec.models.filter(function (f) { return f.id === m.id; })[0] : null;
      var el = document.createElement('div'); el.className = 'model'; el.setAttribute('role', 'radio'); el.tabIndex = 0;
      el.setAttribute('aria-checked', String(selected === m.id));
      var box = document.createElement('div');
      var n = document.createElement('div'); n.className = 'n'; n.textContent = m.id === 'abiray-iq2xxs' ? T('m.best') : T('m.light');
      var tg = function (txt, cls) { var x = document.createElement('span'); x.className = 'tag ' + (cls || ''); x.textContent = txt; n.appendChild(x); };
      if (m.ready) tg(T('tag.ready'), 'ok');
      if (fit) { tg(fit.fitsMemory ? T('tag.memOk') : s.rec.plan === 'rpc' ? T('tag.memRpc') : T('tag.memNg'), fit.fitsMemory ? 'ok' : 'ng'); tg(fit.fitsDisk ? T('tag.diskOk') : T('tag.diskNg'), fit.fitsDisk ? 'ok' : 'ng'); }
      var sd = document.createElement('div'); sd.className = 's'; sd.textContent = T('m.sub', { repo: m.repo, dl: m.sizeGB, mem: m.backboneGB });
      box.appendChild(n); box.appendChild(sd); el.appendChild(box);
      el.onclick = function () { selected = m.id; render(); };
      ml.appendChild(el);
    });
    $('llama-cpp').textContent = s.llamaCpp ? T('llama.ok', { tag: s.llamaCpp.tag, backend: s.llamaCpp.backend }) : T('llama.auto');
    var d = s.download;
    $('dl').hidden = !d;
    if (d) {
      var pct = d.total ? Math.min(100, d.done / d.total * 100) : 0;
      $('dl-bar').style.width = pct.toFixed(1) + '%';
      var ph = d.phase === 'llama' ? 'llama.cpp' : T('dl.model');
      $('dl-text').textContent = (d.state === 'done' ? T('dl.done') : d.state === 'paused' ? T('dl.paused') : d.state === 'error' ? T('dl.error') : ph + ' · ') + fmtBytes(d.done) + ' / ' + fmtBytes(d.total) + ' (' + pct.toFixed(1) + '%)' + (d.state === 'running' && d.bps ? ' · ' + (d.bps / 1e6).toFixed(1) + ' MB/s · ' + fmtEta(d.etaSec) : '');
      $('dl-toggle').textContent = d.state === 'paused' || d.state === 'error' ? T('dl.resume') : T('dl.pause');
      $('dl-toggle').hidden = d.state === 'done';
    }
    if (document.activeElement !== $('bw')) $('bw').value = c.bandwidthMBps;
    $('setup').disabled = !!(d && d.state === 'running');
    var useOnly = s.rec && s.rec.plan === 'use';
    $('setup').className = useOnly ? 'btn' : 'btn primary';
    $('setup').textContent = useOnly ? T('setup.anyway') : T('setup.go');
    var err = (s.download && s.download.error) || '';
    $('setup-err').hidden = !err; $('setup-err').textContent = err;
    var le = s.llamaServer && s.llamaServer.error;
    $('llama-err').hidden = !le; $('llama-err-text').textContent = le || '';
    if (document.activeElement !== $('llama-url')) $('llama-url').value = c.llamaUrl;
    if (document.activeElement !== $('rpc-peers')) $('rpc-peers').value = c.rpcPeers.join(', ');
    // integrations
    $('st-url').textContent = s.apiBase;
    $('cc-cmd').textContent = s.hw && s.hw.os === 'windows'
      ? '$env:ANTHROPIC_BASE_URL="' + s.anthropicBase + '"; $env:ANTHROPIC_AUTH_TOKEN="neuromesh"; $env:ANTHROPIC_MODEL="deepseek-v4.1-flash-uncensored"; $env:ANTHROPIC_SMALL_FAST_MODEL="deepseek-v4.1-flash-uncensored"; claude'
      : 'ANTHROPIC_BASE_URL=' + s.anthropicBase + ' ANTHROPIC_AUTH_TOKEN=neuromesh ANTHROPIC_MODEL=deepseek-v4.1-flash-uncensored ANTHROPIC_SMALL_FAST_MODEL=deepseek-v4.1-flash-uncensored claude';
    $('ver').textContent = 'neuromesh-worker ' + s.version + ' · ' + s.server;
  }
  function refresh() { return api('state').then(function (s) { S = s; render(); }).catch(function () { $('pool-text').textContent = T('launcher.down'); $('pool-dot').className = 'dot err'; }); }

  $('lang').onclick = function () {
    LANG = LANG === 'ja' ? 'en' : 'ja';
    try { localStorage.setItem('nm.lang', LANG); } catch (e) {}
    applyLang();
  };
  $('lend-switch').onclick = function () { setCfg({ enabled: !S.config.enabled }); };
  var segs = document.querySelectorAll('.seg');
  for (var i = 0; i < segs.length; i++) segs[i].onclick = function (e) { setCfg({ mode: e.currentTarget.dataset.mode }); };
  $('idle-min').onchange = function () { setCfg({ idleMinutes: Number($('idle-min').value) }); };
  $('fullscreen').onchange = function () { setCfg({ pauseOnFullscreen: $('fullscreen').checked }); };
  $('free-mem').onchange = function () { setCfg({ freeMemoryOnPause: $('free-mem').checked }); };
  $('sch-from').onchange = $('sch-to').onchange = function () { setCfg({ schedule: { from: $('sch-from').value, to: $('sch-to').value } }); };
  $('bw').onchange = function () { setCfg({ bandwidthMBps: Number($('bw').value) || 0 }); };
  $('setup').onclick = function () { api('setup', { modelId: selected }).then(refresh); };
  $('dl-toggle').onclick = function () { var st = S.download && S.download.state; api(st === 'paused' || st === 'error' ? 'download/resume' : 'download/pause', {}).then(refresh); };
  $('adv-save').onclick = function () { setCfg({ llamaUrl: $('llama-url').value.trim(), rpcPeers: $('rpc-peers').value.split(',').map(function (x) { return x.trim(); }).filter(Boolean) }); };
  $('pair-open').onclick = function () {
    var p = S.pairing;
    if (p && p.status === 'pending') window.open(p.url, '_blank', 'noopener');
    else api('pair', {}).then(function (np) { window.open(np.url, '_blank', 'noopener'); refresh(); });
  };
  $('pair-new').onclick = function () { api('pair', {}).then(refresh); };
  $('qr-make').onclick = makeQr;
  function makeQr() {
    api('link', {}).then(function (j) {
      if (!j.qr) return;
      $('qr-box').innerHTML = j.qr;
      $('qr-code').textContent = j.code;
      $('qr-exp').textContent = T('qr.exp');
    });
  }
  $('open-chat').onclick = function () {
    var win = window.open('about:blank', '_blank');
    api('link', {}).then(function (j) { if (win) win.location.href = j.url; else window.location.href = j.url; });
  };
  $('test').onclick = function () {
    $('test-out').textContent = T('testing');
    api('test', {}).then(function (t) {
      $('test-out').className = 'note ' + (t.ok ? 'ok' : 'ng');
      $('test-out').textContent = t.ok ? T('test.ok', { model: t.model, n: t.workers }) : '✗ ' + (t.poolReachable ? T('test.local') : T('test.pool'));
    });
  };
  var copies = document.querySelectorAll('[data-copy]');
  for (var k = 0; k < copies.length; k++) copies[k].onclick = function (e) {
    var b = e.currentTarget; var txt = $(b.dataset.copy).textContent;
    navigator.clipboard.writeText(txt).then(function () { b.textContent = T('copied'); setTimeout(function () { b.textContent = T('copy'); }, 1500); });
  };
  $('quit').onclick = function () { if (confirm(T('quit.confirm'))) api('quit', {}); };
  applyLang();
  refresh();
  setInterval(refresh, 1500);
})();
</script>
</body>
</html>`;

export const dashboardHtml = (key: string): string => PAGE.replace('__KEY__', key);
