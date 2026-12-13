/**
 * The launcher's local dashboard (Apple soft-light, same palette as the web UI). One self-contained page: no external
 * requests, polls /ui/api/state. The per-run key is filled in at serve time.
 * (Plain JS inside: no template literals, so this file can stay one String.raw literal.)
 */
const PAGE = String.raw`<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="nm-key" content="__KEY__">
<title>NeuroMesh ランチャー</title>
<style>
:root { --bg:#f5f5f7; --card:#fff; --line:rgba(0,0,0,.08); --text:#1d1d1f; --text-2:#6e6e73; --text-3:#86868b; --accent:#007aff; --accent-soft:rgba(0,122,255,.1); --live:#34c759; --warn:#ff9500; --error:#ff3b30; --fill:rgba(118,118,128,.12); --fill-2:rgba(118,118,128,.08); --shadow:0 4px 16px rgba(0,0,0,.06),0 1px 3px rgba(0,0,0,.05); --font:-apple-system,BlinkMacSystemFont,'SF Pro Text','Hiragino Sans','Segoe UI',sans-serif; --mono:ui-monospace,'SF Mono',Menlo,Consolas,monospace; color-scheme:light; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text); font:14px/1.5 var(--font); -webkit-font-smoothing:antialiased; }
button, input, select { font:inherit; color:inherit; }
[hidden] { display:none !important; }
header { position:sticky; top:0; z-index:5; display:flex; align-items:center; gap:12px; padding:12px 24px; background:rgba(255,255,255,.85); backdrop-filter:saturate(180%) blur(20px); -webkit-backdrop-filter:saturate(180%) blur(20px); border-bottom:1px solid var(--line); }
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
.switch { position:relative; width:84px; height:50px; border-radius:999px; border:0; background:#e3e3e8; cursor:pointer; transition:background .2s; }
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
.seg[aria-selected='true'] { background:var(--card); box-shadow:0 1px 3px rgba(0,0,0,.1); }
.row { display:flex; align-items:center; gap:10px; flex-wrap:wrap; margin:8px 0; }
.row label { color:var(--text-2); }
input[type=number], input[type=time], input[type=text] { border:1px solid var(--line); border-radius:8px; padding:6px 9px; background:#fff; min-width:0; }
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
.tag.ok { background:rgba(52,199,89,.15); color:#1f7a37; } .tag.ng { background:rgba(255,59,48,.12); color:#b3261e; }
.bar { height:8px; border-radius:99px; background:var(--fill); overflow:hidden; margin:8px 0 4px; }
.bar i { display:block; height:100%; background:var(--accent); width:0; transition:width .4s; }
.note { font-size:13px; color:var(--text-2); margin:6px 0 0; }
.warnbox { background:rgba(255,149,0,.1); color:#8a5300; border-radius:10px; padding:8px 12px; font-size:13px; margin-top:8px; }
.errbox { background:rgba(255,59,48,.08); color:#b3261e; border-radius:10px; padding:8px 12px; font-size:12px; white-space:pre-wrap; font-family:var(--mono); max-height:160px; overflow:auto; }
.code { display:flex; gap:8px; align-items:center; background:var(--fill-2); border-radius:10px; padding:8px 10px; font-family:var(--mono); font-size:12.5px; }
.code span { flex:1; overflow-wrap:anywhere; }
.qr { display:flex; gap:16px; align-items:center; }
.qr .box { width:168px; height:168px; border-radius:12px; background:#fff; border:1px solid var(--line); display:grid; place-items:center; overflow:hidden; }
.qr .box svg { width:100%; height:100%; }
.big { font-family:var(--mono); font-size:22px; letter-spacing:.08em; font-weight:600; }
.ok { color:#1f7a37; } .ng { color:#b3261e; }
footer { max-width:1040px; margin:0 auto; padding:0 24px 32px; color:var(--text-3); font-size:12px; display:flex; gap:12px; align-items:center; }
.hwgrid { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1.3fr); gap:20px; }
@media (max-width:760px) { .hwgrid { grid-template-columns:1fr; } main { grid-template-columns:1fr; padding:14px; } .hero { grid-template-columns:auto 1fr; } .credit { grid-column:1 / -1; text-align:left; } .stats { grid-template-columns:repeat(2,1fr); } }
</style>
</head>
<body>
<header>
  <div class="logo"><svg width="24" height="24" viewBox="0 0 24 24" aria-hidden="true"><circle cx="6" cy="7" r="3" fill="#007aff"/><circle cx="18" cy="7" r="3" fill="#34c759"/><circle cx="12" cy="18" r="3" fill="#ff9500"/><path d="M6 7L18 7M6 7L12 18M18 7L12 18" stroke="#1d1d1f" stroke-opacity=".25" stroke-width="1.5"/></svg>NeuroMesh ランチャー</div>
  <span class="pill" id="model-pill">DeepSeek V4.1 Flash Uncensored</span>
  <span class="spacer"></span>
  <span class="pill"><span class="dot" id="pool-dot"></span><span id="pool-text">プールに接続中…</span></span>
</header>
<main>
  <section class="card wide" aria-labelledby="lend-h">
    <div class="hero">
      <button class="switch" id="lend-switch" role="switch" aria-checked="false" aria-label="貸出 ON / OFF"></button>
      <div>
        <div class="state" id="lend-state">準備中</div>
        <div class="detail" id="lend-detail"></div>
      </div>
      <div class="credit"><div class="v" id="credit">—</div><div class="l" id="credit-tier">クレジット</div></div>
    </div>
    <div class="stats">
      <div class="stat"><div class="v" id="st-jobs">0</div><div class="l">処理したジョブ</div></div>
      <div class="stat"><div class="v" id="st-tokens">0</div><div class="l">生成トークン</div></div>
      <div class="stat"><div class="v" id="st-tps">—</div><div class="l">直近の速度 (tok/s)</div></div>
      <div class="stat"><div class="v" id="st-pool">—</div><div class="l">プールの稼働 PC / 待ち</div></div>
    </div>
  </section>

  <section class="card" aria-labelledby="mode-h">
    <h2 id="mode-h">稼働モード</h2>
    <p class="sub">いつこの PC を貸すかを選びます。</p>
    <div class="segment" role="tablist">
      <button class="seg" data-mode="smart" role="tab">スマートアイドル</button>
      <button class="seg" data-mode="schedule" role="tab">スケジュール</button>
      <button class="seg" data-mode="manual" role="tab">手動</button>
    </div>
    <div id="mode-smart">
      <div class="row"><label for="idle-min">無操作</label><input type="number" id="idle-min" min="1" max="240"><span>分で自動的に貸出、操作したら即停止</span></div>
      <div class="row"><input type="checkbox" id="fullscreen"><label for="fullscreen">全画面アプリ・ゲーム中は貸さない</label></div>
      <p class="note" id="idle-now"></p>
    </div>
    <div id="mode-schedule" hidden>
      <div class="row"><input type="time" id="sch-from"><span>〜</span><input type="time" id="sch-to"><span>の間だけ貸す</span></div>
    </div>
    <div id="mode-manual" hidden><p class="note">上の大きなスイッチがオンの間はずっと貸します。</p></div>
    <div class="row"><input type="checkbox" id="free-mem"><label for="free-mem">停止中はモデルをメモリから降ろす（ゲーム用に VRAM を空ける）</label></div>
  </section>

  <section class="card" aria-labelledby="pair-h">
    <h2 id="pair-h">アカウント連携</h2>
    <p class="sub" id="pair-sub">ブラウザでワンクリック承認すると、この PC の稼ぎがあなたのクレジットになります。</p>
    <div id="pair-box">
      <div class="row"><span class="big" id="pair-code">—</span><span class="pill" id="pair-status"></span></div>
      <div class="row"><button class="btn primary" id="pair-open">ブラウザで承認する</button><button class="btn" id="pair-new">新しいコード</button></div>
    </div>
    <p class="note ok" id="paired-ok" hidden>✓ ブラウザのアカウントと連携済みです。</p>
  </section>

  <section class="card wide" aria-labelledby="hw-h">
    <h2 id="hw-h">この PC の診断とおすすめ</h2>
    <p class="sub" id="rec-summary">ハードウェアを調べています…</p>
    <div class="hwgrid">
      <dl class="kv" id="hw-kv"></dl>
      <div>
        <div class="models" id="models" role="radiogroup" aria-label="モデル"></div>
        <div id="rec-notes"></div>
        <div class="row" style="margin-top:12px"><button class="btn primary" id="setup">このモデルで始める（自動ダウンロード）</button><span class="note" id="llama-cpp"></span></div>
        <div id="dl" hidden>
          <div class="bar"><i id="dl-bar"></i></div>
          <div class="row" style="justify-content:space-between"><span class="note" id="dl-text"></span>
            <span class="row" style="margin:0"><label for="bw">上限</label><input type="number" id="bw" min="0" max="10000" step="1"><span class="note">MB/s（0 = 無制限）</span><button class="btn" id="dl-toggle">一時停止</button></span></div>
        </div>
        <div class="warnbox" id="setup-err" hidden></div>
      </div>
    </div>
    <details style="margin-top:14px"><summary>詳細設定（既存の llama-server・LAN 内 RPC 合体）</summary>
      <div class="row"><label for="llama-url">既存の llama-server</label><input type="text" id="llama-url" placeholder="http://127.0.0.1:8080" style="flex:1"></div>
      <div class="row"><label for="rpc-peers">RPC ピア</label><input type="text" id="rpc-peers" placeholder="192.168.1.20:50052, 192.168.1.21:50052" style="flex:1"></div>
      <p class="note">RPC 合体: 他の PC で <code>neuromesh-worker rpc</code> を起動し、表示されたアドレスを入れます。RPC には認証がないので信頼できる LAN の中だけで使ってください。</p>
      <div class="row"><button class="btn" id="adv-save">保存</button></div>
    </details>
    <div id="llama-err" hidden><h3>llama-server のエラー</h3><div class="errbox" id="llama-err-text"></div></div>
  </section>

  <section class="card" aria-labelledby="qr-h">
    <h2 id="qr-h">スマホ同期</h2>
    <p class="sub">スマホで読み取ると、同じクレジットでベッドから優先キューを使えます。</p>
    <div class="qr"><div class="box" id="qr-box"><button class="btn" id="qr-make">QR を表示</button></div>
      <div><div class="big" id="qr-code"></div><p class="note" id="qr-exp"></p></div></div>
  </section>

  <section class="card" aria-labelledby="int-h">
    <h2 id="int-h">ワンクリック連携</h2>
    <h3>ブラウザでチャット</h3>
    <div class="row"><button class="btn primary" id="open-chat">チャットを開く（クレジット連携済み）</button></div>
    <h3>SillyTavern に繋ぐ</h3>
    <div class="code"><span id="st-url"></span><button class="btn" data-copy="st-url">コピー</button></div>
    <p class="note">API: Chat Completion → Custom (OpenAI-compatible)、Model: <code>deepseek-v4.1-flash-uncensored</code></p>
    <div class="row"><button class="btn" id="test">接続テスト</button><span class="note" id="test-out"></span></div>
    <h3>Claude Code に繋ぐ</h3>
    <div class="code"><span id="cc-cmd"></span><button class="btn" data-copy="cc-cmd">コピー</button></div>
  </section>
</main>
<footer><span id="ver"></span><span class="spacer"></span><button class="btn" id="quit">ランチャーを終了</button></footer>
<script>
(function () {
  var KEY = document.querySelector('meta[name=nm-key]').content;
  var S = null;
  var $ = function (id) { return document.getElementById(id); };
  function api(path, body) {
    return fetch('/ui/api/' + path, { method: body === undefined ? 'GET' : 'POST', headers: { 'x-nm-ui': KEY, 'content-type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) })
      .then(function (r) { return r.json(); });
  }
  function setCfg(patch) { return api('config', patch).then(refresh); }
  function fmtBytes(b) { if (!b) return '0 GB'; return b >= 1e9 ? (b / 1e9).toFixed(1) + ' GB' : (b / 1e6).toFixed(0) + ' MB'; }
  function fmtEta(s) { if (s == null) return ''; if (s < 90) return '残り約 ' + s + ' 秒'; if (s < 5400) return '残り約 ' + Math.round(s / 60) + ' 分'; return '残り約 ' + (s / 3600).toFixed(1) + ' 時間'; }
  var STATE = { off: 'オフ', waiting: '待機中', loading: '読み込み中', on: '貸出中', error: 'エラー' };
  var selected = null;

  function render() {
    var s = S; if (!s) return;
    var c = s.config;
    $('lend-switch').setAttribute('aria-checked', String(c.enabled));
    var notReady = c.enabled && !s.readiness.ok && s.lend.state !== 'on' && s.lend.state !== 'loading';
    $('lend-state').textContent = notReady ? (s.rec && s.rec.plan === 'use' && !c.llamaUrl ? '使う専用モード' : 'セットアップ待ち') : (STATE[s.lend.state] || s.lend.state);
    $('lend-state').className = 'state ' + (s.lend.state === 'on' ? 'ok' : s.lend.state === 'error' ? 'ng' : '');
    $('lend-detail').textContent = notReady && s.rec && s.rec.plan === 'use' && !c.llamaUrl ? 'この PC はモデルを載せるには小さめです。下の「ワンクリック連携」からプールを使えます。' : (s.lend.detail || s.decision.reason);
    $('credit').textContent = s.credit ? s.credit.balance.toFixed(2) : '—';
    $('credit-tier').textContent = s.credit ? 'クレジット · ' + s.credit.tierName + (s.credit.priority ? ' · 優先キュー' : ' · 無料レーン') : 'クレジット';
    var w = s.worker;
    $('st-jobs').textContent = w ? w.jobs : 0;
    $('st-tokens').textContent = w ? w.tokens.toLocaleString() : 0;
    $('st-tps').textContent = w && w.lastTps ? w.lastTps.toFixed(1) : '—';
    $('st-pool').textContent = s.pool ? s.pool.workers + ' / ' + (((s.pool.queue || {}).priority || 0) + ((s.pool.queue || {}).free || 0)) : '—';
    var up = s.pool !== null;
    $('pool-dot').className = 'dot ' + (s.lend.state === 'on' && w && w.connected ? 'live' : up ? '' : 'err');
    $('pool-text').textContent = !up ? 'プールに接続できません' : s.lend.state === 'on' && w && w.connected ? '貸出中 · ' + (w.active ? '処理中' : '待機') : 'プール接続 OK';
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
    $('idle-now').textContent = a.idleSeconds == null ? 'この環境では無操作時間を取得できません（スケジュール / 手動をおすすめします）' : '現在の無操作時間: ' + Math.floor(a.idleSeconds / 60) + ' 分 ' + Math.floor(a.idleSeconds % 60) + ' 秒' + (a.fullscreen ? ' · 全画面アプリを検出中' : '');
    // pairing
    var p = s.pairing;
    $('pair-box').hidden = s.paired && (!p || p.status === 'approved');
    $('paired-ok').hidden = !s.paired;
    $('pair-sub').textContent = s.paired ? 'この PC の稼ぎはあなたのクレジットに入ります。' : 'ブラウザでワンクリック承認すると、この PC の稼ぎがあなたのクレジットになります（トークンのコピペは不要）。';
    $('pair-code').textContent = p ? p.code : '—';
    $('pair-status').textContent = !p ? '' : p.status === 'pending' ? '承認待ち' : p.status === 'approved' ? '承認済み' : p.status === 'expired' ? '期限切れ' : 'エラー';
    // hardware
    var kv = $('hw-kv'); kv.textContent = '';
    if (s.hw) {
      var gpus = s.hw.gpus.length ? s.hw.gpus.map(function (g) { return g.name + (g.vramGiB ? ' (' + g.vramGiB + ' GB)' : ''); }).join(', ') : 'なし';
      var rows = [['OS', ({ windows: 'Windows', mac: 'macOS', linux: 'Linux' })[s.hw.os] + ' ' + s.hw.arch], ['CPU', s.hw.cpu + ' · ' + s.hw.cores + ' スレッド'], ['GPU', gpus], ['RAM', s.hw.ramGiB + ' GB'], ['空きディスク', s.hw.diskFreeGiB + ' GB'], ['バックエンド', s.rec ? s.rec.backend.toUpperCase() : '—'], ['使えるメモリ', s.rec ? s.rec.usableGiB + ' GB' : '—']];
      rows.forEach(function (r) { var dt = document.createElement('dt'); dt.textContent = r[0]; var dd = document.createElement('dd'); dd.textContent = r[1]; kv.appendChild(dt); kv.appendChild(dd); });
    }
    $('rec-summary').textContent = s.rec ? s.rec.summary : 'ハードウェアを調べています…';
    var notes = $('rec-notes'); notes.textContent = '';
    (s.rec ? s.rec.notes : []).forEach(function (n) { var d = document.createElement('div'); d.className = 'warnbox'; d.textContent = n; notes.appendChild(d); });
    if (selected === null) selected = c.modelId || (s.rec && s.rec.modelId) || (s.models[0] && s.models[0].id);
    var ml = $('models'); ml.textContent = '';
    s.models.forEach(function (m) {
      var fit = s.rec ? s.rec.models.filter(function (f) { return f.id === m.id; })[0] : null;
      var el = document.createElement('div'); el.className = 'model'; el.setAttribute('role', 'radio'); el.tabIndex = 0;
      el.setAttribute('aria-checked', String(selected === m.id));
      var t = document.createElement('div');
      var n = document.createElement('div'); n.className = 'n'; n.textContent = m.id === 'abiray-iq2xxs' ? 'Abiray IQ2_XXS（最高品質）' : 'huihui UD-IQ1_S（軽量）';
      var tg = function (txt, cls) { var x = document.createElement('span'); x.className = 'tag ' + (cls || ''); x.textContent = txt; n.appendChild(x); };
      if (m.ready) tg('ダウンロード済み', 'ok');
      if (fit) { tg(fit.fitsMemory ? 'メモリ OK' : s.rec.plan === 'rpc' ? 'メモリ不足（RPC で可）' : 'メモリ不足', fit.fitsMemory ? 'ok' : 'ng'); tg(fit.fitsDisk ? 'ディスク OK' : 'ディスク不足', fit.fitsDisk ? 'ok' : 'ng'); }
      var sd = document.createElement('div'); sd.className = 's'; sd.textContent = m.repo + ' · ダウンロード ' + m.sizeGB + ' GB · メモリに載る部分 ' + m.backboneGB + ' GB';
      t.appendChild(n); t.appendChild(sd); el.appendChild(t);
      el.onclick = function () { selected = m.id; render(); };
      ml.appendChild(el);
    });
    $('llama-cpp').textContent = s.llamaCpp ? 'llama.cpp ' + s.llamaCpp.tag + '（' + s.llamaCpp.backend + '）導入済み' : 'llama.cpp は自動で取得します';
    var d = s.download;
    $('dl').hidden = !d;
    if (d) {
      var pct = d.total ? Math.min(100, d.done / d.total * 100) : 0;
      $('dl-bar').style.width = pct.toFixed(1) + '%';
      var ph = d.phase === 'llama' ? 'llama.cpp' : 'モデル';
      $('dl-text').textContent = (d.state === 'done' ? '完了' : d.state === 'paused' ? '一時停止中 · ' : d.state === 'error' ? 'エラー · ' : ph + ' · ') + fmtBytes(d.done) + ' / ' + fmtBytes(d.total) + ' (' + pct.toFixed(1) + '%)' + (d.state === 'running' && d.bps ? ' · ' + (d.bps / 1e6).toFixed(1) + ' MB/s · ' + fmtEta(d.etaSec) : '');
      $('dl-toggle').textContent = d.state === 'paused' || d.state === 'error' ? '再開' : '一時停止';
      $('dl-toggle').hidden = d.state === 'done';
    }
    if (document.activeElement !== $('bw')) $('bw').value = c.bandwidthMBps;
    $('setup').disabled = !!(d && d.state === 'running');
    var useOnly = s.rec && s.rec.plan === 'use';
    $('setup').className = useOnly ? 'btn' : 'btn primary';
    $('setup').textContent = useOnly ? 'それでもダウンロードする' : 'このモデルで始める（自動ダウンロード）';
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
  function refresh() { return api('state').then(function (s) { S = s; render(); }).catch(function () { $('pool-text').textContent = 'ランチャーが停止しています'; $('pool-dot').className = 'dot err'; }); }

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
      $('qr-exp').textContent = '5 分間・1 回だけ有効です。スマホのカメラで読み取ってください。';
    });
  }
  $('open-chat').onclick = function () {
    var win = window.open('about:blank', '_blank');
    api('link', {}).then(function (j) { if (win) win.location.href = j.url; else window.location.href = j.url; });
  };
  $('test').onclick = function () {
    $('test-out').textContent = 'テスト中…';
    api('test', {}).then(function (t) {
      $('test-out').className = 'note ' + (t.ok ? 'ok' : 'ng');
      $('test-out').textContent = t.ok ? '✓ 接続 OK（' + t.model + '・プールの稼働 PC ' + t.workers + ' 台）' : '✗ ' + (t.poolReachable ? 'ローカル API に問題があります' : 'プールに接続できません');
    });
  };
  var copies = document.querySelectorAll('[data-copy]');
  for (var k = 0; k < copies.length; k++) copies[k].onclick = function (e) {
    var b = e.currentTarget; var txt = $(b.dataset.copy).textContent;
    navigator.clipboard.writeText(txt).then(function () { b.textContent = 'コピー済み'; setTimeout(function () { b.textContent = 'コピー'; }, 1500); });
  };
  $('quit').onclick = function () { if (confirm('ランチャーを終了しますか？（貸出も API ブリッジも止まります）')) api('quit', {}); };
  refresh();
  setInterval(refresh, 1500);
})();
</script>
</body>
</html>`;

export const dashboardHtml = (key: string): string => PAGE.replace('__KEY__', key);
