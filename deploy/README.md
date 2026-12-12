# NeuroMesh を Cloudflare にデプロイする

構成は 3 つ。どれも Cloudflare のアカウントだけで足りる（サーバー常駐プロセスは不要）。

| 部品 | 置き場所 | 役割 |
|---|---|---|
| シグナリング（`deploy/cloudflare-signaling/`） | Worker + Durable Object（ルーム単位・WebSocket Hibernation） | join / signal 中継 / relay フォールバック / pair。Node 版（`src/server/signaling.ts`）と同じワイヤ・同じ制限 |
| Web UI（`dist/web`） | Cloudflare Pages | origin ビュー・参加ビュー |
| モデルシャード | R2 または Hugging Face（または Pages 自身） | `manifest.json` と `*.nmw` |

事前に一度だけ: `npm install` と `npx wrangler login`（`npx wrangler whoami` で確認）。

## 1. シグナリング Worker

```bash
npm run cf:deploy          # = wrangler deploy -c deploy/cloudflare-signaling/wrangler.toml
```

- 出力される URL が `https://neuromesh-signaling.<account>.workers.dev`。WebSocket は `wss://…/signal`、疎通確認は `GET /health`（`ok`）。
- 独自ドメインで使うなら `wrangler.toml` の `routes` を有効にする（Node 版と同じ `/signal` パス）。
- `GET /pools` は公開プール（モデルごとの固定ルーム）のオンライン台数・貸出メモリ合計を返す（各プールの Durable Object に問い合わせ、10 秒キャッシュ）。
  貢献クレジットは Durable Object `_credits`（同じクラス・ストレージにトークンごとの残高）がサーバー側で計算する。新しいマイグレーションは不要。
- `ALLOWED_ORIGINS`（`wrangler.toml` の `[vars]`）は `/turn-credentials` と `/pools` を呼べるブラウザの Origin。本番は 公開 URL に絞る（例 `https://neuromesh.pages.dev`）。
- ローカルで試す: `npm run cf:dev`（`wrangler dev`、アカウント不要）。テスト: `npm run test:cf-signaling`（wrangler dev を起動 → 同じシグナリングテストを Worker に対して実行 → 停止）。
- 制限は Node 版と同一（メッセージ 64 KiB、1 ルーム 64 人、テキスト 100 burst / 50 毎秒、relay 256 KiB・64 MiB burst・32 MiB/s …）。
  相違点が 1 つ: Workers ランタイムは `WebSocket.bufferedAmount` を公開しないので、受信側が詰まったときの `signal_dropped` / `relay_overflow` は発火しない（ランタイムが自前でバッファを制限し、死んだ接続を切る）。
- 無料プランでも Durable Object（SQLite バックエンド）は使える。Workers の無料枠（1 日 10 万リクエスト・DO の WebSocket メッセージは 20:1 で課金換算）を超える規模なら有料プランへ。

## 2. TURN（NAT 越えが失敗するとき）

既定は Google STUN のみ。対称 NAT・モバイル回線では WebRTC が張れず relay（シグナリング経由の WebSocket 中継）に落ちる。TURN を足すと P2P のまま通る。
**認証情報は絶対にリポジトリに入れない。** 方法は 3 通り（併用可、全部足し算）:

### (a) Cloudflare Calls TURN（推奨。短命クレデンシャルを Worker が発行）
1. ダッシュボード → Calls → TURN → **Create TURN key**。`Key ID` と `API token` が出る。
2. Worker にシークレットとして登録:
   ```bash
   npx wrangler secret put TURN_KEY_ID        -c deploy/cloudflare-signaling/wrangler.toml
   npx wrangler secret put TURN_KEY_API_TOKEN -c deploy/cloudflare-signaling/wrangler.toml
   ```
3. これだけ。ページは `VITE_SIGNALING_URL` の Worker の `GET /turn-credentials` を起動時に呼び、1 時間（`TURN_TTL_SECONDS`、60〜86400）有効の資格情報を `iceServers` に足す。未設定の Worker は 404 を返すだけで、ページは STUN のみで動く。
   ブラウザに出るのは期限付きの資格情報だけで、API token は Worker から出ない。

### (b) Metered など外部 TURN を固定で使う
ビルド時の環境変数（ビルド成果物に含まれ誰でも読める点に注意。Metered の「期限付きキー」運用を推奨）:
```bash
VITE_ICE_SERVERS='[{"urls":["turn:global.relay.metered.ca:80","turns:global.relay.metered.ca:443?transport=tcp"],"username":"…","credential":"…"}]'
# または 1 サーバーだけなら
VITE_TURN_URL=turn:host:3478  VITE_TURN_USERNAME=…  VITE_TURN_CREDENTIAL=…
```
### (c) 利用者が自分で入れる
サイドバー → Model → 詳細設定 → **ICE servers（JSON）**。この端末の localStorage にだけ保存され、再読み込みで反映。

`?ice=none` はこれらを全て無視してホスト候補だけにする（同一 LAN・テスト用）。`VITE_ICE_DEFAULT_STUN=0` で Google STUN も外せる。

## 3. Web UI（静的ホスティング）

```bash
# Worker の URL とモデルの manifest URL を埋め込んでビルド（.env.production に書いておけば npm run build だけでよい）
VITE_SIGNALING_URL=wss://neuromesh-signaling.<account>.workers.dev/signal \
VITE_MODEL_NANBEIGE_URL=https://huggingface.co/<user>/neuromesh-nanbeige43-3b-q4_0/resolve/main/manifest.json \
VITE_MODEL_SMALL_URL=https://huggingface.co/<user>/neuromesh-qwen35-4b-q4_0/resolve/main/manifest.json \
VITE_MODEL_QWEN38_URL=https://huggingface.co/<user>/neuromesh-qwen38-27b-q4_0/resolve/main/manifest.json \
VITE_MODEL_QWEN4_URL=https://huggingface.co/<user>/neuromesh-qwen4-35b-a3b-q4_0/resolve/main/manifest.json \
npm run build

npx wrangler deploy -c deploy/cloudflare-web/wrangler.toml     # = npm run web:deploy
```

> 注意: Wrangler 4.17x 以降は `wrangler pages deploy` / `pages project create` を「Workers（Static Assets）への移行ウィザード」に委譲し、
> 勝手に `wrangler.jsonc` を作って `npm run build`（VITE_* なし）を走らせる。上の `deploy/cloudflare-web/wrangler.toml` は同じ静的配信を明示設定したもの
> （Pages と同じく無料・グローバル配信・HTTPS。URL は `https://neuromesh.<account>.workers.dev`）。
> 従来の Pages プロジェクトを使い続ける場合は、Pages ダッシュボードの Git 連携ビルド（環境変数に VITE_* を設定）か、古い Wrangler で `wrangler pages deploy dist/web --project-name <name>`。

- `VITE_*` はビルド時に埋め込まれる（`.env.example` 参照、`.env` も可）。
- `?signal=` は **ページと同じホスト、または `VITE_SIGNALING_URL` のホスト**のパス・ポート指定だけ受け付ける（リンクで他人のサーバーへ誘導されない）。
- Pages は `models/` を置かないとモデルが無い。同一オリジンで配るなら `dist/web/models/<name>/…` にシャードを置いてデプロイするのが最短（1 ファイル 25 MiB 上限があるので大型モデルは R2 を使う）。

### モデル UI のルール（重要）
ドロップダウンは **Qwen3.5-4B Abliterated（2 台向け）** / **Qwen3.8-27B Abliterated** / **Qwen4-35B-A3B Abliterated** /
**Custom Model URL / Local Shard** の 4 つ（既定は 4B）。0.6B のテストモデルは `?dev=1` のときだけ出る。

- 参加端末（`?join=`）が取得する manifest は **ページと同一オリジン、またはビルド時に焼き込んだプリセット URL（`VITE_MODEL_*`）と完全一致するもの**だけ
  （任意 URL を取得させない安全策。同じホストでも別のリポジトリ・別ファイルは拒否）。
  Custom に入れたそれ以外の URL では画面に警告が出て、参加端末は層を担当できず**質問者の端末だけが全層を計算する**。
- シャードは SHA-256、Qwen4 の n-gram 表は 16 KiB ページごとの SHA-256 で検証されるので、配信元（HF / R2）は信頼しなくてよい。

### Hugging Face に置く（`tools/modal_publish_hf.py`）
Modal Volume の変換済みパッケージを、Modal シークレット `hf-token`（書き込み権限のある HF トークン）の持ち主のパブリックリポジトリへ
CPU コンテナからアップロードする（2 台向け 4B の変換も CPU コンテナで行う）:
```bash
modal run tools/modal_publish_hf.py --step all       # convert-small → 3 モデルを publish
```
`https://huggingface.co/<user>/<repo>/resolve/main/` は CORS（`Access-Control-Allow-Origin: *`）と単一範囲の Range（206）に対応し、
リダイレクト先の CDN も同様なので、ブラウザから manifest・シャード・n-gram ページをそのまま読める。

## 4. モデルシャードの置き場所

変換は `npm run convert` / `npm run convert-gguf`（`tools/`）。出力ディレクトリ（`manifest.json`、`tokenizer.json`、`embed.nmw`、`layer-000.nmw` …、`head.nmw`）をそのまま置く。

### R2
```bash
npx wrangler r2 bucket create neuromesh-models
# rclone / aws cli（S3 互換）で models/qwen4-35b-a3b-q4_0/ を丸ごとアップロード
# 公開: ダッシュボード → R2 → バケット → Settings → Public access（r2.dev かカスタムドメイン）
```
ブラウザから別オリジンで取る（＝origin 端末が直接ダウンロードする）には **CORS が必要**:
```json
[{ "AllowedOrigins": ["https://neuromesh.pages.dev"],
   "AllowedMethods": ["GET", "HEAD"],
   "AllowedHeaders": ["*"],
   "ExposeHeaders": ["Content-Length", "ETag"],
   "MaxAgeSeconds": 86400 }]
```
```bash
npx wrangler r2 bucket cors set neuromesh-models --file cors.json
```
シャードは SHA-256 で検証されるので、公開バケットが改ざんされても読み込み時に弾かれる。

### Hugging Face
Custom に `https://huggingface.co/<user>/<repo>/resolve/main/<dir>/manifest.json` を入力する。`resolve` URL は CORS 付きで配信され、シャードは同じディレクトリの相対パスで取得される（LFS の CDN リダイレクトも可）。

## 5. スマホで開く
PC で 公開 URL を開く → 左上のサイドバー or 画面内の **Add Device** → **QR コード**（と招待リンク）が出る → スマホのカメラで読む → **Contribute** 画面の 1 タップで参加。
- `https://` の Pages なら secure context なので WebGPU / OPFS がスマホでも有効（`http://<LAN IP>` だと CPU 動作・キャッシュなしになる）。
- 招待リンクは `?join=<room>`（ルーム ID は 128bit 乱数）。ルーム ID は URL に出さず、シグナリング接続には ID のハッシュ（`?shard=`）だけが付く。
- 携帯回線同士で繋がらないときは上の TURN を設定する（relay フォールバックでも動くが遅い）。

## 後片付け
```bash
npx wrangler delete -c deploy/cloudflare-signaling/wrangler.toml          # Worker と DO を削除
npx wrangler pages project delete neuromesh
```
