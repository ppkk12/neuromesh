# NeuroMesh v2 — DeepSeek-V4.1-Flash-1214 Uncensored 無料分散プール

**DeepSeek-V4.1-Flash-1214 Uncensored（748B MoE）一択**の、有志の PC が持ち寄った GPU / RAM で動く無料の推論プールです。
ログイン不要。チャットはブラウザ（スマホ可）、計算は mainline **llama.cpp** を裏で動かすネイティブ・ワーカー CLI が担当します。

![チャット](docs/screenshot-chat.png)

## 仕組み

```
 利用者（ブラウザ / スマホ / API ブリッジ）            ワーカー PC（llama-server [+ rpc-server の PC 群]）
            │  WSS                                                  ▲  WSS
            ▼                                                       │
     Cloudflare Worker ──▶ Durable Object「deepseek-v41-flash-uncensored」
                           ・オンラインワーカー登録（VRAM / RAM 申告・コンテキスト・heartbeat・異常切断検知）
                           ・接続直後の 2 トークン疎通チェック（応答したワーカーだけが稼働プールに入る）
                           ・2 レーンのジョブキュー（クレジット保有者 = 優先 / 完全無料 = 空き枠・レート制限）
                           ・トークンのストリーミング中継（遅いクライアントには送信窓で背圧）・キャンセル・
                             ワーカー切断時の自動リキュー（続きから再開）
                           ・クレジット計算（実際に生成したトークン × 実測速度が中心）・PC↔スマホのリンクコード
```

- 利用者とワーカーは **互いの IP アドレスを知りません**（すべて Cloudflare 経由の WSS 中継）。NAT 越え・ポート開放不要で、スマホからも繋がります。
- **ゼロログ**: Durable Object はプロンプト・出力を保存もログ出力もしません（実行中のメモリ上のみ。ストレージにあるのはトークンの SHA-256・残高・5 分のリンクコードだけ）。ワーカー CLI も既定でプロンプト・出力を表示・保存しません。
  ただし処理はワーカーの PC 上で行われるため、機密情報は送らないでください。
- v1 の WebGPU ブラウザ推論・WebRTC・マルチモデル選択は廃止しました（v1 は `release/v1.0.0` / タグ `v1.0.0` に残っています）。

## 使う（チャット）

公開 URL を開くだけです。トップに「オンラインワーカー数 / 待機キュー / 自分のクレジット」を表示します。
UI は **日本語 / English**（初回はブラウザの言語に合わせ、ヘッダーの `JA / EN` で切り替え・記憶）、**ライト / ダーク / システム**のテーマ（macOS 風ダーク）に対応し、ホーム画面に追加すればアプリのように開きます（PWA マニフェスト）。

- プリセット（汎用・コーディング・創作・ロールプレイ）とシステムプロンプトの保存・切り替え、**SillyTavern の PNG キャラカード**（`chara` / `ccv3`）読み込み
- **リロール**、**返答の直接編集 → 続きを生成**、temperature / max_tokens / 推論（thinking）切り替え
- DeepSeek の推論（`reasoning_content` / `<think>…</think>`）は折りたたみ表示。生成中は「思考中…」だけを小さく出し、クリックで開閉
- コードブロックに言語ラベルとワンクリックコピー
- 会話履歴はこの端末の IndexedDB だけに保存。**JSON で書き出し / 読み込み**（別端末への移行・バックアップ）、**履歴をすべて消去**はワンクリック
- **自分の API（BYOK）**: プールのワーカーが 0 台のとき（または常に）、設定に登録した OpenAI 互換 API（Base URL + API キー + モデル）へブラウザから直接送って、この UI のままチャットできます。
  キーはこのブラウザの localStorage にだけ保存され、NeuroMesh の Worker / Durable Object には一切送られません（相手の API が CORS を許可している必要があります）
- クレジットカードの **PC ↔ スマホ同期**: PC でコード発行（QR 付き・5 分・1 回限り）→ スマホのカメラで QR を読むかコード入力。
  スマホの匿名トークンが PC のアカウントに紐付き、昼に PC ワーカーで稼いだクレジットを夜にスマホからそのまま使えます（PC のトークン自体は端末の外に出ません）。

## GPU を貸す（ランチャー：ワンクリック）

Web UI の「GPU を貸す」で OS を自動判定し、次の 2 つを出します。

- **ワンクリックで始める**: 単一実行ファイルのランチャー（`neuromesh-win-x64.exe` / `-darwin-arm64` / `-darwin-x64` / `-linux-x64`、`v*` タグで GitHub Actions がビルドして Releases に公開。Worker の `/download/<file>` がそこへ転送）
- **警告なしで今すぐ起動（1 行コピペ）**: `irm https://<URL>/install.ps1 | iex`（Windows）/ `curl -fsSL https://<URL>/install.sh | sh`（macOS・Linux）。Node 22+ がなければ公式の portable Node を SHA-256 検証して取得し、ランチャーを起動（管理者権限不要）

ランチャー（`neuromesh-worker` を引数なしで起動）がやること:

1. **ローカルダッシュボード** `http://127.0.0.1:11435/ui` と API ブリッジ（OpenAI + Anthropic）を起動してブラウザで開く
2. **Device Pairing**: `/?pair=<コード>` を開き、ブラウザで「この PC を自分のクレジットに紐づける」を 1 回押すだけで、ランチャーがそのアカウントのトークンを自動受信（コピペ不要。サーバーはトークンのハッシュだけ保存）
3. **ハードウェア診断**: OS・GPU（NVIDIA CUDA / AMD ROCm・Vulkan / Intel / Apple Metal）・VRAM・RAM・空きディスクから「単独で稼働 / LAN 内 RPC 合体 / 使う専用（API ブリッジ）」を提案
4. **自動取得**: 公式 llama.cpp（GitHub Releases の最新 `bNNNN` から OS・GPU に合うビルド、CUDA ランタイム込み）と GGUF（Hugging Face、HTTP Range でレジューム・並列・帯域上限 MB/s）。PC を閉じても次回は続きから
5. **稼働モード**: スマートアイドル（既定: 無操作 5 分で貸出、操作や全画面ゲームで即停止。処理中のジョブは他のワーカーへ移って続きから生成）/ 時間帯スケジュール / 手動
6. スマホ同期 QR、「ブラウザでチャットを開く」、SillyTavern 設定値と接続テスト、Claude Code 用コマンド

アイドル検出: Windows は `GetLastInputInfo` と `SHQueryUserNotificationState`（全画面・ゲーム）、macOS は `ioreg`、Linux は `xprintidle` / GNOME Mutter。設定とトークンは `~/.neuromesh/`（`NEUROMESH_HOME` で変更可）。

## GPU を貸す（手動・上級者向け）

「GPU を貸す」ページの「上級者向け」に、**自分のクレジットトークンを埋め込んだ OS 別コマンド**が出ます。前提は Node.js 22+ と mainline llama.cpp（b12017 以降）。

```bash
curl -fsSLo neuromesh-worker.mjs https://<プールの URL>/neuromesh-worker.mjs        # 単一ファイル・依存なし
node neuromesh-worker.mjs models                                                     # 推奨 GGUF
node neuromesh-worker.mjs start --server https://<URL> --token <トークン> --model ~/models/DeepSeek-V4.1-Flash-1214-Uncensored/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00001-of-00007.gguf
node neuromesh-worker.mjs start --server https://<URL> --token <トークン> --llama-url http://127.0.0.1:8080   # 起動済み llama-server を使う
```

推奨モデル:

| 量子化 | サイズ | 備考 |
|---|---|---|
| `IQ2_XXS-Engram-Q3_K`（既定） | 本体 138.4 GB + Engram 84.5 GB（計 222.9 GB） | VRAM + RAM の合計 約 160 GB 以上が目安 |
| `IQ2_XS-Engram-Q2_K` | 本体 181.6 GB + Engram 64.5 GB（計 246.1 GB） | メモリに余裕のある PC 向け |

どちらも [`AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF`](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF)（MIT・ログイン不要）の 7 分割 GGUF です。
Engram（shard 3）は mmap でオンデマンド参照します。配布元でファイルの入れ替えがあったため、ランチャーも手動コマンドもコミット `4f0023f5` に固定して取得します。
1017 のワーカーはプールに参加できません（`wrong_model`）。以前のランチャーを使っている場合は、最新版に更新して 1214 をダウンロードしてください。

**複数台の PC で 1 つの DeepSeek を組む**（llama.cpp RPC・信頼できる LAN 内のみ。RPC には認証がありません）:

```bash
node neuromesh-worker.mjs rpc --bin rpc-server --port 50052                      # メモリを貸すだけの PC
node neuromesh-worker.mjs start ... --model <gguf> --rpc-peers 192.168.1.20:50052,192.168.1.21:50052   # 主 PC
```

主なオプション: `--ctx`（スロットあたりのコンテキスト）· `--slots` · `--ngl` · `--n-cpu-moe`（後段の expert を RAM に置く）· `--vram/--ram`（申告メモリ。既定は自動検出）· `--llama-args "..."` · `--verbose`（llama-server のロードログのみ表示）。

### クレジット（サーバー権威・ログイン不要）

| | 計算 |
|---|---|
| 処理（主） | 他アカウントに生成したトークン: (completion + prompt × 0.25) / 1000 × **速度係数**。速度係数は DO が中継した最初と最後の出力の間隔から測った tok/s ÷ 20（0.5〜1.5 に制限）。ワーカーの自己申告トークン数は DO が実際に中継した量で上限をかける |
| 在席ボーナス（従） | 申告メモリ（上限 64 GiB で計算）× 分 × 0.0005（最大 約 1.9 / 時間）。疎通チェックに通ったワーカーだけ。heartbeat が途切れた区間は最大 45 秒しか払わない。1 アカウントは同時刻を 1 回だけ |
| 消費 | 優先キューのジョブは (completion + prompt × 0.25) / 1000 を残高から差し引き。残高 1 以上で優先キュー |
| 減衰 | 半減期 7 日 |

無料キュー: 1 アカウント 1 件ずつ・毎分 1 件（バースト 3〜5）、同一 IP にも上限。
メモリはクライアント申告なので、稼ぎの中心は「実際に生成して中継されたトークン」と「実測速度」にしてあり、申告を盛っても在席ボーナスしか増えません（影響は優先順位に限られ、誰かを締め出すことはありません）。

**堅牢性**: 登録直後に 2 トークンの疎通チェック（応答しないワーカーは 90 秒で切断）。受信が遅いクライアントには送信窓（256 KiB）で背圧をかけ、30 秒進まなければ安全に打ち切り（ワーカーには生成分を支払い）。ローカルの API ブリッジとワーカー CLI も送信バッファの上限で止めます。

## API ブリッジ（SillyTavern / Cline / Claude Code）

```bash
node neuromesh-worker.mjs serve --server https://<URL> --token <トークン> --port 11435
```

- OpenAI 互換: `http://127.0.0.1:11435/v1`（`/v1/models`, `/v1/chat/completions`・stream・tools）· モデル名 `deepseek-v4.1-flash-1214-uncensored`
- Anthropic 互換: `ANTHROPIC_BASE_URL=http://127.0.0.1:11435`（`/v1/messages`・stream・tool_use・extended thinking、`/v1/messages/count_tokens`）。
  `thinking: {type: "enabled"}` で DeepSeek の推論を仕様どおりの `thinking` ブロック（`thinking_delta` → `signature_delta`）として返します
- 既定は 127.0.0.1 のみで待ち受け。`--api-key` で鍵を要求できます。

## 開発

```bash
npm ci
npm run build            # 型チェック + Web UI（dist/web）+ ワーカー CLI 単一ファイル（dist/cli, dist/web にもコピー）
npm run build:exe        # この OS 向けの単一実行ファイル（Node SEA）→ dist/sea/neuromesh-<os>-<arch>
npm test                 # ユニット（プロトコル・クレジット・スケジューラ・ハード診断・推奨・llama.cpp 選択・稼働ポリシー・レジューム DL…）
npm run test:worker      # Durable Object を local workerd（wrangler dev）で: 優先キュー・クレジット・リンクコード・Device Pairing・リキュー・ゼロログ…
npm run test:e2e         # CLI / ランチャー ⇄ workerd ⇄ ブラウザ（Edge/Chrome）: チャット・ペアリング・ダッシュボード・スマートアイドル・API ブリッジ・日英・ダーク・BYOK・バックアップ・OGP
node tools/brand/render.mjs   # favicon / PWA アイコン / OGP 画像（1200×630）を再生成（ロゴ変更時のみ）
npm run cf:dev           # ローカルで Worker + UI（http://127.0.0.1:8787）
npm run deploy           # build → wrangler deploy -c worker/wrangler.toml
```

| パス | 中身 |
|---|---|
| `src/pool/` | 共有: 定数・ワイヤプロトコル・クレジット・スケジューラ・リンクコード・WSS クライアント |
| `worker/` | Cloudflare Worker + Durable Object `PoolDO`（静的アセットも同じ Worker から配信） |
| `cli/` | ランチャー（launch: ダッシュボード・ペアリング・診断・自動取得・稼働モード）とワーカー CLI（start / serve / rpc / models）、`sea.mjs`（単一実行ファイル） |
| `src/web/` | Web UI |
| `tests/` | unit / worker（workerd）/ e2e と llama-server 互換モック |
| `tools/modal/` | Modal（H200）での実モデル検証スクリプト。1017 実測（1214 と同アーキテクチャ）で、1214 では未実測 |
| `tools/brand/` | ロゴから favicon・PWA アイコン・OGP 画像を描くスクリプト |

ライセンス: MIT
