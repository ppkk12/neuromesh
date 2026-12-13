# NeuroMesh v2 — DeepSeek V4.1 Flash Uncensored 無料分散プール

**DeepSeek-V4.1-Flash-1017 Uncensored（748B MoE）一択**の、有志の PC が持ち寄った GPU / RAM で動く無料の推論プールです。
ログイン不要。チャットはブラウザ（スマホ可）、計算は mainline **llama.cpp** を裏で動かすネイティブ・ワーカー CLI が担当します。

![チャット](docs/screenshot-chat.png)

## 仕組み

```
 利用者（ブラウザ / スマホ / API ブリッジ）            ワーカー PC（llama-server [+ rpc-server の PC 群]）
            │  WSS                                                  ▲  WSS
            ▼                                                       │
     Cloudflare Worker ──▶ Durable Object「deepseek-v41-flash-uncensored」
                           ・オンラインワーカー登録（VRAM / RAM 申告・コンテキスト・heartbeat・異常切断検知）
                           ・2 レーンのジョブキュー（クレジット保有者 = 優先 / 完全無料 = 空き枠・レート制限）
                           ・トークンのストリーミング中継・キャンセル・ワーカー切断時の自動リキュー（続きから再開）
                           ・クレジット計算（貸出時間 × 提供メモリ + 処理トークン数）・PC↔スマホのリンクコード
```

- 利用者とワーカーは **互いの IP アドレスを知りません**（すべて Cloudflare 経由の WSS 中継）。NAT 越え・ポート開放不要で、スマホからも繋がります。
- **ゼロログ**: Durable Object はプロンプト・出力を保存もログ出力もしません（実行中のメモリ上のみ。ストレージにあるのはトークンの SHA-256・残高・5 分のリンクコードだけ）。ワーカー CLI も既定でプロンプト・出力を表示・保存しません。
  ただし処理はワーカーの PC 上で行われるため、機密情報は送らないでください。
- v1 の WebGPU ブラウザ推論・WebRTC・マルチモデル選択は廃止しました（v1 は `release/v1.0.0` / タグ `v1.0.0` に残っています）。

## 使う（チャット）

公開 URL を開くだけです。トップに「オンラインワーカー数 / 待機キュー / 自分のクレジット」を表示します。

- プリセット（汎用・コーディング・創作・ロールプレイ）とシステムプロンプトの保存・切り替え、**SillyTavern の PNG キャラカード**（`chara` / `ccv3`）読み込み
- **リロール**、**返答の直接編集 → 続きを生成**、temperature / max_tokens / 推論（thinking）切り替え
- 会話履歴はこの端末の IndexedDB だけに保存。**履歴をすべて消去**はワンクリック
- クレジットカードの **PC ↔ スマホ同期**: PC でコード発行（QR 付き・5 分・1 回限り）→ スマホのカメラで QR を読むかコード入力。
  スマホの匿名トークンが PC のアカウントに紐付き、昼に PC ワーカーで稼いだクレジットを夜にスマホからそのまま使えます（PC のトークン自体は端末の外に出ません）。

## GPU を貸す（ワーカー）

Web UI の「GPU を貸す」に、**自分のクレジットトークンを埋め込んだ OS 別コマンド**（ワンクリックコピー）が出ます。前提は Node.js 22+ と mainline llama.cpp（b12017 以降）。

```bash
curl -fsSLo neuromesh-worker.mjs https://<プールの URL>/neuromesh-worker.mjs        # 単一ファイル・依存なし
node neuromesh-worker.mjs models                                                     # 推奨 GGUF
node neuromesh-worker.mjs start --server https://<URL> --token <トークン> --model ~/models/DeepSeek-V4.1-Uncensored/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf
node neuromesh-worker.mjs start --server https://<URL> --token <トークン> --llama-url http://127.0.0.1:8080   # 起動済み llama-server を使う
```

推奨モデル:

| リポジトリ | サイズ | 備考 |
|---|---|---|
| `Abiray/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-IQ2_XXS-GGUF`（既定） | 本体 138.6 GB + Engram 110.6 GB | Engram は shard 6 としてリンクし mmap でオンデマンド参照 |
| `huihui-ai/Huihui-DeepSeek-V4.1-Flash-1017-abliterated-GGUF`（UD-IQ1_S） | 本体 82.4 GB + Engram 110.6 GB | 本体が小さく、複数 PC の RPC 構成向き |

**複数台の PC で 1 つの DeepSeek を組む**（llama.cpp RPC・信頼できる LAN 内のみ。RPC には認証がありません）:

```bash
node neuromesh-worker.mjs rpc --bin rpc-server --port 50052                      # メモリを貸すだけの PC
node neuromesh-worker.mjs start ... --model <gguf> --rpc-peers 192.168.1.20:50052,192.168.1.21:50052   # 主 PC
```

主なオプション: `--ctx`（スロットあたりのコンテキスト）· `--slots` · `--ngl` · `--n-cpu-moe`（後段の expert を RAM に置く）· `--vram/--ram`（申告メモリ。既定は自動検出）· `--llama-args "..."` · `--verbose`（llama-server のロードログのみ表示）。

### クレジット（サーバー権威・ログイン不要）

| | 計算 |
|---|---|
| 貸出 | 申告メモリ（VRAM + RAM、上限 1024 GiB）× 分 × 0.01。heartbeat が途切れた区間は最大 45 秒しか払わない。1 アカウントは同時刻を 1 回だけ |
| 処理 | 他アカウントに生成したトークン: (completion + prompt × 0.25) / 1000。ワーカーの自己申告は DO が実際に中継した量で上限をかける |
| 消費 | 優先キューのジョブは同じ式で残高から差し引き。残高 1 以上で優先キュー |
| 減衰 | 半減期 7 日 |

無料キュー: 1 アカウント 1 件ずつ・毎分 1 件（バースト 3〜5）、同一 IP にも上限。申告メモリはクライアント申告なので複数台で稼ぐことは可能です（影響は優先順位に限られ、誰かを締め出すことはありません）。

## API ブリッジ（SillyTavern / Cline / Claude Code）

```bash
node neuromesh-worker.mjs serve --server https://<URL> --token <トークン> --port 11435
```

- OpenAI 互換: `http://127.0.0.1:11435/v1`（`/v1/models`, `/v1/chat/completions`・stream・tools）· モデル名 `deepseek-v4.1-flash-uncensored`
- Anthropic 互換: `ANTHROPIC_BASE_URL=http://127.0.0.1:11435`（`/v1/messages`・stream・tool_use、`/v1/messages/count_tokens`）
- 既定は 127.0.0.1 のみで待ち受け。`--api-key` で鍵を要求できます。

## 開発

```bash
npm ci
npm run build            # 型チェック + Web UI（dist/web）+ ワーカー CLI 単一ファイル（dist/cli, dist/web にもコピー）
npm test                 # ユニット（プロトコル・クレジット・スケジューラ・リンクコード・キャラカード・CLI・Anthropic 変換）
npm run test:worker      # Durable Object を local workerd（wrangler dev）で: 優先キュー・クレジット・リンクコード・リキュー・ゼロログ…
npm run test:e2e         # ワーカー CLI ⇄ workerd ⇄ ブラウザ UI（Edge/Chrome）・OpenAI/Anthropic ブリッジの全通し
npm run cf:dev           # ローカルで Worker + UI（http://127.0.0.1:8787）
npm run deploy           # build → wrangler deploy -c worker/wrangler.toml
```

| パス | 中身 |
|---|---|
| `src/pool/` | 共有: 定数・ワイヤプロトコル・クレジット・スケジューラ・リンクコード・WSS クライアント |
| `worker/` | Cloudflare Worker + Durable Object `PoolDO`（静的アセットも同じ Worker から配信） |
| `cli/` | ワーカー CLI（start / serve / rpc / models） |
| `src/web/` | Web UI |
| `tests/` | unit / worker（workerd）/ e2e と llama-server 互換モック |
| `tools/modal/` | Modal での実モデル検証スクリプト |

ライセンス: MIT
