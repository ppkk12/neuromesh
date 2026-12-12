# NeuroMesh

**ブラウザを開くだけで、手元の端末どうしが 1 つの LLM を層ごとに分け合って動かす。**

ライブデモ: **https://neuromesh.q7xk.workers.dev** （WebGPU 対応ブラウザ。Chrome / Edge 推奨）

| Chat（質問する端末） | Contribute（計算を貸す端末） |
|---|---|
| ![Chat 画面](docs/screenshot-chat.png) | ![Contribute 画面](docs/screenshot-contribute.png) |

NeuroMesh は、ブラウザの WebGPU と Node.js を WebRTC でつなぎ、1 つのモデルを層ごとのパイプラインにして推論する分散推論エンジンです。
演算はすべて本物です。WGSL の WebGPU シェーダと CPU 参照実装で動き、通信も実際の WebRTC / WebSocket を使います。
単一ノードと分散パイプラインで logits とトークンが一致することは、自動テストで確かめています。

## 特徴

- **インストール不要**
  - ページを開けば WebGPU で推論が始まります。
  - 端末どうしは WebRTC DataChannel で P2P に直結します。P2P が張れない回線では、シグナリングサーバー経由の中継（relay）に自動で切り替わります。
  - 重みは SHA-256 を検証してから OPFS にキャッシュします。2 回目以降の起動はダウンロードなしです。
  - 初回は複数シャードを並列に取得します。取得できた層から順に GPU へ送り、未転送のまま溜まる量には上限を設けています（8 GB の PC でも溢れません）。
- **Split-Privacy**
  - 質問した端末（origin）の外へは出ないもの: トークン化、埋め込み、先頭層、末尾 round(L/7) 層（28 層モデルで 4 層）、LM Head、サンプリング。
  - 他の端末に届くのは中間層の重みと中間活性値だけです。
  - プロンプト文字列・トークン ID・logits・生成テキストを運ぶメッセージ型は、プロトコルに存在しません。
  - どこまで推測されうるかは実測して公開しています（下記「プライバシー」）。
- **自己修復**
  - 計算中の端末が消えると、残りの端末で層を割り当て直し、確定済みのトークンを再計算して続行します。
  - 実測では 1.25 秒で復旧し、出力は障害なしの場合と完全に一致しました。
  - 一時的に切れた端末は、GPU 上の重みを 2 分間保持します。再接続すれば再ダウンロードなしで復帰します。
- **公開プールと互助**
  - **公開プール**: モデルごとに誰でも入れる固定ルームがあり、サイドバーからワンクリックで参加できます。
  - **貢献クレジット**: 「貸し出したメモリ × 時間」と処理量に応じて、ログイン不要の匿名トークンで貯まります。計算はすべてサーバー側です。
  - **互助モード**: 同じタブで質問と計算提供を兼ねられます。計算を提供してくれた端末の質問を、上限付きで優先します。
- **CLI と OpenAI 互換 API**
  - Node.js の CLI で、origin・計算ノード・単体実行ができます（ネイティブ WebGPU = Dawn）。
  - `--serve` で `POST /v1/chat/completions`（SSE ストリーミング対応）を 127.0.0.1 に立てます。
- **投機デコード**
  - n-gram ドラフトを 1 回の FORWARD でまとめて検証し、検証するドラフト数を実測から自動で選びます。
  - 出力トークンは投機なしと同一です。

## ベンチマーク

### ブラウザ単体（RAM 8 GB のノート PC・Intel Iris Xe、headless Edge）

| モデル | 量子化 | decode |
|---|---|---:|
| Qwen3-0.6B | Q4_0 | 46.8 tok/s |
| Qwen3.5-4B Abliterated | Q4_0 | 8.4〜11.3 tok/s |
| Nanbeige4.3-3B Abliterated（Looped Transformer） | Q4_0 | 8.08 tok/s |

### 4 ノード分散・Split-Privacy（origin + 計算ノード 3 台、各 NVIDIA L4、ネイティブ WebGPU）

| モデル | decode | 単一ノードとの一致 | ノードあたりメモリ |
|---|---:|---|---|
| Qwen3.8-27B Abliterated（Q4_0） | 9.6〜10.4 tok/s | 64/64 トークン一致 | 3.3〜4.7 GB |
| Qwen4-35B-A3B Abliterated（Q4_0、MoE） | 19.0〜19.3 tok/s | 全トークン一致、logits cos 1.000000 | 4.2〜5.1 GB |

Qwen4-35B-A3B の n-gram 埋め込み表（20.3 GiB）はダウンロードしません。
origin が必要な行だけ HTTP Range で読みます（6 プロンプトで 65 MiB）。行 ID はトークンを表すので、この表を読むのは origin だけです。

### 適応投機デコード（Qwen3-0.6B、3 ノード、各リンク片道 +10 ms の遅延）

| 文章 | 投機なし | 自動選択 | 出力 |
|---|---:|---:|---|
| 日本語の説明（受理率 7%） | 15.2 tok/s | 1.25× | 投機なしと同一 |
| 書き換え（受理率 94%） | 19.3 tok/s | **1.93×** | 投機なしと同一 |

ノード間の遅延が大きいほど、ホップごとの往復を 1 回の検証にまとめる効果が大きくなります。

## クイックスタート

### 1. ライブデモ

1. https://neuromesh.q7xk.workers.dev を開き、モデルを選んで「開始」を押します。
2. 2 台目の端末で「Add Device」のリンクまたは QR を開くと、層を分担します。
3. 公開プールに参加するには、サイドバーの **Public Pools** を開きます。

### 2. ローカル（自分のマシンでハブを立てる）

```
git clone <this repository> && cd neuromesh
npm ci
npm run hub          # vite build + シグナリング + モデル配信（http://127.0.0.1:8787）
```

LAN の他の端末から使うには secure context が必要です（`--tls-cert` / `--tls-key`）。
http の LAN IP では WebGPU / OPFS が使えず、CPU 実行になります。

### 3. CLI と OpenAI 互換 API

```
npm run convert -- --hf <HF safetensors ディレクトリ> --out models/<id> --dtype q4_0
npm run node -- local   --model models/<id> --backend webgpu --prompt "日本の首都は？"
npm run node -- compute --backend webgpu --signal ws://HOST/signal --room ROOM
npm run node -- origin  --model models/<id> --backend webgpu --signal ws://HOST/signal --room ROOM --remotes 2 --serve
curl http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"<id>","messages":[{"role":"user","content":"こんにちは"}],"stream":true}'
```

- `--spec ngram|off`: 投機デコード。
- `--mem-mb N`: 計算ノードが重みと KV に使う上限。
- `--api-port` / `--api-key`: API の待ち受けポートと認証キー。
- GGUF からの変換は `npm run convert-gguf -- <file.gguf> --out models/<id>` です。
  対応アーキテクチャ: llama / qwen2 / qwen3 / qwen2moe / qwen3moe / qwen3next、F32 / F16 / Q8_0 / Q4_0。

> API を受け付けるホスト（127.0.0.1）にはプロンプトの平文が渡ります。他の端末へ送られるのは中間活性値だけです。
> API は 127.0.0.1 だけで待ち受け、ブラウザからのクロスサイト要求は拒否します。

### 4. 自分の Cloudflare にデプロイ

シグナリングは Worker + Durable Object、Web UI は Workers Static Assets です。無料プランで動きます。

```
npx wrangler login
npm run cf:deploy                                  # シグナリング Worker
VITE_SIGNALING_URL=wss://neuromesh-signaling.<account>.workers.dev/signal npm run build
npm run web:deploy                                 # Web UI
```

モデルの置き場所（Hugging Face / R2）、TURN、公開プールの設定は [deploy/README.md](deploy/README.md) にあります。

## 対応モデル

| 系統 | 例 | 備考 |
|---|---|---|
| Dense（Llama / Qwen2 / Qwen3） | Qwen3-0.6B | HF safetensors・GGUF |
| Gated DeltaNet ハイブリッド（qwen3_5） | Qwen3.5-4B、Qwen3.8-27B | 部分 RoPE 対応 |
| MoE + hyper-connections + n-gram 埋め込み（qwen4_moe） | Qwen4-35B-A3B | 256 エキスパート top-8 |
| Looped Transformer（nanbeige） | Nanbeige4.3-3B | 22 物理層 × 2 周。重みは物理層ごとに 1 回だけ保持 |

公開済みパッケージ（Hugging Face）:
- `ppkk12/neuromesh-qwen35-4b-q4_0`
- `ppkk12/neuromesh-nanbeige43-3b-q4_0`
- `ppkk12/neuromesh-qwen38-27b-q4_0`
- `ppkk12/neuromesh-qwen4-35b-a3b-q4_0`

## プライバシー

公開重みだけを使った素朴な攻撃の実測です（`tools/privacy-probe.ts`、Qwen3-0.6B）。境界 k は「層 k に入る活性値」を指します。

| 境界 | 入力トークンの復元率（埋め込みの最近傍） | 次トークンの復元率（logit lens） |
|---|---:|---:|
| k = 0 | 100% | — |
| k = 1 | 14% | — |
| k ≥ 5 | 0% | — |
| k ≤ 18 | — | 7% 以下 |
| k = 24 | — | 28% |
| k = 28（最終層） | — | 100% |

origin が先頭層と末尾 round(L/7) 層を手元に残すのは、このためです。
学習ベースの逆算攻撃はこの数字より強いので、下記の「制限事項」もあわせて読んでください。

## 制限事項（正直に）

- **暗号学的な秘匿ではありません。** 中間活性値は暗号化されていません。テキストやトークン ID は送りませんが、活性値から内容の一部を推測される可能性はあります。信頼できる端末どうしで使ってください。
- **GPU が異なると丸めが変わります。**
  - 同じバックエンドで f32 転送なら、単一ノードと分散はビット一致です。
  - 異なる GPU どうし、CPU と GPU の間では、ビット一致はしません。
  - その場合は cos ≥ 0.9999・KL ≤ 1e-3・僅差（top1 と top2 の差 < 0.05）以外の top-1 不一致なし、を基準に判定しています（`src/core/agreement.ts`）。
  - 長い生成では僅差の位置でトークンが分岐することがあります。
- **貢献クレジットの自己申告分には上限があります。**
  - 貸出メモリは端末の自己申告で、サーバーは上限で丸めるだけです。処理量も origin 側の報告です。
  - 複数の端末を持てば水増しできますが、効果は優先度の上限（最大 4 倍、前倒しは最大 750 ms）までです。他の人を締め出すことはできません。
- **計算結果の正しさは検証していません。** 不正な計算ノードは誤った活性値を返せます。CLI の計算ノードは origin が指定した URL から重みを取得するので、信頼できないルームでは動かさないでください。
- **大型モデルにはメモリが必要です。** 8 GB の PC 1 台で動くのは 4B 程度までです。27B / 35B は複数の端末か GPU サーバーで分担します。
- DFlash2 ドラフタ（Nanbeige4.3-3B 用）は実装済みですが、この量子化モデルでは受理率が低く速くならないため、既定では使いません（`tools/bench-dflash.ts`）。

## 開発

```
npm ci
npm run typecheck && npm run typecheck:worker
npx vite build
npx vitest run tests/unit tests/integration   # 合成モデル・実 GPU・実通信（GPU が無ければ GPU テストはスキップ）
npm run test:cf-signaling                      # Cloudflare Worker 版シグナリング（wrangler dev をローカル起動）
NEUROMESH_REQUIRE_REAL=1 npm test              # Qwen3-0.6B などの実モデルテストを必須にする
NEUROMESH_REQUIRE_BROWSER=1 npm run test:e2e   # headless Edge / Chrome で WebGPU + WebRTC + OPFS
```

ベンチマーク:
- `tools/bench-spec.ts`: 投機デコード。
- `tools/profile.ts`: 1 トークンの時間内訳（GPU タイムスタンプ）。
- `tools/bench-browser.ts`: 実ブラウザ。

GitHub Actions（`.github/workflows/ci.yml`）は push と pull request ごとに、Ubuntu の上で上の型検査・ビルド・テストを実行します。
WebGPU テストには Mesa lavapipe を使います。

## ライセンス

MIT（[LICENSE](LICENSE)）。各モデルの重みは、それぞれの配布元のライセンスに従います。
