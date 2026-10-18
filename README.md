# Cloud LLM

Google ColabのGPUでLLMを動かして、MacからOpenAI互換APIとして使うためのツール。
Macアプリ（とCLI）でモデルを選んで起動すると、Colab VMの確保、エンジンとモデルの準備、サーバの起動まで自動で進み、
`http://127.0.0.1:<ポート>/v1` で使えるようになる。チャットアプリやHermesなどのエージェントはこのURLにつなぐ。

## 必要なもの

- macOS 14以降、Xcode（Swift 6）
- [google-colab-cli](https://pypi.org/project/google-colab-cli/)（`uv tool install google-colab-cli`）で認証済みであること
- Colabの有料プラン（L4 / A100 / G4を使う）とコンピューティングユニット

## ビルド

```sh
cd app
./scripts/build-app.sh          # app/build/Cloud LLM.app（CLIは Contents/MacOS/cloudllm）
swift run cloudllm list         # 開発中はこちらでも動く
```

## 使い方

アプリ：左でモデルを選び、GPUを選んで「起動」。進み具合（GPU確保 → エンジン準備 → ダウンロード → セットアップ →
起動 → ロード → 稼働中）、GPUの使用率とVRAM、CUの消費、ログが見られる。「稼働中」になったら、表示されたBase URLと
モデル名をクライアントに設定する。APIキーは不要（任意の文字列でよい）。

CLI：

```sh
cloudllm list
cloudllm run qwen38-strata-light        # 起動して接続を保つ。Ctrl-Cで停止（--keep でVMを残して抜ける）
cloudllm ping qwen38-strata-light       # 短い質問を送って応答を確認
cloudllm stop qwen38-strata-light
cloudllm status                         # 記録中のセッションとColabの残高
```

## レシピ

`recipes/*.json` が1モデル1ファイル。v1に入っているのは次の3つ。

| レシピ | GPU（左から順に確保を試す） | エンジン | URL |
|---|---|---|---|
| `qwen38-strata-light` | L4 | Strata（IQ2_XS） | `http://127.0.0.1:18081/v1` |
| `qwen38-strata-quality` | G4 → A100 80GB | Strata（UD-Q4_K_XL） | `http://127.0.0.1:18081/v1` |
| `gemma4-31b-quality` | G4 → A100 80GB | vLLM（BF16） | `http://127.0.0.1:18082/v1` |

実測（2026-10-18、CLIで起動。クリックから「稼働中」まで）：

| レシピ | GPU | 起動まで | 内訳 | 生成速度 | 最初のトークン |
|---|---|---|---|---|---|
| Qwen軽量 | L4 | 7分8秒 | DL 68GB 4分46秒（MTPの準備はこの間に済む）、Strataのセットアップ 11秒、ロード 2分3秒 | 約51 tok/s | 1.0秒 |
| Gemma 4 31B | G4 | 5分40秒 | DL 62.6GB 3分23秒、vLLMのロード 2分9秒 | 約23 tok/s | 0.6秒 |
| Qwen品質 | G4 | 10分19秒 | DL 111GB 5分44秒（SHA-256とMTPの準備はこの間に済む）、セットアップ 19秒、ロード 4分9秒 | 約96 tok/s | 0.9秒 |

3つともOpenAI形式のツール呼び出し（`tool_calls`）が返ることを確認済み。

`gpu_options` の各GPUに `strata` / `vllm` の上書き（コンテキスト長やvLLMの引数など）を書ける。
GPU名は `colab new --gpu` が受け付けるもの（T4, L4, G4, H100, A100）だけ。ほかの名前はCLIが黙ってA100にするので、
読み込み時にエラーにしている。

## しくみ

- **VM確保**：`colab new`。レシピのGPUを順に試す。
- **エージェント起動**：確保の直後に `colab exec`。エージェント本体とジョブ（job.json）は実行するコードに埋め込んで送る
  （新しいカーネルへの `colab exec` は、ほかのcolab CLIプロセスと同時に走ると固まることがあったため、最初に単独で実行する）。
- **接続**：`colab ssh --proxy-mode` をProxyCommandにしたSSHを1本張り、APIのポートをMacの127.0.0.1に転送する。
  ColabはVM1台につきSSHを1本しか受け付けないので、状態の取得とファイル転送も同じ接続に相乗りする（ControlMaster）。
  公開URLは作らない。
- **VMエージェント**（`agent/cloudllm_agent.py`）：カーネル内で、エンジンの準備、
  Hugging Faceからの並列ダウンロード（Strataのsetupは1本で落とすため、先に並列で落として `--gguf-dir` で渡す）、
  サーバの起動をして、`/content/cloudllm/status.json` に状態を書き続ける。カーネルが動き続けることがセッションの生存維持になる。
- **自動停止**：リクエストが設定時間（既定30分）なければ、エージェントがVMを自分で解放する（`google.colab.runtime.unassign()`）。
  最長稼働時間（既定8時間）でも止まる。Macがスリープしていても止まる。
- **Strataのエンジン**：Linux用のビルド済みエンジンが配布されていないため、`tools/build_strata_engine.py` でColab上で
  一度ビルドしたzip（sm_80/89/90/120入り）を `engine-cache/` に置き、起動のたびにVMへ送る。zipはgitに入れない（チェックサムだけ）。
- 状態や設定は `~/.cloudllm/`（`settings.json`、`sessions.json`、SSH鍵、制御ソケット）。

## 注意

- Colabの利用規約上、APIは自分のアプリから使う個人用途にとどめ、エンドポイントを他人に公開しないこと。
- Colabの8080番ポートはColab自身が使っているので、サーバは8081/8082で動かしている。
- アプリを終了してもVMは動き続ける（終了時に止めるか聞く）。止め忘れても自動停止が効く。
