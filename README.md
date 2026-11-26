# Cloud LLM

Google ColabのGPUで大きなLLMを動かして、自分のMacから **ローカルのOpenAI互換API** として使うためのmacOSアプリとCLI。

![Cloud LLMの画面。左がモデルの一覧、右が選んだモデルの起動ボタンと接続先](docs/images/app-main.png)

手元に大きなGPUがなくても、アプリでモデルを選んで「起動」を押せば、ColabのGPU（L4 / A100 / G4）の確保から、
推論エンジンとモデルの準備、サーバの起動、Macへの接続までが自動で進む。
使えるようになったら、チャットアプリやコーディングエージェント（Hermesなど）を `http://127.0.0.1:18080/v1` につなぐだけで使える。

## できること

- **ワンクリックで起動**：GPUの確保 → エンジンの準備 → モデルのダウンロード → ロードまでを自動で進める。
  進み具合、GPUの使用率とVRAM、コンピューティングユニット（CU）の消費、ログを画面で見られる。
- **ひとつのURLで全部のモデル**：まとめURL `http://127.0.0.1:18080/v1` に、モデル名としてレシピのIDを指定する。
  止まっているモデルは、リクエストが来た時点で起動する。
- **OpenAI互換API**：チャット、ストリーミング、ツール呼び出し（`tool_calls`）に対応。APIキーは要らない。
- **CUの無駄づかいを防ぐ**：リクエストのない時間が続いたら、VMを自動で止める。起動に失敗したら、ログを保存してすぐ解放する。
- **大きなモデルも動く**：ディスクに入りきらないモデルは、ファイルをRAMとディスクに分けて置く（DeepSeek V4.1 Flashは346GB）。
- **外に公開しない**：APIはこのMacの`127.0.0.1`だけで待ち受け、ColabとはSSHでつなぐ。公開URLは作らない。

## 全体の流れ

```mermaid
flowchart LR
  subgraph mac["Mac"]
    client["チャットアプリ・エージェント"] -->|"OpenAI互換API"| gw["まとめURL<br/>127.0.0.1:18080"]
    app["Cloud LLMアプリ・CLI"] --- gw
  end
  subgraph colab["Google Colab（GPUのVM）"]
    agent["エージェント"] --> engine["推論エンジン<br/>Strata・vLLM・llama.cpp"]
  end
  hf[("Hugging Face")] -->|"モデル"| agent
  app -->|"colab CLIでVMを確保・停止"| agent
  gw -->|"SSHのポート転送"| engine
```

## 入っているモデル

| モデル | エンジン | GPU |
|---|---|---|
| Qwen3.8 Flash Next（軽量・品質） | Strata | L4 / G4 / A100 |
| Gemma 4 31B | vLLM | G4 / A100 |
| DeepSeek V4.1 Flash（abliterated） | llama.cpp | G4 |
| Swift 1.5（abliterated、256K） | Strata | G4 |

モデルは `recipes/*.json` に1ファイルずつ書いてあり、ファイルを足せば増やせる（詳しくは下の「レシピ」）。

## 必要なもの

- macOS 14以降、Xcode（Swift 6）
- [google-colab-cli](https://pypi.org/project/google-colab-cli/)（`uv tool install google-colab-cli`）で認証済みであること
- Colabの有料プラン（L4 / A100 / G4を使う）とコンピューティングユニット
- アクセスに同意が要るリポジトリ（gated）のモデルを使うときは、Hugging Faceのページで条件に同意し、このMacで
  `hf auth login` しておくこと（DeepSeek V4.1 Flash）

## ビルド

```sh
cd app
./scripts/build-app.sh          # app/build/Cloud LLM.app（CLIは Contents/MacOS/cloudllm）
swift run cloudllm list         # 開発中はこちらでも動く
```

## 使い方

アプリ：左でモデルを選び、GPUを選んで「起動」。進み具合（GPU確保 → エンジン準備 → ダウンロード → セットアップ →
起動 → ロード → 稼働中）、GPUの使用率とVRAM、CUの消費、ログが見られる。前回の起動にかかった時間も出る。

クライアントには次を設定する。

| 項目 | 値 |
|---|---|
| Base URL | `http://127.0.0.1:18080/v1`（まとめURL。全部のモデルで共通） |
| モデル名 | レシピのID（`swift15-abliterated`、`qwen38-strata-light`、`qwen38-strata-quality`、`gemma4-31b-quality`、`deepseek41-flash-abliterated`）。Qwenは`-uncensored`を付けた別名も使える（下の「拒否少なめ」） |
| APIキー | 不要（任意の文字列でよい） |

- 止まっているモデルにリクエストが来ると、アプリがそのモデルを起動する（設定で切れる）。起動中のリクエストには
  503（`Retry-After: 30`）を返し、本文のエラーメッセージに進み具合と残り時間の目安（前回の起動時間から）を入れる。
- 使えるようになったとき、起動できなかったとき、自動で止まったときにmacOSの通知が出る（初回に許可を聞かれる）。
- 起動に失敗したときは、VMのログを `~/.cloudllm/logs/<セッション名>/` に保存してから、VMをすぐ解放する。
  画面の「VMのログを開く」で開ける。
- モデルごとの直接のURL（`http://127.0.0.1:18081/v1` など。モデル名はエンジン側の名前）も、動いている間は使える。

CLI（まとめURLはアプリだけが持つので、CLIで起動したモデルは直接のURLで使う）：

```sh
cloudllm list
cloudllm run qwen38-strata-light        # 起動して接続を保つ。Ctrl-Cで停止（--keep でVMを残して抜ける）
cloudllm run swift15-abliterated        # G4・IQ3_S・256K・INT8 KV・MTP
cloudllm run gemma4-31b-quality --gpu A100-highmem   # GPUを選ぶ
cloudllm ping qwen38-strata-light       # 短い質問を送って応答を確認
cloudllm stop qwen38-strata-light
cloudllm status                         # 記録中のセッションとColabの残高
```

## レシピ

`recipes/*.json` が1モデル1ファイル。入っているのは次の5つ。

| レシピ（まとめURLでのモデル名） | GPU（左から順に確保を試す） | エンジン | 直接のURL |
|---|---|---|---|
| `deepseek41-flash-abliterated` | G4 | llama.cpp（b11899のビルド、Mix-256G） | `http://127.0.0.1:18083/v1` |
| `gemma4-31b-quality` | G4 → A100 80GB | vLLM（BF16） | `http://127.0.0.1:18082/v1` |
| `qwen38-strata-light` | L4 | Strata（IQ2_XS） | `http://127.0.0.1:18081/v1` |
| `qwen38-strata-quality` | G4 → A100 80GB | Strata（UD-Q4_K_XL） | `http://127.0.0.1:18081/v1` |
| `swift15-abliterated` | G4 | Strata（IQ3_S・256K・INT8 KV・MTP） | `http://127.0.0.1:18084/v1` |

Strataはv0.2.9のソースと公式エンジン0.1.55に固定。エンジンはColabが公式リリースから取得し、
レシピに固定したSHA-256・バージョン・対応GPUを確認して使う。MacにエンジンのZIPを用意する必要はない。
L4/G4はCUDA 13版、Qwen品質レシピのA100はsm_80を含むCUDA 12版を使う。

`gpu_options` の各GPUに `strata` / `vllm` / `llamacpp` の上書き（コンテキスト長やエンジンの引数など）を書ける。
`auto_stop_idle_minutes` を書いたレシピは、GPUごとの設定ではなくその分数で自動停止する。
`variants` は、まとめURLでの別名。別名で来たリクエストは同じモデルに届き、`request` の項目が足される。

### Swift 1.5（abliterated）

[SC117/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF](https://huggingface.co/SC117/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF)
のIQ3_S（2ファイル、合計83.55GB）。G4（RTX PRO 6000 Blackwell）専用。

- 最大コンテキストは262,144トークン（256K）。入力・思考・出力を合わせた上限で、RoPEの拡張はしない。
- KVはINT8。KV streamingをオフにし、全体をGPUに保持する。参照表（PLE）はRAMに置く。
- MTPは有効、`spec=4`、同時処理は1件。追加の拒否抑制ベクトルは読み込まない。
- samplingの初期値はtemperature 1.0 / top_p 0.95 / top_k 20 / min_p 0。リクエストで変更できる。
- 独立したポートを使うため、既存Qwenとポートが競合しない。画像入力は無効。
- エンジンとモデルの取得は、ほかのStrataレシピと同様に並列で進む。モデルもダウンロード中にSHA-256を確認する。

`strata.kv`、`kv_streaming`、`parallel`はsetupの設定、`spec`と`ple_io`は生成されたエンジン設定に反映する。
`sampling`もレシピから設定できる。SwiftのPLEが入っているファイルはStrata自身が検出する。

### Qwenの「拒否少なめ」（`-uncensored`）

Strataの実験的な機能 experimental speed projection を使う。拒否の方向を打ち消す480KBの制御ベクトルで、
setupの `--experimental-speed-projection on` で読み込む。

- 2つのQwenレシピはこのベクトルを読み込み、既定ではオフにしている（`strata.speed_projection`）。
  - オフは、Strataの実行設定に `"sampling": {"experimental_speed_projection": false}` を書いて実現している。
- まとめURLで `qwen38-strata-light-uncensored` / `qwen38-strata-quality-uncensored` を指定すると、
  そのリクエストだけオンになる（`"experimental_speed_projection": true` を足して送る）。
  - 直接のURLにつなぐときは、この項目を自分でリクエストに入れる。
- Strataの測定では、拒否は50回中50回から1回に減る。普通の文章も少し変わる。
  - 次のトークンの第一候補が入れ替わる位置は10%。
  - perplexityは、コードで+15%、文書で+2.3%、チャットで+0.4%。
  - ロールプレイ向けで、コーディングは元の名前のほうがよい。
- 同じVMでオンとオフを切り替えると、会話のキャッシュを捨てて読み直す。
- Strataのsetupがこのベクトルを読み込むのは、Strata自身のQwenファイル（`family: qwen`）だけ。
  - UnslothのUD-Q4_K_XL（品質レシピ）は「未検証」として外される。
  - 中身は同じQwen3.8-Flash-Nextなので、エージェントがsetupのこの判定にUnslothを足してから実行する。
GPU名は `colab new --gpu` が受け付けるもの（T4, L4, G4, H100, A100）だけ。ほかの名前はCLIが黙ってA100にするので、
読み込み時にエラーにしている。

GemmaのA100では、vLLMのfp8 KVキャッシュが使えない（A100のsm_80では非対応で、SM89以上が要る）ため、bf16のままにしている。
そのぶんコンテキストは32Kにしている（KVキャッシュは55,386トークン分で、64Kは入らない）。

### DeepSeek V4.1 Flash（abliterated）

[orcarouter/DeepSeek-V4.1-Flash-1017-abliterated-GGUF](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1017-abliterated-GGUF)
のMix-256G（エキスパート約3.4ビット、作者の測定で元モデルと次トークン一致93.7%）。

- ファイル構成：本体5,520億パラメータに、Engramという1,960億パラメータの参照表が付く。ファイルは合計346.5GB。
  - Engramは110.6GBのファイル1本。1トークンで48行しか読まないので、ディスクに置いて必要な行だけ読む。
- 置き場所：G4のディスクの空きは207GBしかないので、ファイルを分けて置く。
  - ディスク（204GB、残り約3GB）：Engramと、GPUに載せる層のファイル
  - RAM（`/dev/shm`、142GB）：CPUで計算する層のファイル（`download.in_ram`）
  - CPU側のエキスパートはRAMの上でそのまま計算するので、RAMを二重には使わない（`--no-repack`）。
  - どの層をCPUに置くかは、エージェントがGGUFのヘッダーから決める（CPU 147GB、GPU 88.6GB）。
- エンジン：llama.cppのb11899（2026-10-26のリリース）。DeepSeek V4.1への対応は、10月25日に本家にマージされた（[ggml-org/llama.cpp#31086](https://github.com/ggml-org/llama.cpp/pull/31086)）。
  - このコミットを、ダウンロードと並行してVMでビルドする（G4で約3分、ダウンロードの12分に隠れる）。
- Hugging Faceのトークン：このMacの`hf auth login`のトークンを、SSHがつながってからVMに送る。
  - `colab exec --env`で渡すと、colab CLIの履歴（`~/.config/colab-cli/`）にコードとして残ってしまうため。
- 自動停止：起動に約20分（約3CU）かかるので、このレシピだけ45分にしている。

## 実測

2026-10-18、クリックから「稼働中」まで。以下のQwenの実測は更新前のStrata 0.1.45によるもの。
Strata 0.1.55とSwiftのColab実測はまだ行っていない。

| レシピ | GPU | 起動まで | 内訳 | 生成速度 | 最初のトークン |
|---|---|---|---|---|---|
| Qwen軽量 | L4 | 7分8秒 | DL 68GB 4分46秒（MTPの準備はこの間に済む）、Strataのセットアップ 11秒、ロード 2分3秒 | 約51 tok/s | 1.0秒 |
| Gemma 4 31B | G4 | 5分40秒 | DL 62.6GB 3分23秒、vLLMのロード 2分9秒 | 約23 tok/s | 0.6秒 |
| Qwen品質 | G4 | 10分19秒 | DL 111GB 5分44秒（SHA-256とMTPの準備はこの間に済む）、セットアップ 19秒、ロード 4分9秒 | 約96 tok/s | 0.9秒 |
| Gemma 4 31B | A100 80GB | 9分2秒 | GPU確保 1分23秒（混んでいた）、DL 62.6GB 3分、vLLMのロード 4分30秒（torch.compile 94秒を含む） | 約22 tok/s | — |
| Qwen品質 | A100 80GB | 10分20秒 | DL 111GB 5分16秒、セットアップ 32秒、ロード 4分12秒 | 約80〜92 tok/s | — |
| DeepSeek V4.1 Flash | G4 | 21分41秒 | DL 346GB 11分47秒（llama.cppのビルド2分34秒はこの間に済む）、ロード 9分34秒 | 約16〜22 tok/s | — |

どの組み合わせでもOpenAI形式のツール呼び出し（`tool_calls`）が返ることを確認済み。Qwen軽量をまとめURLへのリクエストで起動した回は、リクエストから使えるようになるまで6分49秒だった。DeepSeekの行も、2026-10-26にまとめURLへのリクエストから測った。
Gemmaの測定と確認（下の長いプロンプトの表も）は、Gemma 4 31Bと同じ構造で重みだけが違うモデルで行った。計算量は同じなので、速さもそのまま当てはまる。

長いプロンプト（このリポジトリのソースをシステムプロンプトに入れて測った。L4はまとめURL経由、A100は直接のURL）：

| レシピ | GPU | プロンプト | 最初のトークンまで | 読み込みの速さ | 続きの質問の最初のトークン | 生成速度 |
|---|---|---|---|---|---|---|
| Qwen軽量 | L4 | 7,017トークン | 32.9秒 | 213 tok/s | 0.8秒 | 63.5 tok/s |
| Qwen軽量 | L4 | 27,420トークン | 59.8秒 | 459 tok/s | 0.7秒 | 64.6 tok/s |
| Qwen品質 | A100 80GB | 7,019トークン | 28.5秒 | 247 tok/s | 0.6秒 | 80.2 tok/s |
| Qwen品質 | A100 80GB | 27,400トークン | 55.1秒 | 497 tok/s | 0.5秒 | 91.7 tok/s |
| Gemma 4 31B | A100 80GB | 7,874トークン | 3.6秒 | 2,195 tok/s | 3.6秒 | 23.2 tok/s |
| Gemma 4 31B | A100 80GB | 22,626トークン | 9.5秒 | 2,376 tok/s | 9.4秒 | 21.8 tok/s |
| DeepSeek V4.1 Flash | G4 | 9,072トークン | 1分41秒 | 96 tok/s（2回目は200） | 5.3秒 | 約17〜20 tok/s |
| DeepSeek V4.1 Flash | G4 | 20,220トークン | 3分52秒 | 89 tok/s（2回目は282） | 4.3秒 | 約21〜22 tok/s |

「続きの質問」は、同じシステムプロンプトに前の答えと次の質問を足したもの（エージェントが次に送る形）。

- DeepSeekは、初めて読む文章が遅い。同じ文章でも2回目は約3倍速い（2万トークンの回）。
  - 9,072トークンの回は、その前の書き写しのテストで前半の約半分を読んだあとに測った。
  - 遅い原因は計算ではない。文章の言い回しに対応するEngramの行を、ディスクから1行ずつ読むところで時間がかかっている。
  - 同じキャラクター設定やシステムプロンプトを使い続けるほど、その行がメモリに残って速くなる。
  - 続きの質問は前半を覚えているので、数秒で返る。書き写しのテスト（16回）では文字化けは出なかった。

- Strata（Qwen）は読み込みが遅い（L4でもA100でも約200〜500 tok/s）。ただし前半を覚えているので、待つのは最初の1回だけになる。
  システムプロンプトが毎回変わる（時刻を入れるなど）と、毎回最初から読み直しになる。
- vLLM（Gemma）は読み込みが速い（A100で約2,300 tok/s）。ただし続きの質問も同じだけ待つ。vLLMのprefix cacheは有効だが、
  このテストで読んだトークンのうちキャッシュに当たったのは25%だけだった。Gemma 4は60層のうち50層が直近1024トークン
  だけを見る層なので、長い前半を使い回せていないのだと思われる。会話が2万トークンなら毎回10秒ほどかかる。

## しくみ

- **VM確保**：`colab new`。レシピのGPUを順に試す（確保を断られたら次のGPU）。
- **エージェント起動**：確保の直後に `colab exec`。エージェント本体とジョブ（job.json）は実行するコードに埋め込んで送る。
  エージェントの最初の出力が届くまでは、ほかのcolab CLIプロセス（SSHなど）を動かさない。新しいカーネルへの
  `colab exec` は、横でSSHのプロキシが動き出すと接続が切れることがあった。届かなければ一度だけやり直す。
  VMの上ではエージェントは1つしか動かない（ロックを取る）ので、やり直しで2つ動くことはない。
- **接続**：`colab ssh --proxy-mode` をProxyCommandにしたSSHを1本張り、APIのポートをMacの127.0.0.1に転送する。
  ColabはVM1台につきSSHを1本しか受け付けないので、状態の取得とファイル転送も同じ接続に相乗りする（ControlMaster）。
  切れたらつなぎ直す（プロキシを落とした試験では4秒で戻った）。公開URLは作らない。
- **まとめURL**：アプリの中の小さなHTTPプロキシ（`127.0.0.1:18080`）。リクエストの `model` でレシピを選び、
  そのモデルのポートフォワードに流す（`model` はエンジン側の名前に書き換える）。応答はそのまま流すので、
  ストリーミングもそのまま届く。リクエストでVMが起動するので、ほかのWebサイトから叩かれて課金されないように、
  WebページからのリクエストはこのMacで開いたページ（`Origin` がlocalhost）のものだけ受け付け、`Host` もこのMacの名前に限る。
- **llama.cppのエンジン**：レシピの`llamacpp.commit`をVMでビルドする（ダウンロードと並行）。
  - GPUに載せきれないモデルは、`download.in_ram`のファイルをRAMに置く。そのファイルにある層のエキスパートは、CPUで計算する。
  - 起動時にGPUのメモリが足りなかったら、GPUに載せる層を減らしてやり直す（2回まで）。
- **VMエージェント**（`agent/cloudllm_agent.py`）：カーネル内で、エンジンの準備、
  Hugging Faceからの並列ダウンロード（Strataのsetupは1本で落とすため、先に並列で落として `--gguf-dir` で渡す）、
  サーバの起動をして、`/content/cloudllm/status.json` に状態を書き続ける。カーネルが動き続けることがセッションの生存維持になる。
- **自動停止**：リクエストのない時間が、GPUごとに決めた分数（既定はL4が60分、G4とA100が20分）を超えると、
  エージェントがVMを自分で解放する（`google.colab.runtime.unassign()`）。最長稼働時間（既定8時間）でも止まる。
  Macがスリープしていても止まる。分数は「止めずに待つ費用」と「止めて次にまた起動する費用（起動にかかる時間と、
  待たされる手間）」が釣り合うあたりを目安にしている（スキーレンタル問題と同じ形）。待つ手間を同じに見積もっても、
  時給の高いGPUほど早く止めたほうが得になる。
- **失敗したとき**：アプリはエラーを見たらVMのログを保存してすぐ解放する。アプリが見ていないとき（Macのスリープ中など）は、
  エージェントが5分待ってから自分で解放する。
- **Strataのエンジン**：`strata.engine_package` に固定した公式Linuxパッケージを、モデルと並行してColabで取得する。
  SHA-256とメタデータを確認し、CUDAライブラリごと配置する。A100用のパッケージはGPU設定で上書きする。
  自前ビルドが必要なら `tools/build_strata_engine.py` を使い、`engine_package` の代わりに従来の `engine_zip` を指定できる。
- 状態や設定は `~/.cloudllm/`（`settings.json`、`sessions.json`、`start-history.json`、`logs/`、SSH鍵、制御ソケット）。

## 注意

- Colabの利用規約上、APIは自分のアプリから使う個人用途にとどめ、エンドポイントを他人に公開しないこと。
- Colabの8080番ポートはColab自身が使っているので、サーバは8081/8082で動かしている。
- まとめURLはアプリが動いている間だけ使える（ウィンドウを閉じてもメニューバーに残る。終了すると使えない）。
- アプリを終了してもVMは動き続ける（終了時に止めるか聞く）。止め忘れても自動停止が効く。
- アプリとCLIで同じセッションに同時につながない（ColabはVM1台にSSH1本なので、どちらかの接続が切れる）。
- DeepSeek V4.1 Flashは、標準では考えてから答える（thinking）。止めたいときは、リクエストに`"chat_template_kwargs": {"enable_thinking": false}`を付ける。

## 作者

コードと文書は、Claude（AnthropicのAI）が書いた。
