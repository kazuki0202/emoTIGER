# emoTIGER

Music4All の同じ再生履歴を使い、TIGER、SASRec、GRU4Rec、P5 で次の1曲を予測します。既定の TIGER は Qwen3-Omni の感情要約を FLAN-T5-XL で埋め込んだ Semantic ID を使います。

## 最初の実験

Windows のコマンドプロンプト（`cmd.exe`）を開き、次のコマンドを実行します。Python 3.10 以上を使用します。

```cmd
cd /d "C:\Users\kazuk\lab\emoTIGER"
python -m pip install -r requirements.txt
python main.py check
python main.py run tiger
```

要約モデルは `--summary qwen`、`--summary gemma`、`--summary voxtral` で切り替えます。埋め込みは `--embedding flant5xl`（既定）と `--embedding openai` から選べます。

| 要約モデル | FLAN-T5-XL の ID | OpenAI の ID |
| --- | --- | --- |
| [Qwen3-Omni](output/summaries/qwen/) | 作成済み | 作成済み |
| [Gemma 4](output/summaries/gemma/) | 作成済み | 未作成 |
| [Voxtral](output/summaries/voxtral/) | 作成済み | 未作成 |

作成済みの組み合わせはすぐに使用できます。通常の学習・評価には音源、歌詞、API キーは不要です。P5 の初回学習には事前学習済みの T5 とトークナイザーが必要です。キャッシュにない場合は初回に取得します。

[コマンド.txt](コマンド.txt) に4モデルの比較、最低履歴長の変更、分割や Semantic ID の再作成方法をまとめています。[実験条件と移行内容](docs/実験条件.md) でデータ件数と評価方法を確認できます。

## 次曲を全件予測してから履歴長で絞り込む

train・validation・test は、同じセッションに先行曲が1曲以上ある全件が対象です。例えば test で A から G まで順に聴いた場合、A から B、AB から C、最後は ABCDEF から G を予測します。入力に使うのはその時点までに実際に聴いた曲です。

各モデルの `predictions.jsonl` に全件を保存します。次の例では、1・5・10曲以上の評価を行った後、同じ予測を使って7曲以上の結果を追加します。各予測を1件として平均します。

```cmd
python main.py check -c history10
python main.py run -c history10
python main.py evaluate -c history10 --min-history 7
```

`history10.yaml` の新しい保存先は `output/recommendations/history10_all/qwen/openai/` です。旧 `history10` の予測には各ユーザーの最初の対象曲しかありません。validation の対象も変わったため、新方式では学習から実行します。既存の分割ファイルと Semantic ID は再利用できます。

## YAML で条件を切り替える

[tiger_template.yaml](config/model/tiger_template.yaml) に、旧実験の TIGER のパラメータと現行の次曲評価条件をまとめています。Qwen と FLAN-T5-XL の Semantic ID を使い、同じセッションの直近20曲までを入力します。test では先行1曲から対象にします。

[history10.yaml](config/model/history10.yaml) は Qwen と OpenAI の Semantic ID を使った4モデル比較です。入力上限は20曲、test の最低先行曲数は1・5・10曲です。TIGER の学習率は 0.001、計算精度は FP32 です。

以下の例ではテンプレートを新しいファイルにコピーします。コピーしたファイルを編集して保存し、`check` で確認してから `run` を実行します。

```cmd
copy /-Y "config\model\tiger_template.yaml" "config\model\trial01.yaml"
notepad "config\model\trial01.yaml"
python main.py check -c trial01
python main.py run -c trial01
```

`-c trial01` は `--config config\model\trial01.yaml` の短縮形です。コピー先のファイル名が保存先の実験名になります。既存の Semantic ID ファイルを直接指定する例は [custom_ids.yaml](config/model/custom_ids.yaml)、設定項目の一覧は [実験条件](docs/実験条件.md#5-yaml-の設定項目) にあります。結果と一緒に保存される `config.yaml` も再実行に使えます。

## TIGER のパラメータをまとめて比較する

[tiger_sweep.yaml](config/model/tiger_sweep.yaml) の `sweep` に候補を並べます。以下の例では学習率とドロップアウト率の組み合わせを4通り試します。最初の条件は [tiger_template.yaml](config/model/tiger_template.yaml) と同じです。

```yaml
sweep:
  learning_rate: [0.001, 0.0005]
  architecture:
    dropout: [0.1, 0.2]
```

```cmd
cd /d "C:\Users\kazuk\lab\emoTIGER"
python main.py check -c tiger_sweep --jobs 2
python main.py run -c tiger_sweep --jobs 2
type "output\recommendations\tiger_sweep\qwen\flant5xl\comparison.csv"
```

`--jobs` は同時に実行する条件数の上限です。省略すると1条件ずつ実行します。各プロセスがデータとモデルを保持し、`device: auto` では同じGPUを使うため、メモリに合わせて調整してください。`--output` で指定したフォルダに直接 `comparison.csv` と条件別のフォルダを保存できます。

```cmd
python main.py run -c tiger_sweep --jobs 2 --output "output\recommendations\lr_dropout"
```

全組み合わせのうち特定の条件だけを試す場合は、上の `sweep` を次のように置き換えます。各条件で省略した値は共通の `tiger` 設定を引き継ぎます。

```yaml
sweep:
  - name: baseline
  - name: lower_lr
    learning_rate: 0.0005
  - name: more_dropout
    architecture:
      dropout: 0.2
```

各条件で validation loss が最小のモデルを選び、同じ test 対象者で Recall・NDCG を計算します。`comparison.csv` は条件が完了するたびに更新されます。`delta_Recall@10` などの列は、同じ `min_history` における先頭条件との差です。例えば `0.012` は1.2ポイントの向上を表します。学習の経過は各条件の `tiger\run.log` で確認できます。[実験条件](docs/実験条件.md#tiger-の一括比較) に再開と再評価の手順をまとめています。

## 学習曲線を見る

実験名を指定すると、[learning_curve.py](learning_curve.py) が `output\recommendations\実験名` 以下の結果をまとめて `learning_curve.html` に保存します。`--open` を付けるとブラウザで開きます。学習や評価は実行せず、Python の標準ライブラリだけで動きます。

```cmd
cd /d "C:\Users\kazuk\lab\emoTIGER"
python learning_curve.py history10_all --open
```

モデルや一括比較の条件は画面上部で選択します。グラフでエポックごとの損失を確認でき、検証損失が最小の点には丸印が付きます。各系列はチェックボックスで切り替えられます。SASRec と GRU4Rec は訓練と検証で損失の計算方法が異なるため、それぞれの推移を確認してください。

モデルのフォルダ、`training.json`、`run.log` も直接指定できます。次の例は TIGER だけを表示します。

```cmd
python learning_curve.py "output\recommendations\default\qwen\flant5xl\tiger" --open
```

各エポックの完了時に `training.json` の `history` に訓練損失と検証損失を記録します。学習中は表示コマンドを再実行すると、最新の記録まで反映されます。旧形式の結果では、同じフォルダの `run.log` から検証損失を取得します。ログがなければ最良・最終エポックの検証損失だけを表示し、欠損区間は補間しません。

## ファイルの場所

| 場所 | 内容 |
| --- | --- |
| `config/model/` | 共通条件、4モデル、要約、埋め込み、RQ-KMeans の YAML |
| `config/prompt/` | 感情要約と P5 のプロンプト |
| `data/music4all/` | 再生履歴、曲情報 |
| `output/summaries/<要約モデル>/summaries.jsonl` | 各曲の感情要約 |
| `output/embeddings/<入力>/<埋め込み>/` | 埋め込みと曲 ID の対応表 |
| `output/semantic_ids/<入力>/<埋め込み>/` | Semantic ID とコードブック（保存済みの場合） |
| `data/sequences/temporal.npz` | 共通分割とセッション内の入力範囲 |
| `script/models/` | 推薦モデルと負例サンプリング |
| `script/` | 前処理、学習、予測、評価 |
| `output/recommendations/<実験名>/<入力>/<埋め込み>/<モデル>/` | 学習結果、全件の予測、最低履歴長別の指標 |
| `old/<旧フォルダ名>/` | 元の生成ログや旧形式の ID など |

入力は `qwen`、`gemma`、`voxtral` または `metadata` です。`output` には実験の入力も含まれます。学習結果だけを整理する場合は `output/recommendations` を対象にしてください。

同じ学習コマンドを再実行すると、完了したエポックから再開します。別の実験を始めるときは `--name trial2` のように保存先を分けます。実験名は `--name`、YAML の `name`、指定したファイルの拡張子を除いた名前の順で決めます。どれも省略すると `default` です。
