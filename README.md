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

`main.py` は起動時にプロジェクトルートの `.env` を自動で読み込みます。OpenAI API を使う場合は、そこに `OPENAI_API_KEY` を設定してください。既存の環境変数を優先し、`.env` がない場合も通常どおり動作します。キーの値はログや実験設定に保存しません。

| 要約モデル | FLAN-T5-XL の ID | OpenAI の ID |
| --- | --- | --- |
| [Qwen3-Omni](output/summaries/qwen/) | 作成済み | 作成済み |
| [Gemma 4](output/summaries/gemma/) | 作成済み | 作成済み |
| [Voxtral](output/summaries/voxtral/) | 作成済み | 作成済み |

作成済みの組み合わせはすぐに使用できます。通常の学習・評価には音源、歌詞、API キーは不要です。P5 の初回学習には事前学習済みの T5 とトークナイザーが必要です。キャッシュにない場合は初回に取得します。

[コマンド.txt](コマンド.txt) に4モデルの比較、最低履歴長の変更、分割や Semantic ID の再作成方法をまとめています。[実験条件と移行内容](docs/実験条件.md) でデータ件数と評価方法を確認できます。

## Qwen3-1.7B をフルファインチューニングする

次曲推薦の比較用に、事前学習済みの [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/commit/8d4744f9e13072f4920c326350fa81eedb74eae9) を専用の [finetune.py](finetune.py) で学習します。TIGER は従来どおり `python main.py run tiger` で初期値から学習できます。`python main.py run all` は従来の4モデルだけを実行します。

```cmd
cd /d "C:\Users\kazuk\lab\emoTIGER"
python finetune.py check
python finetune.py run
type "output\finetune\qwen3_finetune\qwen\flant5xl\min1\evaluation.json"
```

`check` は重みを取得せず、分割・曲集合・実行デバイス・実効バッチサイズを確認します。初回の学習でモデルを取得します。感情要約用の Qwen3-Omni と次曲予測用の Qwen3-1.7B は別のモデルです。`--summary` と `--embedding` は既存の Semantic ID を選びます。

- **入力と正解**　TIGER と同じ Semantic ID の各階層に専用トークンを割り当て、Qwen3 の語彙に追加します。同一セッションの直近20曲までを時系列順に並べ、区切りの後で次の1曲を生成します。損失は正解曲のコードだけで計算し、埋め込みを含む全パラメータを更新します。
- **学習と選択**　train の全例で学習し、各エポックで validation 全件の平均損失を比較します。最良の重みを `best.pt`、再開用の重みと最適化状態を `last.pt` に保存します。同じ設定で再実行すると完了したエポックから再開します。
- **予測と集計**　最良の重みでカタログ内の曲に限定したビーム探索を行います。test は先行1曲から全件を `predictions.jsonl` に保存します。`python finetune.py evaluate --min-history 5` は同じ予測から、入力を20曲に切り詰める前の履歴が5曲以上の例を集計します。

[専用設定](config/model/qwen3_finetune.yaml) の既定は最大3エポック、学習率 `1e-5`、AdamW、8件ずつ16回の勾配累積です。対応する CUDA 環境では学習の一部に BF16 を使います。FP32 の重み、勾配、AdamW の状態だけで概算約27 GB を使い、さらに中間結果のメモリが必要です。保存先には一時ファイルを含めて約50 GB 以上の空きを見込んでください。

GPU メモリが不足する場合は設定をコピーして `qwen3.batch_size` を下げ、`gradient_accumulation_steps` を増やすと実効バッチサイズを維持できます。`optimizer: adafactor` で最適化状態を小さくする方法もあります。予測時のメモリは `prediction_batch_size` で調整できます。学習条件を変えるときは別の設定ファイル名か `--name` を使います。実行例は [コマンド.txt](コマンド.txt) の 3b にあります。

## 次曲を全件予測してから履歴長で絞り込む

train・validation・test は、同じセッションに先行曲が1曲以上ある全件が対象です。例えば test で A から G まで順に聴いた場合、A から B、AB から C、最後は ABCDEF から G を予測します。入力に使うのはその時点までに実際に聴いた曲です。

各モデルの `predictions.jsonl` に全件を保存します。次の例では、1・5・10曲以上の評価を行った後、同じ予測を使って7曲以上の結果を追加します。各予測を1件として平均します。

評価には Recall@K・NDCG@K に加え、`CatalogCoverage@K`（対象予測の上位 K 曲に登場した異なる曲数 ÷ 全候補曲数）を保存します。Coverage は予測ごとの平均ではなく、履歴長別・ユーザー群別に推薦曲の和集合から計算します。作成済みの予測にも `evaluate` で追加でき、TIGER の一括比較 CSV にも出力します。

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

[tiger_sweep.yaml](config/model/tiger_sweep.yaml) は学習率、ヘッド数、埋め込み次元、エンコーダー層数、デコーダー層数、中間次元を各2通り、計64条件で比較します。比較する条件を学習率とドロップアウト率の4通りに絞る場合は、`sweep` 全体を以下に差し替え、別の出力先を使います。

```yaml
sweep:
  learning_rate: [0.001, 0.0005]
  architecture:
    dropout: [0.1, 0.2]
```

```cmd
cd /d "C:\Users\kazuk\lab\emoTIGER"
python main.py check -c tiger_sweep --jobs 1
python main.py run -c tiger_sweep --jobs 1
type "output\recommendations\tiger_sweep\qwen\flant5xl\comparison.csv"
```

`--jobs`（別名 `--njobs`）は同時に実行する条件数の上限です。GPU 1枚ならまず1条件ずつ試してください。`device: auto` の複数プロセスは同じ GPU と VRAM を共有します。TIGER は各条件内でも複数の履歴をまとめてビーム探索します。`--output` を指定すると、そのフォルダに直接 `comparison.csv` と条件別のフォルダを保存します。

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

各条件で validation loss が最小のモデルを選び、同じ test 全件の予測から Recall・NDCG を計算します。`comparison.csv` は条件が完了するたびに更新されます。`delta_Recall@10` などの列は、同じ `min_history` における先頭条件との差です。例えば `0.012` は1.2ポイントの向上を表します。各条件の `tiger\run.log` には学習秒数、検証秒数、予測の進捗と毎秒の処理件数が出ます。[実験条件](docs/実験条件.md#tiger-の一括比較) に再開と再評価の手順をまとめています。

## Google Colab 専用モードで高速に学習する

研究室サーバーと同じ分割・候補曲・バッチサイズ・評価指標・チェックポイント互換性を保ったまま、Colab の GPU（L4 / A100 / T4）向けに実行処理を高速化する `--colab` モードを用意しています。通常実行（`--colab` なし）の挙動は変わりません。

- **CUDA TF32 と cuDNN 自動最適化**　L4 / A100 で FP32 学習・全件検証・ビーム探索の行列演算に Tensor Core を使用します。
- **P5 の高速前処理とバッチ化ビーム探索**　曲コードのトークン配列を事前計算し、KV キャッシュ付きの複数クエリ一括ビーム探索で test 全件予測を高速化します。
- **検証・予測バッチの自動拡大**　GPU メモリ容量に応じて validation と TIGER・P5 のビーム探索の同時処理件数を引き上げます。

初回のみ、手元の `cmd.exe` で学習に必要な入力データを ZIP にまとめ、Google Drive の `マイドライブ/emoTIGER/colab_inputs.zip` に配置します。

```cmd
cd /d "C:\Users\kazuk\lab\emoTIGER"
tar -a -c -f "colab_inputs.zip" "data\music4all" "data\sequences" "output\semantic_ids"
```

Colab では [colab_train.ipynb](colab_train.ipynb) を開いて上から実行するか、通常のコマンドに `--colab` を付けます。

```cmd
python main.py check -c history10 --colab
python main.py run -c history10 --colab
python main.py run -c tiger_sweep --jobs 2 --colab
```

Google Drive の `recommendations` に保存された学習済みモデルと予測は、手元の PC や研究室サーバーにコピーして `--colab` なしでそのまま再開・再評価・学習曲線表示に使えます。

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

## MUSE で Semantic ID と感情距離を評価する

`data/emoeval/muse_dataset.csv` の Valence・Arousal・Dominance（タグ由来の3軸）を使います。Music4All の `id_metadata.csv` と Spotify ID で照合し、両側で一対一に対応する曲だけを採用します。重複した Spotify ID は、同じ曲の二重計上や異なる感情値の混在を避けるため除外します。曲名の近似照合や行位置による補正は行いません。

```cmd
python emoeval.py --target muse --all
type "output\emoeval\muse\code_sharing.csv"
```

比較する全 Semantic ID に共通する曲集合で各軸を標準化します。末尾の重複解消用コードを除いた量子化階層について、`prefix`（先頭から指定階層まで一致）と `level`（前の階層によらず、その階層のコードが一致）を調べます。コードの整数値自体の差は距離として使いません。

`code_sharing.csv` の `shared_rms_l2_z` は共有ペア、`different_rms_l2_z` は非共有ペアの標準化ユークリッド距離の二乗平均平方根です。`reduction_pct_z` が正なら、共有ペアの感情距離が小さいことを表します。全ての異なる曲の非順序ペアを等しく重み付けし、これらの距離は標本抽出せず厳密計算します。元スケールの距離も併記します。

検定ではコードとクラスタサイズを固定し、曲の3軸ベクトルをまとめて999回シャッフルします。「共有ペアの標準化二乗距離がランダム対応より小さい」という片側検定で、全手法・全階層の `prefix` と `level` をまとめて Holm 補正した値を `p_value_holm` に保存します。ペアは曲を共有して独立ではないため、ペア単位の独立性は仮定しません。`--permutations 0` で検定を省略できます。

対応表は `matched_tracks.csv`、既存の共有深度別指標は `comparison.csv`、入力ハッシュ・対象曲数・乱数条件を含む全結果は `summary.json` に保存します。距離の縮小は MUSE のタグ由来感情との対応を示すもので、聴取者による直接評定や推薦精度とは区別します。

Spotify の Valence・Energy でも同じ距離指標と検定を使えます。標準では全候補曲を対象とし、`--muse-matched` を付けると MUSE と一対一に対応する曲に限定します。どちらも比較する全 Semantic ID に共通する曲だけを使い、その集合で各軸を標準化します。`code_sharing.csv` に元スケールと標準化後の距離を保存します。

```cmd
python emoeval.py --target valence-energy --all -o "output\emoeval\valence_energy_six"
python emoeval.py --target valence-energy --all --muse-matched -o "output\emoeval\valence_energy_muse_matched"
```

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
