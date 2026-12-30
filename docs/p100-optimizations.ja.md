# Tesla P100 (Pascal) 向け最適化の一覧

[English](p100-optimizations.md) | 日本語

このフォークは、Tesla P100 (Pascal、compute capability 6.0) で llama.cpp を速くするためのものです。upstream への PR は出しません。

## 結果

計測はすべて Tesla P100-PCIE-16GB x4 のサーバで行いました。特に断りのない値は、比較する 2 つを交互に 3 巡測った平均です (2026-12-28〜30)。2 つの目標に分けて進めたので、表ごとに基準が違います。倍率どうしは掛け合わせられません。

### llama-bench: upstream との比較 (最初の目標)

Qwen4-35B-A3B (MoE、UD-Q4_K_XL)。upstream (`3c13a6e30`) は、指標ごとに最も速い構成です。

| | upstream | 最適化後 (4 GPU) | 倍率 |
|---|---:|---:|---:|
| プロンプト処理 (pp512) | 1031 t/s (4 GPU) | **1528 t/s** | 1.48 倍 |
| 生成 (tg128) | 54.6 t/s (2 GPU) | **66.7 t/s** | 1.22 倍 |
| 32k の文脈でのプロンプト処理 | 625 t/s (4 GPU) | **965 t/s** | 1.55 倍 |
| 32k の文脈での生成 | 49.3 t/s (2 GPU) | **57.8 t/s** | 1.17 倍 |

### llama-server: 実際に使うときの速さ (2 つ目の目標)

同じモデルを MTP (K=2) 付きで動かしたときの値です。基準は、上の「最適化後」のビルドです。

| 文脈 | 生成: 前 | 後 | 倍率 | プロンプト全体: 前 | 後 | 倍率 |
|---|---:|---:|---:|---:|---:|---:|
| なし | 82.8 t/s | **100.0 t/s** | 1.21 倍 | - | - | - |
| 32k | 69.4 t/s | **85.2 t/s** | 1.23 倍 | 1040 t/s | **1484 t/s** | 1.43 倍 |
| 64k | 63.4 t/s | **79.2 t/s** | 1.25 倍 | 893 t/s | **1440 t/s** | 1.61 倍 |

プロンプトの向上には設定の変更 (`-ub 512` から `-ub 1344`) も含みます。`-ub 512` のままなら、32k で 1.15〜1.18 倍、64k で 1.31〜1.33 倍です (基準とは別の回の計測)。MTP なしの生成は速くなっておらず、32k と 64k では 0.6〜0.9% 遅くなりました。これはコードではなく `-ub 1344` の影響で、64k では同じ `-ub` どうしなら差がありません。

### 密なモデル: upstream との比較

Qwen3.8-27B (UD-Q4_K_XL)、MTP なし、両方とも 4 GPU の tensor 分割です。

| | upstream | 最適化後 | 倍率 |
|---|---:|---:|---:|
| プロンプト処理 (pp512) | 611 t/s | **754 t/s** | 1.23 倍 |
| 生成 (tg128) | 35.4 t/s | **47.2 t/s** | 1.33 倍 |

プロンプト処理の差は、短いプロンプトか `-ub 512` のときだけです。約 32k のプロンプトで `-ub 4096` にすると、upstream も最適化後も 618 t/s で差がありません (2 回の平均)。生成の差は `-ub` によりません。

### 品質

upstream の layer 分割を基準にした出力分布のずれです (文脈 512、20 chunks)。

| モデル | 構成 | mean KLD | 99% KLD | 最上位 token の一致率 | PPL の比 |
|---|---|---:|---:|---:|---:|
| 35B | upstream の tensor 分割 | 0.0215 | 0.196 | 93.7% | 1.0011 |
| 35B | 最適化後 | 0.0215 | 0.209 | 93.8% | 1.0040 |
| 27B | upstream の tensor 分割 | 0.0044 | 0.0255 | 95.7% | 0.9986 |
| 27B | 最適化後 | 0.0044 | 0.0255 | 95.7% | 0.9986 |

35B のずれは、改造していない upstream で計算の順序だけを変えたときと同じ程度です。

## 使い方

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON \
      -DCMAKE_CUDA_ARCHITECTURES=60 -DGGML_CUDA_NCCL=ON -DNCCL_ROOT=<NCCL の場所>
cmake --build build -j

export GGML_CUDA_ALLREDUCE=flat GGML_CUDA_GRAPHS_PRE_VOLTA=1 NCCL_PROTO=Simple \
       LLAMA_SPLIT_EXPERTS=2 LLAMA_SPLIT_ATTN_REPLICAS=1
llama-server -m <model> -ngl 99 -fa on -np 1 -sm tensor -c 131072 -ub 1344 -b 2688 \
             --spec-type draft-mtp --spec-draft-n-max 2 --lazy-mode off
```

| 環境変数 | 働き |
|---|---|
| `GGML_CUDA_ALLREDUCE=flat` | 小さいデータの集計を専用のカーネルで行う |
| `GGML_CUDA_GRAPHS_PRE_VOLTA=1` | CUDA graphs を Pascal で使う |
| `LLAMA_SPLIT_EXPERTS=2` | expert を番号ごとに GPU へ割り当て、隣の GPU にも複製を置く (`1` は複製なし) |
| `LLAMA_SPLIT_ATTN_REPLICAS=1` | K/V head の複製を置き、attention を全 GPU で分担する |
| `GGML_CUDA_F16_CACHE_MB=<MB>` | 重みを fp16 に展開し、余った VRAM に置く。密なモデルのプロンプト処理用で、既定は無効 |

注意:

- 上の設定で 35B を動かすと、VRAM は GPU あたり約 15.8 GB を使います
- Qwen4-35B-A3B は 10.7 GiB の埋め込み表を持ち、既定では必要な行だけをディスクから読みます。遅いディスクでは生成が 94 から 60 t/s に落ちました。`--lazy-mode off` は起動時に全体をメモリへ読み込むので、この低下を防げます。表が最初からメモリにある場合と生成速度は同じでした (3 回の比較で差は 0.6% 以内)。ファイルがメモリに無い状態からの起動は約 47 秒かかりました (1 回の計測)
- 27B の値は `GGML_CUDA_F16_CACHE_MB=10000` での llama-bench の値で、GPU あたり約 15.4 GB を使います。llama-server の `-c 131072` では 16.3 GB になり、残りがほとんどありません。8000 にすると 15.1 GB です
- **27B で長いプロンプトを使うなら、`-ub 4096 -b 8192` にして、`GGML_CUDA_F16_CACHE_MB` は使わないでください**。約 32k のプロンプト処理は 618 t/s で、VRAM は GPU あたり 8.5 GB です。`-ub 512` では、キャッシュなしで約 517 t/s、8000 MB のキャッシュありで 579 t/s (15.1 GB) です。`-ub 4096` に 4000 MB のキャッシュを足しても約 1% しか速くなりません。キャッシュが役に立つのは、数百 token の短いプロンプトです
- 27B の llama-server (`-c 131072`) での生成は、upstream -> 最適化後で、文脈なしが 35.0 -> 47.1 t/s (1.35 倍)、32k の文脈で 33.2 -> 44.0 t/s (1.33 倍) です (3 回の平均)。キャッシュを使わなくても同じ速さです
- `GGML_CUDA_F16_CACHE_MB` を使うと、fp16 の重みを起動時の試運転で作ります。起動は約 3 秒長くなりますが、最初のリクエスト (850 token) のプロンプト処理は 4.38 秒から 1.67 秒になりました (3 回の平均)。`--no-warmup` を付けると、最初のリクエストで作ります
- **4 人で同時に使うなら MTP を切ってください** (`-np 4` にして、`--spec-type` と `--spec-draft-n-max` を外す)。35B の 4 人の合計は、MTP ありの 48.6 t/s に対して、なしでは 79.7 t/s です (約 1.6 倍)。1 人なら MTP ありが速く、51.5 対 47.8 t/s です。どちらも約 2k token のプロンプト処理の時間を含む、2 回の平均です

## なぜ遅かったか

| P100 の制約 | 起きていたこと | 対策 |
|---|---|---|
| int8 の内積命令 (dp4a) がない | 量子化された行列積が遅い | 重みを fp16 / fp32 に戻して計算する |
| CUDA graphs が既定で無効 | カーネルの起動を毎回 CPU が行う | Pascal でも有効にする |
| GPU が PCIe だけでつながる | tensor 分割の集計で待つ | 小さいデータは専用の集計カーネルで処理する |

## 最適化の一覧

効果は、施策ごとの A/B の値です。土台のコードが違うので、掛け合わせても合計にはなりません。特に書いていなければ 35B の値です。

### 1. 計算カーネル

| 内容 | 効果 | 主なコード |
|---|---|---|
| MoE の行列積を 1 回の起動にまとめて計算する ([図](#fig-k2)) | プロンプト処理 1037 -> 1312 t/s (`NCCL_PROTO=Simple` を含む) | `mmid-nodp4a.cu` |
| fp16 の行列ベクトル積 ([出典](#出典)) と、Q6_K の一括処理 ([図](#fig-k1)) | プロンプト処理 1347 -> 1428 t/s | `mmvq-gp100.cu`、`mmid-nodp4a.cu` |
| 少数 token の MoE を fp16 で計算する | 生成 57.6 -> 62.7 t/s | `mmid-nodp4a.cu`、`mmvq-gp100.cu` |
| 正規化と活性の変換、gate / up / GLU をまとめる | 生成 62.5 -> 65.7 t/s | `fusion.cu`、`mmvq-gp100.cu` |
| 超接続の計算で、64 bit の除算と重複した読み出しをなくす | プロンプト処理 +2.9%、+1.6% | `dsv4-hc.cu` |
| 疎な attention で、選ばれた行だけを計算する ([図](#fig-k3)) | プロンプト処理 (llama-server、`-ub 512`、MTP の変更を含む): 32k で約 1.18 倍、64k で約 1.33 倍 | `fattn-tile.cuh`、`fattn.cu` |
| 重みを fp16 に展開し、転置して余った VRAM に置く ([図](#fig-k4)) | 27B のプロンプト処理 606 -> 752 t/s (1 回の計測) | `f16-cache.cu`、`mm.cu` |

### 2. 待ち時間の削減と MTP

| 内容 | 効果 | 主なコード |
|---|---|---|
| 入力の書き込みで GPU を待たない ([図](#fig-l2)) | 生成 66.0 -> 67.0 t/s | `ggml-cuda.cu` |
| MTP の「追いつき」を次の下書きとまとめ、プロンプト処理中の MTP 層は K と V だけを計算する ([図 1](#fig-l3), [図 2](#fig-l4)) | 単独の値は未計測 | `common/speculative.cpp`、`llama-graph.cpp` |
| サンプリングの候補を減らし、分割状態のコピーを短くする | 生成の 1 周期 30.1 -> 27.0 ms (1 回の計測) | `common/sampling.cpp`、`ggml-backend-meta.cpp` |
| MTP の下書きの形をそろえ、CUDA graphs の作り直しをなくす ([図](#fig-l5)) | 生成の 1 周期 27.8 -> 26.3 ms | `common/speculative.cpp` |

### 3. 複数 GPU での分担

| 内容 | 効果 | 主なコード |
|---|---|---|
| 小さいデータの集計の自作、expert の分割、CUDA graphs ([図](#fig-g1)) | 4 GPU の生成 32 -> 56 t/s | `allreduce.cu`、`llama-model.cpp`、`ggml-backend-meta.cpp` |
| うち、小さいデータの集計だけの効果 | 生成 +5% (NCCL を `NCCL_PROTO=LL` で使う場合との比較)、+32% (`Simple` のまま使う場合との比較) | `allreduce.cu` |
| expert と K/V head の複製を余った VRAM に置く ([図 1](#fig-g2), [図 2](#fig-g3)) | プロンプト処理 1422 -> 1500 t/s | `llama-model.cpp`、`ggml-backend-meta.cpp` |
| 集計の読み出しを 16 バイト単位で同時に出す | 生成 67.1 -> 69.3 t/s | `allreduce.cu` |

ファイル名だけのものは、`ggml-backend-meta.cpp` が `ggml/src/`、`llama-model.cpp` と `llama-graph.cpp` が `src/`、それ以外は `ggml/src/ggml-cuda/` にあります。

## 仕組みの図解

図は考え方を示すもので、目盛りや数値のない棒の長さは実際の時間とは一致しません。橙は変更前のむだや待ち、または別々に持つデータ、青は変更後の計算を表します。

### 図解: 1. 計算カーネル

<a id="fig-k1"></a>

#### fp16 で内積を計算する

P100 には int8 の内積命令 (dp4a) がないため、元のカーネルは整数の積を 1 バイトずつ計算していました。一方、fp16 の積和命令は 1 回で 2 個の積を計算できます。重みは、バイトを並べ替えるだけで fp16 の非常に小さい数 (非正規化数) として正確に表せます。入力は 32 個ごとに桁あふれしない倍率を掛けて fp16 にします。

![fp16 で内積を計算する](p100-images/k1_fp16.svg)

<a id="fig-k2"></a>

#### MoE の計算を 1 回の起動にまとめる

プロンプト処理では、どの expert に何個の token が来るかが毎回変わります。以前は CPU がその番号を読み、expert ごとに計算を起動していました。今は GPU が番号を数えて仕事の表を作るので、CPU を待たず、1 つの行列積が 1 回の起動で済みます。

![MoE の計算を 1 回の起動にまとめる](p100-images/k2_one_launch.svg)

<a id="fig-k3"></a>

#### 選ばれた行だけの attention

このモデルの一部の層は、token ごとに文脈の中から最大 2051 行だけを選んで attention を計算します。以前の P100 用カーネルは、文脈の全体を読んでから、選ばれなかった行を mask で捨てていました。文脈が長いほど差が広がります。文脈が短いとき (目安は 4096 行未満) は、これまでのカーネルを使います。

![選ばれた行だけの attention](p100-images/k3_sparse.svg)

<a id="fig-k4"></a>

#### fp16 の重みを VRAM に置いておく

密なモデルのプロンプト処理では、cuBLAS で計算する前に、量子化された重みを毎回 fp16 に展開していました。展開した重みを残しておけば、この手間がなくなります。さらに転置しておくと、cuBLAS の行列積そのものも速くなります。

![fp16 の重みを VRAM に置いておく](p100-images/k4_f16_cache.svg)

### 図解: 2. 待ち時間の削減と MTP

<a id="fig-l1"></a>

#### 手順を記録して再生する

CUDA graphs は、カーネルの並びを記録しておき、1 回の呼び出しで全部を実行する機能です。Pascal では無効だったので、`GGML_CUDA_GRAPHS_PRE_VOLTA=1` で使えるようにしました。効果は、下の「複数 GPU での分担」の 1 行目に含まれます。

![手順を記録して再生する](p100-images/l1_graphs.svg)

<a id="fig-l2"></a>

#### 入力の書き込みで待たない

1 回の計算の前に、位置や mask などの小さい入力を 50〜70 回書き込みます。以前は 1 回ごとに CPU が完了を待っていました。今はホストメモリの輪状の置き場に写し、専用のストリームで送ります。

![入力の書き込みで待たない](p100-images/l2_async_input.svg)

<a id="fig-l3"></a>

#### MTP の追いつきを次の下書きにまとめる

MTP の層は、検証で確定した token を読んで、本体に追いつく必要があります。どうせ次の下書きですぐに動かすので、そのときに一緒に読ませます。

![MTP の追いつきを次の下書きにまとめる](p100-images/l3_catch_up.svg)

<a id="fig-l4"></a>

#### プロンプトを読む間の MTP の層

プロンプトの途中では、MTP の層の出力を誰も使いません。後の下書きで使う K と V (と、行の選択に使うキー) だけを計算します。

![プロンプトを読む間の MTP の層](p100-images/l4_prefill.svg)

<a id="fig-l5"></a>

#### 下書きの形をそろえる

下書きで計算する token の数は、直前に確定した数によって 1〜4 個と変わります。数が変わると、計算の手順と CUDA graphs を作り直します。常に 4 個 (K+2 個) にそろえると、同じ手順を使い回せます。32 問で比べた生成文は、変更の前後ですべて同じでした。

![下書きの形をそろえる](p100-images/l5_constant_shape.svg)

### 図解: 3. 複数 GPU での分担

<a id="fig-g1"></a>

#### flat 集計

flat 集計は、小さいデータ用の AllReduce (全 GPU の値を合計し、全員が同じ結果を持つ処理) です。主に生成で効果を発揮します。大きいデータは、これまでどおり NCCL の AllReduce が受け持ちます。NCCL の設定は `LL` が生成向き、`Simple` がプロンプト処理向きで、どちらか 1 つしか選べません。小さいデータを flat に任せると、`Simple` を選んでも生成が遅くなりません。

tensor 分割では、層の途中で何度も 4 枚の値を合計します。生成のときのデータは数 KB しかなく、転送よりも段取りの時間が目立ちます。そこで、全 GPU が読み書きできるホストメモリを使い、1 段で終わらせます。通番は、今回の値がそろったことを確かめるための番号です。

![flat 集計](p100-images/g1_flat.svg)

<a id="fig-g2"></a>

#### expert の割り当てと複製

expert を細かく切ると、どの GPU も使う expert の全部に手を付けることになり、小さな計算が増えます。丸ごと割り当てると計算の数は減りますが、今度は人気のある expert を持つ GPU に仕事が偏ります。隣の GPU の expert も持っておけば、仕事の一部を引き受けられます。どの GPU も同じ番号を見て同じ分け方を計算するので、相談の通信は要りません。

![expert の割り当てと複製](p100-images/g2_experts.svg)

<a id="fig-g3"></a>

#### attention を 4 枚で分担する

tensor 分割は K/V head を単位に割り当てます。このモデルの K/V head は 2 個なので、4 枚のうち 2 枚だけが計算していました。K/V head を 2 枚ずつに持たせれば、Q head を 4 等分できます。

![attention を 4 枚で分担する](p100-images/g3_heads.svg)

## 詳しい記録

- 計測の規則: [PROTOCOL.md](../experiments/p100/PROTOCOL.md)、経過と、うまくいかなかった試み: [STATE.md](../experiments/p100/STATE.md)
- レポート: [最初の目標](../report/2026-12-28_161354_p100_first_goal_result.md)、[2 つ目の目標](../report/2026-12-29_202439_p100_second_goal_result.md)

## 出典

- fp16 の行列ベクトル積は [qr0n/p100-llama-cpp](https://github.com/qr0n/p100-llama-cpp) (MIT) のコードを変更したものです
- 集計、expert の分割、K/V head の複製、MTP のまとめ処理は [llama.cpp-m10](https://github.com/miminashi/llama.cpp-m10) から移植しました
