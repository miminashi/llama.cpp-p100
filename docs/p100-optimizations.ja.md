# Tesla P100 (Pascal) 向け最適化の一覧

[English](p100-optimizations.md) | 日本語

このフォークは、Tesla P100 (Pascal、compute capability 6.0) で llama.cpp を速くするためのものです。upstream への PR は出しません。

## 結果

計測はすべて Tesla P100-PCIE-16GB x4 のサーバで、比較する 2 つを交互に 3 巡測った平均です (2026-12-28〜29)。2 つの目標に分けて進めたので、表ごとに基準が違います。倍率どうしは掛け合わせられません。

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

プロンプトの向上には設定の変更 (`-ub 512` から `-ub 1344`) も含みます。`-ub 512` のままなら、32k で約 1.18 倍、64k で約 1.33 倍です (1 回の計測)。MTP なしの生成は速くなっておらず、32k と 64k では 0.6〜0.9% 遅くなりました。

### 密なモデル: upstream との比較

Qwen3.8-27B (UD-Q4_K_XL)、MTP なし、両方とも 4 GPU の tensor 分割です。

| | upstream | 最適化後 | 倍率 |
|---|---:|---:|---:|
| プロンプト処理 (pp512) | 611 t/s | **754 t/s** | 1.23 倍 |
| 生成 (tg128) | 35.4 t/s | **47.2 t/s** | 1.33 倍 |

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
             --spec-type draft-mtp --spec-draft-n-max 2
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
- Qwen4-35B-A3B は 10.7 GiB の埋め込み表を持ち、既定では必要な行だけをディスクから読みます。遅いディスクでは生成が 94 から 60 t/s に落ちました。起動前に `cat <gguf> > /dev/null` でメモリに載せてください。`--lazy-mode off` でも防げました (1 回の計測)
- 27B の値は `GGML_CUDA_F16_CACHE_MB=10000` での llama-bench の値で、GPU あたり約 15.4 GB を使います。長い文脈では値を下げてください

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
| MoE の行列積を 1 回の起動にまとめて計算する | プロンプト処理 1037 -> 1312 t/s (`NCCL_PROTO=Simple` を含む) | `mmid-nodp4a.cu` |
| fp16 の行列ベクトル積 ([出典](#出典)) と、Q6_K の一括処理 | プロンプト処理 1347 -> 1428 t/s | `mmvq-gp100.cu`、`mmid-nodp4a.cu` |
| 少数 token の MoE を fp16 で計算する | 生成 57.6 -> 62.7 t/s | `mmid-nodp4a.cu`、`mmvq-gp100.cu` |
| 正規化と活性の変換、gate / up / GLU をまとめる | 生成 62.5 -> 65.7 t/s | `fusion.cu`、`mmvq-gp100.cu` |
| 超接続の計算で、64 bit の除算と重複した読み出しをなくす | プロンプト処理 +2.9%、+1.6% | `dsv4-hc.cu` |
| 疎な attention で、選ばれた行だけを計算する | プロンプト処理 (llama-server、`-ub 512`、MTP の変更を含む): 32k で約 1.18 倍、64k で約 1.33 倍 | `fattn-tile.cuh`、`fattn.cu` |
| 重みを fp16 に展開し、転置して余った VRAM に置く | 27B のプロンプト処理 606 -> 752 t/s (1 回の計測) | `f16-cache.cu`、`mm.cu` |

### 2. 待ち時間の削減と MTP

| 内容 | 効果 | 主なコード |
|---|---|---|
| 入力の書き込みで GPU を待たない | 生成 66.0 -> 67.0 t/s | `ggml-cuda.cu` |
| MTP の「追いつき」を次の下書きとまとめ、プロンプト処理中の MTP 層は K と V だけを計算する | 単独の値は未計測 | `common/speculative.cpp`、`llama-graph.cpp` |
| サンプリングの候補を減らし、分割状態のコピーを短くする | 生成の 1 周期 30.1 -> 27.0 ms (1 回の計測) | `common/sampling.cpp`、`ggml-backend-meta.cpp` |
| MTP の下書きの形をそろえ、CUDA graphs の作り直しをなくす | 生成の 1 周期 27.8 -> 26.3 ms | `common/speculative.cpp` |

### 3. 複数 GPU での分担

| 内容 | 効果 | 主なコード |
|---|---|---|
| 小さいデータの集計の自作、expert の分割、CUDA graphs | 4 GPU の生成 32 -> 56 t/s | `allreduce.cu`、`llama-model.cpp`、`ggml-backend-meta.cpp` |
| expert と K/V head の複製を余った VRAM に置く | プロンプト処理 1422 -> 1500 t/s | `llama-model.cpp`、`ggml-backend-meta.cpp` |
| 集計の読み出しを 16 バイト単位で同時に出す | 生成 67.1 -> 69.3 t/s | `allreduce.cu` |

ファイル名だけのものは、`ggml-backend-meta.cpp` が `ggml/src/`、`llama-model.cpp` と `llama-graph.cpp` が `src/`、それ以外は `ggml/src/ggml-cuda/` にあります。

## 詳しい記録

- 計測の規則: [PROTOCOL.md](../experiments/p100/PROTOCOL.md)、経過と、うまくいかなかった試み: [STATE.md](../experiments/p100/STATE.md)
- レポート: [最初の目標](../report/2026-12-28_161354_p100_first_goal_result.md)、[2 つ目の目標](../report/2026-12-29_202439_p100_second_goal_result.md)

## 出典

- fp16 の行列ベクトル積は [qr0n/p100-llama-cpp](https://github.com/qr0n/p100-llama-cpp) (MIT) のコードを変更したものです
- 集計、expert の分割、K/V head の複製、MTP のまとめ処理は [llama.cpp-m10](https://github.com/miminashi/llama.cpp-m10) から移植しました
