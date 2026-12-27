# Tesla P100 最適化の最初の目標案と基準計測レポート

- **実施日時**: 2026年12月28日 00:05 (計測は 2026年12月27日 22:42 から 28日 0:04)
- **状態**: 中断。目標は案で、ユーザの確認前

## 添付ファイル

- [計測スクリプト](attachment/2026-12-28_000504_p100_first_goal_baseline/scripts/)
- [ログ](attachment/2026-12-28_000504_p100_first_goal_baseline/logs/) (m1: 文脈なし、m5 と m6: 冷却調整後、fan.log: 10 分の負荷試験)
- [nsys の集計](attachment/2026-12-28_000504_p100_first_goal_baseline/prof/)

## 前提・目的

- 目的: Tesla P100 向け最適化の最初の目標を、実測を基準にして立てる
- モデルはユーザ指定の Qwen4-35B-A3B。M10 で効いた「余った GPU と VRAM を使う」戦略が P100 でも使えるかも調べる
- 参照: llama.cpp-m10 の `docs/m10-optimizations.ja.md` と `experiments/m10/PROTOCOL.md`、他者の P100 / Pascal 向けフォークの報告。Fable に 2 回相談した

## 環境情報

- サーバ: t120h-p100、Tesla P100-PCIE-16GB x4 (NVLink なし、GPU 0,1 が NUMA 0、GPU 2,3 が NUMA 1)、ドライバ 575.51.03
- ECC は GPU 0,1 が無効、GPU 2,3 が有効
- base: `p100-opt` の fe78f72ba (upstream 3c13a6e30 に CLAUDE.md を足したもの)
- m10: llama.cpp-m10 の `m10-opt` 24f6b0a4a を、P100 向けの調整なしでビルド
- ビルド: Release、GGML_NATIVE、GGML_CUDA、FA_ALL_QUANTS、arch 60、CUDA 12.9、NCCL 2.31.2
- モデル: Qwen4-35B-A3B-UD-Q4_K_XL (2 分割、SHA-256 は配布元と一致)

## 結果

m10 の行は flat AllReduce、expert の番号分割、CUDA graphs、NCCL_PROTO=LL を有効にした値。単位は t/s。

| 構成 | pp512 | tg128 | 32k pp512 | 32k tg128 | MTP K=2 code / prose |
|---|---:|---:|---:|---:|---:|
| base、2 GPU layer | 629.5 | 50.4 | 386.2 | 44.1 | 63.9 / 53.3 |
| base、2 GPU tensor | 984.1 | **55.0** | 610.9 | **49.0** | 65.2 / 54.4 |
| base、4 GPU layer | 625.9 | 47.9 | - | - | - |
| base、4 GPU tensor | 1031.0 | 32.2 | 624.6 | 31.6 | 51.9 / 43.9 |
| m10、4 GPU tensor | **1231.9** | 48.6 | **696.6** | 43.6 | **67.4 / 61.9** |

| pp4096、4 GPU tensor | ub512 | ub2048 |
|---|---:|---:|
| base | 998.9 | 1249.9 |
| m10 | 1194.6 | **1440.9** |

- m10 で graphs なし、expert 分割ありの pp512 は 1246.8
- expert と attention の複製を足しても変化なし (1232.7 / 48.4)。attention の複製は Qwen3.5/3.6 専用のコードで、Qwen4 には働かない
- MTP は構成によって出力と採択率が変わる (code 0.62-0.71)。m10 の KLD は未測定なので、m10 の値は品質を確かめていない速度

### 内訳 (nsys)

- 2 GPU layer の生成は GPU 律速。カーネル合計 19.2 ms/token のうち mul_mat_vec_q が 12.4 ms (65%)
- base の 4 GPU tensor の生成はホストの発行律速。cudaLaunchKernel が 29 ms/token で、各 GPU の稼働は約 26%。この走行のクロックは 1189 MHz
- m10 の Q8_0 カーネル mvq8s は P100 では遅い (1 回 38.5 us)
- 集計 1 回の正味時間 (4 GPU のうち最短の中央値): flat 20.8 us、NCCL 20.7 us。待ち込みの平均は 73.6 us と 29.1 us。80 回でも正味は約 1.7 ms/token
- プロンプト処理 (m10、graphs なし、512 token) の bf16 集計は正味 1 回 0.81 ms、1 GPU あたり約 40 回で約 32 ms

### 余った GPU と VRAM の活用

- プロンプト処理と MTP には 4 GPU の tensor 分割が効く
- MTP なしの生成は 2 GPU の tensor 分割が最速。4 GPU が勝つには、発行回数の削減と P100 用の行列積カーネルが先に要る
- attention と delta-net も複製して集計を 80 回から 40 回に減らす案は、Fable の再検討の境界 (正味 50 us 以上) に対し実測 21 us なので、今は見送る
- expert の 2 重複製はプロンプト処理 +8-12% の見込み (Fable の外挿)

### 冷却

- 調整前は GPU 0,1 が 79-80 度に張り付き、クロックが 405 MHz まで落ちた。ファンは負荷で自動的に上がったが (10 分後 64-86%)、GPU 0 のクロックは戻らなかった
- ユーザが最小ファン速度を 70% にし、エアフローを GPU に寄せた後は、計測中の最高 64 度、1150 MHz 未満の記録なし (m5 の MTP 以降と m6)
- **m2.log の GPU 0,1 を使った 32k と MTP の値、4 GPU の 32k は無効**。上の表には使っていない

## 最初の目標 (案)

- 構成: Qwen4-35B-A3B UD-Q4_K_XL、KV f16、最大 4 GPU。同じビルドで、指標ごとに分割方法を選んでよい
- 基準: base の指標ごとの最良値。達成の判定時に交互に測り直す

| 指標 | 基準 | 目標 | 倍率 |
|---|---:|---:|---:|
| tg128、文脈なし | 55.0 | 65 | 1.18 |
| MTP、code と prose の平均 | 59.8 | 70 | 1.17 |
| pp512、文脈なし、ub512 | 1031 | 1500 | 1.45 |
| tg128、文脈 32k | 49.0 | 57 | 1.16 |
| pp512、文脈 32k | 624.6 | 800 | 1.28 |

- 目標値はすべて外挿。Fable の案は tg 62 / MTP 70 / pp 1500 だが、2 GPU tensor の 55.0 を測る前の値なので、tg を 65 に上げ、32k の値を置いた (この 2 点は Fable に未確認)
- 達成条件: 交互 3 巡以上の平均で全指標が目標以上、layer 分割の base に対する mean KLD 0.004 以下、op テストの FAIL が増えない、クロック低下のない走行だけを使う、レポートをコミット
- 終了条件: 達成、実稼働 48 時間、ユーザの中断、安全停止のどれか

### 施策の順番 (案)

1. 設定とゲート: tensor 分割時の CUDA graphs、flat 集計、expert の番号分割を移植し、mvq8s は P100 で使わない。2 GPU 用の内蔵 AllReduce も試す
2. P100 用の行列積カーネル (FP16、Q8_0 と K 量子化)。A/B で +3% 未満なら中止
3. プロンプト処理の集計と MoE、続いて expert の 2 重複製
4. hyper-connection と delta-net の起動をまとめる

## 再現方法

サーバの `~/p100-opt/` に base、m10、スクリプト、結果が残っている。

```bash
cd ~/p100-opt
./m5.sh   # プロファイル、MTP、32k
./m6.sh   # 2 GPU tensor の MTP と 32k、4 GPU の 32k と pp4096
python3 -I prof.py; python3 -I net.py
```

## 未実施

- KLD、op テスト、文脈 64k 以上、4 GPU で P100 用に調整したビルド
- 冷却調整後の文脈なし (m1) の測り直し。base 2 GPU tensor だけは調整後の値
- 目標の確定と、`experiments/p100/PROTOCOL.md` への記載
