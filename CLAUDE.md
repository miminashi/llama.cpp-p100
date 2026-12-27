@AGENTS.md

## プロジェクトの目的

Tesla P100 (Pascal、`sm_60`) 向けに llama.cpp を最適化する。主な対象サーバは t120h-p100 (Tesla P100 x4、VRAM 合計 64GB)。

## このフォークでの例外ルール

このリポジトリは upstream (ggml-org/llama.cpp) に PR を出さないフォークである。AGENTS.md のうち PR・issue・upstream への投稿に関するルールは適用しない。

- `p100-opt` ブランチと `p100/*` ブランチへの `git commit` は、確認なしで行ってよい。それ以外のブランチ (master を含む) への commit は確認する
- `git push`、`gh pr` / `gh issue` などの外部への書き込みは、必ず確認する。upstream には push しない
- サーバの電源操作は、必ず確認する
- t120h-p100 は他の用途と共用である。使う前に `llm-server-ops:gpu-server` スキルの手順でロックを取得し、終わったら解放する

## レポート作成ルール

- レポートはプロジェクトルート以下の `report` ディレクトリに作成する
- レポートのタイトルは日本語で記載する
- レポートには日時（分まで）を入れる
- レポートのファイル名は `yyyy-mm-dd_hhmmss_レポート名.md` にする（ファイル名のレポート名は英語）
- タイムスタンプは `TZ=Asia/Tokyo date +%Y-%m-%d_%H%M%S` コマンドで取得すること（LLM が時刻を推測してはならない）
- レポート内の日時表記は JST (日本標準時) で記載すること。システムが UTC の場合は +9 時間に変換する
- 実験やタスクの前提条件・目的は専用のセクションを設けて記載する
- 実験の再現方法（手順・コマンド等）を記載する
- 実験に際して参照した過去のレポートがある場合は、そのレポートへのリンクを記載する
- 実験レポートにはサーバ構成・GPU 構成・ビルド構成（commit、ビルドオプション）・モデル等の環境情報を記載する
- レポートに添付ファイル（プランファイル、ログ、スクリーンショット等）がある場合は `report/attachment/<レポートファイル名>/` ディレクトリに格納し、レポート本文から相対パスでリンクすること
  - `<レポートファイル名>` は `.md` を除いたファイル名（例: `2026-02-21_143052_p100_bench`）
  - リンク例: `[実装プラン](attachment/2026-02-21_143052_p100_bench/plan.md)`
- **プランファイルの添付（必須）**: プランモードで作業を行った場合、レポート作成時に必ず以下の手順でプランファイルを添付すること:
  1. 添付ディレクトリを作成: `mkdir -p report/attachment/<レポートファイル名>/`
  2. プランファイルをコピー: `cp /home/ubuntu/.claude/plans/<plan-name>.md report/attachment/<レポートファイル名>/plan.md`
     - `<plan-name>` はプランモード開始時に指定されたファイル名（例: `groovy-humming-candy`）
  3. レポート本文に `## 添付ファイル` セクションを設け、リンクを記載:
     ```markdown
     ## 添付ファイル

     - [実装プラン](attachment/<レポートファイル名>/plan.md)
     ```
- `report/` は git で追跡する。作成したレポートと添付ファイルはコミット対象に含める
  - `*.log` は `.gitignore` の対象なので、添付したログは `git add -f` で追加する

### 例

```
report/
  2026-02-21_143052_p100_bench.md
  attachment/
    2026-02-21_143052_p100_bench/
      plan.md
```

ファイル内の例:
````markdown
# Tesla P100 での llama-bench 計測レポート

- **実施日時**: 2026年2月21日 14:30

## 添付ファイル

- [実装プラン](attachment/2026-02-21_143052_p100_bench/plan.md)

## 前提・目的

- 背景: ...
- 目的: ...
- 前提条件: ...

## 環境情報

- サーバ: t120h-p100
- GPU: ...
- llama.cpp: commit `xxxxxxx`、ビルドオプション `-DGGML_CUDA=ON ...`
- モデル: ...

## 再現方法

1. ビルド
   ```bash
   cmake -B build -DGGML_CUDA=ON && cmake --build build -j
   ```

2. 計測
   ```bash
   ./build/bin/llama-bench -m <model.gguf>
   ```
````
