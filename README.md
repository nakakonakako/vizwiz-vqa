# VizWiz の画像質問応答（松尾研 DeepLearning 基礎講座 最終課題）

視覚障害者が撮影した写真と質問から回答を予測する VQA モデル。リーダーボードで **174 人中 5 位**。

## モデル

```
画像 ──► SigLIP2 (so400m, 384px) ──► パッチ特徴 ──► Linear ─┐ Key / Value
                                                             ├─► Cross-Attention ─► FFN ─► 分類器（3,000 回答）
質問 ──► ModernBERT-base ──► [CLS] 特徴 ──► Linear ─────────┘ Query
```

- 画像エンコーダをベースラインの ResNet から `google/siglip2-so400m-patch14-384` に変更
- テキストエンコーダに `answerdotai/ModernBERT-base` を採用
- 質問を Query、画像パッチを Key/Value とした Cross-Attention で画像と質問の特徴を統合
- 10 人の回答から VQA スコア（`min(回数/3, 1)`）のソフトラベルを作り、BCE で学習
- エンコーダは小さい学習率（1e-5 / 2e-5）、統合部・分類器は 2e-4。warmup 付きコサイン、AMP、勾配クリップ
- 分割を変えて学習した 2 モデルのロジット平均で最終提出

手元の検証分割（学習データの 20%）での VQA Acc は単体モデルで 0.676。

## ファイル

- `notebooks/vqa_siglip2_modernbert.ipynb`: 学習・推論・アンサンブル

## 実行環境

- Google Colab（A100）
- PyTorch, transformers, timm

講座で配布されたデータ（`data.zip`: `train.json` / `valid.json` / 画像）を Google Drive に置いて実行する。

## 含めていないもの

- 講座の課題説明・配布データ・提出物
- 学習済み重み、セル出力

`process_text`（回答の正規化）と `VQA_criterion`（評価関数）は講座ベースラインのものを使っている。

## データの出典

- [VizWiz](https://vizwiz.org/tasks-and-datasets/vqa/)（CC BY 4.0）。講座では独自の分割で配布
