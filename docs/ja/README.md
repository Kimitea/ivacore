# 🎧 ivacore（日本語）

[English](../../README.md)（正式版。内容が食い違う場合は英語版を参照してください）

独立ベクトル分析（IVA）によるブラインド音源分離のライブラリです。M 本のマイクの録音から、学習データや部屋の
情報なしに、最大 M 人の話者の声を取り出します。一括処理とブロックオンライン処理、Rust コアと NumPy 参照実装、
任意の PyTorch 版、コマンドラインツールがあります。まだ公開前で、PyPI にはありません。

## 📦 インストール
Python 3.10 以降と Rust ツールチェーンが必要です。

```sh
git clone https://github.com/Kimitea/ivacore.git
cd ivacore
pip install ".[io]"
```

## 📖 使い方
```python
import ivacore
y = ivacore.separate(x, fs)          # x: (サンプル, M) -> y: (サンプル, M)
y = ivacore.separate(x, fs, n_src=2) # マイクが話者より多い場合
```
```sh
ivacore mix.wav out                  # out_1.wav, out_2.wav, ... を出力
```

## 🧠 手法と結果
提案しているのは、話者ごとの時変分散を周波数帯域ごとに分ける**帯域細分化**の段階です。既定の `ss-band-tvg` は
サブバンド分割の後にこれを行います。説明と図は [method.md](method.md)、数値は [../evaluation.md](../evaluation.md)、
分離サンプルは [../samples/README.md](../samples/README.md) にあります（後の 2 つは英語）。

雑音があり話者が 3〜4 人の条件では、どの手法も性能が低く、差は小さくなります。

## 📚 そのほかの文書（英語）
- [使い方の詳細](../usage.md)（オンライン、PyTorch、オプション）
- [ビルドとパッケージ作成](../build.md)

## 📄 ライセンス
Apache-2.0。分離サンプルは CC BY 4.0（[出典](../samples/CREDITS.txt)）。
