<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/ivacore-logo-dark.svg">
    <img alt="ivacore" src="../assets/ivacore-logo-light.svg" width="320">
  </picture>
</h1>

[![CI](https://github.com/Kimitea/ivacore/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Kimitea/ivacore/actions/workflows/ci.yml)
[English](../../README.md)（正式版。内容が食い違う場合は英語版を参照してください）・
[聞き比べページ](https://kimitea.github.io/ivacore/samples/)・
[文書の一覧](../README.md)（英語）

独立ベクトル分析（IVA）によるブラインド音源分離のライブラリです。M 本のマイクの録音から、学習データや部屋の
情報なしに、最大 M 人の話者の声を取り出します。一括処理とブロックオンライン処理、Rust コアと NumPy 参照実装、
任意の PyTorch 版、コマンドラインツールがあります。

NumPy 版、Rust 版、コマンドライン、PyTorch 版は同じ出力を返します。その許容誤差を CI が毎回 Linux・macOS・Windows
で確かめています（[一致表](../consistency.md)、英語）。

## 🆕 バージョン
**0.2.0**（[変更履歴](../../CHANGELOG.md)、英語）
- ⚠️ **コマンドラインの既定が変わりました。** `ivacore mix.wav` は音源数を数え、音源らしい出力だけを書き出します。
  ファイル数は録音によって変わります。従来どおりチャンネル数ぶん出すには `--no-drop-weak`。`--sources`、
  `--noise-outputs`、`--online` を指定すると数えず、指定した数になります。ライブラリの既定は変わりません。
- 新機能: `drop_weak=True`（音源数が不明なとき）、雑音推定 `estimate_noise` と `n_noise`。
- 使い分けの案内: [usage.md](../usage.md#-which-mode-to-use)（英語）。

## 📦 インストール

### コマンドラインツールだけ入れる（Python も Rust も不要）
Linux（x86_64 / aarch64）用の静的リンクされた実行ファイル 1 つで、多チャンネルの WAV を分離します。
ファイルは [Releases](https://github.com/Kimitea/ivacore/releases) にあります。

```sh
curl -fsSL https://github.com/Kimitea/ivacore/releases/latest/download/install.sh | sh
```
スクリプトは SHA-256 を確認し、`~/.local/bin/ivacore` に入れます。`~/.local/bin` が `PATH` に入っていなければ、
追加するコマンド（例: `~/.bashrc` に `export PATH="$HOME/.local/bin:$PATH"`）を表示します。
シェルの設定ファイルは書き換えません。`--version X.Y.Z` で版を、`--prefix DIR` で入れ先を指定できます。
アンインストールは `~/.local/bin/ivacore` を消すだけです。

```sh
ivacore mix.wav          # mix_1.wav, mix_2.wav, ... を出力（見つけた音源の数だけ）
```
扱える音声形式は [usage.md](../usage.md#-audio-formats)（英語）にあります。

### Python パッケージ（ライブラリとコマンド）
Python 3.10 以降。Linux（x86_64・aarch64）、macOS、Windows 用の wheel があります。

```sh
pip install "ivacore[io]"      # io: 音声ファイルの読み書き。Python 版コマンドに必要
pip install ivacore            # ライブラリだけ
```

ソースからビルドするには [Rust ツールチェーン](https://rustup.rs)が必要です:
`git clone https://github.com/Kimitea/ivacore.git && cd ivacore && pip install ".[io]"`。

その他のビルド方法（Debian パッケージなど）は `make help` と [../build.md](../build.md)（英語）を見てください。

## 📖 使い方
```python
import ivacore
y = ivacore.separate(x, fs)          # x: (サンプル, M) -> y: (サンプル, M)
y = ivacore.separate(x, fs, n_src=2) # マイクが話者より多い場合
y = ivacore.separate(x, fs, drop_weak=True)  # 話者数が不明: (サンプル, n)、1 <= n <= min(M, 6)
```
```sh
ivacore mix.wav out                  # out_1.wav, out_2.wav, ... を出力
ivacore mix.wav                      # 同じ。出力名は入力名から: mix_1.wav, mix_2.wav, ...
ivacore mix.wav --no-drop-weak       # 0.2 より前のとおり、チャンネル数ぶん出力
```

## 🧠 手法と結果
提案しているのは、話者ごとの時変分散を周波数帯域ごとに分ける**帯域細分化**の段階です。既定の `ss-band-tvg` は
サブバンド分割の後にこれを行います。説明と図は [method.md](method.md)、数値は [../evaluation.md](../evaluation.md)（英語）にあります。
分離サンプルは[聞き比べページ](https://kimitea.github.io/ivacore/samples/)で、混合音と各手法の出力をブラウザで再生できます
（英語。リンクの表は [../samples/README.md](../samples/README.md)）。

雑音があり話者が 3〜4 人の条件では、どの手法も性能が低く、差は小さくなります。

## ⚠️ 制限事項
- 音源数はマイク数まで。音源数の推定は `drop_weak` を指定したときだけ（正解率は約 70%。話者 3 人以上、断続的な発話、SNR 10 dB 以下の白色雑音では下がります）。雑音抑圧や移動音源には対応しません。
- 16 kHz で評価しています。出力の順序は任意です。
- CI では Linux（x86_64・aarch64）、macOS（arm64）、Windows（x86_64）で Python 3.10 と 3.13 を試験しています。
  ビルド済みのコマンドは Linux 用だけで、ほかの OS ではソースからビルドします。
- オンライン処理は低遅延ではありません（窓 512 ms、最初の推定は 4 秒後）。
- 詳細は[英語版 README](../../README.md#️-limitations)を参照してください。

## 📚 そのほかの文書（英語）
- [文書の一覧](../README.md)
- [使い方の詳細](../usage.md)（オンライン、PyTorch、オプション）
- [実装間の一致表](../consistency.md)
- [ビルドとパッケージ作成](../build.md)

## 📄 ライセンス
Apache-2.0。分離サンプルは CC BY 4.0（[出典](../samples/CREDITS.txt)）。
