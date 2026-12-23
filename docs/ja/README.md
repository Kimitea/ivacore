# 🎧 ivacore（日本語）

[English](../../README.md)（正式版。内容が食い違う場合は英語版を参照してください）

独立ベクトル分析（IVA）によるブラインド音源分離のライブラリです。M 本のマイクの録音から、学習データや部屋の
情報なしに、最大 M 人の話者の声を取り出します。一括処理とブロックオンライン処理、Rust コアと NumPy 参照実装、
任意の PyTorch 版、コマンドラインツールがあります。まだ公開前で、PyPI にはありません。

## 📦 インストール

### コマンドラインツールだけ入れる（Python も Rust も不要）
Linux（x86_64 / aarch64）用の静的リンクされた実行ファイル 1 つで、多チャンネルの WAV を分離します。
次のどれかを選んでください。ファイルは [Releases](https://github.com/Kimitea/ivacore/releases) にあります。

```sh
# 1. インストールスクリプト: SHA-256 を確認し ~/.local/bin/ivacore に入れる
curl -fsSL https://github.com/Kimitea/ivacore/releases/latest/download/install.sh | sh

# 2. tar.gz: 展開してそのまま実行
tar xzf ivacore-*-$(uname -m)-linux.tar.gz && ./ivacore-*/ivacore mix.wav

# 3. Debian / Ubuntu パッケージ（依存なし。amd64 か arm64）
sudo dpkg -i ivacore-cli_*_$(dpkg --print-architecture).deb
```

```sh
ivacore mix.wav          # mix_1.wav, mix_2.wav, ... を出力
```
スクリプトは `--version X.Y.Z` で版を、`--prefix DIR` で入れ先を指定できます。リポジトリが非公開のあいだは、
上の `curl` は使えないので、`gh release download` でファイルを取得してください。扱える音声形式は
[usage.md](../usage.md#-audio-formats)（英語）にあります。

### Python パッケージ（ライブラリとコマンド）
ソースからのビルドには Python 3.10 以降と [Rust ツールチェーン](https://rustup.rs)が必要です。

```sh
git clone https://github.com/Kimitea/ivacore.git
cd ivacore
pip install ".[io]"      # io: 音声ファイルの読み書き。Python 版コマンドに必要
```

その他のビルド方法（Debian パッケージなど）は `make help` と [../build.md](../build.md)（英語）を見てください。

## 📖 使い方
```python
import ivacore
y = ivacore.separate(x, fs)          # x: (サンプル, M) -> y: (サンプル, M)
y = ivacore.separate(x, fs, n_src=2) # マイクが話者より多い場合
```
```sh
ivacore mix.wav out                  # out_1.wav, out_2.wav, ... を出力
ivacore mix.wav                      # 同じ。出力名は入力名から: mix_1.wav, mix_2.wav, ...
```

## 🧠 手法と結果
提案しているのは、話者ごとの時変分散を周波数帯域ごとに分ける**帯域細分化**の段階です。既定の `ss-band-tvg` は
サブバンド分割の後にこれを行います。説明と図は [method.md](method.md)、数値は [../evaluation.md](../evaluation.md)、
分離サンプルは [../samples/README.md](../samples/README.md) にあります（後の 2 つは英語）。

雑音があり話者が 3〜4 人の条件では、どの手法も性能が低く、差は小さくなります。

## ⚠️ 制限事項
- 音源数はマイク数まで。音源数は推定しません。雑音抑圧や移動音源には対応しません。
- 16 kHz で評価しています。出力の順序は任意です。Linux でのみ試験しています（主に aarch64）。
- オンライン処理は低遅延ではありません（窓 512 ms、最初の推定は 4 秒後）。
- 詳細は[英語版 README](../../README.md#️-limitations)を参照してください。

## 📚 そのほかの文書（英語）
- [使い方の詳細](../usage.md)（オンライン、PyTorch、オプション）
- [ビルドとパッケージ作成](../build.md)

## 📄 ライセンス
Apache-2.0。分離サンプルは CC BY 4.0（[出典](../samples/CREDITS.txt)）。
