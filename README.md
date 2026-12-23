# 🎧 ivacore

[日本語](https://github.com/Kimitea/ivacore/blob/main/docs/ja/README.md)

Blind source separation by independent vector analysis (IVA): from an M-microphone recording,
recover the speech of up to M speakers without training data or knowledge of the room.

- Batch and block-online processing
- A Rust core and a NumPy reference implementation with the same methods and options
- Optional [PyTorch](https://github.com/Kimitea/ivacore/blob/main/docs/usage.md#-pytorch) version with batches, GPU tensors and gradients
- A command line tool

Not released yet: there is no package on PyPI.

## 📦 Install

### Command line tool only (no Python, no Rust)
A single static binary for Linux (x86_64 and aarch64) that separates a multichannel WAV file.
Pick one of the following. The files are on the
[Releases page](https://github.com/Kimitea/ivacore/releases).

```sh
# 1. install script: checks the SHA-256 sum, installs to ~/.local/bin/ivacore
curl -fsSL https://github.com/Kimitea/ivacore/releases/latest/download/install.sh | sh

# 2. tar.gz: unpack and run
tar xzf ivacore-*-$(uname -m)-linux.tar.gz && ./ivacore-*/ivacore mix.wav

# 3. Debian / Ubuntu package (no dependencies; use amd64 or arm64)
sudo dpkg -i ivacore-cli_*_$(dpkg --print-architecture).deb
```

```sh
ivacore mix.wav          # writes mix_1.wav, mix_2.wav, ...
```
The script takes `--version X.Y.Z` for a specific release and `--prefix DIR` for another
location. While the repository is private, download the files with `gh release download`
instead. Supported audio formats: [docs/usage.md](https://github.com/Kimitea/ivacore/blob/main/docs/usage.md#-audio-formats).

### Python package (library and command)
Building from source needs Python 3.10 or later and a [Rust toolchain](https://rustup.rs).

```sh
git clone https://github.com/Kimitea/ivacore.git
cd ivacore
pip install ".[io]"      # io: reading and writing audio files, needed by the Python command
```

`make help` lists the other ways to build it, including a Debian package
([docs/build.md](https://github.com/Kimitea/ivacore/blob/main/docs/build.md)).

## 🚀 Quick start
```python
import ivacore

y = ivacore.separate(x, fs)          # x: (samples, M) -> y: (samples, M)
y = ivacore.separate(x, fs, n_src=2) # more microphones than speakers -> y: (samples, 2)
```

```sh
ivacore mix.wav out                  # writes out_1.wav, out_2.wav, ...
ivacore mix.wav                      # same, named after the input: mix_1.wav, mix_2.wav, ...
```

Online processing, PyTorch, the STFT-domain functions and all options: [docs/usage.md](https://github.com/Kimitea/ivacore/blob/main/docs/usage.md).

## 🧠 Methods
The element proposed here is a **band-wise refinement** stage, which lets the time-varying variance
of each speaker differ between frequency bands ([how it works](https://github.com/Kimitea/ivacore/blob/main/docs/method.md)).

| name | what it is |
|---|---|
| `ss-band-tvg` (default, proposed) | subband splitting, then band-wise refinement |
| `ss-band-tvg-fast` | the same with fewer subband sweeps; about 3-4 times faster |
| `tvg-band` (proposed, variant) | TVG-ISS, then band-wise refinement |
| `ss-tvg` | subband splitting with TVG-ISS (existing) |
| `tvg-iss`, `laplace-iss` | ISS (existing) |
| `auxiva` | AuxIVA with iterative projection (existing) |

## 📊 Results
Mean SI-SDR improvement (dB; higher is better) over 1440 mixtures in measured and simulated rooms,
with as many microphones as speakers. ILRMA and AuxIVA are from pyroomacoustics.

| speakers, noise | `ss-band-tvg` | `tvg-band` | `ss-tvg` | `tvg-iss` | ILRMA | AuxIVA |
|---|---|---|---|---|---|---|
| 2, none | **16.6** | 15.6 | 14.2 | 11.4 | 11.5 | 7.8 |
| 3, none | **15.0** | 13.5 | 12.5 | 9.5 | 8.0 | 5.9 |
| 4, none | **13.5** | 11.1 | 10.9 | 7.3 | 2.9 | 3.5 |
| 2, SNR 20 dB | **10.3** | 8.3 | 8.9 | 5.9 | 5.4 | 4.4 |
| 3, SNR 20 dB | **3.7** | 3.1 | 3.1 | 2.7 | 1.1 | 0.9 |
| 4, SNR 20 dB | **2.4** | 1.4 | 1.8 | 0.9 | 0.0 | -0.5 |

With noise and 3 or 4 speakers all methods do poorly and the differences are small.
AuxIVA here uses the same 8192-sample STFT as the others; its figures with 4096 samples, confidence
intervals, run times, online results and limits of the comparison are in
[docs/evaluation.md](https://github.com/Kimitea/ivacore/blob/main/docs/evaluation.md).

**[Listening samples](https://github.com/Kimitea/ivacore/blob/main/docs/samples/README.md)**

## ⚠️ Limitations
- No more sources than microphones. The number of sources is not estimated. No noise suppression, no
  moving sources.
- With noise (SNR 20 dB) and 3 or 4 speakers, `ss-band-tvg-fast` was worse than `tvg-iss`; use the
  default there.
- Evaluated at 16 kHz. At 10 dB SNR the band-wise refinement gave almost no gain.
- Online mode is **not low latency**: a 512 ms window, and the first estimate after 4 s. It loses more
  than batch processing with 3-4 speakers, and its real-room check is small.
- The order of the outputs is arbitrary.
- The `ss-*` methods can swap sources between frequency bands when the bands of a source get louder
  and quieter independently of each other. This was seen on synthetic signals, not on real speech.
- Tested on Linux only, mainly on aarch64.

## 📚 Related work
Subband splitting follows Matsumoto & Yatabe,
[arXiv:2409.09294](https://arxiv.org/abs/2409.09294). Band-wise variance models in IVA have prior
work (for example Ikeshita et al., EUSIPCO 2017); no novelty is claimed. Details:
[docs/method.md](https://github.com/Kimitea/ivacore/blob/main/docs/method.md).

## 📄 License
[Apache-2.0](https://github.com/Kimitea/ivacore/blob/main/LICENSE). The listening samples are CC BY 4.0, see
[their credits](https://github.com/Kimitea/ivacore/blob/main/docs/samples/CREDITS.txt).
