# 📖 Usage

## 📥 Batch
```python
import ivacore

y = ivacore.separate(x, fs, method="ss-band-tvg")   # x: (samples, M) -> (samples, M)
```

Each output is the image of one source at microphone 0. `ivacore.METHODS` lists the method names.

| option | meaning |
|---|---|
| `n_src` | number of sources, from 2 to M (default M) |
| `n_iter` | number of iterations (the default depends on the method) |
| `config` | `ivacore.STFTConfig(nfft, hop)` |
| `normalize` | `False` turns off the rescaling after every iteration (faster) |
| `backend` | `"rust"` (default when built) or `"numpy"` |

`ivacore.set_backend(...)` or the environment variable `IVACORE_BACKEND` sets the default backend.

## 🎤 More microphones than sources
Give the number of sources (`n_src`, `--sources`). Each frequency bin is projected onto its `n_src`
principal components, expressed in the coordinates of the first `n_src` microphones, and separated
with the chosen method. `W` is then `(freqs, n_src, M)`. The number of sources is not estimated.

## 🔴 Online
```python
separator = ivacore.OnlineSeparator(fs=16000, channels=2)
out = [separator.process(chunk) for chunk in chunks]   # chunk: (samples, channels)
out.append(separator.flush())
```

| option | default | meaning |
|---|---|---|
| `start` | 4.0 | seconds of audio before the first estimate |
| `update` | 2.0 | seconds between estimates |
| `buffer` | 8.0 | seconds of audio used by an estimate |
| `mode` | `"causal"` | `"lookahead"` holds each block until the filter has been updated with it |
| `startup` | `"delayed"` | `"passthrough"` outputs microphone 0 until the first estimate |

`method`, `n_src`, `config`, `normalize` and `backend` are as above. Estimation runs inside
`process()`, so call it from a worker thread, not from an audio callback
([example](../examples/online_thread.py)).

## 💻 Command line
Needs `ivacore[io]` (soundfile).

```sh
ivacore INPUT [PREFIX] [--method NAME] [--sources N] [--online] [--no-normalize] [--backend NAME]
```
It writes `PREFIX_1.wav` ... `PREFIX_N.wav` as 32-bit float in the current directory. Without `PREFIX` it
is the input name without directory and extension: `ivacore rec/a.wav` writes `a_1.wav`, `a_2.wav`, ...

### 🎼 Audio formats
Input is **one multichannel file**. Several mono files cannot be passed; merge them first
(e.g. `sox a.wav b.wav -M mix.wav`). Channels are the microphones, stored interleaved as in any
WAV file (frame 0: ch0, ch1, ...; frame 1: ch0, ch1, ...), not as stacked planar blocks.
There must be at least 2 channels, with no fixed upper limit, and one sampling rate for all.
`--sources` is 2 to the number of channels (default: all channels).

| | `ivacore` standalone binary | `ivacore` Python command |
|---|---|---|
| Container | WAV (RIFF) only | anything libsndfile reads (WAV, FLAC, OGG, AIFF, ...) |
| Integer PCM | 8, 16, 24, 32-bit | as libsndfile |
| Floating point | 32-bit | 32-bit and 64-bit |
| Not accepted | 64-bit float, A-law/mu-law, ADPCM, FLAC, OGG, MP3 | what libsndfile cannot read |
| Backend | always Rust | `--backend` |

Integer samples are scaled to [-1, 1) by 2^(bits-1); float samples are used as they are.
Any sampling rate is accepted. The STFT size is the power of two nearest to 0.512 s
(8192 at 16 kHz, hop = size / 4); only 16 kHz has been evaluated.
Output is mono 32-bit float WAV, one file per source, at the input sampling rate.
Both commands give the same result on the same WAV file.

## 🌊 STFT domain
```python
X = ivacore.stft(x)                  # (freqs, M, frames)
W = ivacore.estimate(X)              # (freqs, M, M)
Y = ivacore.project_back(W, X)       # source images at microphone 0
y = ivacore.istft(Y, length=len(x))
```
`project_back` fits all outputs jointly by least squares, which equals the inverse of `W` where that
exists and stays bounded where `W` is singular. `per_output=True` fits each output on its own, as
`pyroomacoustics.bss.projection_back` does; on 108 test scenes that lost 0.4-3.3 dB on average.

## 🔥 PyTorch
`pip install ".[io,torch]"`. The rest of the library does not need PyTorch.

```python
import ivacore.torch

y = ivacore.torch.separate(x, fs)    # x: ([batch,] samples, M) tensor -> same device and dtype
```

`separate`, `estimate`, `project_back`, `stft` and `istft` take the same arguments as the NumPy
versions (no `backend`) and accept a leading batch dimension. Batch items are separated
independently. Gradients flow through the iterations; use `.detach()` or `torch.no_grad()` when they
are not needed. Online processing is not included.

- **Gradients need much memory**, because every iteration is kept: for one 4 s, 2-channel item on
  CPU, about 2 GB with `ss-band-tvg` and 0.65 GB with `ss-band-tvg-fast` (0.04 GB without gradients).
- Only finiteness of the gradient has been checked, not its usefulness for training; through many
  iterations it can become very large.
- Padding items of different lengths to a common length may change their results slightly.
- Tested on CPU only. The device follows the input; CUDA has not been run.

## 🔇 Silence and input level
The input is scaled by its RMS, so the result does not depend on the level. Frames (or bands of a
frame) without energy are left out of the averages, so digital silence does not make the filters
diverge. The outputs are also rescaled after every iteration unless `normalize=False`.

## 🏎️ Speed
Seconds for one 12 s, 2-channel file on one aarch64 core, including the STFT:

| method | Rust | NumPy |
|---|---|---|
| `ss-band-tvg` | 0.25 | 0.80 |
| `ss-tvg` | 0.44 | 1.24 |
| `tvg-iss` | 1.64 | 4.72 |
| `auxiva` | 1.88 | 3.85 |

`normalize=False` saved about 20-30 % with Rust and 30-60 % with NumPy; the separation scores
differed by at most 0.03 dB per scene.
