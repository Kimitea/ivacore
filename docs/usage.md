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
| `n_noise` | strong noise sources to drop (default 0), see below |
| `drop_weak` | separate into more outputs and keep only those that look like sources (default off), see below |
| `n_iter` | number of iterations (the default depends on the method) |
| `config` | `ivacore.STFTConfig(nfft, hop)` |
| `normalize` | `False` turns off the rescaling after every iteration (faster) |
| `backend` | `"rust"` (default when built) or `"numpy"` |

`ivacore.set_backend(...)` or the environment variable `IVACORE_BACKEND` sets the default backend.

## 🧭 Which mode to use

| you know... | call | outputs | notes |
|---|---|---|---|
| nothing special; you want the plain method | `separate(x, fs)` (the library default) | one per microphone, always M | predictable; with more speakers than microphones' worth of sources, or noise, some outputs are mixtures or noise |
| the number of speakers N < M | `separate(x, fs, n_src=N)` | exactly N | the best choice when N is known |
| the number of speakers N < M and one strong point noise | `separate(x, fs, n_src=N, n_noise=1)` | exactly N | drops the output that looks most like steady noise; needs N + 1 <= M |
| nothing about the speakers | `separate(x, fs, drop_weak=True)` | 1 to min(M, 6), depends on the recording | counted right about 70% of the time |

The command line uses `drop_weak` by default (`--no-drop-weak`: one file per channel; `--sources`,
`--noise-outputs` and `--online` keep a fixed count). The library never changes its default.

**When the number of outputs varies** (`drop_weak`), do not index outputs by a fixed number:

```python
y = ivacore.separate(x, fs, drop_weak=True)      # (samples, n)
for k in range(y.shape[1]):
    sf.write(f"speaker{k + 1}.wav", y[:, k], fs)
# a fixed number, when you know it: y = ivacore.separate(x, fs, n_src=2)
```
The order of the outputs is arbitrary. To get the kept outputs of your own filters, use
`W = ivacore.estimate(X, drop_weak=True)` or `ivacore.drop_weak_outputs(W, X)`.

**Where counting is weak** (the count is right less than about 55% of the time): 3 or more talkers
(56% with 3, 49% with 4, 30% with 5), talkers who speak only part of the time (24%), talkers of very
different loudness (44%), and white noise at 10 dB SNR or below (47-50%). Too few outputs there mean a
talker is merged into another output or lost; the separation quality of the outputs hardly depends on the
count. A single non-speech, noise-like source with little noise may keep several outputs. If you need
every talker, give `n_src` when you know the number.

## 🎤 More microphones than sources
Give the number of sources (`n_src`, `--sources`). Each frequency bin is projected onto its `n_src`
principal components, expressed in the coordinates of the first `n_src` microphones, and separated
with the chosen method. `W` is then `(freqs, n_src, M)`. The number of sources is not estimated unless you ask for it (`drop_weak`, below).

### 🔢 Unknown number of sources

If you do not know how many people speak, `drop_weak=True` separates into min(channels, 6) outputs and
keeps only those that look like sources:

```python
y = ivacore.separate(x, fs, drop_weak=True)     # (samples, n) with 1 <= n <= min(channels, 6)
```

An output is dropped when it is more than 8 dB weaker than the strongest, when its loudness over time
follows a stronger output (a copy), or when it is the steadiest of the rest and much steadier than they are
(noise from a point source). On simulated and recorded rooms with 3 to 8 microphones and 1 to 5 talkers the
count is right about 70% of the time (high noise, 3 or more talkers, intermittent speakers and
talkers of very different loudness are counted too low more often); the quality of the separation hardly depends on the
count. `ivacore.source_outputs(W, X)` returns the indices that are kept.

The command line writes one file per kept output and uses `drop_weak` by default; an explicit `--drop-weak`
cannot be combined with `--sources`, `--noise-outputs` or `--online`. In the library the default is off.

Limits: with one talker, speech is counted right (98% in tests); a single Gaussian-noise-like source mixed
with little noise is not recognised as one source and several outputs may be kept; silence gives one output.

### 🔊 A few strong noise sources
A fan or a loudspeaker is a point source too, and with `n_src` outputs it takes the place of a
talker. With spare microphones (`n_src + n_noise <= M`) give `n_noise` (`--noise-outputs`): `n_src + n_noise`
outputs are estimated and the `n_noise` whose power over time is the steadiest (the least bursty,
which is what noise looks like next to speech) are dropped.

```python
y = ivacore.separate(x, fs, n_src=2, n_noise=1)   # 2 talkers and 1 fan, 4 or more microphones
```

`n_noise=0` (default) changes nothing. The choice is made by `ivacore.select_outputs(W, X, keep)`.
Use `n_noise=1`. On simulated and measured rooms (12 rooms, 3 talkers, one white point noise, 4 or 5 microphones, 2 mixtures
each) it raised the SI-SDR improvement from 10.5 to 15.0 dB at 20 dB SNR and from 4.1 to 12.9 dB at 10 dB SNR
(4 microphones; 5 microphones: 10.8 to 15.1 and 4.5 to 13.5), against `n_src` outputs from the same
microphones, and was better in 93 of 95 mixtures. With `n_noise=2` the choice is less reliable (9.1 and
10.2 dB with 5 microphones, below `n_noise=1`). The rule needs the noise to be steadier than speech: it can pick
wrongly for steady sources such as a second continuous talker.

## 📉 Noise level
`ivacore.estimate_noise(X)` estimates the noise from the recording alone: `sigma2` (power per channel and bin), `snr_db`
and `tone_bins` (bins with a steady narrow tone such as mains hum). It assumes noise that is white across the
channels and roughly steady, and needs two blocks of `max(12, 3 * channels)` frames (about 3 s at 2 or 3
channels with the default window). It costs about 4 % of a separation. `ivacore INPUT --noise-info` prints the
result and changes no output. It does not change the separation; nothing in ivacore uses it yet.

It is reliable for steady noise of any spectral shape that is the same in all channels (error within about 3 dB
below 15 dB SNR). It is not for:
- a different noise level or spectrum in each channel,
- bursts and strong time variation (the quiet blocks decide),
- a hum, which is reported in `tone_bins` instead,
- high SNR with reverberation: the estimate stops at about 15 to 18 dB (RT60 0.3 s) and lower for a longer one.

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
ivacore INPUT [PREFIX] [--method NAME] [--sources N] [--online] [--no-normalize]
        [--noise-outputs N] [--drop-weak | --no-drop-weak] [--noise-info] [--backend NAME]
```
It writes `PREFIX_1.wav` ... `PREFIX_N.wav` as 32-bit float in the current directory. By default the
sources are counted (`--drop-weak`, see [which mode to use](#-which-mode-to-use)) and N is what is found,
1 to min(channels, 6); with `--no-drop-weak` N is the number of channels, with `--sources N` it is N. Without `PREFIX` it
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
