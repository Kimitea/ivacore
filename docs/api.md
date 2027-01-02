# 🔤 Python API reference

Every public name of `ivacore` and `ivacore.torch`, with its signature and its docstring. Shapes
are written `(samples, channels)` for waveforms and `(freqs, channels, frames)` for STFT arrays;
the guide with examples is [usage.md](usage.md). This page is made by `tools/gen_api.py` (CI
checks that it is up to date).

## `ivacore`

ivacore: multichannel blind source separation, batch and block-online.

### `ivacore.available_backends()`

The backends that can be used here: ("numpy",) or ("numpy", "rust").

### `ivacore.drop_weak_outputs(W, X, **kw)`

W (freqs, n, channels) without the rows that source_outputs drops.

### `ivacore.estimate(X, method='ss-band-tvg', W0=None, n_iter=None, normalize=True, backend=None, n_src=None, n_noise=0, drop_weak=False)`

Estimate the demixing matrices of an STFT X (freqs, M, frames) -> W (freqs, M, M).

M >= 2 microphones are separated into M sources, or into n_src < M sources: each bin is then
projected onto its n_src principal components first, and W is (freqs, n_src, M).

W0 warm-starts from an earlier solution. n_iter sets the sweeps of the main stage.
normalize rescales the outputs to unit power after every iteration (numerical safety only;
it does not change the separation).
The scale of W is arbitrary; use project_back to obtain source images.

n_noise=1 is for a strong noise source (a fan, a speaker playing music) and needs
n_src + n_noise <= M: n_src + n_noise outputs are estimated and the n_noise that look least like
speech (a steady power over time, see select_outputs) are dropped. n_noise=0 changes nothing;
more than one is less reliable.

drop_weak=True does not need n_src: min(M, 6) outputs are estimated and the ones that are
weak, copies of a stronger one or steady noise are dropped (see count.source_outputs), so W has
between 1 and min(M, 6) rows. Without n_src the number of rows then depends on the recording.
drop_weak=False changes nothing.

### `ivacore.estimate_noise(X, backend=None)`

NoiseEstimate of an STFT X (freqs, channels, frames); needs 2 to 16 channels and at least
two blocks of max(12, 3 * channels) frames.

### `ivacore.get_backend()`

The backend that calls without backend= use: "numpy" or "rust".

### `ivacore.istft(X, cfg=STFTConfig(nfft=8192, hop=2048), length=None, backend=None)`

X: (freqs, channels, frames) -> (samples, channels).

### `ivacore.METHODS`

`('ss-band-tvg', 'ss-band-tvg-fast', 'tvg-band', 'ss-tvg', 'tvg-iss', 'laplace-iss', 'auxiva')`

### `ivacore.NoiseEstimate(sigma2: numpy.ndarray, snr_db: float, tone_bins: int, tone_fraction: float)`

Result of estimate_noise.

sigma2: (freqs,) noise power per channel and bin, in the units of |X|^2.
snr_db: 10 log10((P - noise) / noise), P = mean |X|^2 over everything.
tone_bins: bins holding a steady narrow-band component (mains hum etc.).
tone_fraction: share of the long-term power spectrum in those bins.

### `ivacore.OnlineSeparator(fs=16000, method='ss-band-tvg', start=4.0, update=2.0, buffer=8.0, mode='causal', startup='delayed', config=None, normalize=True, backend=None, channels=2, n_src=None)`

Block-online separation of a stream of (samples, channels) chunks into n_src outputs.

The filter is re-estimated every `update` seconds from the last `buffer` seconds; the first
estimate comes after `start` seconds. mode: "causal" (each frame uses the filter estimated
before it arrived) or "lookahead" (each block waits for the estimate that includes it).
startup: "delayed" (the first block is output after the first estimate) or "passthrough"
(microphone 0 on every output until then). Estimation runs inside process(), so do not call
it from a real-time audio callback.

- `flush()`: Process the remaining samples, return the tail and reset.

- `process(chunk)`: chunk: (samples, channels), any length -> (n, sources), whatever is ready.

- `reset()`: Forget all input and the filter; the next process() starts a new stream.

### `ivacore.project_back(W, X, backend=None, per_output=False)`

Images of the M outputs at microphone 0: (freqs, M, frames).

The gains are fitted on X itself, all outputs jointly (for an invertible W, the first row of
inv(W)). per_output=True fits every output on its own, as pyroomacoustics.bss.projection_back
does; this loses some quality when the outputs are correlated within a bin.

### `ivacore.select_outputs(W, X, keep, backend=None)`

Keep the `keep` outputs of W (freqs, n, channels) that look most like sources, drop the others.

A speech output has a bursty power over time and a noise output a steady one, so the outputs
are ranked by the mean over bins and frames of P^2 / mean_t(P)^2, P = |W X|^2 (a kurtosis of
the power). Returns (freqs, keep, channels), the rows kept in their original order.

### `ivacore.separate(x, fs=16000, method='ss-band-tvg', config=None, n_iter=None, normalize=True, backend=None, n_src=None, n_noise=0, drop_weak=False)`

x: (samples, M) waveform -> (samples, n_src) separated source images at microphone 0.

n_src defaults to M, the number of microphones. n_noise, drop_weak: see estimate
(with drop_weak the number of columns is what is left).

### `ivacore.set_backend(name)`

Set the default for all calls that do not pass backend=.

### `ivacore.source_outputs(W, X, level_db=-8.0, corr_max=0.3, kurt_gate=0.5, backend=None)`

Indices (increasing) of the outputs of W that look like sources.

An output is dropped when it is more than -level_db dB weaker than the strongest, when its
power envelope correlates with a stronger output by corr_max or more (a copy), or, if two or
more are left, when the least peaky of them (see output_features) has a kurtosis below kurt_gate
times the mean of the others (a steady noise source). At least one output is kept.
The defaults were tuned on simulated and recorded rooms with 3 to 8 microphones and
1 to 5 talkers; the count is right about 70% of the time and the quality of the kept
outputs does not depend much on the count.

### `ivacore.stft(x, cfg=STFTConfig(nfft=8192, hop=2048), backend=None)`

x: (samples, channels) -> (freqs, channels, frames) complex128.

### `ivacore.STFTConfig(nfft: int = 8192, hop: int = 2048)`

Window length nfft and hop in samples (periodic Hann window). The default suits 16 kHz.

- `for_sample_rate(fs)` (classmethod): About 512 ms window, 75% overlap. Only 16 kHz has been evaluated.

- `freqs` (property): Frequency bins: nfft // 2 + 1.

- `window()`: The analysis window, (nfft,).

## `ivacore.torch`

PyTorch version of the batch methods: same arguments as ivacore, tensors in and out.

Differences from the NumPy API: inputs may carry a leading batch dimension, everything runs on the
device of the input, and gradients flow through the iterations (call .detach() on the input, or use
torch.no_grad(), when they are not needed). The NumPy version in ivacore is the reference.

Online processing is not included. Gradients through many iterations are not checked for
stability: they can become very large.

### `ivacore.torch.estimate(X, method='ss-band-tvg', W0=None, n_iter=None, normalize=True, n_src=None)`

Demixing matrices of an STFT X (..., freqs, M, frames) -> W (..., freqs, n_src, M).

Arguments as ivacore.estimate. Every item of a batch is treated on its own.

### `ivacore.torch.istft(X, cfg=STFTConfig(nfft=8192, hop=2048), length=None)`

X: (..., freqs, channels, frames) -> (..., samples, channels) float64.

### `ivacore.torch.METHODS`

`('ss-band-tvg', 'ss-band-tvg-fast', 'tvg-band', 'ss-tvg', 'tvg-iss', 'laplace-iss', 'auxiva')`

### `ivacore.torch.project_back(W, X, per_output=False)`

Images of the outputs at microphone 0: (..., freqs, K, frames) complex128.

### `ivacore.torch.separate(x, fs=16000, method='ss-band-tvg', config=None, n_iter=None, normalize=True, n_src=None)`

x: (samples, M) or (batch, samples, M) -> the same with n_src (default M) in place of M.

The result is on the device and of the dtype of x, and differentiable with respect to x.
Items of a batch are separated independently of each other.

### `ivacore.torch.stft(x, cfg=STFTConfig(nfft=8192, hop=2048))`

x: (..., samples, channels) -> (..., freqs, channels, frames) complex128.

### `ivacore.torch.STFTConfig(nfft: int = 8192, hop: int = 2048)`

Window length nfft and hop in samples (periodic Hann window). The default suits 16 kHz.

- `for_sample_rate(fs)` (classmethod): About 512 ms window, 75% overlap. Only 16 kHz has been evaluated.

- `freqs` (property): Frequency bins: nfft // 2 + 1.

- `window()`: The analysis window, (nfft,).
