"""Block-online separation of a multichannel stream into as many sources as channels, or fewer (n_src).

The demixing filter is re-estimated every `update` seconds from the last `buffer` seconds.

causal:    each frame is filtered with the filter estimated before it arrived.
lookahead: each block is held and filtered with the filter re-estimated including it.

Nothing can be output before the first estimate (`start` seconds). With startup="delayed" the
first block is emitted afterwards, filtered retroactively; with startup="passthrough" the
microphone-0 signal is emitted on all outputs until then.

The output gains are fitted on the estimation buffer and held until the next estimate.

Estimation runs inside process(), so do not call it from a real-time audio callback.
"""
import numpy as np

from . import _backend
from .separate import apply_gains, check_method, estimate, output_gains
from .stft import STFTConfig, analyze_frames, synthesize_frames


class OnlineSeparator:
    """Block-online separation of a stream of (samples, channels) chunks into n_src outputs.

    The filter is re-estimated every `update` seconds from the last `buffer` seconds; the first
    estimate comes after `start` seconds. mode: "causal" (each frame uses the filter estimated
    before it arrived) or "lookahead" (each block waits for the estimate that includes it).
    startup: "delayed" (the first block is output after the first estimate) or "passthrough"
    (microphone 0 on every output until then). Estimation runs inside process(), so do not call
    it from a real-time audio callback.
    """

    def __init__(self, fs=16000, method="ss-band-tvg", start=4.0, update=2.0, buffer=8.0,
                 mode="causal", startup="delayed", config=None, normalize=True,
                 backend=None, channels=2, n_src=None):
        check_method(method)
        if channels < 2:
            raise ValueError("channels must be at least 2")
        self.channels = channels
        self.sources = channels if n_src is None else n_src
        if not 2 <= self.sources <= channels:
            raise ValueError("n_src must be between 2 and channels")
        if mode not in ("causal", "lookahead"):
            raise ValueError("mode must be 'causal' or 'lookahead'")
        if startup not in ("delayed", "passthrough"):
            raise ValueError("startup must be 'delayed' or 'passthrough'")
        self.cfg = config or STFTConfig.for_sample_rate(fs)
        self.method, self.mode, self.startup = method, mode, startup
        self.normalize = normalize
        to_frames = lambda s: max(1, int(s * fs / self.cfg.hop))
        self.start_frames = to_frames(start)
        self.update_frames = to_frames(update)
        self.buffer_frames = to_frames(buffer)
        self.backend = _backend.resolve(backend)
        self._core = None
        if self.backend == "rust":
            self._core = _backend.core.OnlineSeparator(
                method, self.cfg.nfft, self.cfg.hop, self.start_frames, self.update_frames,
                self.buffer_frames, mode == "lookahead", startup == "passthrough", normalize, channels,
                self.sources)
        self.reset()

    def reset(self):
        """Forget all input and the filter; the next process() starts a new stream."""
        if self._core is not None:
            self._core.reset()
            return
        half, F, M = self.cfg.nfft // 2, self.cfg.freqs, self.channels
        self.W = self._gains = None
        self._in = np.zeros((half, M))       # samples not yet consumed by a frame
        self._hist = np.zeros((F, M, 0), complex)  # estimation buffer
        self._held = []                      # frames waiting for a filter
        self._ola = np.zeros((self.cfg.nfft, self.sources))
        self._norm = np.zeros(self.cfg.nfft)
        self._frames = 0
        self._next_update = self.start_frames
        self._skip = half                    # leading padding to drop from the output
        self._n_in = self._n_out = 0

    def process(self, chunk):
        """chunk: (samples, channels), any length -> (n, sources), whatever is ready."""
        chunk = np.asarray(chunk, dtype=float)
        if chunk.ndim != 2 or chunk.shape[1] != self.channels:
            raise ValueError(f"chunk must have shape (samples, {self.channels})")
        if not np.all(np.isfinite(chunk)):
            raise ValueError("chunk contains NaN or infinity")
        if self._core is not None:
            return self._core.process(chunk)
        self._n_in += len(chunk)
        self._in = np.concatenate([self._in, chunk])
        return self._consume()

    def flush(self):
        """Process the remaining samples, return the tail and reset."""
        if self._core is not None:
            return self._core.flush()
        nfft, hop = self.cfg.nfft, self.cfg.hop
        total = self._n_in + nfft
        total += (-(total - nfft)) % hop
        pad = total - (self._frames * hop + len(self._in))
        self._in = np.concatenate([self._in, np.zeros((max(pad, 0), self.channels))])
        out = [self._consume()]
        if self._held and self._hist.shape[2]:
            self._estimate()                 # short stream, or last look-ahead block
            out.append(self._release())
        out.append(self._emit(nfft - hop))   # remaining overlap
        y = np.concatenate(out)
        y = y[:max(0, len(y) - (self._n_out - self._n_in))]
        self.reset()
        return y

    def _consume(self):
        out = [np.zeros((0, self.sources))]
        nfft, hop = self.cfg.nfft, self.cfg.hop
        pos = 0
        while len(self._in) - pos >= nfft:
            X = analyze_frames(self._in[pos:pos + nfft].T, self.cfg).T[:, :, None]
            pos += hop
            out.append(self._push(X))
        self._in = self._in[pos:]
        return np.concatenate(out)

    def _push(self, X):
        """Add one STFT frame (freqs, channels, 1)."""
        self._frames += 1
        self._hist = np.concatenate([self._hist, X], axis=2)[:, :, -self.buffer_frames:]
        out = [np.zeros((0, self.sources))]
        if self.W is not None and self.mode == "causal":
            out.append(self._synthesize(apply_gains(self.W, X, self._gains)))
        else:
            self._held.append(X)
            if self.W is None and self.startup == "passthrough":
                dry = np.repeat(X[:, :1], self.sources, axis=1)
                out.append(self._synthesize(dry))
                self._held.pop()
        if self._frames == self._next_update:
            self._estimate()
            self._next_update += self.update_frames
            out.append(self._release())
        return np.concatenate(out)

    def _estimate(self):
        X = self._hist.astype(np.complex64)
        # a shorter first run for plain TVG-ISS, as in the evaluated online setup
        n_iter = 60 if self.W is None and self.method == "tvg-iss" else None
        self.W = estimate(X, self.method, W0=self.W, n_iter=n_iter,
                          normalize=self.normalize, backend="numpy", n_src=self.sources)
        self._gains = output_gains(self.W, self._hist)

    def _release(self):
        if not self._held:
            return np.zeros((0, self.sources))
        X = np.concatenate(self._held, axis=2)
        self._held = []
        return self._synthesize(apply_gains(self.W, X, self._gains))

    def _synthesize(self, Y):
        w2 = self.cfg.window() ** 2
        frames = synthesize_frames(Y.transpose(2, 1, 0), self.cfg)
        out = [np.zeros((0, self.sources))]
        for frame in frames:
            self._ola += frame.T
            self._norm += w2
            out.append(self._emit(self.cfg.hop))
        return np.concatenate(out)

    def _emit(self, n):
        norm = np.where(self._norm[:n] > 1e-10, self._norm[:n], 1.0)
        y = self._ola[:n] / norm[:, None]
        self._ola = np.concatenate([self._ola[n:], np.zeros((n, self.sources))])
        self._norm = np.concatenate([self._norm[n:], np.zeros(n)])
        skip = min(self._skip, len(y))
        self._skip -= skip
        y = y[skip:]
        self._n_out += len(y)
        return y
