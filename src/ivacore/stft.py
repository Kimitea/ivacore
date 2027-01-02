"""STFT/iSTFT in NumPy (same convention as scipy.signal.stft with its defaults)."""
from dataclasses import dataclass

import numpy as np

from . import _backend


@dataclass(frozen=True)
class STFTConfig:
    """Window length nfft and hop in samples (periodic Hann window). The default suits 16 kHz."""

    nfft: int = 8192
    hop: int = 2048

    def __post_init__(self):
        if self.nfft < 4 or self.nfft % 2 or self.hop < 1 or self.hop > self.nfft // 2 \
                or self.nfft % self.hop:
            raise ValueError("nfft must be even, hop must divide nfft and be at most nfft/2")

    @classmethod
    def for_sample_rate(cls, fs):
        """About 512 ms window, 75% overlap. Only 16 kHz has been evaluated."""
        nfft = 1 << round(np.log2(0.512 * fs))
        return cls(nfft, nfft // 4)

    @property
    def freqs(self):
        """Frequency bins: nfft // 2 + 1."""
        return self.nfft // 2 + 1

    def window(self):
        """The analysis window, (nfft,)."""
        return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(self.nfft) / self.nfft))


def analyze_frames(seg, cfg):
    """seg: (..., nfft) real -> (..., freqs) complex."""
    win = cfg.window()
    return np.fft.rfft(seg * win, axis=-1) / win.sum()


def synthesize_frames(X, cfg):
    """X: (..., freqs) -> windowed time frames (..., nfft), to be overlap-added."""
    win = cfg.window()
    return np.fft.irfft(X, n=cfg.nfft, axis=-1) * win * win.sum()


def stft(x, cfg=STFTConfig(), backend=None):
    """x: (samples, channels) -> (freqs, channels, frames) complex128."""
    if _backend.resolve(backend) == "rust":
        return _backend.core.stft(np.asarray(x, dtype=float), cfg.nfft, cfg.hop)
    n = len(x)
    half = cfg.nfft // 2
    total = n + 2 * half
    total += (-(total - cfg.nfft)) % cfg.hop
    z = np.zeros((total, x.shape[1]))
    z[half:half + n] = x
    frames = np.lib.stride_tricks.sliding_window_view(z, cfg.nfft, axis=0)[::cfg.hop]
    return analyze_frames(frames, cfg).transpose(2, 1, 0)


def istft(X, cfg=STFTConfig(), length=None, backend=None):
    """X: (freqs, channels, frames) -> (samples, channels)."""
    if _backend.resolve(backend) == "rust":
        y = _backend.core.istft(np.asarray(X, dtype=np.complex128), cfg.nfft, cfg.hop)
        return y if length is None else y[:length]
    _, M, T = X.shape
    frames = synthesize_frames(X.transpose(2, 1, 0), cfg)
    total = cfg.nfft + (T - 1) * cfg.hop
    out = np.zeros((total, M))
    norm = np.zeros(total)
    w2 = cfg.window() ** 2
    for t in range(T):
        s = slice(t * cfg.hop, t * cfg.hop + cfg.nfft)
        out[s] += frames[t].T
        norm[s] += w2
    out /= np.where(norm > 1e-10, norm, 1.0)[:, None]
    out = out[cfg.nfft // 2: total - cfg.nfft // 2]
    return out if length is None else out[:length]
