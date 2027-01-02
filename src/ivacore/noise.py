"""Noise floor and signal-to-noise ratio of a multichannel STFT, from the recording alone.

The estimator assumes noise that is white across the channels (equal power, uncorrelated) and
roughly stationary; speech from point sources is correlated across the channels. In every block of
frames the smallest eigenvalue of the spatial covariance is the noise power plus whatever the
sources leak into the weakest direction, so the minimum over blocks is an upper bound of it. The
bias of that minimum on pure noise is removed with a table (tools/gen_noise_table.py).

It does not see noise that is not white across channels (different level or colour per channel),
bursts that are absent in the quiet blocks, or a hum (a steady tone has a rank-one covariance and
is reported by tone_bins instead). With reverberation the SNR is underestimated when it is high.
"""
from typing import NamedTuple

import numpy as np

from . import _backend
from ._noise_table import CAL, MAX_CHANNELS, MAX_GROUP

HALF = 20              # tone detector: neighbourhood of +-HALF bins
STABILITY = 0.7        # tone detector: 10th percentile over time / median over time
PROMINENCE_DB = 8.0    # tone detector: bin power over the median of its neighbourhood


class NoiseEstimate(NamedTuple):
    """Result of estimate_noise.

    sigma2: (freqs,) noise power per channel and bin, in the units of |X|^2.
    snr_db: 10 log10((P - noise) / noise), P = mean |X|^2 over everything.
    tone_bins: bins holding a steady narrow-band component (mains hum etc.).
    tone_fraction: share of the long-term power spectrum in those bins.
    """

    sigma2: np.ndarray       # (freqs,) noise power per channel and bin, in the units of |X|^2
    snr_db: float            # 10 log10((P - noise) / noise), P = mean |X|^2 over everything
    tone_bins: int           # bins holding a steady narrow-band component (mains hum etc.)
    tone_fraction: float     # share of the long-term power spectrum in those bins


def block_length(channels):
    return max(12, 3 * channels)


def _groups(n_blocks):
    """Sizes of the consecutive groups of blocks that are reduced by a minimum (each <= MAX_GROUP)."""
    n = -(-n_blocks // MAX_GROUP)
    return [n_blocks // n + (i < n_blocks % n) for i in range(n)]


def estimate_noise(X, backend=None):
    """NoiseEstimate of an STFT X (freqs, channels, frames); needs 2 to 16 channels and at least
    two blocks of max(12, 3 * channels) frames."""
    X = np.asarray(X)
    if X.ndim != 3 or X.shape[1] < 2 or X.shape[0] < 1:
        raise ValueError("X must have shape (freqs, channels, frames) with at least 2 channels")
    F, M, T = X.shape
    if M > MAX_CHANNELS:
        raise ValueError(f"noise estimation supports at most {MAX_CHANNELS} channels")
    if T < 2 * block_length(M):
        raise ValueError(f"noise estimation needs at least {2 * block_length(M)} frames for "
                         f"{M} channels")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains NaN or infinity")
    if _backend.resolve(backend) == "rust":
        sigma2, snr, bins, frac = _backend.core.estimate_noise(X.astype(np.complex128, copy=False))
        return NoiseEstimate(sigma2, snr, bins, frac)
    X = np.asarray(X, dtype=np.complex128)
    B = block_length(M)
    nb = T // B
    Xb = X[:, :, :nb * B].reshape(F, M, nb, B)
    C = np.einsum("fmbt,fnbt->fbmn", Xb, Xb.conj()) / B
    lam = np.linalg.eigvalsh(C)[:, :, 0]                                    # (F, nb)
    sigma2 = np.zeros(F)
    start = 0
    sizes = _groups(nb)
    for g in sizes:
        sigma2 += lam[:, start:start + g].min(axis=1) * CAL[M - 2][g - 1]
        start += g
    sigma2 /= len(sizes)
    total = float(np.mean(np.abs(X) ** 2))
    noise = float(sigma2.mean())
    snr = 10 * np.log10(max(total - noise, 1e-12 * total) / max(noise, 1e-300))
    bins, frac = tone_bins(X)
    return NoiseEstimate(sigma2, float(snr), bins, frac)


def tone_bins(X):
    """(number of bins, share of the power spectrum) of steady narrow-band components: bins whose
    power over time is nearly constant and that stand out from their neighbours."""
    P = np.mean(np.abs(X) ** 2, axis=1)                                     # (F, T)
    med = np.median(P, axis=1)
    p10 = np.percentile(P, 10, axis=1)
    stable = p10 / np.maximum(med, 1e-30) > STABILITY
    pad = np.pad(med, HALF, mode="edge")
    nbr = np.median(np.lib.stride_tricks.sliding_window_view(pad, 2 * HALF + 1), axis=1)
    tone = stable & (med / np.maximum(nbr, 1e-30) > 10 ** (PROMINENCE_DB / 10))
    total = med.sum()
    return int(tone.sum()), float(med[tone].sum() / total) if total > 0 else 0.0


def select_outputs(W, X, keep, backend=None):
    """Keep the `keep` outputs of W (freqs, n, channels) that look most like sources, drop the others.

    A speech output has a bursty power over time and a noise output a steady one, so the outputs
    are ranked by the mean over bins and frames of P^2 / mean_t(P)^2, P = |W X|^2 (a kurtosis of
    the power). Returns (freqs, keep, channels), the rows kept in their original order.
    """
    W = np.asarray(W, dtype=np.complex64)
    X = np.asarray(X)
    if X.ndim != 3 or W.ndim != 3 or W.shape[0] != X.shape[0] or W.shape[2] != X.shape[1]:
        raise ValueError("W and X shapes do not match")
    n = W.shape[1]
    if not 1 <= keep <= n:
        raise ValueError("keep must be between 1 and the number of outputs")
    if _backend.resolve(backend) == "rust":
        return _backend.core.select_outputs(W, X.astype(np.complex128, copy=False), keep)
    P = np.abs(W.astype(np.complex128) @ np.asarray(X, dtype=np.complex128)) ** 2   # (F, n, T)
    mean = P.mean(axis=2, keepdims=True)
    kurt = (P ** 2 / np.maximum(mean ** 2, 1e-30)).mean(axis=2).sum(axis=0)       # (n,)
    order = sorted(range(n), key=lambda i: (-kurt[i], i))
    return np.ascontiguousarray(W[:, sorted(order[:keep])])
