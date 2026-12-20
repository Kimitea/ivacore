"""Batch separation."""
import numpy as np

from .auxiva_ip import auxiva_ip
from .band import band_refine
from .iss import identity, sweep
from .stft import STFTConfig, istft, stft
from .subband import subband_split

METHODS = ("ss-band-tvg", "ss-tvg", "tvg-iss", "laplace-iss", "auxiva")


def check_method(method):
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")


def _sweeps(W, X, n, model="tvg"):
    for _ in range(n):
        W = sweep(W, X, model)
    return W


def _run(X, method, W, n_iter):
    """X is already normalised; W is None for a cold start."""
    F, M, _ = X.shape
    cold = W is None
    if method == "ss-band-tvg":
        if cold:
            W = subband_split(X, n_iter=6 if n_iter is None else n_iter)
        else:
            W = _sweeps(W, X, 5 if n_iter is None else n_iter)
        return band_refine(W, X, n_iter=3 if cold else 2)
    if method == "ss-tvg":
        if cold:
            return subband_split(X, n_iter=20 if n_iter is None else n_iter)
        return _sweeps(W, X, 20 if n_iter is None else n_iter)
    if method == "auxiva":
        return auxiva_ip(X, W, (100 if cold else 20) if n_iter is None else n_iter)
    model = "laplace" if method == "laplace-iss" else "tvg"
    if n_iter is None:
        n_iter = 160 if cold else 20
    return _sweeps(identity(F, M) if cold else W, X, n_iter, model)


def estimate(X, method="ss-band-tvg", W0=None, n_iter=None):
    """Estimate the demixing matrices of an STFT X (freqs, 2, frames) -> W (freqs, 2, 2).

    W0 warm-starts from an earlier solution. n_iter sets the sweeps of the main stage.
    The scale of W is arbitrary; use project_back to obtain source images.
    """
    check_method(method)
    X = np.asarray(X)
    if X.ndim != 3 or X.shape[1] != 2 or X.shape[2] < 1:
        raise ValueError("X must have shape (freqs, 2, frames); only 2 channels are supported")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains NaN or infinity")
    scale = float(np.sqrt(np.mean(np.abs(X) ** 2)))
    if scale == 0.0:
        return identity(X.shape[0]) if W0 is None else W0.copy()
    # near-silent frames (60 dB below average) would get enormous TVG weights and make the
    # iteration diverge, so they are left out of the estimation
    power = (np.abs(X) ** 2).mean((0, 1))
    X = X[:, :, power > 1e-6 * power.mean()]
    Xn = np.ascontiguousarray((X / scale).astype(np.complex64))
    W = None if W0 is None else (W0 * np.float32(scale)).astype(np.complex64)
    return (_run(Xn, method, W, n_iter) / np.float32(scale)).astype(np.complex64)


def project_back(W, X):
    """Images of the two outputs at microphone 0: (freqs, 2, frames)."""
    Wc = W.astype(np.complex128)
    a, b, c, d = Wc[:, 0, 0], Wc[:, 0, 1], Wc[:, 1, 0], Wc[:, 1, 1]
    det = a * d - b * c
    size = (np.abs(Wc) ** 2).sum((1, 2))
    ok = np.abs(det) > 1e-10 * size
    safe = np.where(ok, det, 1.0)
    # first row of inv(W)
    A = np.stack([d / safe, -b / safe], axis=1)
    Y = A[:, :, None] * (Wc @ X)
    if not ok.all():  # singular bins: share microphone 0 equally
        Y[~ok] = 0.5 * X[~ok, :1]
    return Y


def separate(x, fs=16000, method="ss-band-tvg", config=None, n_iter=None):
    """x: (samples, 2) waveform -> (samples, 2) separated source images at microphone 0."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or len(x) == 0:
        raise ValueError("x must have shape (samples, 2)")
    cfg = config or STFTConfig.for_sample_rate(fs)
    X = stft(x, cfg)
    W = estimate(X, method, n_iter=n_iter)
    return istft(project_back(W, X), cfg, length=len(x))
