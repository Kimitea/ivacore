"""Batch separation."""
import numpy as np

from . import _backend
from .auxiva_ip import auxiva_ip
from .band import band_refine
from .iss import identity, sweep
from .stft import STFTConfig, istft, stft
from .subband import subband_split

MIN_FRAMES = 4
METHODS = ("ss-band-tvg", "ss-tvg", "tvg-iss", "laplace-iss", "auxiva")


def check_method(method):
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")


def _sweeps(W, X, n, model, normalized):
    for _ in range(n):
        W = sweep(W, X, model, normalized=normalized)
    return W


def _run(X, method, W, n_iter, normalized):
    """X is already normalised; W is None for a cold start."""
    F, M, _ = X.shape
    cold = W is None
    if method == "ss-band-tvg":
        if cold:
            W = subband_split(X, n_iter=6 if n_iter is None else n_iter, normalized=normalized)
        else:
            W = _sweeps(W, X, 5 if n_iter is None else n_iter, "tvg", normalized)
        return band_refine(W, X, n_iter=3 if cold else 2, normalized=normalized)
    if method == "ss-tvg":
        if cold:
            return subband_split(X, n_iter=20 if n_iter is None else n_iter, normalized=normalized)
        return _sweeps(W, X, 20 if n_iter is None else n_iter, "tvg", normalized)
    if method == "auxiva":
        n = (100 if cold else 20) if n_iter is None else n_iter
        return auxiva_ip(X, W, n, normalized=normalized)
    model = "laplace" if method == "laplace-iss" else "tvg"
    if n_iter is None:
        n_iter = 160 if cold else 20
    return _sweeps(identity(F, M) if cold else W, X, n_iter, model, normalized)


def estimate(X, method="ss-band-tvg", W0=None, n_iter=None, normalize=True, backend=None):
    """Estimate the demixing matrices of an STFT X (freqs, 2, frames) -> W (freqs, 2, 2).

    W0 warm-starts from an earlier solution. n_iter sets the sweeps of the main stage.
    normalize rescales the outputs to unit power after every iteration (numerical safety only;
    it does not change the separation).
    The scale of W is arbitrary; use project_back to obtain source images.
    """
    check_method(method)
    X = np.asarray(X)
    if X.ndim != 3 or X.shape[1] != 2 or X.shape[2] < 1:
        raise ValueError("X must have shape (freqs, 2, frames); only 2 channels are supported")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains NaN or infinity")
    if _backend.resolve(backend) == "rust":
        W0 = None if W0 is None else np.asarray(W0, dtype=np.complex64)
        return _backend.core.estimate(X.astype(np.complex128, copy=False), method, W0, n_iter,
                                      normalize)
    power = (np.abs(X) ** 2).mean((0, 1))
    scale = float(np.sqrt(power.mean()))
    # with only a few frames that contain sound, a 2x2 filter is not determined
    if scale == 0.0 or (power > 1e-10 * power.mean()).sum() < MIN_FRAMES:
        return identity(X.shape[0]) if W0 is None else W0.copy()
    Xn = np.ascontiguousarray((X / scale).astype(np.complex64))
    W = None if W0 is None else (W0 * np.float32(scale)).astype(np.complex64)
    return (_run(Xn, method, W, n_iter, normalize) / np.float32(scale)).astype(np.complex64)


def project_back(W, X, backend=None):
    """Images of the two outputs at microphone 0: (freqs, 2, frames)."""
    if _backend.resolve(backend) == "rust":
        return _backend.core.project_back(np.asarray(W, dtype=np.complex64),
                                          np.asarray(X, dtype=np.complex128))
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


def separate(x, fs=16000, method="ss-band-tvg", config=None, n_iter=None, normalize=True,
             backend=None):
    """x: (samples, 2) waveform -> (samples, 2) separated source images at microphone 0."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or len(x) == 0:
        raise ValueError("x must have shape (samples, 2)")
    cfg = config or STFTConfig.for_sample_rate(fs)
    backend = _backend.resolve(backend)
    X = stft(x, cfg, backend)
    W = estimate(X, method, n_iter=n_iter, normalize=normalize, backend=backend)
    return istft(project_back(W, X, backend), cfg, length=len(x), backend=backend)
