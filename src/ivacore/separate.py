"""Batch separation."""
import numpy as np

from . import _backend
from .auxiva_ip import auxiva_ip
from .band import band_refine
from .iss import identity, sweep
from .noise import select_outputs
from .stft import STFTConfig, istft, stft
from .subband import subband_split

MIN_FRAMES = 4
METHODS = ("ss-band-tvg", "ss-band-tvg-fast", "tvg-band", "ss-tvg", "tvg-iss", "laplace-iss", "auxiva")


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
    if method in ("ss-band-tvg", "ss-band-tvg-fast"):
        if cold:
            # default: 20 sweeps, subbands shifted by a quarter of their width;
            # fast: 6 sweeps, shifted by half (enough for 2 clean sources, weaker beyond that)
            n, th_d = (6, 2) if method == "ss-band-tvg-fast" else (20, 4)
            W = subband_split(X, n_iter=n if n_iter is None else n_iter, th_d=th_d,
                              normalized=normalized)
        else:
            W = _sweeps(W, X, 5 if n_iter is None else n_iter, "tvg", normalized)
        return band_refine(W, X, n_iter=3 if cold else 2, normalized=normalized)
    if method == "tvg-band":
        if cold:
            W = _sweeps(identity(F, M), X, 160 if n_iter is None else n_iter, "tvg", normalized)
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


def subspace(X, n_src):
    """Reduce (freqs, M, frames) to the n_src-dimensional principal subspace of each bin, expressed
    in the coordinates of the first n_src microphones.

    Returns (Z, A, B): Z = A X is (freqs, n_src, frames); A (freqs, n_src, M) are the first rows of
    the projector; B (freqs, M, n_src) maps Z back into the subspace of all microphones.
    """
    F, M, _ = X.shape
    C = X @ X.conj().swapaxes(1, 2)
    # a tiny preference for the first microphones decides bins without energy
    lam = 1e-12 * float(np.einsum("fmm->", C).real) / F + 1e-30
    C = C + lam * np.diag((np.arange(M) < n_src).astype(float))
    V = np.linalg.eigh(C)[1][:, :, M - n_src:]
    P = V @ V.conj().swapaxes(1, 2)
    A = P[:, :n_src]
    head = A[:, :, :n_src] + 1e-10 * np.eye(n_src)
    B = np.linalg.solve(head.swapaxes(1, 2), P[:, :, :n_src].swapaxes(1, 2)).swapaxes(1, 2)
    return A @ X, A, B


def estimate(X, method="ss-band-tvg", W0=None, n_iter=None, normalize=True, backend=None,
             n_src=None, n_noise=0, drop_weak=False):
    """Estimate the demixing matrices of an STFT X (freqs, M, frames) -> W (freqs, M, M).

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
    """
    check_method(method)
    X = np.asarray(X)
    if X.ndim != 3 or X.shape[1] < 2 or X.shape[0] < 1 or X.shape[2] < 1:
        raise ValueError("X must have shape (freqs, channels, frames) with at least 2 channels")
    M = X.shape[1]
    if drop_weak:
        if n_noise or W0 is not None:
            raise ValueError("drop_weak cannot be combined with n_noise or W0")
        from .count import MAX_OUTPUTS, drop_weak_outputs
        W = estimate(X, method, None, n_iter, normalize, backend, min(M, MAX_OUTPUTS) if n_src is None else n_src)
        return drop_weak_outputs(W, X, backend=backend)
    K = M if n_src is None else n_src
    if not 2 <= K <= M:
        raise ValueError("n_src must be between 2 and the number of channels")
    if W0 is not None and np.shape(W0) != (X.shape[0], K, M):
        raise ValueError("W0 must have shape (freqs, sources, channels)")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains NaN or infinity")
    if n_noise:
        if n_noise < 0 or K + n_noise > M:
            raise ValueError("n_noise must be between 0 and channels - n_src")
        if W0 is not None:
            raise ValueError("W0 cannot be combined with n_noise")
        W = estimate(X, method, None, n_iter, normalize, backend, K + n_noise)
        return select_outputs(W, X, K, backend)
    if _backend.resolve(backend) == "rust":
        W0 = None if W0 is None else np.asarray(W0, dtype=np.complex64)
        return _backend.core.estimate(X.astype(np.complex128, copy=False), method, W0, n_iter,
                                      normalize, K)
    if K < M:
        Z, A, B = subspace(np.asarray(X, dtype=np.complex128), K)
        if W0 is not None:
            W0 = (np.asarray(W0, dtype=np.complex128) @ B).astype(np.complex64)
        W = estimate(Z, method, W0, n_iter, normalize, "numpy")
        return (W.astype(np.complex128) @ A).astype(np.complex64)
    power = (np.abs(X) ** 2).mean((0, 1))
    scale = float(np.sqrt(power.mean()))
    # with only a few frames that contain sound, an M x M filter is not determined
    if scale == 0.0 or (power > 1e-10 * power.mean()).sum() < max(MIN_FRAMES, 2 * M):
        return identity(X.shape[0], M) if W0 is None else W0.copy()
    Xn = np.ascontiguousarray((X / scale).astype(np.complex64))
    W = None if W0 is None else (W0 * np.float32(scale)).astype(np.complex64)
    return (_run(Xn, method, W, n_iter, normalize) / np.float32(scale)).astype(np.complex64)


def output_gains(W, X, per_output=False):
    """Complex gain (freqs, M) that brings the outputs of W back to microphone 0 over X.

    The default fits all outputs jointly: the gains g minimise |x0 - sum_k g_k y_k|^2. For an
    invertible W this is the first row of inv(W); where W is (nearly) singular the gains stay
    bounded. per_output=True fits every output on its own, as
    pyroomacoustics.bss.projection_back does; this loses some separation quality when the
    outputs are correlated within a bin.
    A tiny prior (white, uncorrelated microphones) decides bins in which X has no energy.
    """
    W = np.asarray(W, dtype=np.complex128)
    K, M = W.shape[1:]
    lam = 1e-12 * float((np.abs(X) ** 2).sum()) / X.shape[0] + 1e-30
    C = X @ X.conj().swapaxes(1, 2) + lam * np.eye(M)        # microphone covariance
    Wh = W.conj().swapaxes(1, 2)
    G = W @ C @ Wh                                           # output covariance
    b = (C[:, :1] @ Wh)[:, 0]                                # microphone 0 against outputs
    d = np.sqrt(np.maximum(np.einsum("fkk->fk", G).real, 0))
    d = np.where(d > 0, d, 1)
    if per_output:
        return b / d ** 2
    G = G / (d[:, :, None] * d[:, None, :]) + 1e-10 * np.eye(K)
    a = np.linalg.solve(G.swapaxes(1, 2), (b / d)[..., None])[..., 0]
    return a / d


def apply_gains(W, X, g):
    """Source images g * (W X): (freqs, sources, frames)."""
    return g[:, :, None] * (np.asarray(W, dtype=np.complex128) @ X)


def project_back(W, X, backend=None, per_output=False):
    """Images of the M outputs at microphone 0: (freqs, M, frames).

    The gains are fitted on X itself, all outputs jointly (for an invertible W, the first row of
    inv(W)). per_output=True fits every output on its own, as pyroomacoustics.bss.projection_back
    does; this loses some quality when the outputs are correlated within a bin.
    """
    if _backend.resolve(backend) == "rust":
        return _backend.core.project_back(np.asarray(W, dtype=np.complex64),
                                          np.asarray(X, dtype=np.complex128), per_output)
    return apply_gains(W, X, output_gains(W, X, per_output))


def separate(x, fs=16000, method="ss-band-tvg", config=None, n_iter=None, normalize=True,
             backend=None, n_src=None, n_noise=0, drop_weak=False):
    """x: (samples, M) waveform -> (samples, n_src) separated source images at microphone 0.

    n_src defaults to M, the number of microphones. n_noise, drop_weak: see estimate
    (with drop_weak the number of columns is what is left)."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] < 2 or len(x) == 0:
        raise ValueError("x must have shape (samples, channels) with at least 2 channels")
    cfg = config or STFTConfig.for_sample_rate(fs)
    backend = _backend.resolve(backend)
    X = stft(x, cfg, backend)
    W = estimate(X, method, n_iter=n_iter, normalize=normalize, backend=backend, n_src=n_src,
                 n_noise=n_noise, drop_weak=drop_weak)
    return istft(project_back(W, X, backend), cfg, length=len(x), backend=backend)
