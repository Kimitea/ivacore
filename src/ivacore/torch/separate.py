"""Batch separation, as in ivacore.separate."""
import torch

from ..separate import MIN_FRAMES, check_method
from ..stft import STFTConfig
from .auxiva_ip import auxiva_ip
from .band import band_refine
from .iss import identity, power, sweep
from .stft import istft, stft
from .subband import subband_split


def _sweeps(W, X, n, model, normalized):
    for _ in range(n):
        W = sweep(W, X, model, normalized=normalized)
    return W


def _run(X, method, W, n_iter, normalized):
    """X is already normalised; W is None for a cold start."""
    F, M = X.shape[-3:-1]
    start = identity(F, M, X.shape[:-3], X.device)
    cold = W is None
    if method in ("ss-band-tvg", "ss-band-tvg-fast"):
        if cold:
            n, th_d = (6, 2) if method == "ss-band-tvg-fast" else (20, 4)
            W = subband_split(X, n_iter=n if n_iter is None else n_iter, th_d=th_d,
                              normalized=normalized)
        else:
            W = _sweeps(W, X, 5 if n_iter is None else n_iter, "tvg", normalized)
        return band_refine(W, X, n_iter=3 if cold else 2, normalized=normalized)
    if method == "tvg-band":
        if cold:
            W = _sweeps(start, X, 160 if n_iter is None else n_iter, "tvg", normalized)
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
    return _sweeps(start if cold else W, X, n_iter, model, normalized)


class _Projector(torch.autograd.Function):
    """Projector onto the eigenvectors of the K largest eigenvalues of a Hermitian matrix.

    Its own backward, because the one of torch.linalg.eigh divides by the differences of all
    pairs of eigenvalues, also equal ones that the projector does not depend on (e.g. the empty
    directions of noise-free mixtures).
    """

    @staticmethod
    def forward(ctx, C, K):
        lam, V = torch.linalg.eigh(C)
        ctx.save_for_backward(lam, V)
        ctx.K = K
        return V[..., -K:] @ V[..., -K:].mH

    @staticmethod
    def backward(ctx, grad):
        lam, V = ctx.saved_tensors
        M = lam.shape[-1]
        chosen = torch.arange(M, device=lam.device) >= M - ctx.K
        gap = (lam[..., :, None] - lam[..., None, :]).abs()
        H = V.mH @ ((grad + grad.mH) / 2) @ V
        H = torch.where(chosen[:, None] != chosen, H / gap.clamp(min=1e-12), 0)
        return V @ H @ V.mH, None


def subspace(X, n_src):
    """Principal-subspace reduction, see ivacore.separate.subspace. Returns (Z, A, B)."""
    F, M = X.shape[-3:-1]
    C = X @ X.mH
    total = torch.diagonal(C, dim1=-2, dim2=-1).real.sum((-2, -1))
    lam = 1e-12 * total / F + 1e-30
    first = torch.arange(M, device=X.device) < n_src
    C = C + lam[..., None, None, None] * torch.diag(first.to(C.dtype))
    P = _Projector.apply(C, n_src)
    A = P[..., :n_src, :]
    head = A[..., :n_src] + 1e-10 * torch.eye(n_src, device=X.device)
    B = torch.linalg.solve(head.mT, P[..., :n_src].mT).mT
    return A @ X, A, B


def estimate(X, method="ss-band-tvg", W0=None, n_iter=None, normalize=True, n_src=None):
    """Demixing matrices of an STFT X (..., freqs, M, frames) -> W (..., freqs, n_src, M).

    Arguments as ivacore.estimate. Every item of a batch is treated on its own.
    """
    check_method(method)
    if X.ndim < 3 or X.shape[-2] < 2 or X.shape[-3] < 1 or X.shape[-1] < 1:
        raise ValueError("X must have shape (..., freqs, channels, frames) with >= 2 channels")
    F, M = X.shape[-3:-1]
    K = M if n_src is None else n_src
    if not 2 <= K <= M:
        raise ValueError("n_src must be between 2 and the number of channels")
    if W0 is not None and W0.shape != X.shape[:-3] + (F, K, M):
        raise ValueError("W0 must have shape (..., freqs, sources, channels)")
    if not torch.isfinite(X).all():
        raise ValueError("X contains NaN or infinity")
    X = X.to(torch.complex128)
    if K < M:
        Z, A, B = subspace(X, K)
        if W0 is not None:
            W0 = (W0.to(torch.complex128) @ B).to(torch.complex64)
        W = estimate(Z, method, W0, n_iter, normalize)
        return (W.to(torch.complex128) @ A).to(torch.complex64)
    frame_power = power(X).mean((-3, -2))                                     # (..., frames)
    mean = frame_power.mean(-1)
    # items with too few sounding frames are not estimated (see ivacore.estimate)
    ok = (mean > 0) & ((frame_power > 1e-10 * mean[..., None]).sum(-1) >= max(MIN_FRAMES, 2 * M))
    scale = torch.where(ok, mean, 1.0).sqrt()[..., None, None, None]
    Xn = torch.where(ok[..., None, None, None], X / scale, 0).to(torch.complex64)
    W = None if W0 is None else (W0 * scale.float()).to(torch.complex64)
    W = _run(Xn, method, W, n_iter, normalize) / scale.float()
    fallback = identity(F, M, X.shape[:-3], X.device) if W0 is None else W0.to(torch.complex64)
    return torch.where(ok[..., None, None, None], W, fallback)


def output_gains(W, X, per_output=False):
    """Complex gain (..., freqs, K) that brings the outputs of W back to microphone 0 over X."""
    K, M = W.shape[-2:]
    total = power(X).sum((-3, -2, -1))
    lam = 1e-12 * total / X.shape[-3] + 1e-30
    eye = torch.eye(M, device=X.device)
    C = X @ X.mH + lam[..., None, None, None] * eye                 # microphone covariance
    G = W @ C @ W.mH                                                # output covariance
    b = (C[..., :1, :] @ W.mH)[..., 0, :]                           # microphone 0 vs outputs
    p = torch.diagonal(G, dim1=-2, dim2=-1).real
    d = torch.where(p > 0, p, 1.0).sqrt()
    if per_output:
        return b / d ** 2
    G = G / (d[..., :, None] * d[..., None, :]) + 1e-10 * torch.eye(K, device=X.device)
    return torch.linalg.solve(G.mT, (b / d)[..., None])[..., 0] / d


def project_back(W, X, per_output=False):
    """Images of the outputs at microphone 0: (..., freqs, K, frames) complex128."""
    W, X = W.to(torch.complex128), X.to(torch.complex128)
    return output_gains(W, X, per_output)[..., None] * (W @ X)


def separate(x, fs=16000, method="ss-band-tvg", config=None, n_iter=None, normalize=True,
             n_src=None):
    """x: (samples, M) or (batch, samples, M) -> the same with n_src (default M) in place of M.

    The result is on the device and of the dtype of x, and differentiable with respect to x.
    Items of a batch are separated independently of each other.
    """
    if x.ndim not in (2, 3) or x.shape[-1] < 2 or x.shape[-2] == 0:
        raise ValueError("x must have shape ([batch,] samples, channels) with >= 2 channels")
    if not x.is_floating_point():
        raise ValueError("x must be a floating-point tensor")
    cfg = config or STFTConfig.for_sample_rate(fs)
    X = stft(x, cfg)
    W = estimate(X, method, n_iter=n_iter, normalize=normalize, n_src=n_src)
    return istft(project_back(W, X), cfg, length=x.shape[-2]).to(x.dtype)
