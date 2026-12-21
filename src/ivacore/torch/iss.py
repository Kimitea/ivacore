"""Iterative source steering (ISS) sweeps, as in ivacore.iss.

X: (..., F, M, T) complex64, W: (..., F, M, M) complex64; "..." are batch dimensions.
"""
import torch

FLOOR = 1e-10


def identity(F, M=2, batch=(), device=None, dtype=torch.complex64):
    return torch.eye(M, dtype=dtype, device=device).expand(*batch, F, M, M).clone()


def power(y):
    """|y|^2, with a gradient that is defined at zero."""
    return y.real ** 2 + y.imag ** 2


def _steer(W, Y, k, num, den):
    """Apply the rank-1 update of source k. Bins with no energy are left unchanged."""
    M = W.shape[-2]
    den_k = den[..., k]
    own = torch.arange(M, device=W.device) == k
    v = num / den.clamp(min=FLOOR)
    v = torch.where(own, (1 - 1 / den_k.clamp(min=FLOOR).sqrt())[..., None].to(v.dtype), v)
    v = torch.where((den_k <= FLOOR)[..., None], 0, v)
    Y = Y - v[..., None] * Y[..., k:k + 1, :]
    W = W - v[..., None] * W[..., k:k + 1, :]
    return W, Y


def normalize(W, Y, sounding, return_factor=False):
    """Scale each output to unit mean power over the sounding frames (..., T). See ivacore.iss."""
    count = Y.shape[-3] * sounding.sum(-1, keepdim=True)
    g = (power(Y) * sounding[..., None, None, :]).sum((-3, -1)) / count.clamp(min=1)     # (..., M)
    c = torch.where(g > FLOOR, 1 / g.clamp(min=FLOOR).sqrt(), 1.0).to(torch.float32)
    W = W * c[..., None, :, None]
    return (W, c) if return_factor else W


def sounding_frames(X):
    return power(X).sum((-3, -2)) > FLOOR


def sweep(W, X, model="tvg", skip_silent=True, return_factor=False, normalized=True):
    """One sweep with a variance shared by all bins of X. model: "tvg" or "laplace"."""
    F, M, T = X.shape[-3:]
    Y = W @ X
    for k in range(M):                                  # sources are updated one after another
        r = power(Y).sum(-3)                            # (..., M, T)
        if model == "tvg":                              # silent frames are not counted
            active = r > FLOOR
            count = active if skip_silent else torch.ones_like(active)
            ph = torch.where(active, F / r.clamp(min=FLOOR), 0.0)
            n = count.sum(-1).clamp(min=1).to(torch.float32)                             # (..., M)
        else:
            ph = 0.5 / r.clamp(min=FLOOR ** 2).sqrt()
            n = ph.new_full(ph.shape[:-1], T)
        ph = ph.to(torch.float32)
        Yk = Y[..., k, :]
        num = torch.einsum("...mt,...fmt,...ft->...fm", ph.to(Y.dtype), Y, Yk.conj())
        den = torch.einsum("...mt,...ft->...fm", ph, power(Yk))
        W, Y = _steer(W, Y, k, num / n[..., None, :], den / n[..., None, :])
    c = torch.ones(W.shape[:-3] + (M,), device=W.device)
    if normalized:
        W, c = normalize(W, Y, sounding_frames(X), return_factor=True)
    return (W, c) if return_factor else W


def sweep_band(W, X, edges, widths, skip_silent=True, normalized=True):
    """One sweep with a time-varying variance per frequency band.

    edges, widths: first bin and number of bins of each band (integer tensors).
    """
    M = X.shape[-2]
    band = torch.repeat_interleave(torch.arange(len(edges), device=X.device), widths)  # bin -> band
    Y = W @ X
    for k in range(M):
        a = power(Y)
        r = a.new_zeros(a.shape[:-3] + (len(edges),) + a.shape[-2:]).index_add(-3, band, a)
        r = r.index_select(-3, band)                    # (..., F, M, T): sum over the bin's band
        active = r > FLOOR                              # silent in this band: not counted
        ph = widths[band][:, None, None] / r.clamp(min=FLOOR)
        ph = torch.where(active, ph, 0.0).to(torch.float32)
        count = active if skip_silent else torch.ones_like(active)
        n = count.sum(-1).clamp(min=1).to(torch.float32)                              # (..., F, M)
        Yk = Y[..., k, :]
        num = torch.einsum("...fmt,...fmt,...ft->...fm", ph.to(Y.dtype), Y, Yk.conj())
        den = torch.einsum("...fmt,...ft->...fm", ph, power(Yk))
        W, Y = _steer(W, Y, k, num / n, den / n)
    if normalized:
        W = normalize(W, Y, sounding_frames(X))
    return W
