"""Iterative source steering (ISS) sweeps. X: (F, M, T) complex64, W: (F, M, M) complex64.

This is the NumPy reference: the future Rust core must reproduce these functions.
"""
import numpy as np

FLOOR = np.float32(1e-10)


def identity(F, M=2):
    return np.tile(np.eye(M, dtype=np.complex64), (F, 1, 1))


def _steer(W, Y, k, num, den):
    """Apply the rank-1 update of source k. Bins with no energy are left unchanged."""
    v = num / np.maximum(den, FLOOR)
    v[:, k] = 1 - 1 / np.sqrt(np.maximum(den[:, k], FLOOR))
    v[den[:, k] <= FLOOR] = 0
    Yk = Y[:, k]
    Y = Y - v[..., None] * Yk[:, None, :]
    W = W - v[..., None] * W[:, k:k + 1]
    return W, Y


def normalize(W, Y, sounding, return_factor=False):
    """Scale each output to unit mean power. One factor per output, shared by all bins of Y.

    The scale of an output is arbitrary (project_back removes it), so this only keeps the numbers
    bounded. The mean is taken over frames with sound: with silence included, W would depend on
    how much silence the input has.
    """
    g = (np.abs(Y[:, :, sounding]) ** 2).mean((0, 2)) if sounding.any() else np.zeros(W.shape[1])
    c = np.where(g > FLOOR, 1 / np.sqrt(np.maximum(g, FLOOR)), 1).astype(np.float32)
    W = W * c[:, None]
    return (W, c) if return_factor else W


def sounding_frames(X):
    return (np.abs(X) ** 2).sum((0, 1)) > FLOOR


def sweep(W, X, model="tvg", skip_silent=True, return_factor=False, normalized=True):
    """One sweep with a variance shared by all bins of X. model: "tvg" or "laplace".

    skip_silent=False counts silent frames in the TVG average (only used by tests).
    return_factor=True also returns the factor (M,) that normalize() applied to each output.
    normalized=False leaves the scale of the outputs as the update produced it.
    """
    F, M, T = X.shape
    Y = W @ X
    for k in range(M):
        r = (np.abs(Y) ** 2).sum(0)
        if model == "tvg":
            # The TVG weight F/r does not depend on the scale of W, so a silent frame (r = 0)
            # adds nothing to num and den. It must not be counted in the mean either, or
            # den_kk stays below 1 and W grows by the same factor in every sweep.
            active = r > FLOOR
            count = active if skip_silent else np.ones_like(active)
            ph = np.where(active, F / np.maximum(r, FLOOR), 0)
            n = np.maximum(count.sum(1), 1).astype(np.float32)          # (M,)
        else:
            ph = 0.5 / np.maximum(np.sqrt(r), FLOOR)
            n = T
        ph = ph.astype(np.float32)
        Yk = Y[:, k]
        num = np.einsum("mt,fmt,ft->fm", ph, Y, Yk.conj(), optimize=True) / n
        den = np.einsum("mt,ft->fm", ph, np.abs(Yk) ** 2, optimize=True) / n
        W, Y = _steer(W, Y, k, num, den)
    c = np.ones(M, np.float32)
    if normalized:
        W, c = normalize(W, Y, sounding_frames(X), return_factor=True)
    W = W.astype(np.complex64)
    return (W, c) if return_factor else W


def sweep_band(W, X, edges, widths, skip_silent=True, normalized=True):
    """One sweep with a time-varying variance per frequency band."""
    _, M, _ = X.shape
    Y = W @ X
    for k in range(M):
        a = np.abs(Y) ** 2
        r = np.repeat(np.add.reduceat(a, edges, axis=0), widths, axis=0)
        active = r > FLOOR                     # silent in this band: not counted (see sweep)
        ph = np.repeat(widths, widths)[:, None, None] / np.maximum(r, FLOOR)
        ph = np.where(active, ph, 0).astype(np.float32)
        count = active if skip_silent else np.ones_like(active)
        n = np.maximum(count.sum(2), 1).astype(np.float32)          # (F, M)
        Yk = Y[:, k]
        num = np.einsum("fmt,fmt,ft->fm", ph, Y, Yk.conj(), optimize=True) / n
        den = np.einsum("fmt,ft->fm", ph, np.abs(Yk) ** 2, optimize=True) / n
        W, Y = _steer(W, Y, k, num, den)
    if normalized:
        W = normalize(W, Y, sounding_frames(X))
    return W.astype(np.complex64)
