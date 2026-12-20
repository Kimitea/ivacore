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


def sweep(W, X, model="tvg"):
    """One sweep with a variance shared by all bins of X. model: "tvg" or "laplace"."""
    F, M, T = X.shape
    Y = W @ X
    for k in range(M):
        r = (np.abs(Y) ** 2).sum(0)
        if model == "tvg":
            ph = F / np.maximum(r, FLOOR)
        else:
            ph = 0.5 / np.maximum(np.sqrt(r), FLOOR)
        ph = ph.astype(np.float32)
        Yk = Y[:, k]
        num = np.einsum("mt,fmt,ft->fm", ph, Y, Yk.conj(), optimize=True) / T
        den = np.einsum("mt,ft->fm", ph, np.abs(Yk) ** 2, optimize=True) / T
        W, Y = _steer(W, Y, k, num, den)
    return W.astype(np.complex64)


def sweep_band(W, X, edges, widths):
    """One sweep with a time-varying variance per frequency band."""
    _, M, T = X.shape
    Y = W @ X
    for k in range(M):
        a = np.abs(Y) ** 2
        r = np.repeat(np.add.reduceat(a, edges, axis=0), widths, axis=0)
        ph = (np.repeat(widths, widths)[:, None, None] / np.maximum(r, FLOOR)).astype(np.float32)
        Yk = Y[:, k]
        num = np.einsum("fmt,fmt,ft->fm", ph, Y, Yk.conj(), optimize=True) / T
        den = np.einsum("fmt,ft->fm", ph, np.abs(Yk) ** 2, optimize=True) / T
        W, Y = _steer(W, Y, k, num, den)
    return W.astype(np.complex64)
