"""Band-TVG: two-stage determined 2ch IVA (research code, see NOTES.md E112-E135).

Stage 1: Subband-Splitting TVG-ISS (high->low, overlapping subbands), float32.
Stage 2: ISS with band-wise time-varying variance, band counts refined 16 -> 64 -> 256.
Input X: STFT (F, M=2, T) complex; returns W (F,2,2) complex64. Use project-back per bin
(scale = inv(W)[:,0,:]) to get mic-0 images.
"""
import numpy as np


def sweep_tvg(W, X):
    """One ISS sweep, TVG model (variance shared across all bins of X)."""
    F, M, T = X.shape
    Y = W @ X
    for k in range(M):
        a = np.abs(Y) ** 2
        ph = (F / np.maximum(a.sum(0), np.float32(1e-10))).astype(np.float32)
        Yk = Y[:, k]
        num = np.einsum('mt,fmt,ft->fm', ph, Y, Yk.conj(), optimize=True) / T
        den = np.einsum('mt,ft->fm', ph, np.abs(Yk) ** 2, optimize=True) / T
        v = num / np.maximum(den, np.float32(1e-10))
        v[:, k] = 1 - 1 / np.sqrt(np.maximum(den[:, k], np.float32(1e-10)))
        Y = Y - v[..., None] * Yk[:, None, :]
        W = W - v[..., None] * W[:, k:k + 1]
    return W.astype(np.complex64)


def sweep_band(W, X, edges, widths):
    """One ISS sweep with band-wise time-varying variance (bands given by edges/widths)."""
    F, M, T = X.shape
    Y = W @ X
    for k in range(M):
        a = np.abs(Y) ** 2
        r = np.repeat(np.add.reduceat(a, edges, axis=0), widths, axis=0)
        ph = (np.repeat(widths, widths)[:, None, None] / np.maximum(r, np.float32(1e-10))).astype(np.float32)
        Yk = Y[:, k]
        num = np.einsum('fmt,fmt,ft->fm', ph, Y, Yk.conj(), optimize=True) / T
        den = np.einsum('fmt,ft->fm', ph, np.abs(Yk) ** 2, optimize=True) / T
        v = num / np.maximum(den, np.float32(1e-10))
        v[:, k] = 1 - 1 / np.sqrt(np.maximum(den[:, k], np.float32(1e-10)))
        Y = Y - v[..., None] * Yk[:, None, :]
        W = W - v[..., None] * W[:, k:k + 1]
    return W.astype(np.complex64)


def make_bands(F, nb):
    e = np.linspace(0, F, nb + 1).astype(int)[:-1]
    return e, np.diff(np.append(e, F))


def subband_split(X, n=6, th_w=4, th_d=2, high_to_low=True):
    F = X.shape[0]
    W = np.tile(np.eye(2, dtype=np.complex64), (F, 1, 1))
    wd = F // th_w
    sh = max(1, wd // th_d)
    starts = list(range(0, F - wd + 1, sh))
    if starts[-1] + wd < F:
        starts.append(F - wd)
    if high_to_low:
        starts = starts[::-1]
    for s in starts:
        sl = slice(s, s + wd)
        Xs = np.ascontiguousarray(X[sl])
        Ws = W[sl].copy()
        for _ in range(n):
            Ws = sweep_tvg(Ws, Xs)
        W[sl] = Ws
    return W


def band_refine(W, X, levels=(16, 64, 256), n=3):
    F = X.shape[0]
    for nb in levels:
        e, w = make_bands(F, nb)
        for _ in range(n):
            W = sweep_band(W, X, e, w)
    return W


def separate(X, n_ss=6, levels=(16, 64, 256), n_band=3):
    """X: (F,2,T) complex STFT (nfft 8192, 75% overlap recommended) -> W (F,2,2) complex64."""
    X = np.ascontiguousarray(X.astype(np.complex64))
    return band_refine(subband_split(X, n_ss), X, levels, n_band)


def apply_project_back(W, X):
    """Mic-0 images of the two outputs: (F,2,T)."""
    Wc = W.astype(complex)
    A = np.linalg.inv(Wc)[:, 0, :]
    return A[:, :, None] * (Wc @ X)
