"""The compared methods. Every method gets the STFT X (freqs, mics, frames) of the mixture and returns the
separated signals (freqs, K, frames) before the common projection back to microphone 0."""
import numpy as np
import pyroomacoustics as pra

import ivacore
from ivacore._backend import core

NAMES = ("ss-band-tvg", "ss-band-tvg-fast", "ss-tvg", "tvg-iss", "tvg-band", "auxiva", "ilrma")


def joint_pb(Y, x0):
    """images at microphone 0 of separated Y (F, K, T): the library's projection back, applied to any method"""
    G = Y @ Y.conj().swapaxes(1, 2)
    b = (x0[:, None, :] @ Y.conj().swapaxes(1, 2))[:, 0]
    d = np.sqrt(np.maximum(np.einsum("fkk->fk", G).real, 0))
    d = np.where(d > 0, d, 1)
    G = G / (d[:, :, None] * d[:, None, :]) + 1e-10 * np.eye(Y.shape[1])
    return (np.linalg.solve(G.swapaxes(1, 2), (b / d)[..., None])[..., 0] / d)[:, :, None] * Y


def estimators(X):
    """name -> function returning the separated signals (F, K, T) before projection back"""
    Xt = X.transpose(2, 0, 1)
    Xn = np.ascontiguousarray((X / np.sqrt(np.mean(np.abs(X) ** 2))).astype(np.complex64))

    def lib(m):
        return lambda: ivacore.estimate(X, m, backend="rust").astype(np.complex128) @ X

    def tvg_band():
        W = ivacore.estimate(Xn, "tvg-iss", backend="rust")
        return core.band_refine(W, Xn, [16, 64, 256], 3).astype(np.complex128) @ Xn

    def pra_method(f, **kw):
        np.random.seed(0)
        return f(Xt, proj_back=False, **kw).transpose(1, 2, 0)

    return {"ss-band-tvg": lib("ss-band-tvg"), "ss-band-tvg-fast": lib("ss-band-tvg-fast"), "ss-tvg": lib("ss-tvg"),
            "tvg-iss": lib("tvg-iss"), "tvg-band": tvg_band,
            "auxiva": lambda: pra_method(pra.bss.auxiva, n_iter=100),
            "ilrma": lambda: pra_method(pra.bss.ilrma, n_iter=100, n_components=2)}
