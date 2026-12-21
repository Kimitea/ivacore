"""Subband splitting (Matsumoto & Yatabe, arXiv:2409.09294), with TVG-ISS in each subband."""
import numpy as np

from .iss import identity, sweep


def subband_starts(F, th_w=4, th_d=2):
    width = max(1, F // th_w)
    shift = max(1, width // th_d)
    starts = list(range(0, F - width + 1, shift))
    if starts[-1] + width < F:
        starts.append(F - width)
    return starts, width


def subband_split(X, W0=None, n_iter=6, th_w=4, th_d=2, normalized=True):
    """Process overlapping subbands from high to low frequency."""
    F, M, _ = X.shape
    W = identity(F, M) if W0 is None else W0.copy()
    starts, width = subband_starts(F, th_w, th_d)
    for s in reversed(starts):
        sl = slice(s, s + width)
        Xs = np.ascontiguousarray(X[sl])
        Ws = W[sl].copy()
        total = np.ones(M)
        for _ in range(n_iter):
            Ws, c = sweep(Ws, Xs, return_factor=True, normalized=normalized)
            total *= c
        # Undo the normalisation before handing over: bins shared with the next subband must
        # keep their scale relative to the bins that have not been processed yet.
        W[sl] = Ws / total.astype(np.float32)[:, None]
    return W
