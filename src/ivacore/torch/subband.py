"""Subband splitting with TVG-ISS in each subband, as in ivacore.subband."""
import torch

from ..subband import subband_starts
from .iss import identity, sweep


def subband_split(X, W0=None, n_iter=6, th_w=4, th_d=2, normalized=True):
    """Process overlapping subbands from high to low frequency.

    The subbands are processed one after another by design; batch and bins are vectorised.
    """
    F, M = X.shape[-3:-1]
    W = identity(F, M, X.shape[:-3], X.device) if W0 is None else W0
    starts, width = subband_starts(F, th_w, th_d)
    for s in reversed(starts):
        Xs = X[..., s:s + width, :, :]
        Ws = W[..., s:s + width, :, :]
        total = torch.ones(W.shape[:-3] + (M,), device=X.device)
        for _ in range(n_iter):
            Ws, c = sweep(Ws, Xs, return_factor=True, normalized=normalized)
            total = total * c
        # undo the normalisation before handing over (see ivacore.subband)
        Ws = Ws / total[..., None, :, None]
        W = torch.cat([W[..., :s, :, :], Ws, W[..., s + width:, :, :]], dim=-3)
    return W
