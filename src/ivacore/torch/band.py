"""Band-TVG refinement, as in ivacore.band."""
import torch

from ..band import make_bands
from .iss import sweep_band


def band_refine(W, X, levels=(16, 64, 256), n_iter=3, normalized=True):
    F = X.shape[-3]
    for n_bands in levels:
        edges, widths = (torch.as_tensor(a, device=X.device) for a in make_bands(F, n_bands))
        for _ in range(n_iter):
            W = sweep_band(W, X, edges, widths, normalized=normalized)
    return W
