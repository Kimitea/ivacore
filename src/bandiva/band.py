"""Band-TVG refinement. It needs a TVG-type solution as the starting point:
from the identity matrix it fails."""
import numpy as np

from .iss import sweep_band


def make_bands(F, n_bands):
    edges = np.linspace(0, F, min(n_bands, F) + 1).astype(int)[:-1]
    return edges, np.diff(np.append(edges, F))


def band_refine(W, X, levels=(16, 64, 256), n_iter=3, normalized=True):
    F = X.shape[0]
    for n_bands in levels:
        edges, widths = make_bands(F, n_bands)
        for _ in range(n_iter):
            W = sweep_band(W, X, edges, widths, normalized=normalized)
    return W
