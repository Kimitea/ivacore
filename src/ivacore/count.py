"""Estimating how many sources there are: separate into more outputs than needed, then drop the
outputs that are weak or copies of a stronger one (and a steady, noise-like one)."""
import numpy as np

from .separate import project_back

MAX_OUTPUTS = 6          # more outputs cost time and do not help: 6 microphones' worth is the cap
LEVEL_DB = -8.0
CORR_MAX = 0.3
KURT_GATE = 0.5


def output_features(W, X, backend=None):
    """Per output of W (freqs, n, channels) on the STFT X (freqs, channels, frames), in the
    order of decreasing energy: (order, level_db, corr, kurt), the outputs scaled back to microphone 0.

    level_db: energy relative to the strongest output; corr: the largest correlation of the
    power envelope over time with any stronger output (power-weighted over bins);
    kurt: mean over bins and frames of P^2 / mean_t(P)^2, P = |output|^2 (large for speech,
    near 2 for a steady noise)."""
    Z = project_back(W, X, backend)                                    # (F, n, T)
    P = np.abs(Z) ** 2
    en = P.sum((0, 2))
    order = np.argsort(-en, kind="stable")
    P = P[:, order]
    A = np.sqrt(P)
    A = A - A.mean(2, keepdims=True)
    num = np.einsum("fit,fjt->fij", A, A)
    d = np.sqrt(np.maximum(np.einsum("fii->fi", num), 1e-30))
    w = P.sum((1, 2))
    w = w / max(w.sum(), 1e-30)
    corr = np.einsum("f,fij->ij", w, num / (d[:, :, None] * d[:, None, :]))
    n = len(order)
    corr_max = np.array([0.0] + [corr[i, :i].max() for i in range(1, n)])
    kurt = (P ** 2 / np.maximum(P.mean(2, keepdims=True) ** 2, 1e-30)).mean((0, 2))
    level = 10 * np.log10(np.maximum(en[order] / max(en[order[0]], 1e-30), 1e-12))
    return order, level, corr_max, kurt


def source_outputs(W, X, level_db=LEVEL_DB, corr_max=CORR_MAX, kurt_gate=KURT_GATE, backend=None):
    """Indices (increasing) of the outputs of W that look like sources.

    An output is dropped when it is more than -level_db dB weaker than the strongest, when its
    power envelope correlates with a stronger output by corr_max or more (a copy), or, if two or
    more are left, when the least peaky of them (see output_features) has a kurtosis below kurt_gate
    times the mean of the others (a steady noise source). At least one output is kept.
    The defaults were tuned on simulated and recorded rooms with 3 to 8 microphones and
    1 to 5 talkers; the count is right about 70% of the time and the quality of the kept
    outputs does not depend much on the count."""
    order, level, corr, kurt = output_features(W, X, backend)
    keep = [i for i in range(len(order)) if i == 0 or (level[i] > level_db and corr[i] < corr_max)]
    if kurt_gate and len(keep) >= 2:
        k = kurt[keep]
        lo = int(np.argmin(k))
        if k[lo] < kurt_gate * np.delete(k, lo).mean():
            keep.pop(lo)
    return sorted(int(order[i]) for i in keep)


def drop_weak_outputs(W, X, **kw):
    """W (freqs, n, channels) without the rows that source_outputs drops."""
    W = np.asarray(W)
    return np.ascontiguousarray(W[:, source_outputs(W, X, **kw)])
