"""SI-SDR, SDR, SIR (BSS Eval, 512 taps) and STOI; the permutation is the best one by SI-SDR."""
import itertools

import numpy as np

from .datasets import FS


def sisdr(e, r):
    e = e - e.mean()
    r = r - r.mean()
    a = e @ r / (r @ r)
    return 10 * np.log10(np.sum((a * r) ** 2) / np.sum((e - a * r) ** 2))


def _fast_bss_eval():
    import fast_bss_eval
    # fast_bss_eval still relies on the NumPy 1 meaning of a stacked vector b in np.linalg.solve
    if not getattr(np.linalg.solve, "_eval1440", False):
        _solve = np.linalg.solve

        def solve(a, b):
            return _solve(a, b[..., None])[..., 0] if np.ndim(b) == np.ndim(a) - 1 else _solve(a, b)
        solve._eval1440 = True
        np.linalg.solve = solve
    return fast_bss_eval


def metrics(y, refs):
    """y, refs: (K, N). Means over the sources. -> dict(sisdr, sdr, sir, stoi)"""
    from pystoi import stoi
    fbe = _fast_bss_eval()
    K = len(refs)
    S = np.array([[sisdr(y[i], r) for r in refs] for i in range(K)])
    p = max(itertools.permutations(range(K)), key=lambda p: sum(S[p[k], k] for k in range(K)))
    y = y[list(p)]
    sdr, sir, _ = fbe.bss_eval_sources(refs, y, compute_permutation=False, load_diag=1e-10)
    return {"sisdr": float(np.mean([sisdr(y[k], refs[k]) for k in range(K)])), "sdr": float(np.mean(sdr)),
            "sir": float(np.mean(sir)), "stoi": float(np.mean([stoi(refs[k], y[k], FS) for k in range(K)]))}
