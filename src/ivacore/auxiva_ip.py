"""Plain AuxIVA with iterative projection (IP)."""
import numpy as np

from .iss import identity, normalize, sounding_frames


def auxiva_ip(X, W0=None, n_iter=100, model="laplace", normalized=True):
    X = X.astype(np.complex128)
    F, M, T = X.shape
    W = (identity(F, M) if W0 is None else W0).astype(np.complex128)
    Xh = X.conj().swapaxes(1, 2)
    eye = np.eye(M)
    sounding = sounding_frames(X)
    for _ in range(n_iter):
        r = np.linalg.norm(W @ X, axis=0)
        r = 2.0 * r if model == "laplace" else r ** 2 / F
        r_inv = 1.0 / np.maximum(r, 1e-15)
        n = np.full(M, T)
        if model == "tvg":  # silent frames are not counted (see iss.sweep)
            active = r > 1e-15
            r_inv = np.where(active, r_inv, 0)
            n = np.maximum(active.sum(1), 1)
        for s in range(M):
            V = (X * r_inv[None, None, s]) @ Xh / n[s]
            # relative diagonal loading keeps silent or rank-deficient bins solvable
            load = 1e-12 * np.trace(V, axis1=1, axis2=2).real + 1e-30
            V = V + load[:, None, None] * eye
            w = np.linalg.solve(W @ V, np.broadcast_to(eye[:, s:s + 1], (F, M, 1)))[..., 0]
            power = np.einsum("fm,fmn,fn->f", w.conj(), V, w).real
            W[:, s] = (w / np.sqrt(np.maximum(power, 1e-30))[:, None]).conj()
        if normalized:
            W = normalize(W, W @ X, sounding)
    return W.astype(np.complex64)
