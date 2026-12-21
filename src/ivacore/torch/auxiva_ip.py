"""Plain AuxIVA with iterative projection (IP), as in ivacore.auxiva_ip."""
import torch

from .iss import identity, normalize, power, sounding_frames


def auxiva_ip(X, W0=None, n_iter=100, model="laplace", normalized=True):
    X = X.to(torch.complex128)
    F, M, T = X.shape[-3:]
    W = identity(F, M, X.shape[:-3], X.device) if W0 is None else W0
    W = W.to(torch.complex128)
    Xh = X.mH
    eye = torch.eye(M, dtype=torch.complex128, device=X.device)
    sounding = sounding_frames(X)
    for _ in range(n_iter):
        r2 = power(W @ X).sum(-3)                                   # (..., M, T)
        r = 2.0 * r2.clamp(min=1e-30).sqrt() if model == "laplace" else r2 / F
        r_inv = 1.0 / r.clamp(min=1e-15)
        n = r.new_full(r.shape[:-1], T)
        if model == "tvg":                                          # silent frames not counted
            active = r > 1e-15
            r_inv = torch.where(active, r_inv, 0.0)
            n = active.sum(-1).clamp(min=1).to(r.dtype)
        for s in range(M):                              # sources are updated one after another
            V = (X * r_inv[..., None, s:s + 1, :]) @ Xh / n[..., s, None, None, None]
            load = 1e-12 * torch.diagonal(V, dim1=-2, dim2=-1).real.sum(-1) + 1e-30
            V = V + load[..., None, None] * eye
            e = eye[:, s:s + 1].expand(V.shape[:-2] + (M, 1))
            w = torch.linalg.solve(W @ V, e)[..., 0]
            p = torch.einsum("...fm,...fmn,...fn->...f", w.conj(), V, w).real
            w = (w / p.clamp(min=1e-30).sqrt()[..., None]).conj()
            row = torch.arange(M, device=X.device)[:, None] == s
            W = torch.where(row, w[..., None, :], W)
        if normalized:
            W = normalize(W, W @ X, sounding)
    return W.to(torch.complex64)
