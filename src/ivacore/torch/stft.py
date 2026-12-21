"""STFT/iSTFT, the same convention as ivacore.stft."""
import torch

from ..stft import STFTConfig

_DEFAULT = STFTConfig()


def window(cfg, device):
    n = torch.arange(cfg.nfft, dtype=torch.float64, device=device)
    return 0.5 - 0.5 * torch.cos(2 * torch.pi * n / cfg.nfft)


def stft(x, cfg=_DEFAULT):
    """x: (..., samples, channels) -> (..., freqs, channels, frames) complex128."""
    half = cfg.nfft // 2
    total = x.shape[-2] + 2 * half
    total += (-(total - cfg.nfft)) % cfg.hop
    z = torch.nn.functional.pad(x.double().mT, (half, total - half - x.shape[-2]))
    frames = z.unfold(-1, cfg.nfft, cfg.hop)                    # (..., channels, frames, nfft)
    win = window(cfg, x.device)
    return (torch.fft.rfft(frames * win) / win.sum()).movedim(-1, -3)


def istft(X, cfg=_DEFAULT, length=None):
    """X: (..., freqs, channels, frames) -> (..., samples, channels) float64."""
    T = X.shape[-1]
    win = window(cfg, X.device)
    frames = torch.fft.irfft(X.to(torch.complex128).movedim(-3, -1), n=cfg.nfft) * win * win.sum()
    total = cfg.nfft + (T - 1) * cfg.hop
    # overlap-add: every sample of every frame is added at its position in the signal
    t = torch.arange(T, device=X.device)[:, None] * cfg.hop
    index = (t + torch.arange(cfg.nfft, device=X.device)).flatten()
    out = frames.new_zeros(frames.shape[:-2] + (total,)).index_add(-1, index, frames.flatten(-2))
    norm = win.new_zeros(total).index_add(0, index, (win ** 2).repeat(T))
    out = out / torch.where(norm > 1e-10, norm, 1.0)
    out = out[..., cfg.nfft // 2: total - cfg.nfft // 2].mT
    return out if length is None else out[..., :length, :]
