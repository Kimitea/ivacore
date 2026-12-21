"""PyTorch version of the batch methods: same arguments as ivacore, tensors in and out.

Differences from the NumPy API: inputs may carry a leading batch dimension, everything runs on the
device of the input, and gradients flow through the iterations (call .detach() on the input, or use
torch.no_grad(), when they are not needed). The NumPy version in ivacore is the reference.

Online processing is not included. Gradients through many iterations are not checked for
stability: they can become very large.
"""
try:
    import torch as _torch  # noqa: F401
except ImportError as e:
    raise ImportError("ivacore.torch needs PyTorch: pip install 'ivacore[torch]'") from e

from ..separate import METHODS
from ..stft import STFTConfig
from .separate import estimate, project_back, separate
from .stft import istft, stft

__all__ = ["METHODS", "STFTConfig", "estimate", "istft", "project_back", "separate", "stft"]
