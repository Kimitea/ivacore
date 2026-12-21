"""ivacore: determined blind source separation (as many sources as channels), batch and block-online."""
from ._backend import available_backends, get_backend, set_backend
from .online import OnlineSeparator
from .separate import METHODS, estimate, project_back, separate
from .stft import STFTConfig, istft, stft

__all__ = ["METHODS", "OnlineSeparator", "STFTConfig", "available_backends", "estimate",
           "get_backend", "istft", "project_back", "separate", "set_backend", "stft"]
__version__ = "0.1.0.dev0"
