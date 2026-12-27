"""ivacore: multichannel blind source separation, batch and block-online."""
from ._backend import available_backends, get_backend, set_backend
from .count import drop_weak_outputs, source_outputs
from .noise import NoiseEstimate, estimate_noise, select_outputs
from .online import OnlineSeparator
from .separate import METHODS, estimate, project_back, separate
from .stft import STFTConfig, istft, stft

__all__ = ["METHODS", "NoiseEstimate", "OnlineSeparator", "STFTConfig", "available_backends",
           "drop_weak_outputs", "estimate", "estimate_noise", "get_backend", "istft", "project_back", "select_outputs",
           "separate", "set_backend", "source_outputs", "stft"]
__version__ = "0.2.0.dev0"
