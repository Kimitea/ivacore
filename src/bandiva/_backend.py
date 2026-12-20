"""Choice between the NumPy reference and the compiled Rust core (bandiva._core)."""
import importlib
import os

try:
    core = importlib.import_module("bandiva._core")
except ImportError:
    core = None

_current = "auto"


def available_backends():
    return ("numpy",) if core is None else ("numpy", "rust")


def resolve(name=None):
    """name: "numpy", "rust", "auto" or None (the global choice) -> "numpy" or "rust"."""
    name = name or _current
    if name == "auto":
        return available_backends()[-1]
    if name not in ("numpy", "rust"):
        raise ValueError("backend must be 'auto', 'numpy' or 'rust'")
    if name not in available_backends():
        raise ImportError("the Rust core (bandiva._core) is not built")
    return name


def set_backend(name):
    """Set the default for all calls that do not pass backend=."""
    global _current
    if name != "auto":
        resolve(name)
    _current = name


def get_backend():
    return resolve()


if os.environ.get("BANDIVA_BACKEND"):
    set_backend(os.environ["BANDIVA_BACKEND"])
