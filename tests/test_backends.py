"""Rust/NumPy parity. Activated in v0.2, when the compiled module bandiva._core exists.

The core must expose sweep(W, X, model) and sweep_band(W, X, edges, widths) with the same
array conventions as bandiva.iss. CI sets BANDIVA_REQUIRE_RUST=1 once rust/ exists, so a
missing build cannot pass silently.
"""
import importlib
import os

import numpy as np
import pytest

from bandiva import iss
from bandiva.band import make_bands

try:
    core = importlib.import_module("bandiva._core")
except ImportError:
    if os.environ.get("BANDIVA_REQUIRE_RUST") == "1":
        raise
    pytest.skip("Rust core not built (planned for v0.2)", allow_module_level=True)


def data():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((129, 2, 50)) + 1j * rng.standard_normal((129, 2, 50))
    return np.ascontiguousarray(X.astype(np.complex64)), iss.identity(129)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("model", ["tvg", "laplace"])
def test_sweep(model):
    X, W = data()
    close(core.sweep(W, X, model), iss.sweep(W, X, model))


def test_sweep_band():
    X, W = data()
    edges, widths = make_bands(129, 16)
    close(core.sweep_band(W, X, edges, widths), iss.sweep_band(W, X, edges, widths))
