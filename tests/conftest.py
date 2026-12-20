"""Every test runs once per backend, so the NumPy and Rust versions cannot drift apart.
New test files do this automatically; list a module in NUMPY_ONLY only if it has no meaning
for the Rust core. CI sets BANDIVA_REQUIRE_RUST=1 so that a missing build cannot pass."""
import os
import types

import pytest

import bandiva
from bandiva import _backend
from bandiva.auxiva_ip import auxiva_ip
from bandiva.band import band_refine
from bandiva.iss import identity, sweep, sweep_band
from bandiva.subband import subband_split

NUMPY_ONLY = {"test_reference",   # compares the NumPy reference with the research code
              "test_backends"}    # compares the two backends itself

if os.environ.get("BANDIVA_REQUIRE_RUST") == "1" and _backend.core is None:
    raise ImportError("BANDIVA_REQUIRE_RUST=1 but bandiva._core is not built")

NUMPY_STAGES = types.SimpleNamespace(
    identity=identity, sweep=sweep, sweep_band=sweep_band, subband_split=subband_split,
    band_refine=band_refine, auxiva_ip=auxiva_ip)


def pytest_generate_tests(metafunc):
    if "backend" in metafunc.fixturenames:
        name = metafunc.module.__name__
        backends = ("numpy",) if name in NUMPY_ONLY else bandiva.available_backends()
        metafunc.parametrize("backend", backends, indirect=True)


@pytest.fixture(autouse=True)
def backend(request):
    bandiva.set_backend(request.param)
    yield request.param
    bandiva.set_backend("auto")


@pytest.fixture
def stages(backend):
    """The individual processing stages of the current backend."""
    return NUMPY_STAGES if backend == "numpy" else _backend.core
