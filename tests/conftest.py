"""Every test runs once per backend, so the NumPy and Rust versions cannot drift apart.
New test files do this automatically; list a module in NUMPY_ONLY only if it has no meaning
for the Rust core. CI sets IVACORE_REQUIRE_RUST=1 so that a missing build cannot pass."""
import os
import types

import consistency
import pytest

import ivacore
from ivacore import _backend
from ivacore.auxiva_ip import auxiva_ip
from ivacore.band import band_refine
from ivacore.iss import identity, sweep, sweep_band
from ivacore.subband import subband_split

NUMPY_ONLY = {"test_reference",   # compares the NumPy reference with the research code
              "test_torch",       # compares PyTorch with the NumPy reference itself
              "test_backends"}    # compares the two backends itself

if os.environ.get("IVACORE_REQUIRE_RUST") == "1" and _backend.core is None:
    raise ImportError("IVACORE_REQUIRE_RUST=1 but ivacore._core is not built")

NUMPY_STAGES = types.SimpleNamespace(
    identity=identity, sweep=sweep, sweep_band=sweep_band, subband_split=subband_split,
    band_refine=band_refine, auxiva_ip=auxiva_ip)


def pytest_generate_tests(metafunc):
    if "backend" in metafunc.fixturenames:
        name = metafunc.module.__name__
        backends = ("numpy",) if name in NUMPY_ONLY else ivacore.available_backends()
        metafunc.parametrize("backend", backends, indirect=True)


@pytest.fixture(autouse=True)
def backend(request):
    ivacore.set_backend(request.param)
    yield request.param
    ivacore.set_backend("auto")


@pytest.fixture
def stages(backend):
    """The individual processing stages of the current backend."""
    return NUMPY_STAGES if backend == "numpy" else _backend.core


def pytest_sessionfinish(session):
    consistency.write_report()
