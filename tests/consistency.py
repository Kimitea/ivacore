"""The cross-implementation checks that docs/consistency.md lists.

A test that compares two implementations calls `check(id, error)`: it fails when the error is above
the tolerance given here, and the largest error of each id is appended to the file named by
$IVACORE_CONSISTENCY_OUT (the Rust tests write the `golden/rust` and `golden/cli` rows the same
way). tools/consistency_table.py turns those files into the table. Changing a row here changes the
page: regenerate it as docs/consistency.md describes.
"""
import os
import pathlib
import platform
from dataclasses import dataclass

import numpy as np

GOLDEN = pathlib.Path(__file__).parent / "golden"


@dataclass(frozen=True)
class Check:
    pair: str       # the implementation checked, then its reference
    what: str       # what is compared
    measure: str    # a key of MEASURES
    tol: float


MEASURES = {
    "rel": "‖a − b‖ / ‖b‖",
    "max": "max |a − b| / max |b|",
    "abs": "max |a − b|",
    "each": "max of |a − b| / |b| over the elements",
}


def golden_cases():
    """(name, input, expected prefix, tolerance, options) of tests/golden/cases.txt."""
    cases = []
    for line in (GOLDEN / "cases.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            name, inp, expected, tol, *args = line.split()
            cases.append((name, inp, expected, float(tol), args))
    return cases


_GOLDEN_TOL = max(c[3] for c in golden_cases())

CHECKS = {
    # the shared files, read by every implementation
    "golden/numpy": Check("NumPy ↔ expected files", "tests/golden: every case (Python command)", "rel", _GOLDEN_TOL),
    "golden/rust-python": Check("Rust from Python ↔ expected files", "tests/golden: every case (Python command)",
                                "rel", _GOLDEN_TOL),
    "golden/rust": Check("Rust ↔ expected files", "tests/golden: every case (`cargo test`, no Python)",
                         "rel", _GOLDEN_TOL),
    "golden/cli": Check("command ↔ expected files", "tests/golden: every case (`cargo test`, no Python)",
                        "rel", _GOLDEN_TOL),
    # NumPy reference and Rust core, function by function
    "numpy-rust/stft": Check("Rust ↔ NumPy", "STFT and inverse STFT (white noise, std 1)", "abs", 1e-12),
    "numpy-rust/project-back": Check("Rust ↔ NumPy", "projection back to microphone 0", "rel", 1e-5),
    "rust/sweep": Check("Rust ↔ NumPy in complex128", "one ISS sweep (TVG, Laplace, band-wise)", "max", 1e-5),
    "numpy32/sweep": Check("NumPy ↔ NumPy in complex128", "one ISS sweep (TVG, Laplace, band-wise)",
                           "max", 2e-4),
    "numpy-rust/stages": Check("Rust ↔ NumPy", "subband splitting, band-wise refinement, AuxIVA-IP "
                               "(separated images)", "rel", 2e-4),
    "numpy-rust/estimate": Check("Rust ↔ NumPy", "`estimate`, every method, cold and warm start "
                                 "(separated images)", "rel", 1e-3),
    "numpy-rust/separate": Check("Rust ↔ NumPy", "`separate`, every method, 2 to 4 channels", "rel", 1e-3),
    "numpy-rust/online": Check("Rust ↔ NumPy", "`OnlineSeparator`, every method and mode, 2 to 4 "
                               "channels", "rel", 1e-3),
    "numpy-rust/overdetermined": Check("Rust ↔ NumPy", "more microphones than sources (`n_src`, "
                                       "`n_noise`)", "rel", 2e-2),
    "numpy-rust/noise": Check("Rust ↔ NumPy", "`estimate_noise` (noise floor); the same outputs kept",
                              "each", 1e-8),
    # the two command line tools
    "cli/outputs": Check("Rust command ↔ Python command", "output files for each group of options",
                         "max", 1e-6),
    "cli/noise": Check("Rust command ↔ Python command", "`--noise-outputs` files; `--noise-info` "
                       "text identical", "max", 1e-5),
    # PyTorch version
    "torch/stft": Check("PyTorch ↔ NumPy", "STFT", "rel", 1e-12),
    "torch/separate": Check("PyTorch ↔ NumPy", "`separate`, every method, 2 of 2, 3 of 3, 2 of 4",
                            "rel", 1e-2),
    # other code
    "research/stages": Check("NumPy ↔ research code", "each stage and the default methods (frozen "
                             "copy in tests/reference)", "rel", 1e-4),
    "research/online": Check("NumPy ↔ research code", "block-online processing", "rel", 5e-2),
    "pra/auxiva": Check("NumPy ↔ pyroomacoustics", "AuxIVA (Laplace and Gauss), 10 iterations",
                        "rel", 1e-4),
    "pra/project-back": Check("NumPy, Rust ↔ pyroomacoustics", "projection back, 2 to 4 channels",
                              "rel", 1e-8),
}

_measured: dict[str, float] = {}


def rel(a, b):
    return float(np.linalg.norm(np.asarray(a) - b) / np.linalg.norm(b))


def max_rel(a, b):
    return float(np.abs(np.asarray(a) - b).max() / np.abs(b).max())


def max_abs(a, b):
    return float(np.abs(np.asarray(a) - b).max())


def check(check_id, error, tol=None):
    """Fail when `error` is above the tolerance of `check_id` (or `tol`, which must be lower)."""
    limit = CHECKS[check_id].tol
    if tol is not None:
        assert tol <= limit, (check_id, tol, limit)
        limit = tol
    _measured[check_id] = max(_measured.get(check_id, 0.0), float(error))
    assert error <= limit, f"{check_id}: {error:.3g} > {limit:g}"


def platform_name():
    system = {"Darwin": "macOS"}.get(platform.system(), platform.system())
    machine = {"AMD64": "x86_64"}.get(platform.machine(), platform.machine())
    return f"{system} {machine}"


def write_report():
    path = os.environ.get("IVACORE_CONSISTENCY_OUT")
    if path and _measured:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"#platform\t{platform_name()}\n")
            f.writelines(f"{k}\t{v:.3e}\n" for k, v in sorted(_measured.items()))
