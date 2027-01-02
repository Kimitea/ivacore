"""The shared files in tests/golden: the Python command gives the expected outputs with either
backend. The Rust library and the command read the same files in `cargo test`."""
import numpy as np
import pytest
from consistency import GOLDEN, check, golden_cases, rel

sf = pytest.importorskip("soundfile")
from ivacore.cli import main


def outputs(prefix):
    files = sorted(prefix.parent.glob(prefix.name + "_*.wav"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))
    return np.stack([sf.read(f)[0] for f in files], axis=1)


@pytest.mark.parametrize("name,inp,expected,tol,args", golden_cases(), ids=[c[0] for c in golden_cases()])
def test_expected_outputs(tmp_path, backend, name, inp, expected, tol, args):
    main([str(GOLDEN / inp), str(tmp_path / "y"), "--backend", backend, *args])
    y, ref = outputs(tmp_path / "y"), outputs(GOLDEN / expected)
    assert y.shape == ref.shape
    check("golden/numpy" if backend == "numpy" else "golden/rust-python", rel(y, ref), tol)
