"""Check an installed ivacore (for example a wheel before it is published):

    python -I tools/smoke_test.py

-I keeps the source tree out of the import path, so the installed package is tested. Checks that
the Rust core is there and agrees with NumPy, and that the `ivacore` command writes its files.
"""
import pathlib
import shutil
import subprocess
import sys
import sysconfig
import tempfile

import numpy as np

import ivacore

print("ivacore", ivacore.__version__, "from", pathlib.Path(ivacore.__file__).parent)
assert "rust" in ivacore.available_backends(), "the Rust core is missing"

rng = np.random.default_rng(0)
n, fs = 4 * 16000, 16000
env = np.repeat(rng.gamma(0.5, 1.0, (n // 800, 2)), 800, axis=0)   # bursty, like speech
s = rng.standard_normal((n, 2)) * env
x = s @ np.array([[1.0, 0.6], [0.5, 1.0]])
cfg = ivacore.STFTConfig(1024, 256)
a, b = (ivacore.separate(x, fs, config=cfg, backend=k) for k in ("rust", "numpy"))
err = np.linalg.norm(a - b) / np.linalg.norm(b)
print(f"Rust against NumPy: {err:.1e}")
assert err < 1e-3, err

try:
    import soundfile as sf
except ImportError:
    print("soundfile not installed: the command is not checked")
    sys.exit(0)
with tempfile.TemporaryDirectory() as d:
    sf.write(f"{d}/in.wav", 0.3 * x / np.abs(x).max(), fs, subtype="FLOAT")
    exe = shutil.which("ivacore", path=sysconfig.get_path("scripts")) or shutil.which("ivacore")
    assert exe, "the ivacore command is not installed"
    subprocess.run([exe, f"{d}/in.wav", f"{d}/out", "--no-drop-weak"], check=True)
    outs = sorted(pathlib.Path(d).glob("out_*.wav"))
    assert len(outs) == 2, outs
print("ok")
