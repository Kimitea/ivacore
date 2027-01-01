"""The standalone command (rust/ivacore-cli) gives the same files as the Python command.
Needs the binary: `cd rust && cargo build --release -p ivacore-cli` (or IVACORE_BIN=/path)."""
import os
import pathlib
import subprocess

import numpy as np
import pytest
import synth

sf = pytest.importorskip("soundfile")
from ivacore.cli import main

ROOT = pathlib.Path(__file__).parents[1]
BIN = pathlib.Path(os.environ.get("IVACORE_BIN", ROOT / "rust/target/release/ivacore"))
pytestmark = pytest.mark.skipif(not BIN.exists(), reason="standalone binary not built")


@pytest.mark.parametrize("args", [[], ["--no-drop-weak"], ["--online"], ["--method", "auxiva"],
                                  ["--sources", "2"], ["--method", "tvg-band", "--no-normalize"]])
def test_same_output_as_python(tmp_path, args):
    mix, _ = synth.mixture(1, seconds=6.0)
    third = mix[:, :1] * 0.3 + mix[:, 1:] * 0.5
    sf.write(tmp_path / "in.wav", np.c_[mix, third], 16000, subtype="PCM_24")
    subprocess.run([BIN, tmp_path / "in.wav", tmp_path / "rs", *args], check=True)
    main([str(tmp_path / "in.wav"), str(tmp_path / "py"), *args])
    n = len(list(tmp_path.glob("py_*.wav")))                     # the count is the recording's with drop_weak
    fixed = 2 if "--sources" in args else 3 if {"--online", "--no-drop-weak"} & set(args) else None
    assert n >= 1 and (fixed is None or n == fixed)
    for k in range(1, n + 1):
        a, fa = sf.read(tmp_path / f"rs_{k}.wav")
        b, fb = sf.read(tmp_path / f"py_{k}.wav")
        assert fa == fb and a.shape == b.shape
        np.testing.assert_allclose(a, b, atol=1e-6 * np.abs(b).max())
    assert not (tmp_path / f"rs_{n + 1}.wav").exists()


def test_default_prefix_is_input_name_in_cwd(tmp_path, monkeypatch):
    mix, _ = synth.mixture(1, seconds=5.0)
    (tmp_path / "rec").mkdir()
    (tmp_path / "rs").mkdir()
    (tmp_path / "py").mkdir()
    sf.write(tmp_path / "rec/a.b.wav", mix, 16000, subtype="FLOAT")
    monkeypatch.chdir(tmp_path / "rs")
    subprocess.run([BIN, tmp_path / "rec/a.b.wav", "--method", "auxiva"], check=True)
    monkeypatch.chdir(tmp_path / "py")
    main([str(tmp_path / "rec/a.b.wav"), "--method", "auxiva"])
    for k in (1, 2):
        a, _ = sf.read(tmp_path / f"rs/a.b_{k}.wav")
        b, _ = sf.read(tmp_path / f"py/a.b_{k}.wav")
        np.testing.assert_allclose(a, b, atol=1e-6 * np.abs(b).max())


def test_noise_options_match_python(tmp_path, capfd):
    mix, _ = synth.mixture(1, seconds=12.0, n_src=2, n_mics=3)
    rng = np.random.default_rng(0)
    mix = mix + rng.standard_normal(mix.shape) * mix.std() * 0.3
    sf.write(tmp_path / "in.wav", mix, 16000, subtype="FLOAT")
    args = ["--sources", "2", "--noise-outputs", "1", "--noise-info"]
    rs = subprocess.run([BIN, tmp_path / "in.wav", tmp_path / "rs", *args], check=True,
                        capture_output=True, text=True)
    main([str(tmp_path / "in.wav"), str(tmp_path / "py"), *args])
    py = capfd.readouterr().err.strip()
    assert rs.stderr.strip() == py and py.startswith("noise: estimated SNR ")
    for k in (1, 2):
        a, _ = sf.read(tmp_path / f"rs_{k}.wav")
        b, _ = sf.read(tmp_path / f"py_{k}.wav")
        np.testing.assert_allclose(a, b, atol=1e-5 * np.abs(b).max())
    bad = subprocess.run([BIN, tmp_path / "in.wav", "--noise-outputs", "2", "--sources", "2"],
                         check=False, capture_output=True, text=True)
    assert bad.returncode == 2


def test_drop_weak_is_the_default_and_matches_python(tmp_path):
    mix, _ = synth.mixture(2, seconds=10.0, n_src=2, n_mics=4)
    sf.write(tmp_path / "in.wav", mix, 16000, subtype="FLOAT")
    for args in ([], ["--drop-weak"], ["--no-drop-weak"], ["--online"], ["--noise-outputs", "1", "--sources", "2"]):
        for f in tmp_path.glob("*_*.wav"):
            f.unlink()
        subprocess.run([BIN, tmp_path / "in.wav", tmp_path / "rs", *args], check=True)
        main([str(tmp_path / "in.wav"), str(tmp_path / "py"), *args])
        rs, py = sorted(tmp_path.glob("rs_*.wav")), sorted(tmp_path.glob("py_*.wav"))
        assert len(rs) == len(py) >= 1, args
        for a, b in zip(rs, py):
            np.testing.assert_allclose(sf.read(a)[0], sf.read(b)[0], atol=1e-6 * np.abs(sf.read(b)[0]).max())
    assert len(py) == 2                      # the last call: --sources 2
    for bad in (["--drop-weak", "--sources", "2"], ["--drop-weak", "--online"]):
        assert subprocess.run([BIN, tmp_path / "in.wav", tmp_path / "rs", *bad], check=False).returncode != 0
