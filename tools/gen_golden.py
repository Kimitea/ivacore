"""Write the shared test data in tests/golden: the input recording and, from the NumPy version, the
expected outputs of every case in tests/golden/cases.txt.

    python tools/gen_golden.py

Run it only when a change of the results is intended, and say so in the changelog: every
implementation is tested against these files. Needs the test extras (scipy, soundfile).
"""
import pathlib
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests")]

import synth
from consistency import GOLDEN, golden_cases

from ivacore.cli import main


def write_input(path):
    """Two talkers at two microphones, 6 s at 8 kHz, 16-bit (kept small for the repository)."""
    mix, _ = synth.mixture(3, seconds=6.0)
    x = resample_poly(mix, 1, 2)
    sf.write(path, 0.5 * x / np.abs(x).max(), 8000, subtype="PCM_16")


def main_():
    inputs = {c[1] for c in golden_cases()}
    assert inputs == {"mix2.wav"}, inputs
    write_input(GOLDEN / "mix2.wav")
    done = set()
    for name, inp, expected, _, args in golden_cases():
        if expected in done:
            continue
        for old in GOLDEN.glob(f"{expected}_*.wav"):
            old.unlink()
        main([str(GOLDEN / inp), str(GOLDEN / expected), "--backend", "numpy", *args])
        done.add(expected)
        print(name, "->", sorted(p.name for p in GOLDEN.glob(f"{expected}_*.wav")))


if __name__ == "__main__":
    main_()
