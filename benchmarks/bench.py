"""Run time and SI-SDR improvement on the synthetic mixtures: python benchmarks/bench.py"""
import pathlib
import platform
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "tests"))
import synth

import ivacore

print(platform.machine(), "numpy", np.__version__)
for method in ivacore.METHODS:
    scores, times = [], []
    for seed in range(3):
        mix, refs = synth.mixture(seed, seconds=12.0)
        t = time.perf_counter()
        y = ivacore.separate(mix, 16000, method)
        times.append(time.perf_counter() - t)
        scores.append(synth.improvement(y, mix, refs))
    print(f"{method:12s} {np.mean(scores):6.2f} dB  {np.mean(times):6.2f} s / 12 s")
