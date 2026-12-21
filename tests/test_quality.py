"""SI-SDR regression on synthetic mixtures. Baselines are recorded values of this package;
they guard against regressions and say nothing about performance on real speech."""
import json
import pathlib

import numpy as np
import pytest
import synth

from ivacore import METHODS, OnlineSeparator, separate

BASE = json.loads((pathlib.Path(__file__).parent / "baselines.json").read_text())
SEEDS = (0, 1, 2)


def score(method, online):
    out = []
    for seed in SEEDS:
        mix, refs = synth.mixture(seed)
        if online:
            s = OnlineSeparator(method=method)
            y = np.concatenate([s.process(mix), s.flush()])
        else:
            y = separate(mix, 16000, method)
        out.append(synth.improvement(y, mix, refs))
    return float(np.mean(out))


@pytest.mark.parametrize("online", [False, True], ids=["batch", "online"])
@pytest.mark.parametrize("method", METHODS)
def test_si_sdr(method, online):
    key = f"{method}/{'online' if online else 'batch'}"
    assert score(method, online) >= BASE[key] - 0.5
