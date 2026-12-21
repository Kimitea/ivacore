"""normalize=False must give the same separation: only the numerical range differs."""
import numpy as np
import pytest
import synth

from ivacore import METHODS, OnlineSeparator, STFTConfig, estimate, project_back, stft

CFG = STFTConfig(1024, 256)


@pytest.mark.parametrize("method", METHODS)
def test_on_and_off_give_the_same_images(method):
    X = stft(synth.mixture(0, seconds=3.0)[0], CFG)
    on = estimate(X, method)
    off = estimate(X, method, normalize=False)
    if method != "ss-tvg":                   # SS undoes the factor at every subband
        assert not np.allclose(on, off)      # the option does something
    a, b = project_back(on, X), project_back(off, X)
    assert np.linalg.norm(a - b) <= 1e-2 * np.linalg.norm(a)


def test_online_accepts_the_option():
    mix = synth.mixture(0, seconds=4.0)[0]
    out = []
    for flag in (True, False):
        s = OnlineSeparator(start=2.0, update=1.0, config=CFG, normalize=flag)
        out.append(np.concatenate([s.process(mix), s.flush()]))
    assert np.linalg.norm(out[0] - out[1]) <= 1e-2 * np.linalg.norm(out[0])
