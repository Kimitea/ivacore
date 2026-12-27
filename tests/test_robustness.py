import numpy as np
import pytest
import synth

from ivacore import METHODS, OnlineSeparator, STFTConfig, separate
from ivacore.cli import main

CFG = STFTConfig(1024, 256)


def degenerate():
    mix = synth.mixture(0, seconds=2.0)[0]
    n = len(mix)
    one_channel = mix.copy()
    one_channel[:, 1] = 0
    gap = mix.copy()
    gap[n // 4: 3 * n // 4] = 0
    return {"silence": np.zeros((n, 2)), "identical": np.repeat(mix[:, :1], 2, axis=1),
            "one_channel": one_channel, "gap": gap, "tiny": mix * 1e-9,
            "huge": mix * 1e9, "short": mix[:10]}


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("name,x", degenerate().items(), ids=list(degenerate()))
def test_degenerate_input_gives_finite_bounded_output(method, name, x):
    s = OnlineSeparator(method=method, start=0.5, update=0.5, config=CFG)
    for y in (separate(x, 16000, method, config=CFG),
              np.concatenate([s.process(x), s.flush()])):
        assert y.shape == x.shape and np.isfinite(y).all()
        assert np.abs(y).max() <= 20 * max(np.abs(x).max(), 1e-30)


def test_level_independence():
    mix = synth.mixture(0, seconds=3.0)[0]
    a = separate(mix, config=CFG)
    b = separate(mix * 1e-6, config=CFG)
    np.testing.assert_allclose(b * 1e6, a, atol=1e-2 * np.abs(a).max())


@pytest.mark.parametrize("bad", [np.zeros((100, 1)), np.zeros(100), np.full((100, 2), np.nan)])
def test_invalid_input(bad):
    with pytest.raises(ValueError):
        separate(bad)


def test_cli(tmp_path):
    sf = pytest.importorskip("soundfile")
    sf.write(tmp_path / "in.wav", synth.mixture(0, seconds=2.0)[0] * 0.01, 16000, subtype="FLOAT")
    main([str(tmp_path / "in.wav"), str(tmp_path / "out"), "--no-drop-weak"])
    assert len(sf.read(tmp_path / "out_2.wav")[0]) == 32000
