"""Three and four sources at as many microphones."""
import numpy as np
import pyroomacoustics as pra
import pytest
import synth
from consistency import check, rel

from ivacore import METHODS, OnlineSeparator, STFTConfig, estimate, project_back, separate, stft
from ivacore.cli import main

CFG = STFTConfig(1024, 256)


@pytest.fixture(scope="module", params=[3, 4])
def scene(request):
    return synth.mixture(0, seconds=5.0, n_src=request.param)


@pytest.mark.parametrize("method", METHODS)
def test_batch_and_online_shapes(scene, method):
    mix = scene[0]
    s = OnlineSeparator(method=method, start=2.0, update=1.0, buffer=3.0, config=CFG,
                        channels=mix.shape[1])
    for y in (separate(mix, 16000, method, config=CFG),
              np.concatenate([s.process(mix), s.flush()])):
        assert y.shape == mix.shape and np.isfinite(y).all()


@pytest.mark.parametrize("method", ["ss-band-tvg", "ss-band-tvg-fast", "tvg-band", "tvg-iss"])
def test_separates(scene, method):
    mix, refs = scene
    y = separate(mix, 16000, method)          # default window; a short one costs about 10 dB
    assert synth.improvement(y, mix, refs) > 15.0


@pytest.mark.parametrize("n", [2, 3, 4])
def test_project_back_matches_pyroomacoustics(n):
    X = stft(synth.mixture(0, seconds=3.0, n_src=n)[0], CFG)
    W = estimate(X, "tvg-iss", n_iter=10)
    Y = (W.astype(complex) @ X).transpose(2, 0, 1)          # (frames, freqs, sources)
    c = pra.bss.projection_back(Y, X[:, 0].T)
    ref = (Y * c.conj()[None]).transpose(1, 2, 0)
    got = project_back(W, X, per_output=True)
    check("pra/project-back", rel(got, ref))


@pytest.mark.parametrize("n", [2, 3, 4])
def test_project_back_equals_inverse(n):
    X = stft(synth.mixture(0, seconds=3.0, n_src=n)[0], CFG)
    W = estimate(X, "tvg-iss", n_iter=10).astype(complex)
    ref = np.linalg.inv(W)[:, 0, :][:, :, None] * (W @ X)
    got = project_back(W, X)
    assert np.linalg.norm(got - ref) <= 1e-4 * np.linalg.norm(ref)


@pytest.mark.parametrize("per_output", [False, True])
def test_singular_filter_stays_bounded(per_output):
    X = stft(synth.mixture(0, seconds=2.0, n_src=3)[0], CFG)
    W = np.tile(np.eye(3, dtype=np.complex64), (X.shape[0], 1, 1))
    W[:, 2] = W[:, 1] * (1 + 1e-7)                          # two outputs nearly equal
    Y = project_back(W, X, per_output=per_output)
    energy = (np.abs(X[:, :1]) ** 2).sum((1, 2))
    assert np.isfinite(Y).all() and np.all((np.abs(Y.sum(1) if not per_output else Y) ** 2).sum(-1).reshape(len(X), -1)
                                         <= energy[:, None] * 1.001)


def test_level_and_silence():
    mix = synth.mixture(0, seconds=3.0, n_src=3)[0]
    a = separate(mix, config=CFG)
    np.testing.assert_allclose(separate(mix * 1e-6, config=CFG) * 1e6, a,
                               atol=1e-2 * np.abs(a).max())
    for x in (np.zeros_like(mix), np.repeat(mix[:, :1], 3, axis=1), mix[:10]):
        y = separate(x, config=CFG)
        assert y.shape == x.shape and np.isfinite(y).all()
        assert np.abs(y).max() <= 20 * max(np.abs(x).max(), 1e-30)


def test_invalid_shapes():
    with pytest.raises(ValueError):
        estimate(np.ones((5, 1, 8), complex))
    with pytest.raises(ValueError):
        estimate(np.ones((5, 3, 8), complex), W0=np.ones((5, 2, 2)))
    with pytest.raises(ValueError):
        OnlineSeparator(channels=3, config=CFG).process(np.zeros((100, 2)))
    with pytest.raises(ValueError):
        OnlineSeparator(channels=1, config=CFG)


def test_cli_three_channels(tmp_path):
    sf = pytest.importorskip("soundfile")
    mix = synth.mixture(0, seconds=2.0, n_src=3)[0] * 0.01
    sf.write(tmp_path / "in.wav", mix, 16000, subtype="FLOAT")
    main([str(tmp_path / "in.wav"), str(tmp_path / "out"), "--online"])
    assert len(sf.read(tmp_path / "out_3.wav")[0]) == 32000
