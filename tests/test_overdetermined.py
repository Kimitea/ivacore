"""More microphones than sources."""
import numpy as np
import pytest
import soundfile as sf
import synth

from bandiva import METHODS, OnlineSeparator, STFTConfig, estimate, separate, stft
from bandiva.cli import main
from bandiva.separate import subspace

CFG = STFTConfig(1024, 256)

@pytest.fixture(scope="module", params=[(2, 4), (3, 6)], ids=["2of4", "3of6"])
def scene(request):
    K, M = request.param
    return synth.mixture(0, seconds=5.0, n_src=K, n_mics=M)


def noisy(mix, snr=20.0):
    rng = np.random.default_rng(1)
    return mix + rng.standard_normal(mix.shape) * mix.std() * 10 ** (-snr / 20)


@pytest.mark.parametrize("method", METHODS)
def test_batch_and_online_shapes(scene, method):
    mix, refs = scene
    K, M = len(refs), mix.shape[1]
    s = OnlineSeparator(method=method, start=2.0, update=1.0, buffer=3.0, config=CFG,
                        channels=M, n_src=K)
    for y in (separate(mix, 16000, method, config=CFG, n_src=K),
              np.concatenate([s.process(mix), s.flush()])):
        assert y.shape == (len(mix), K) and np.isfinite(y).all()


@pytest.mark.parametrize("method", ["ss-band-tvg", "tvg-band", "tvg-iss"])
def test_separates(scene, method):
    mix, refs = scene
    y = separate(noisy(mix), 16000, method, n_src=len(refs))
    assert synth.improvement(y, noisy(mix), refs) > 10.0


def test_n_src_equal_to_channels_changes_nothing():
    mix = synth.mixture(0, seconds=2.0, n_src=3)[0]
    a = separate(mix, 16000, config=CFG)
    b = separate(mix, 16000, config=CFG, n_src=3)
    np.testing.assert_array_equal(a, b)


def test_warm_start():
    X = stft(synth.mixture(0, seconds=2.0, n_src=2, n_mics=4)[0], CFG)
    W = estimate(X, n_src=2)
    assert W.shape == (X.shape[0], 2, 4)
    W2 = estimate(X, W0=W, n_src=2)
    assert W2.shape == W.shape and np.isfinite(W2).all()


def test_subspace_shapes_and_mapping():
    X = stft(noisy(synth.mixture(0, seconds=2.0, n_src=2, n_mics=4)[0]), CFG)
    Z, A, B = subspace(X.astype(complex), 2)
    np.testing.assert_allclose(Z, A @ X)
    np.testing.assert_allclose(B @ Z, np.linalg.svd(X, full_matrices=False)[0][:, :, :2]
                               @ (np.linalg.svd(X, full_matrices=False)[0][:, :, :2].conj()
                                  .swapaxes(1, 2) @ X), atol=1e-5)


def test_silence():
    x = np.zeros((16000, 4))
    y = separate(x, 16000, config=CFG, n_src=2)
    assert y.shape == (16000, 2) and not y.any()


@pytest.mark.parametrize("n_src", [1, 5])
def test_invalid_n_src(n_src):
    x = synth.mixture(0, seconds=1.0, n_src=2, n_mics=4)[0]
    with pytest.raises(ValueError):
        separate(x, 16000, config=CFG, n_src=n_src)
    with pytest.raises(ValueError):
        OnlineSeparator(channels=4, n_src=n_src)


def test_cli(tmp_path):
    mix = synth.mixture(0, seconds=6.0, n_src=2, n_mics=4)[0]
    sf.write(tmp_path / "mix.wav", mix / np.abs(mix).max() * 0.5, 16000)
    for extra in ([], ["--online"]):
        (tmp_path / "out").mkdir(exist_ok=True)
        main([str(tmp_path / "mix.wav"), str(tmp_path / "out" / "src"), "--sources", "2", *extra])
        assert len(list((tmp_path / "out").glob("*.wav"))) == 2
