"""Digital silence. With TVG weights, silent frames that are counted in the frame average make
W grow geometrically until float32 overflows."""
import numpy as np
import pytest
import synth

from bandiva import METHODS, STFTConfig, estimate, project_back, stft
from bandiva.auxiva_ip import auxiva_ip
from bandiva.band import make_bands
from bandiva.iss import identity, sweep, sweep_band

CFG = STFTConfig(1024, 256)


@pytest.fixture(scope="module")
def X():
    return stft(synth.mixture(0, seconds=3.0)[0], CFG)


def with_silence(X):
    z = np.zeros(X.shape[:2] + (X.shape[2],), X.dtype)
    return np.concatenate([X, z], axis=2)


def same_images(W1, W2, X, tol):
    a, b = project_back(W1, X), project_back(W2, X)
    assert np.linalg.norm(a - b) <= tol * np.linalg.norm(b)


@pytest.mark.parametrize("method", METHODS)
def test_silent_frames_do_not_change_the_solution(X, method):
    W = estimate(with_silence(X), method)
    assert np.abs(W).max() < 1e6 / np.sqrt(np.mean(np.abs(X) ** 2))
    if method in ("ss-band-tvg", "ss-tvg", "tvg-iss"):
        same_images(W, estimate(X, method), X, 1e-3)


def test_auxiva_tvg_with_silence(X):
    Xs = (X / np.sqrt(np.mean(np.abs(X) ** 2))).astype(np.complex64)
    W = auxiva_ip(with_silence(Xs), n_iter=50, model="tvg")
    same_images(W, auxiva_ip(Xs, n_iter=50, model="tvg"), Xs, 1e-3)


@pytest.mark.parametrize("method", METHODS)
def test_partly_silent_band(X, method):
    """The upper half of the spectrum is exactly zero in half of the frames."""
    Xb = X.copy()
    Xb[X.shape[0] // 2:, :, ::2] = 0
    W = estimate(Xb, method)
    assert np.abs(W).max() < 1e6 / np.sqrt(np.mean(np.abs(Xb) ** 2))


@pytest.mark.parametrize("stage", ["full", "band"])
def test_normalisation_alone_keeps_w_bounded(X, stage):
    """Even if silent frames are counted, the per-sweep normalisation stops the growth."""
    Xs = np.ascontiguousarray(with_silence(X / np.sqrt(np.mean(np.abs(X) ** 2))), np.complex64)
    W = identity(Xs.shape[0])
    edges, widths = make_bands(Xs.shape[0], 16)
    for _ in range(300):
        if stage == "full":
            W = sweep(W, Xs, skip_silent=False)
        else:
            W = sweep_band(W, Xs, edges, widths, skip_silent=False)
    assert W.dtype == np.complex64
    assert np.abs(W).max() < 1e6
    power = (np.abs(W @ Xs) ** 2)[:, :, : X.shape[2]].mean((0, 2))
    np.testing.assert_allclose(power, 1, rtol=1e-3)


@pytest.mark.parametrize("method", METHODS)
def test_scale_of_carried_filter_does_not_matter(X, method):
    """Online mode carries only W between updates; rescaling it must not change the output."""
    W0 = estimate(X, method)
    scaled = (W0 * np.array([37.0, 0.02], np.float32)[:, None]).astype(np.complex64)
    same_images(estimate(X, method, W0=scaled), estimate(X, method, W0=W0), X, 1e-3)
