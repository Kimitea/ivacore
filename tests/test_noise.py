"""Noise floor / SNR estimation and the n_noise route (a few strong noise sources, more channels than sources)."""
import numpy as np
import pytest
import synth
from scipy.signal import fftconvolve

import ivacore
from ivacore import STFTConfig, estimate, estimate_noise, project_back, select_outputs, stft

CFG = STFTConfig.for_sample_rate(16000)


def shaped(rng, shape, tilt):
    """independent noise per channel with power ~ f^-tilt (0: white, 1: pink)"""
    n = shape[0]
    spec = np.fft.rfft(rng.standard_normal(shape), axis=0)
    f = np.maximum(np.fft.rfftfreq(n, 1 / 16000), 1.0)
    return np.fft.irfft(spec * (f ** (-tilt / 2))[:, None], n, axis=0)


def noisy(snr_db, tilt=0.0, seed=1, n_src=2, seconds=12):
    mix, _ = synth.mixture(seed, seconds=seconds, n_src=n_src)
    nz = shaped(np.random.default_rng(seed), mix.shape, tilt)
    nz *= np.sqrt(np.mean(mix[:, 0] ** 2) / np.mean(nz[:, 0] ** 2)) * 10 ** (-snr_db / 20)
    return stft(mix + nz, CFG, "numpy")


@pytest.mark.parametrize("snr", [0, 10])
@pytest.mark.parametrize("tilt", [0.0, 1.0])
def test_snr_estimate(snr, tilt):
    """white and pink noise: within 3 dB at 0 and 10 dB (the estimate saturates when it is high)"""
    e = estimate_noise(noisy(snr, tilt))
    assert abs(e.snr_db - snr) < 3.0
    assert e.tone_bins == 0


def test_high_snr_reads_as_clean():
    assert estimate_noise(noisy(30)).snr_db > 15
    assert estimate_noise(noisy(30)).snr_db > estimate_noise(noisy(10)).snr_db + 5


def test_sigma2_on_pure_noise():
    rng = np.random.default_rng(0)
    for m in (2, 3, 5):
        X = np.sqrt(2.0) * (rng.standard_normal((200, m, 300)) + 1j * rng.standard_normal((200, m, 300))) / np.sqrt(2)
        e = estimate_noise(X)
        assert abs(e.sigma2.mean() / 2.0 - 1) < 0.05      # the table removes the bias of the minimum
        assert e.tone_bins == 0


def test_hum_is_reported():
    mix, _ = synth.mixture(2, seconds=12)
    t = np.arange(len(mix)) / 16000
    hum = sum(np.cos(2 * np.pi * 50 * h * t + 1.0 + h) / h for h in range(1, 9))[:, None] * np.array([1.0, 0.7])
    X = stft(mix + 0.3 * hum * np.std(mix), CFG, "numpy")
    e = estimate_noise(X)
    assert e.tone_bins >= 3
    assert e.tone_fraction > 0.01
    assert estimate_noise(stft(mix, CFG, "numpy")).tone_bins == 0


def test_estimate_noise_errors():
    X = noisy(10)
    with pytest.raises(ValueError, match="at least 2 channels"):
        estimate_noise(X[:, :1])
    with pytest.raises(ValueError, match="frames"):
        estimate_noise(X[:, :, :20])
    with pytest.raises(ValueError, match="at most 16"):
        estimate_noise(np.ones((4, 17, 100), complex))
    bad = X.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        estimate_noise(bad)


def test_select_outputs_drops_the_steady_one():
    rng = np.random.default_rng(3)
    F, T = 40, 200
    burst = lambda: np.exp(rng.standard_normal((1, T))) * rng.standard_normal((F, T))
    steady = rng.standard_normal((F, T))
    Y = np.stack([burst(), steady, burst()], axis=1).astype(complex)                   # (F, 3, T)
    W = np.broadcast_to(np.eye(3, dtype=np.complex64), (F, 3, 3)).copy()
    kept = select_outputs(W, Y, 2)
    assert kept.shape == (F, 2, 3)
    assert np.array_equal(kept, W[:, [0, 2]])
    assert np.array_equal(select_outputs(W, Y, 3), W)
    with pytest.raises(ValueError):
        select_outputs(W, Y, 4)


def point_noise_mixture(seed, M, snr_db=10):
    mix, refs = synth.mixture(seed, seconds=8, rt60=0.15, n_src=2, n_mics=M)
    rng = np.random.default_rng(100 + seed)
    n = len(mix)
    nz = np.stack([fftconvolve(rng.standard_normal(n), synth.rir(rng, 0.15, 30 + 4 * m))[:n]
                   for m in range(M)], 1)
    nz *= np.sqrt(np.mean(mix[:, 0] ** 2) / np.mean(nz[:, 0] ** 2)) * 10 ** (-snr_db / 20)
    return mix + nz, refs


def test_n_noise_helps_with_a_point_noise_source():
    plain, dropped = [], []
    for seed in range(3):
        x, refs = point_noise_mixture(seed, 3)
        plain.append(synth.improvement(ivacore.separate(x, 16000, n_src=2), x, refs))
        dropped.append(synth.improvement(ivacore.separate(x, 16000, n_src=2, n_noise=1), x, refs))
    assert np.mean(dropped) > np.mean(plain) + 0.5


def test_n_noise_default_is_the_old_behaviour():
    x, _ = point_noise_mixture(0, 3)
    X = stft(x, CFG, ivacore.get_backend())
    assert np.array_equal(estimate(X, n_src=2), estimate(X, n_src=2, n_noise=0))
    assert estimate(X, n_src=2, n_noise=1).shape == (X.shape[0], 2, 3)


def test_n_noise_errors():
    X = stft(point_noise_mixture(0, 3)[0], CFG, ivacore.get_backend())
    with pytest.raises(ValueError, match="n_noise"):
        estimate(X, n_src=3, n_noise=1)
    with pytest.raises(ValueError, match="n_noise"):
        estimate(X, n_src=2, n_noise=-1)
    with pytest.raises(ValueError, match="W0"):
        estimate(X, n_src=2, n_noise=1, W0=np.zeros((X.shape[0], 2, 3), np.complex64))


def test_clean_recordings_are_untouched():
    """estimating the noise changes nothing about the separation itself"""
    x, _ = synth.mixture(0, seconds=6)
    X = stft(x, CFG, ivacore.get_backend())
    W = estimate(X)
    estimate_noise(np.asarray(X))
    assert np.array_equal(W, estimate(X))
    assert np.allclose(project_back(W, X), project_back(estimate(X, n_noise=0), X))
