import numpy as np
import pytest
from scipy.signal import istft as sp_istft
from scipy.signal import stft as sp_stft

from bandiva import STFTConfig, istft, stft


@pytest.mark.parametrize("n", [1, 100, 2048, 16001])
def test_roundtrip_and_scipy(n):
    cfg = STFTConfig(1024, 256)
    x = np.random.default_rng(n).standard_normal((n, 2))
    X = stft(x, cfg)
    np.testing.assert_allclose(istft(X, cfg, length=n), x, atol=1e-10)
    if n >= cfg.nfft:
        ref = sp_stft(x.T, 16000, nperseg=1024, noverlap=768)[2].transpose(1, 0, 2)
        np.testing.assert_allclose(X, ref, atol=1e-12)
        _, back = sp_istft(ref.transpose(1, 0, 2), 16000, nperseg=1024, noverlap=768)
        np.testing.assert_allclose(istft(X, cfg, length=n), back.T[:n], atol=1e-10)


def test_bad_config():
    with pytest.raises(ValueError):
        STFTConfig(1000, 300)
