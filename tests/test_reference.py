"""The package must agree with the frozen research code and with pyroomacoustics."""
import numpy as np
import pyroomacoustics as pra
import pytest
import research_bandtvg as R
import research_online as RO
import synth

from ivacore import OnlineSeparator, STFTConfig, project_back, stft
from ivacore.auxiva_ip import auxiva_ip
from ivacore.band import band_refine
from ivacore.iss import identity, sweep
from ivacore.separate import estimate
from ivacore.subband import subband_split

CFG = STFTConfig(2048, 512)


@pytest.fixture(scope="module")
def X():
    mix, _ = synth.mixture(0)
    X = stft(mix, CFG)
    return np.ascontiguousarray((X / np.sqrt(np.mean(np.abs(X) ** 2))).astype(np.complex64))


def close(W1, W2, X, tol=1e-4):
    """Compare separated images, which do not depend on the scale of W."""
    a, b = project_back(W1, X), project_back(W2, X)
    assert np.linalg.norm(a - b) <= tol * np.linalg.norm(b)


def test_stages(X):
    F = X.shape[0]
    W = subband_split(X)
    close(W, R.subband_split(X), X)
    close(band_refine(W, X), R.band_refine(W, X), X)
    close(sweep(identity(F), X), R.sweep_tvg(identity(F), X), X)
    close(estimate(X, "ss-band-tvg-fast"), R.separate(X), X)
    default = R.band_refine(R.subband_split(X, n=20, th_d=4), X)
    close(estimate(X, "ss-band-tvg"), default, X)
    W = identity(F)
    for _ in range(160):
        W = R.sweep_tvg(W, X)
    close(estimate(X, "tvg-band"), R.band_refine(W, X), X)


@pytest.mark.parametrize("model,pra_model", [("laplace", "laplace"), ("tvg", "gauss")])
def test_auxiva_matches_pyroomacoustics(X, model, pra_model):
    Xt = X.transpose(2, 0, 1).astype(np.complex128)
    _, W = pra.bss.auxiva(Xt, n_iter=10, model=pra_model, proj_back=False, return_filters=True)
    close(auxiva_ip(X, n_iter=10, model=model), W.astype(np.complex64), X)


@pytest.mark.parametrize("mode", ["causal", "lookahead"])
def test_online_matches_research(mode):
    mix, _ = synth.mixture(1)
    cfg = CFG
    X = stft(mix, cfg)
    scale = np.sqrt(np.mean(np.abs(X) ** 2))
    X32 = np.ascontiguousarray((X / scale).astype(np.complex64))
    hop_s = cfg.hop / 16000
    start, update, buffer = 60, 30, 100   # frames
    Y, _ = RO.run_online(X32, RO.make_updater("ssband_first"), update, buffer, start,
                         causal=mode == "causal")
    s = OnlineSeparator(method="ss-band-tvg-fast", start=start * hop_s, update=update * hop_s,
                        buffer=buffer * hop_s, mode=mode, config=cfg)
    out = np.concatenate([s.process(mix), s.flush()])
    from ivacore import istft
    ref = istft(Y * scale, cfg, length=len(mix))
    # the research loop normalises the whole signal once, the package each buffer
    assert np.linalg.norm(out - ref) <= 0.05 * np.linalg.norm(ref)
