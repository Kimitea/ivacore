"""Direct NumPy/Rust comparison of every function, and of the two API surfaces."""
import inspect

import numpy as np
import pytest
import synth
from conftest import NUMPY_STAGES
from consistency import check, max_abs, rel

from ivacore import (
    METHODS,
    OnlineSeparator,
    STFTConfig,
    _backend,
    estimate,
    estimate_noise,
    istft,
    project_back,
    select_outputs,
    separate,
    stft,
)
from ivacore.band import make_bands

core = _backend.core
if core is None:
    pytest.skip("Rust core not built", allow_module_level=True)

CFG = STFTConfig(1024, 256)


@pytest.fixture(scope="module")
def mix():
    return synth.mixture(0, seconds=3.0)[0]


@pytest.fixture(scope="module")
def X(mix):
    X = stft(mix, CFG, "numpy")
    return np.ascontiguousarray((X / np.sqrt(np.mean(np.abs(X) ** 2))).astype(np.complex64))


def close(check_id, a, b, X):
    """Compare separated images (the scale of W is free)."""
    ya, yb = (project_back(w, X, "numpy") for w in (a, b))
    check(check_id, rel(ya, yb))


def both(name, *args, **kw):
    return getattr(core, name)(*args, **kw), getattr(NUMPY_STAGES, name)(*args, **kw)


def test_same_stage_functions_and_arguments():
    for name, fn in vars(NUMPY_STAGES).items():
        ref = [p for p in inspect.signature(fn).parameters]
        got = [p for p in inspect.signature(getattr(core, name)).parameters]
        if name == "identity":
            assert len(got) == len(ref)
        else:
            assert [p.lower() for p in got] == [p.lower() for p in ref], name


def vs_float64(name, *args, **kw):
    """Errors of the Rust and the float32 NumPy sweep against the NumPy code run in complex128.

    Both float32 paths round differently (and NumPy's own summation order changes between
    versions), so they are not compared with each other: each is compared with the same
    higher-precision result, as a fraction of its largest element. Measured on this input:
    Rust 1e-7 to 3e-7; NumPy 1e-7 to 6e-7 without normalisation and up to 5e-5 with it, with
    NumPy 2.2 and 2.5 alike.
    """
    to64 = lambda v: v.astype(np.complex128) if isinstance(v, np.ndarray) and np.iscomplexobj(v) else v
    ref = getattr(NUMPY_STAGES, name)(*map(to64, args), **kw)
    scale = np.abs(ref).max()
    rust, numpy32 = both(name, *args, **kw)
    return np.abs(rust - ref).max() / scale, np.abs(numpy32 - ref).max() / scale


@pytest.mark.parametrize("normalized", [True, False])
@pytest.mark.parametrize("skip_silent", [True, False])
def test_sweeps(X, normalized, skip_silent):
    Xs = X.copy()
    Xs[:, :, 10:40] = 0
    W = NUMPY_STAGES.identity(X.shape[0])
    edges, widths = make_bands(X.shape[0], 16)
    kw = {"skip_silent": skip_silent, "normalized": normalized}
    calls = [("sweep", (W, Xs, model)) for model in ("tvg", "laplace")]
    calls.append(("sweep_band", (W, Xs, edges, widths)))
    for name, args in calls:
        rust, numpy32 = vs_float64(name, *args, **kw)
        check("rust/sweep", rust)
        check("numpy32/sweep", numpy32)


@pytest.mark.parametrize("normalized", [True, False])
def test_stages(X, normalized):
    W, ref = both("subband_split", X, normalized=normalized)
    close("numpy-rust/stages", W, ref, X)
    close("numpy-rust/stages", *both("band_refine", ref, X, normalized=normalized), X)
    for model in ("laplace", "tvg"):
        close("numpy-rust/stages", *both("auxiva_ip", X, n_iter=10, model=model,
                                         normalized=normalized), X)


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("method", METHODS)
def test_estimate_cold_and_warm(mix, method, normalize):
    X = stft(mix, CFG, "numpy")
    a, b = (estimate(X, method, normalize=normalize, backend=k) for k in ("rust", "numpy"))
    close("numpy-rust/estimate", a, b, X)
    a, b = (estimate(X, method, W0=b, normalize=normalize, backend=k) for k in ("rust", "numpy"))
    close("numpy-rust/estimate", a, b, X)


@pytest.mark.parametrize("n", [1, 100, 2048, 16001])
def test_stft_and_project_back(n):
    x = np.random.default_rng(n).standard_normal((n, 2))
    X = stft(x, CFG, "numpy")
    check("numpy-rust/stft", max_abs(stft(x, CFG, "rust"), X))
    check("numpy-rust/stft", max_abs(istft(X, CFG, n, "rust"), istft(X, CFG, n, "numpy")))
    W = np.random.default_rng(1).standard_normal((513, 2, 2)).astype(np.complex64)
    W[0] = 1                                       # a singular bin
    for per_output in (False, True):
        a, b = (project_back(W, X, k, per_output) for k in ("rust", "numpy"))
        # n=1 gives a rank-1 X, where only the regularisation separates the outputs
        check("numpy-rust/project-back", rel(a, b))


@pytest.mark.parametrize("method", METHODS)
def test_separate(mix, method):
    a, b = (separate(mix, method=method, config=CFG, backend=k) for k in ("rust", "numpy"))
    check("numpy-rust/separate", rel(a, b))


@pytest.mark.parametrize("startup", ["delayed", "passthrough"])
@pytest.mark.parametrize("mode", ["causal", "lookahead"])
def test_online(mix, mode, startup):
    out = []
    for name in ("rust", "numpy"):
        s = OnlineSeparator(start=1.0, update=0.5, buffer=2.0, mode=mode, startup=startup,
                            config=CFG, backend=name)
        parts = [s.process(mix[i:i + 700]) for i in range(0, len(mix), 700)]
        out.append(np.concatenate(parts + [s.flush()]))
    assert out[0].shape == out[1].shape
    check("numpy-rust/online", rel(out[0], out[1]))


@pytest.mark.parametrize("n", [3, 4])
@pytest.mark.parametrize("method", METHODS)
def test_multichannel(method, n):
    mix = synth.mixture(0, seconds=3.0, n_src=n)[0]
    a, b = (separate(mix, method=method, config=CFG, backend=k) for k in ("rust", "numpy"))
    check("numpy-rust/separate", rel(a, b))
    out = []
    for name in ("rust", "numpy"):
        s = OnlineSeparator(method=method, start=1.0, update=0.5, buffer=2.0, config=CFG,
                            backend=name, channels=n)
        parts = [s.process(mix[i:i + 700]) for i in range(0, len(mix), 700)]
        out.append(np.concatenate(parts + [s.flush()]))
    check("numpy-rust/online", rel(out[0], out[1]))


def test_errors_match():
    for name in ("rust", "numpy"):
        for bad in (np.zeros((5, 1, 4), complex), np.full((5, 2, 4), np.nan + 0j)):
            with pytest.raises(ValueError):
                estimate(bad, backend=name)
        with pytest.raises(ValueError):
            estimate(np.ones((5, 2, 4), complex), "nope", backend=name)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("K,M", [(2, 4), (3, 6)])
def test_overdetermined(method, K, M):
    mix = synth.mixture(0, seconds=5.0, n_src=K, n_mics=M)[0]
    # without noise the unused directions are empty and arbitrary
    mix = mix + np.random.default_rng(1).standard_normal(mix.shape) * mix.std() * 0.1
    a, b = (separate(mix, 16000, method, config=STFTConfig(1024, 256), n_src=K, backend=k)
            for k in ("numpy", "rust"))
    check("numpy-rust/overdetermined", rel(b, a))


@pytest.mark.parametrize("K,M,seconds", [(2, 2, 8.0), (3, 3, 8.0), (2, 4, 8.0), (2, 8, 20.0)])
def test_estimate_noise(K, M, seconds):
    mix = synth.mixture(0, seconds=seconds, n_src=K, n_mics=M)[0]
    mix = mix + np.random.default_rng(1).standard_normal(mix.shape) * mix.std() * 0.1
    t = np.arange(len(mix)) / 16000
    mix = mix + 0.1 * mix.std() * np.cos(2 * np.pi * 100 * t + np.arange(M)[:, None])[:, :len(mix)].T
    X = stft(mix, CFG, "numpy")
    a, b = (estimate_noise(X, k) for k in ("rust", "numpy"))
    check("numpy-rust/noise", float(np.max(np.abs(a.sigma2 - b.sigma2) / np.abs(b.sigma2))))
    assert abs(a.snr_db - b.snr_db) < 1e-7
    assert (a.tone_bins, a.tone_fraction) == pytest.approx((b.tone_bins, b.tone_fraction), rel=1e-9)
    Y = estimate(X, n_src=K, backend="numpy") if M == K else estimate(X, n_src=K, n_noise=1, backend="numpy")
    kept = [select_outputs(Y, X, K, k) for k in ("rust", "numpy")]
    assert np.array_equal(*kept)


@pytest.mark.parametrize("method", ["ss-band-tvg", "ss-tvg"])
def test_n_noise(method):
    mix = synth.mixture(0, seconds=5.0, n_src=3, n_mics=5)[0]
    mix = mix + np.random.default_rng(1).standard_normal(mix.shape) * mix.std() * 0.1
    a, b = (separate(mix, 16000, method, config=STFTConfig(1024, 256), n_src=2, n_noise=1,
                     backend=k) for k in ("numpy", "rust"))
    check("numpy-rust/overdetermined", rel(b, a))
