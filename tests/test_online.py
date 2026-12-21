import numpy as np
import pytest
import synth

from ivacore import OnlineSeparator, STFTConfig

KW = {"start": 2.0, "update": 1.0, "buffer": 3.0, "config": STFTConfig(1024, 256)}


def run(x, sizes, **kw):
    s = OnlineSeparator(**{**KW, **kw})
    out, pos, i = [], 0, 0
    while pos < len(x):
        n = sizes[i % len(sizes)]
        out.append(s.process(x[pos:pos + n]))
        pos, i = pos + n, i + 1
    out.append(s.flush())
    return np.concatenate(out)


@pytest.fixture(scope="module")
def mix():
    return synth.mixture(0, seconds=5.0)[0]


@pytest.mark.parametrize("mode", ["causal", "lookahead"])
@pytest.mark.parametrize("startup", ["delayed", "passthrough"])
def test_chunking_invariance_and_length(mix, mode, startup):
    a = run(mix, [len(mix)], mode=mode, startup=startup)
    b = run(mix, [1, 317, 4096, 37], mode=mode, startup=startup)
    assert a.shape == b.shape == mix.shape
    np.testing.assert_allclose(a, b, atol=1e-10)


def test_causal_output_ignores_future_input(mix):
    other = mix.copy()
    cut = 4 * 16000
    other[cut:] = np.random.default_rng(1).standard_normal(other[cut:].shape)
    a, b = run(mix, [512]), run(other, [512])
    safe = cut - 1024
    np.testing.assert_array_equal(a[:safe], b[:safe])


def test_causal_latency_is_one_window_after_start(mix):
    s = OnlineSeparator(**KW)
    n_in = n_out = 0
    for pos in range(0, len(mix), 256):
        chunk = mix[pos:pos + 256]
        n_in += len(chunk)
        n_out += len(s.process(chunk))
        if n_in > 3 * 16000:
            assert n_in - n_out <= 1024


def test_reset_and_short_stream(mix):
    s = OnlineSeparator(**KW)
    first = np.concatenate([s.process(mix), s.flush()])
    again = np.concatenate([s.process(mix), s.flush()])
    np.testing.assert_array_equal(first, again)
    short = np.concatenate([s.process(mix[:800]), s.flush()])
    assert short.shape == (800, 2) and np.isfinite(short).all()
