"""drop_weak: separate into more outputs than sources and drop weak outputs, copies and steady noise."""
import numpy as np
import synth

from ivacore import STFTConfig, drop_weak_outputs, estimate, separate, source_outputs, stft

CFG = STFTConfig.for_sample_rate(16000)


def test_defaults_unchanged():
    mix, _ = synth.mixture(3, seconds=6, n_src=2, n_mics=3)
    y = separate(mix, 16000, n_src=2)
    assert y.shape[1] == 2
    assert separate(mix, 16000).shape[1] == 3


def test_drop_weak_keeps_the_sources():
    mix, _ = synth.mixture(1, seconds=10, n_src=2, n_mics=4)
    X = stft(mix, CFG, "numpy")
    W = estimate(X, drop_weak=True)
    assert 1 <= W.shape[1] <= 4 and W.shape[0] == X.shape[0] and W.shape[2] == 4
    assert W.shape[1] == 2


def test_source_outputs_drops_a_weak_output_and_a_copy():
    mix, _ = synth.mixture(2, seconds=10, n_src=2, n_mics=3)
    X = stft(mix, CFG, "numpy")
    W = estimate(X)                                               # 3 outputs for 2 sources
    keep = source_outputs(W, X)
    assert 1 <= len(keep) <= 3 and keep == sorted(set(keep))
    assert drop_weak_outputs(W, X).shape[1] == len(keep)
    # an exact copy of an output is dropped (the pair keeps one member)
    W2 = np.concatenate([W, W[:, :1]], axis=1)
    assert len({0, 3} & set(source_outputs(W2, X))) <= 1


def test_drop_weak_arguments():
    mix, _ = synth.mixture(1, seconds=6, n_src=2, n_mics=3)
    X = stft(mix, CFG, "numpy")
    import pytest
    with pytest.raises(ValueError):
        estimate(X, drop_weak=True, n_noise=1)
    with pytest.raises(ValueError):
        estimate(X, drop_weak=True, W0=np.zeros((X.shape[0], 3, 3)))


def test_cli_counts_the_sources_by_default(tmp_path):
    import pytest
    import soundfile as sf

    from ivacore import cli
    mix, _ = synth.mixture(1, seconds=8, n_src=2, n_mics=4)
    f = tmp_path / "m.wav"
    sf.write(f, mix, 16000, subtype="FLOAT")
    n = separate(mix, 16000, drop_weak=True, backend="numpy").shape[1]

    def files(*args):
        for g in tmp_path.glob("o_*.wav"):
            g.unlink()
        cli.main([str(f), str(tmp_path / "o"), "--backend", "numpy", *args])
        return len(list(tmp_path.glob("o_*.wav")))

    assert files() == files("--drop-weak") == n >= 1          # the default
    assert files("--no-drop-weak") == 4                       # one per channel, as before
    assert files("--sources", "2") == 2                       # a given count switches it off
    assert files("--online") == 4
    with pytest.raises(SystemExit):
        files("--drop-weak", "--sources", "2")


def test_drop_weak_edge_cases():
    rng = np.random.default_rng(0)
    for n_mics in (2, 4):
        y = separate(np.zeros((16000, n_mics)), 16000, drop_weak=True)   # silence: no crash, one output
        assert y.shape == (16000, 1) and np.isfinite(y).all()
    y = separate(rng.standard_normal((300, 4)), 16000, drop_weak=True)    # shorter than one STFT frame
    assert y.shape[0] == 300 and np.isfinite(y).all()
    y = separate(rng.standard_normal((16000, 2)), 16000, drop_weak=True)  # two microphones
    assert y.shape == (16000, 2)
    y = separate(rng.standard_normal((16000, 8)), 16000, drop_weak=True)  # 8 microphones: at most 6 outputs
    assert 1 <= y.shape[1] <= 6
