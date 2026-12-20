"""Signals whose frequency bands vary independently are a known weak point: subband splitting
(the SS stage) swaps the source order between bands on them. TVG-ISS followed by the band
stage does solve seeds 1 and 2, which guards the band refinement against losing the order.
It says nothing about the SS stage. (Seed 0 fails with every method and is not used.)"""
import numpy as np
import pytest
import synth

from bandiva import STFTConfig, istft, project_back, stft
from bandiva.band import band_refine
from bandiva.iss import identity, sweep


@pytest.mark.parametrize("seed", [1, 2])
def test_tvg_then_band_keeps_source_order(seed):
    mix, refs = synth.mixture(seed, independent=True)
    cfg = STFTConfig()
    X = stft(mix, cfg)
    Xn = np.ascontiguousarray((X / np.sqrt(np.mean(np.abs(X) ** 2))).astype(np.complex64))
    W = identity(X.shape[0])
    for _ in range(160):
        W = sweep(W, Xn)
    W = band_refine(W, Xn)
    y = istft(project_back(W, X), cfg, length=len(mix))
    assert synth.improvement(y, mix, refs) >= 19.0
