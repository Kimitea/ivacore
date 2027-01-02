"""The evaluation package of benchmarks/eval1440: what can be checked without the source datasets."""
import gzip
import json
import pathlib
import sys

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyroomacoustics")
pytest.importorskip("soundfile")

ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.eval1440 import report, scenes

PKG = ROOT / "benchmarks" / "eval1440"


def test_manifest_covers_the_1440_mixtures():
    with gzip.open(PKG / "manifest.jsonl.gz", "rt") as f:
        recs = [json.loads(l) for l in f]
    assert len(recs) == 1440
    assert {tuple(r["key"]) for r in recs} == set(scenes.all_keys())
    with open(PKG / "data_files.json") as f:
        listing = json.load(f)
    for r in recs:
        for fs in r["files"].values():
            assert all("LibriSpeech/test-clean/" + f in listing for f in fs)


def test_reference_results_give_the_published_means():
    R = report.load(PKG / "reference_results.jsonl.gz")
    assert len(R) == 1440
    S = [r for r in R if r["K"] == 2 and r["snr"] is None]
    assert np.mean([report.val(r, "ss-band-tvg", "sisdr") for r in S]) == pytest.approx(16.6, abs=0.05)
    assert "| 2, none | 16.6 [" in report.tables(R)


def test_mixture_is_a_function_of_its_key():
    rng = np.random.default_rng(0)
    imgs = rng.standard_normal((2, 2, 1000))
    a = scenes.mixture(imgs, 20, [3, 2, 1])
    assert np.array_equal(a, scenes.mixture(imgs, 20, [3, 2, 1]))
    assert not np.array_equal(a, scenes.mixture(imgs, 20, [3, 2, 2]))
    assert np.array_equal(scenes.mixture(imgs, None, [0]), imgs.sum(0))


def test_simulated_room_is_reproducible():
    sig = [np.random.default_rng(k).standard_normal(scenes.N) for k in range(2)]
    one = scenes.Scenes.simulate(np.random.default_rng([156, 7, 2, 0]), 0.3, 2, sig)
    two = scenes.Scenes.simulate(np.random.default_rng([156, 7, 2, 0]), 0.3, 2, sig)
    assert one.shape[:2] == (2, 8) and np.array_equal(one, two)
