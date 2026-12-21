"""Deterministic synthetic mixtures (no data download needed)."""
import itertools

import numpy as np

FS = 16000


def source(rng, n, independent=False):
    """Speech-like signal: coloured noise with syllable-rate, band-wise envelopes.

    independent=True makes the loudness of the four bands unrelated to each other, which is
    much harder for separation (a known weakness of subband splitting)."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / FS)
    y = np.zeros(n)
    t = np.arange(n)
    # loudness varies together across bands (as in speech), with some band-wise variation
    common = (np.ones if independent else lambda m: rng.gamma(0.3, 1.0, m))(n // 2000 + 2)
    for lo, hi in ((60, 500), (500, 1500), (1500, 3500), (3500, 8000)):
        band = np.fft.irfft(spec * ((f >= lo) & (f < hi)), n)
        knots = (rng.gamma(0.3, 1.0, len(common)) if independent
                 else common * rng.gamma(4.0, 0.25, len(common)))
        env = np.interp(t, np.arange(len(knots)) * 2000, knots)
        y += band * env * (500 / (lo + 440))
    return y / np.std(y)


def rir(rng, rt60, delay):
    n = int(rt60 * FS)
    h = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n) * 0.05
    h[:delay] = 0
    h[delay] = 1.0
    return h


def mixture(seed=0, seconds=8.0, rt60=0.15, independent=False, n_src=2, n_mics=None):
    """n_src sources at n_mics (default n_src) microphones: mixture (n, n_mics), images at mic 0
    (n_src, n)."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    delays = ((20, 23), (24, 20))
    n_mics = n_src if n_mics is None else n_mics
    if n_mics > 2:   # source k arrives first at microphone k
        delays = [[20 + (3 + k) * ((m - k) % n_mics) for m in range(n_mics)] for k in range(n_src)]
    images = []
    for k in range(n_src):
        s = source(rng, n, independent)
        nfft = 1 << int(np.ceil(np.log2(n + int(rt60 * FS))))
        S = np.fft.rfft(s, nfft)
        images.append(np.stack(
            [np.fft.irfft(S * np.fft.rfft(rir(rng, rt60, delays[k][m]), nfft), nfft)[:n]
             for m in range(n_mics)], axis=1))
    return sum(images), np.stack([im[:, 0] for im in images])


def si_sdr(est, ref):
    a = est @ ref / (ref @ ref)
    return 10 * np.log10(np.sum((a * ref) ** 2) / np.sum((est - a * ref) ** 2))


def improvement(y, mix, refs):
    """Mean SI-SDR improvement over the unprocessed microphone 0, best permutation."""
    K = len(refs)
    before = np.mean([si_sdr(mix[:, 0], r) for r in refs])
    after = max(np.mean([si_sdr(y[:, p[k]], refs[k]) for k in range(K)])
                for p in itertools.permutations(range(K)))
    return after - before
