"""Mixture generation: 12 rooms x K=2,3,4 speakers (as many microphones) x clean / white sensor noise 20 dB x 20.

Every random choice comes from numpy.random.default_rng([156, room, K, i]) (the noise from the same triple), so a
mixture is a pure function of (room, K, snr, i) and of the source files. 156 is the number of the experiment that
produced the published table; it is kept so that the table can be regenerated exactly.
"""
import glob
import itertools
import os

import numpy as np
import pyroomacoustics as pra
import scipy.io as sio
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly

from .datasets import FS, N

ORDER = (3, 4, 2, 5, 1, 6, 0, 7)     # MIRD microphone indices; channel 0 = mic 3 is the reference
ANG = [0, 15, 30, 45, 60, 75, 90, 270, 285, 300, 315, 330, 345]
ROOMS = [("mird1m", 0.16), ("mird1m", 0.36), ("mird1m", 0.61), ("mird2m", 0.16), ("mird2m", 0.36), ("mird2m", 0.61),
         ("sim", 0.15), ("sim", 0.3), ("sim", 0.5), ("dech", "000000"), ("dech", "011000"), ("dech", "011111")]
KS = (2, 3, 4)
SNRS = (None, 20)
N_MIX = 20
SEED = 156


def room_name(r):
    ds, rt = ROOMS[r]
    return f"{ds}-{rt}"


class Scenes:
    """Reads the source data once and builds the scenes."""

    def __init__(self, data):
        self.data = data
        self.speakers = sorted(os.listdir(data.librispeech))
        self._speech, self._mird, self._dech = {}, {}, {}

    # source material --------------------------------------------------------------------------------------
    def speech_files(self, spk):
        """the flac files of one speaker that make up its 12 s signal (sorted, until 12 s are reached)"""
        files, n = [], 0
        for f in sorted(glob.glob(f"{self.data.librispeech}/{spk}/*/*.flac")):
            files.append(f)
            n += sf.info(f).frames
            if n >= N:
                break
        return files

    def speech(self, spk):
        if spk not in self._speech:
            xs = []
            for f in self.speech_files(spk):
                x, sr = sf.read(f)
                assert sr == FS
                xs.append(x / np.abs(x).max())
            x = np.concatenate(xs)[:N]
            assert len(x) == N
            self._speech[spk] = x
        return self._speech[spk]

    def mird(self, rt, dist, ang):
        k = (rt, dist, ang)
        if k not in self._mird:
            f = glob.glob("%s/*_%dm_%03d.mat" % (self.data.mird(rt), dist, ang))[0]
            h = sio.loadmat(f)["impulse_response"][:48000]
            self._mird[k] = resample_poly(h, 1, 3, axis=0).T[list(ORDER)]
        return self._mird[k]

    def dech(self, code):
        if code not in self._dech:
            import h5py
            with h5py.File(self.data.dechorate, "r") as f:
                h = f[code][()]
            self._dech[code] = resample_poly(h, 1, 3, axis=0).T        # (source, mic, time); 6 arrays of 5 mics
        return self._dech[code]

    # scene -------------------------------------------------------------------------------------------------
    @staticmethod
    def angles(rng, K):
        while True:
            a = rng.choice(ANG, K, replace=False)
            if all(min((x - y) % 360, (y - x) % 360) >= 30 for x, y in itertools.combinations(a, 2)):
                return [int(x) for x in a]

    @staticmethod
    def simulate(rng, rt, K, spk):
        """Shoebox room with the 8-mic MIRD geometry (3-3-3-8-3-3-3 cm), sources 1-2 m away."""
        while True:
            room = np.array([rng.uniform(5, 8), rng.uniform(4.5, 7), rng.uniform(2.6, 3.5)])
            try:
                absn, order = pra.inverse_sabine(rt, room)
                break
            except ValueError:
                pass
        c = np.array([room[0] / 2 + rng.uniform(-.4, .4), rng.uniform(1.0, 1.6), 1.3])
        pos = np.array([0, 3, 6, 9, 17, 20, 23, 26]) / 100 - 0.13
        mics = np.stack([c + np.array([pos[m], 0, 0]) for m in ORDER], 1)
        while True:
            az = rng.uniform(15, 165, K)
            if all(abs(x - y) >= 30 for x, y in itertools.combinations(az, 2)):
                break
        src = [np.clip(c + rng.uniform(1, 2) * np.array([np.cos(np.radians(a)), np.sin(np.radians(a)), 0]),
                       0.2, room - 0.2) for a in az]
        imgs = []
        for k in range(K):
            r = pra.ShoeBox(room, fs=FS, materials=pra.Material(absn), max_order=min(order, 30))
            r.add_microphone_array(mics)
            r.add_source(src[k], signal=spk[k])
            r.simulate()
            imgs.append(r.mic_array.signals[:, :N])
        return np.stack(imgs)

    def scene(self, r, K, i):
        """-> (images (K, K, N): source k at microphone m, description of what was drawn).
        Microphone 0 is the reference."""
        ds, rt = ROOMS[r]
        rng = np.random.default_rng([SEED, r, K, i])
        names = list(rng.choice(self.speakers, K, replace=False))
        spk = [self.speech(s) for s in names]
        info = dict(speakers=[str(s) for s in names])
        if ds == "sim":
            return self.simulate(rng, rt, K, spk)[:, :K], info
        if ds == "dech":
            h = self.dech(rt)
            a = int(rng.integers(6))
            mics = [a * 5 + m for m in (2, 3, 1, 4, 0)[:K]]
            srcs = [int(s) for s in rng.choice(6, K, replace=False)]
            hs = [h[s, mics] for s in srcs]
            info.update(array=a, mics=mics, sources=srcs)
        else:
            angs = self.angles(rng, K)
            hs = [self.mird(rt, 1 if ds == "mird1m" else 2, a)[:K] for a in angs]
            info.update(angles=angs)
        return np.stack([np.stack([fftconvolve(spk[k], hs[k][m])[:N] for m in range(K)]) for k in range(K)]), info


def mixture(imgs, snr, key):
    """sum of the source images plus, if snr is given, white noise at that SNR at microphone 0 (key seeds the noise)"""
    mix = imgs.sum(0)
    if snr is not None:
        nz = np.random.default_rng(key).standard_normal(mix.shape)
        mix = mix + nz * np.sqrt(np.mean(mix[0] ** 2) / np.mean(nz[0] ** 2)) * 10 ** (-snr / 20)
    return mix


def all_keys():
    """(room, K, snr, i) of the 1440 mixtures, in the order in which the published run went through them"""
    return [(r, K, snr, i) for i in range(N_MIX) for K in KS for snr in SNRS for r in range(len(ROOMS))]
