"""python examples/batch.py mix.wav"""
import sys

import soundfile as sf

import ivacore

x, fs = sf.read(sys.argv[1], always_2d=True)
y = ivacore.separate(x, fs)
for k in range(y.shape[1]):
    sf.write(f"source_{k + 1}.wav", y[:, k], fs, subtype="FLOAT")
