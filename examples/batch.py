"""python examples/batch.py mix.wav"""
import sys

import soundfile as sf

import bandiva

x, fs = sf.read(sys.argv[1], always_2d=True)
y = bandiva.separate(x, fs)
for k in range(2):
    sf.write(f"source_{k + 1}.wav", y[:, k], fs, subtype="FLOAT")
