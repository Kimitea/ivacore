"""Feed a file in 20 ms chunks while separation runs in a worker thread.
python examples/online_thread.py mix.wav"""
import queue
import sys
import threading

import numpy as np
import soundfile as sf

import bandiva

x, fs = sf.read(sys.argv[1], always_2d=True)
inbox, results = queue.Queue(), []


def worker():
    separator = bandiva.OnlineSeparator(fs=fs)
    while (chunk := inbox.get()) is not None:
        results.append(separator.process(chunk))
    results.append(separator.flush())


thread = threading.Thread(target=worker)
thread.start()
step = fs // 50
for pos in range(0, len(x), step):   # an audio callback would only do this put()
    inbox.put(x[pos:pos + step])
inbox.put(None)
thread.join()
sf.write("separated.wav", np.concatenate(results), fs, subtype="FLOAT")
