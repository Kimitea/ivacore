"""bandiva input.wav output_prefix [--method ...] [--online]"""
import argparse

import numpy as np

from .online import OnlineSeparator
from .separate import METHODS, separate


def main(argv=None):
    p = argparse.ArgumentParser(description="Separate an M-channel recording into M sources.")
    p.add_argument("input")
    p.add_argument("prefix", help="writes PREFIX_1.wav ... PREFIX_M.wav")
    p.add_argument("--method", choices=METHODS, default="ss-band-tvg")
    p.add_argument("--online", action="store_true", help="block-online processing")
    p.add_argument("--no-normalize", dest="normalize", action="store_false",
                   help="do not rescale the outputs after every iteration")
    p.add_argument("--backend", choices=("auto", "numpy", "rust"), default="auto")
    args = p.parse_args(argv)
    try:
        import soundfile as sf
    except ImportError:
        p.error("the command line tool needs soundfile: pip install 'bandiva[io]'")
    x, fs = sf.read(args.input, always_2d=True)
    if x.shape[1] < 2:
        p.error(f"input has {x.shape[1]} channel; at least 2 are required")
    if args.online:
        s = OnlineSeparator(fs=fs, method=args.method, normalize=args.normalize,
                            backend=args.backend, channels=x.shape[1])
        y = np.concatenate([s.process(x), s.flush()])
    else:
        y = separate(x, fs, args.method, normalize=args.normalize, backend=args.backend)
    for k in range(x.shape[1]):
        sf.write(f"{args.prefix}_{k + 1}.wav", y[:, k], fs, subtype="FLOAT")


if __name__ == "__main__":
    main()
