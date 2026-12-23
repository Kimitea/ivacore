"""ivacore input.wav [output_prefix] [--method ...] [--online]"""
import argparse
from pathlib import Path

import numpy as np

from . import __version__
from .online import OnlineSeparator
from .separate import METHODS, separate


def main(argv=None):
    p = argparse.ArgumentParser(description="Separate an M-channel recording into M sources, or fewer (--sources).")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("input")
    p.add_argument("prefix", nargs="?",
                   help="writes PREFIX_1.wav ... PREFIX_N.wav (one per source) in the current "
                        "directory; default: the input file name without its extension")
    p.add_argument("--method", choices=METHODS, default="ss-band-tvg")
    p.add_argument("--sources", type=int, help="number of sources (default: one per channel)")
    p.add_argument("--online", action="store_true", help="block-online processing")
    p.add_argument("--no-normalize", dest="normalize", action="store_false",
                   help="do not rescale the outputs after every iteration")
    p.add_argument("--backend", choices=("auto", "numpy", "rust"), default="auto")
    args = p.parse_args(argv)
    prefix = args.prefix if args.prefix is not None else Path(args.input).stem
    try:
        import soundfile as sf
    except ImportError:
        p.error("the command line tool needs soundfile: pip install 'ivacore[io]'")
    x, fs = sf.read(args.input, always_2d=True)
    if x.shape[1] < 2:
        p.error(f"input has {x.shape[1]} channel; at least 2 are required")
    n_src = x.shape[1] if args.sources is None else args.sources
    if not 2 <= n_src <= x.shape[1]:
        p.error(f"--sources must be between 2 and {x.shape[1]}")
    if args.online:
        s = OnlineSeparator(fs=fs, method=args.method, normalize=args.normalize,
                            backend=args.backend, channels=x.shape[1], n_src=n_src)
        y = np.concatenate([s.process(x), s.flush()])
    else:
        y = separate(x, fs, args.method, normalize=args.normalize, backend=args.backend,
                     n_src=n_src)
    for k in range(n_src):
        sf.write(f"{prefix}_{k + 1}.wav", y[:, k], fs, subtype="FLOAT")


if __name__ == "__main__":
    main()
