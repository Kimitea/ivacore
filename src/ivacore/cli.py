"""ivacore input.wav [output_prefix] [--method ...] [--online]"""
import argparse
import sys
from pathlib import Path

import numpy as np

from . import __version__
from .noise import estimate_noise
from .online import OnlineSeparator
from .separate import METHODS, separate
from .stft import STFTConfig, stft


def noise_line(x, fs, backend="auto"):
    """The line --noise-info prints (the Rust command prints the same text)."""
    cfg = STFTConfig.for_sample_rate(fs)
    try:
        e = estimate_noise(stft(x, cfg, backend), backend)
    except ValueError:
        return "noise: recording too short for an estimate"
    line = f"noise: estimated SNR {e.snr_db:.1f} dB"
    if e.tone_bins:
        line += f", steady tones in {e.tone_bins} bins ({100 * e.tone_fraction:.1f}% of the power)"
    return line


def main(argv=None):
    p = argparse.ArgumentParser(description="Separate an M-channel recording into its sources: by default the sources are counted "
                                             "(--no-drop-weak: one per channel; --sources: a given number).")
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
    p.add_argument("--noise-outputs", type=int, default=0, metavar="N",
                   help="estimate N more outputs than sources and drop the N that look least like "
                        "speech (for strong point noise; needs sources + N <= channels; not with "
                        "--online)")
    p.add_argument("--drop-weak", action=argparse.BooleanOptionalAction, default=None,
                   help="separate into more outputs than sources and keep only those that look like "
                        "sources (weak outputs, copies and steady noise are dropped); the number of "
                        "files written then depends on the recording. On by default, unless "
                        "--sources, --noise-outputs or --online is given; --no-drop-weak writes one "
                        "file per channel as before")
    p.add_argument("--noise-info", action="store_true",
                   help="print the estimated SNR of the recording to stderr (changes no output)")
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
    if args.noise_outputs < 0 or (args.noise_outputs and (args.online or n_src + args.noise_outputs > x.shape[1])):
        p.error("--noise-outputs does not work with --online" if args.online else
                f"--noise-outputs must be between 0 and {x.shape[1] - n_src}")
    fixed_count = args.online or args.noise_outputs or args.sources is not None
    if args.drop_weak and fixed_count:
        p.error("--drop-weak cannot be combined with --online, --sources or --noise-outputs")
    drop_weak = not fixed_count if args.drop_weak is None else args.drop_weak
    if args.noise_info:
        print(noise_line(x, fs, args.backend), file=sys.stderr)
    if args.online:
        s = OnlineSeparator(fs=fs, method=args.method, normalize=args.normalize,
                            backend=args.backend, channels=x.shape[1], n_src=n_src)
        y = np.concatenate([s.process(x), s.flush()])
    else:
        y = separate(x, fs, args.method, normalize=args.normalize, backend=args.backend,
                     n_src=None if drop_weak else n_src, n_noise=args.noise_outputs, drop_weak=drop_weak)
    for k in range(y.shape[1]):
        sf.write(f"{prefix}_{k + 1}.wav", y[:, k], fs, subtype="FLOAT")


if __name__ == "__main__":
    main()
