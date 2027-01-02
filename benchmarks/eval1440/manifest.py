"""The manifest of the 1440 mixtures (manifest.jsonl.gz next to this file): for each one the room, the number of
speakers, the SNR, the index, what was drawn (speakers and their files, MIRD angles or dEchorate array/sources) and
the SHA-256 of the mixture (float64 samples) with its RMS.

    python -m benchmarks.eval1440.manifest build  --data-root DATA [--out FILE]     # (re)make the manifest
    python -m benchmarks.eval1440.manifest verify --data-root DATA [--manifest FILE] # regenerate and compare

A hash can differ on another machine in the last bit (different BLAS, SciPy or pyroomacoustics); verify therefore says
"identical", "close" (RMS within 1e-6 relative, same draw) or "DIFFERENT".
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # the mixtures can differ in the last bits with another number of threads

import argparse
import gzip
import hashlib
import json
import pathlib
import sys

import numpy as np

from .datasets import DataRoot
from .scenes import ROOMS, Scenes, all_keys, mixture, room_name

DEFAULT = pathlib.Path(__file__).with_name("manifest.jsonl.gz")


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype=np.float64).tobytes()).hexdigest()



def iter_records(scenes, keys):
    cache = {}
    for key in keys:
        r, K, snr, i = key
        if (r, K, i) not in cache:               # the images are shared by the clean and the noisy mixture
            cache = {(r, K, i): scenes.scene(r, K, i)}
        imgs, info = cache[(r, K, i)]
        info = dict(info)
        info["files"] = {s: [os.path.relpath(f, scenes.data.librispeech) for f in scenes.speech_files(s)] for s in info["speakers"]}
        mix = mixture(imgs, snr, [r, K, i])
        yield {"key": list(key), "room": room_name(r), "K": K, "snr": snr, "i": i, "rng_seed": [156, r, K, i],
               "noise_seed": [r, K, i], **info, "mix_sha256": sha(mix),
               "mix_rms": float(np.sqrt(np.mean(mix ** 2)))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build", "verify"])
    ap.add_argument("--data-root", default=os.environ.get("EVAL1440_DATA"))
    ap.add_argument("--out", default=str(DEFAULT), help="build: where to write")
    ap.add_argument("--manifest", default=str(DEFAULT), help="verify: the manifest to compare with")
    ap.add_argument("--rooms", type=int, nargs="*", help="only these rooms (indices of scenes.ROOMS)")
    ap.add_argument("--limit", type=int, help="verify only the first LIMIT entries of the chosen rooms")
    a = ap.parse_args(argv)
    if not a.data_root:
        ap.error("--data-root (or $EVAL1440_DATA) is required")
    data = DataRoot(a.data_root)
    scenes = Scenes(data)
    keys = [k for k in all_keys() if a.rooms is None or k[0] in a.rooms]
    if a.command == "build":
        keys = sorted(keys, key=lambda k: (k[0], k[1], k[3], -1 if k[2] is None else k[2]))
        if any(ROOMS[k[0]][0] == "dech" for k in keys) and not data.has_dechorate():
            sys.exit(f"{data.dechorate} is missing; build needs all 12 rooms (or pass --rooms)")
        with gzip.open(a.out, "wt") as fo:
            for n, rec in enumerate(iter_records(scenes, keys)):
                fo.write(json.dumps(rec) + "\n")
                if n % 60 == 0:
                    print(n, "of", len(keys), flush=True)
        print("wrote", a.out)
        return
    with gzip.open(a.manifest, "rt") as fm:
        ref = {tuple(r["key"]): r for r in map(json.loads, fm)}
    keys = sorted(keys, key=lambda k: (k[0], k[1], k[3], -1 if k[2] is None else k[2]))
    if a.limit:
        keys = keys[:a.limit]
    bad, counts = [], {"identical": 0, "close": 0, "DIFFERENT": 0}
    for rec in iter_records(scenes, keys):
        o = ref[tuple(rec["key"])]
        same_draw = all(rec.get(k) == o.get(k) for k in ("speakers", "files", "angles", "array", "mics", "sources"))
        if not same_draw:
            res = "DIFFERENT"
        elif rec["mix_sha256"] == o["mix_sha256"]:
            res = "identical"
        elif abs(rec["mix_rms"] - o["mix_rms"]) <= 1e-6 * o["mix_rms"]:
            res = "close"
        else:
            res = "DIFFERENT"
        counts[res] += 1
        if res == "DIFFERENT":
            bad.append(rec["key"])
    print(counts)
    if bad:
        print("different:", bad[:20])
        sys.exit(1)


if __name__ == "__main__":
    main()
