"""Checks that the source data is where the evaluation expects it and is the data the published table was made with.

    python -m benchmarks.eval1440.check_data --data-root DATA           # layout + SHA-256 of every file that is used
    python -m benchmarks.eval1440.check_data --data-root DATA --quick   # layout and sizes only
    python -m benchmarks.eval1440.check_data --data-root DATA --write   # maintainers: (re)write data_files.json

data_files.json lists, relative to the data root, the SHA-256 and size of the LibriSpeech files, the 78 MIRD
files and the processed dEchorate file that the 1440 mixtures read. The exit code is 0 if everything that is present
matches and nothing required is missing (the dEchorate file is optional: without it its 360 mixtures are skipped).
"""
import argparse
import glob
import gzip
import hashlib
import json
import os
import pathlib
import sys

from .datasets import MIRD_RT, DataRoot

LISTING = pathlib.Path(__file__).with_name("data_files.json")
MANIFEST = pathlib.Path(__file__).with_name("manifest.jsonl.gz")
OPTIONAL = ("dEchorate/",)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def used_files(root):
    """relative paths of every source file the 1440 mixtures read"""
    files = set()
    with gzip.open(MANIFEST, "rt") as fm:
        for l in fm:
            for fs in json.loads(l)["files"].values():
                files.update("LibriSpeech/test-clean/" + f for f in fs)
    for rt in MIRD_RT:
        for f in glob.glob(str(DataRoot(root).mird(rt)) + "/*.mat"):
            files.add(os.path.relpath(f, root))
    files.add("dEchorate/dechorate_rir_processed.hdf5")
    return sorted(files)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=os.environ.get("EVAL1440_DATA"))
    ap.add_argument("--quick", action="store_true", help="sizes only, no hashing")
    ap.add_argument("--write", action="store_true", help="write data_files.json from the data at --data-root")
    a = ap.parse_args(argv)
    if not a.data_root:
        ap.error("--data-root (or $EVAL1440_DATA) is required")
    root = pathlib.Path(a.data_root).expanduser()
    if a.write:
        listing = {}
        for n, rel in enumerate(used_files(root)):
            p = root / rel
            if p.exists():
                listing[rel] = {"size": p.stat().st_size, "sha256": sha256(p)}
        with open(LISTING, "w") as fo:
            json.dump(listing, fo, indent=0, sort_keys=True)
        print("wrote", LISTING, len(listing), "files")
        return 0
    with open(LISTING) as fl:
        listing = json.load(fl)
    data = DataRoot(root)
    problems, missing_optional = [], 0
    spk = len(os.listdir(data.librispeech)) if data.librispeech.is_dir() else 0
    print(f"LibriSpeech test-clean speakers: {spk} (expected 40)")
    if spk != 40:
        problems.append("LibriSpeech/test-clean: expected 40 speaker folders")
    for rt in MIRD_RT:
        n = len(glob.glob(str(data.mird(rt)) + "/*.mat"))
        print(f"MIRD {data.mird(rt).name}: {n} .mat files (expected 26: 1 m and 2 m, 13 angles)")
        if n != 26:
            problems.append(f"{data.mird(rt)}: expected 26 .mat files")
    bad = ok = 0
    for rel, want in listing.items():
        p = root / rel
        if not p.exists():
            if rel.startswith(OPTIONAL):
                missing_optional += 1
            else:
                problems.append(f"missing: {rel}")
            continue
        if p.stat().st_size != want["size"] or (not a.quick and sha256(p) != want["sha256"]):
            problems.append(f"differs from the data of the published run: {rel}")
            bad += 1
        else:
            ok += 1
    print(f"{ok} files match, {bad} differ, {len([q for q in problems if q.startswith('missing')])} missing")
    if missing_optional:
        print("note: dEchorate/dechorate_rir_processed.hdf5 is absent; the 360 dEchorate mixtures will be skipped")
    for q in problems:
        print("PROBLEM:", q)
    print("OK" if not problems else "NOT OK")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
