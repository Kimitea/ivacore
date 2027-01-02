"""Runs the evaluation; resumable (appends to --out and skips what is already there).

    python -m benchmarks.eval1440.run --data-root DATA --out results/eval1440.jsonl [--budget SECONDS]
    python -m benchmarks.eval1440.run --data-root DATA --out results/smoke.jsonl --smoke     # a few minutes

One line per mixture: the key (room, K, snr, i), the input scores, and for every method its scores and run time.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")           # the run times of the table are single-threaded

import argparse
import hashlib
import json
import sys
import time

import numpy as np

from .datasets import FS, DataRoot, N
from .scenes import KS, N_MIX, ROOMS, Scenes, all_keys, mixture, room_name

# the scenes of --smoke: two rooms, two speakers, no noise, two mixtures each
SMOKE_ROOMS = (1, 7)


def mix_sha256(mix):
    return hashlib.sha256(np.ascontiguousarray(mix, dtype=np.float64).tobytes()).hexdigest()


def run_method(name, f, X, back, refs, rec):
    import pyroomacoustics as pra

    from .methods import joint_pb
    from .metrics import metrics
    t = time.perf_counter()
    try:
        Y = f()
        Z = joint_pb(Y, X[:, 0])
        rec["t"][name] = time.perf_counter() - t
        assert np.isfinite(Z).all()
        rec["m"][name] = metrics(back(Z), refs)
        if name in ("auxiva", "ilrma"):        # pyroomacoustics' own projection back, for reference
            c = pra.bss.projection_back(Y.transpose(2, 0, 1), X[:, 0].T)
            rec["m"][name + " (own projection)"] = metrics(back(Y * c.conj()[:, :, None]), refs)
    except Exception as e:  # noqa: BLE001  keep going, record the failure
        rec["m"][name] = {"error": f"{type(e).__name__}: {e}"[:200]}


def evaluate(scenes, key, stft_cfg, stft_cfg_4096, methods=None):
    import ivacore

    from .methods import estimators, joint_pb
    from .metrics import metrics
    r, K, snr, i = key
    imgs, info = scenes.scene(r, K, i)
    refs = imgs[:, 0]
    mix = mixture(imgs, snr, [r, K, i])
    X = ivacore.stft(mix.T, stft_cfg)

    def back(Y):
        return ivacore.istft(Y, stft_cfg, length=N).T

    base = metrics(np.tile(mix[0], (K, 1)), refs)
    rec = {"key": list(key), "ds": ROOMS[r][0], "rt": ROOMS[r][1], "K": K, "snr": snr, "i": i, "input": base,
           "m": {}, "t": {}, "mix_sha256": mix_sha256(mix), "scene": info}
    for name, f in estimators(X).items():
        if methods is None or name in methods:
            run_method(name, f, X, back, refs, rec)
    if methods is None or "auxiva" in methods:
        # AuxIVA also with the window that was best for it on the development scenes; the others prefer 8192
        name = "auxiva@4096"
        X4 = ivacore.stft(mix.T, stft_cfg_4096)
        try:
            t = time.perf_counter()
            Z = joint_pb(estimators(X4)["auxiva"](), X4[:, 0])
            rec["t"][name] = time.perf_counter() - t
            rec["m"][name] = metrics(ivacore.istft(Z, stft_cfg_4096, length=N).T, refs)
        except Exception as e:  # noqa: BLE001
            rec["m"][name] = {"error": f"{type(e).__name__}: {e}"[:200]}
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=os.environ.get("EVAL1440_DATA"), help="(or $EVAL1440_DATA) see docs/reproduce-evaluation.md")
    ap.add_argument("--out", required=True, help="jsonl file, appended to")
    ap.add_argument("--budget", type=float, default=None, help="stop by itself after this many seconds")
    ap.add_argument("--smoke", action="store_true", help="a few mixtures only (two rooms, K=2, no noise)")
    ap.add_argument("--rooms", type=int, nargs="*", help="room indices (0-11, see scenes.ROOMS); default all")
    ap.add_argument("--ks", type=int, nargs="*", choices=KS, help="numbers of speakers; default 2 3 4")
    ap.add_argument("--n-mix", type=int, default=N_MIX, help="mixtures per cell (default 20)")
    ap.add_argument("--methods", nargs="*", help="only these methods (default all; see methods.NAMES)")
    a = ap.parse_args(argv)
    if not a.data_root:
        ap.error("--data-root (or $EVAL1440_DATA) is required")
    data = DataRoot(a.data_root)
    import ivacore
    keys = all_keys()
    rooms = a.rooms
    ks = a.ks
    n_mix = a.n_mix
    if a.smoke:
        rooms, ks, n_mix = rooms or SMOKE_ROOMS, ks or [2], min(n_mix, 2)
        keys = [k for k in keys if k[2] is None]
    keys = [k for k in keys if (rooms is None or k[0] in rooms) and (ks is None or k[1] in ks) and k[3] < n_mix]
    skipped = [k for k in keys if ROOMS[k[0]][0] == "dech" and not data.has_dechorate()]
    if skipped:
        print(f"dEchorate file not found ({data.dechorate}): skipping its {len(skipped)} mixtures", file=sys.stderr)
        keys = [k for k in keys if k not in skipped]
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as fd:
            done = {tuple(json.loads(l)["key"]) for l in fd}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    scenes = Scenes(data)
    cfg = ivacore.STFTConfig.for_sample_rate(FS)
    cfg4096 = ivacore.STFTConfig(4096, 1024)
    t0 = time.time()
    for n, key in enumerate(keys):
        if key in done:
            continue
        if a.budget is not None and time.time() - t0 > a.budget:
            break
        rec = evaluate(scenes, key, cfg, cfg4096, a.methods)
        with open(a.out, "a") as fo:
            fo.write(json.dumps(rec) + "\n")
        done.add(key)
        print(f"[{len(done)}/{len(keys)}] {room_name(key[0])} K={key[1]} snr={key[2]} i={key[3]}  "
              f"ss-band-tvg {rec['m'].get('ss-band-tvg', {}).get('sisdr', float('nan')) - rec['input']['sisdr']:+.1f} dB", flush=True)
    print("done", len(done), "of", len(keys), "elapsed", round(time.time() - t0))


if __name__ == "__main__":
    main()
