"""Tables from the jsonl written by run.py: improvement over microphone 0 of the mixture, mean and 95 %
bootstrap confidence interval (2000 resamples, seed 0).

    python -m benchmarks.eval1440.report results/eval1440.jsonl
    python -m benchmarks.eval1440.report results/eval1440.jsonl --reference benchmarks/eval1440/reference_results.jsonl.gz   # compare
"""
import argparse
import gzip
import json

import numpy as np

ORDER = ["ss-band-tvg", "ss-band-tvg-fast", "tvg-band", "ss-tvg", "tvg-iss", "ilrma", "auxiva", "auxiva@4096"]


def load(path):
    with (gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)) as f:
        return [json.loads(l) for l in f]


def val(r, n, k):
    m = r["m"].get(n, {})
    return m[k] - r["input"][k] if k in m else np.nan


def ci(x, rng):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return "n/a"
    b = x[rng.integers(0, len(x), (2000, len(x)))].mean(1)
    return f"{x.mean():.1f} [{np.percentile(b, 2.5):.1f}, {np.percentile(b, 97.5):.1f}]"


def tables(R):
    rng = np.random.default_rng(0)
    names = [n for n in ORDER if any(n in r["m"] for r in R)]
    out = [f"{len(R)} mixtures", "", "SI-SDR improvement (dB), mean and 95 % CI", "",
           "| speakers, noise | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for K in (2, 3, 4):
        for snr in (None, 20):
            S = [r for r in R if r["K"] == K and r["snr"] == snr]
            if S:
                out.append(f"| {K}, {'none' if snr is None else f'{snr} dB'} | "
                           + " | ".join(ci([val(r, n, 'sisdr') for r in S], rng) for n in names) + " |")
    out += ["", "By room (SI-SDR improvement, all K and noise)", "", "| room | n | " + " | ".join(names) + " |",
            "|---|---|" + "---|" * len(names)]
    for key in sorted({(r["ds"], str(r["rt"])) for r in R}):
        S = [r for r in R if (r["ds"], str(r["rt"])) == key]
        out.append(f"| {key[0]} {key[1]} | {len(S)} | "
                   + " | ".join(f"{np.nanmean([val(r, n, 'sisdr') for r in S]):.1f}" for n in names) + " |")
    out += ["", "Median run time (s per 12 s clip, 1 thread)", "", "| K | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for K in (2, 3, 4):
        S = [r for r in R if r["K"] == K]
        if S:
            out.append(f"| {K} | " + " | ".join(
                f"{np.median([r['t'][n] for r in S if n in r['t']]):.2f}" if any(n in r["t"] for r in S) else "n/a"
                for n in names) + " |")
    return "\n".join(out)


def compare(R, ref):
    """largest differences of every score between this run and a reference run, on the keys they share"""
    refs = {tuple(r["key"]): r for r in ref}
    rows, hashes = {}, [0, 0]
    for r in R:
        o = refs.get(tuple(r["key"]))
        if o is None:
            continue
        if "mix_sha256" in r and "mix_sha256" in o:
            hashes[0] += r["mix_sha256"] == o["mix_sha256"]
            hashes[1] += 1
        for n, m in r["m"].items():
            for k, v in m.items():
                ov = o["m"].get(n, {}).get(k)
                if ov is not None and k in ("sisdr", "sdr", "sir", "stoi"):
                    rows.setdefault((n, k), []).append(abs(v - ov))
    out = [f"{sum(1 for r in R if tuple(r['key']) in refs)} mixtures in common with the reference"]
    if hashes[1]:
        out.append(f"identical mixture hashes: {hashes[0]} of {hashes[1]}")
    out += ["", "| method | metric | n | max abs difference | mean abs difference |", "|---|---|---|---|---|"]
    for (n, k), d in sorted(rows.items()):
        out.append(f"| {n} | {k} | {len(d)} | {max(d):.3g} | {np.mean(d):.3g} |")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--reference", help="another jsonl; print how far the scores are from it instead of the tables")
    a = ap.parse_args(argv)
    R = load(a.results)
    print(compare(R, load(a.reference)) if a.reference else tables(R))


if __name__ == "__main__":
    main()
