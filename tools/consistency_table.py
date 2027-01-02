"""Write docs/consistency.md from the error reports of the test runs.

    IVACORE_CONSISTENCY_OUT=report.tsv cargo test --release -p ivacore-core -p ivacore-cli  # in rust/
    IVACORE_CONSISTENCY_OUT=report.tsv python -m pytest
    python tools/consistency_table.py report.tsv [more reports or folders] > docs/consistency.md
    python tools/consistency_table.py --check docs/consistency.md [reports ...]

Each report holds `id<TAB>error` lines and a `#platform<TAB>name` line (tests/consistency.py). The
table shows, per check and platform, the largest error over all reports of that platform. CI does
this in its `consistency` job on every push, shows the table in the run's summary and as the
check "consistency table" of the commit, and keeps it as the `consistency-table` artifact. `--check` fails when the page no longer matches the checks in
tests/consistency.py, or when a report set leaves a check unmeasured.
"""
import argparse
import hashlib
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests")]

from consistency import CHECKS, MEASURES

PLATFORMS = ["Linux x86_64", "Linux aarch64", "macOS arm64", "Windows x86_64"]
MARK = "<!-- checks: {} -->"


def checks_hash():
    text = "\n".join(f"{k}|{c.pair}|{c.what}|{c.measure}|{c.tol!r}" for k, c in CHECKS.items())
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def read_reports(paths):
    """{platform: {id: largest error}}"""
    files = []
    for p in map(pathlib.Path, paths):
        files += sorted(p.rglob("*.tsv")) if p.is_dir() else [p]
    out = {}
    for f in files:
        lines = [line.split("\t") for line in f.read_text(encoding="utf-8").splitlines() if line]
        names = [v for k, v in lines if k == "#platform"]
        if not names:
            sys.exit(f"{f}: no #platform line (run pytest with the same IVACORE_CONSISTENCY_OUT)")
        table = out.setdefault(names[0], {})
        for k, v in lines:
            if not k.startswith("#"):
                if k not in CHECKS:
                    sys.exit(f"{f}: unknown check {k!r}")
                table[k] = max(table.get(k, 0.0), float(v))
    return out


def fmt(v):
    if v == 0:
        return "0"
    m, e = f"{v:.0e}".split("e")
    return f"{m}e{int(e)}"


def render(measured, run=None):
    platforms = [p for p in PLATFORMS if p in measured] + sorted(set(measured) - set(PLATFORMS))
    head = ["compared", "what", "measure", "tolerance", *platforms]
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for k, c in CHECKS.items():
        cells = [fmt(measured[p][k]) if k in measured[p] else "–" for p in platforms]
        measure = MEASURES[c.measure].replace("|", "\\|")
        rows.append(f"| {c.pair} | {c.what} | {measure} | {fmt(c.tol)} | "
                    + " | ".join(cells) + " |")
    source = f"[this CI run]({run})" if run else "the CI reports"
    return f"""# ⚖️ Consistency between the implementations

ivacore has a NumPy reference, a Rust core (used from Python, as a Rust library and by the
command), a Python and a Rust command line tool and a PyTorch version. They are meant to give the
same results. This table lists every comparison the tests make, the tolerance each test allows
and the largest difference measured on each platform. A test fails when a difference is above its
tolerance, so each cell is also a passed check.

{chr(10).join(rows)}

`a` is the output of the first implementation of the pair, `b` that of the second, which is the
reference; "–" means the check does not run on that platform. The figures are the largest over Python 3.10 and 3.13 (NumPy 1.24 and the newest
release); the PyTorch rows run on Linux x86_64 only.

## Shared test files
[tests/golden](../tests/golden) holds a 2-channel recording and the outputs the NumPy version
gives for it with four sets of options ([cases.txt](../tests/golden/cases.txt)). The Python
tests, `cargo test` (the Rust library and the command, without Python) and the command itself
must reproduce these files. `python tools/gen_golden.py` rewrites them when a change of the
results is intended.

## Not checked here
- CUDA: `tests/test_torch.py` has a GPU test, but CI has no GPU.
- The static musl build of the command (`make cli`): CI builds the command for each platform
  natively. [docs/build.md](build.md) gives the comparison made for the static build.

Made by `tools/consistency_table.py` from {source}. CI makes this table again on every push: it is
the check "consistency table" of each commit on `main` and in pull requests.
{MARK.format(checks_hash())}
"""


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("reports", nargs="*", help="report files or folders of them")
    p.add_argument("--run", help="link to the CI run the reports come from")
    p.add_argument("--check", metavar="PAGE", help="check PAGE (and that the reports measure every check)")
    a = p.parse_args()
    measured = read_reports(a.reports)
    if a.check:
        problems = []
        if MARK.format(checks_hash()) not in pathlib.Path(a.check).read_text(encoding="utf-8"):
            problems.append(f"{a.check} does not match tests/consistency.py: make it again "
                            "(tools/consistency_table.py)")
        if a.reports:
            seen = set().union(*measured.values()) if measured else set()
            problems += [f"not measured on any platform: {k}" for k in CHECKS if k not in seen]
        if problems:
            sys.exit("\n".join(problems))
        return
    if not measured:
        sys.exit("no reports given")
    sys.stdout.write(render(measured, a.run))


if __name__ == "__main__":
    main()
