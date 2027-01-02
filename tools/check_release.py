"""Check that the versions agree before a release, and print the release notes.

    python tools/check_release.py              # the versions agree (a .devN version is allowed)
    python tools/check_release.py --tag v0.2.0 # ... and are exactly 0.2.0, ready to publish
    python tools/check_release.py --notes      # the CHANGELOG section of the current version
    python tools/check_release.py --print-version

The versions are in pyproject.toml, src/ivacore/__init__.py, rust/Cargo.toml (the Rust crates,
without the .devN part) and the first heading of CHANGELOG.md.
"""
import argparse
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def read(path, pattern):
    m = re.search(pattern, (ROOT / path).read_text(encoding="utf-8"), re.MULTILINE)
    if not m:
        sys.exit(f"{path}: no version found")
    return m.group(1)


def changelog():
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    m = re.search(r"^## (\S+)([^\n]*)\n(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL)
    if not m:
        sys.exit("CHANGELOG.md: no version heading")
    return m.group(1), m.group(2).strip(), m.group(3).strip()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tag", help="the release tag, vX.Y.Z")
    p.add_argument("--notes", action="store_true")
    p.add_argument("--print-version", action="store_true", help="print the version in pyproject.toml")
    a = p.parse_args()
    py = read("pyproject.toml", r'^version = "([^"]+)"')
    init = read("src/ivacore/__init__.py", r'^__version__ = "([^"]+)"')
    rust = read("rust/Cargo.toml", r'^version = "([^"]+)"')
    log, when, notes = changelog()
    if a.notes:
        print(notes)
        return
    if a.print_version:
        print(py)
        return
    problems = []
    if init != py:
        problems.append(f"src/ivacore/__init__.py has {init}, pyproject.toml {py}")
    if rust != re.sub(r"\.dev\d+$", "", py):
        problems.append(f"rust/Cargo.toml has {rust}, pyproject.toml {py}")
    if log != py:
        problems.append(f"CHANGELOG.md starts with {log}, pyproject.toml has {py}")
    if a.tag:
        if a.tag != f"v{py}":
            problems.append(f"tag {a.tag} does not match version {py}")
        if ".dev" in py:
            problems.append(f"{py} is a development version")
        if "unreleased" in when:
            problems.append("CHANGELOG.md still says unreleased")
    if problems:
        sys.exit("\n".join(problems))
    print(f"versions agree: {py}")


if __name__ == "__main__":
    main()
