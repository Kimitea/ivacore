"""Change the provisional project name everywhere: python tools/rename.py NEWNAME
Run it on a clean working tree, then rebuild and run the tests."""
import pathlib
import re
import subprocess
import sys

OLD = "ivacore"


def main(new):
    if not re.fullmatch(r"[a-z][a-z0-9]*", new):
        sys.exit("the name must be lower-case letters and digits, starting with a letter")
    root = pathlib.Path(__file__).resolve().parents[1]
    files = subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True,
                           check=True).stdout.split()
    forms = ((OLD, new), (OLD.upper(), new.upper()), (OLD.capitalize(), new.capitalize()))
    for name in files:
        if name.startswith("tests/reference/") or name == "tools/rename.py":
            continue
        path = root / name
        if path.suffix in (".png", ".mp3"):
            continue
        text = path.read_text(encoding="utf-8")
        for a, b in forms:
            text = text.replace(a, b)
        path.write_text(text, encoding="utf-8")
    for old_dir in ("rust/ivacore-core", "rust/ivacore-py", "src/ivacore"):
        (root / old_dir).rename(root / old_dir.replace(OLD, new))
    for stale in (root / "src" / new).glob("_core*"):
        stale.unlink()
    this = pathlib.Path(__file__)
    this.write_text(this.read_text().replace(f'OLD = "{OLD}"', f'OLD = "{new}"')
                    .replace('"rust/ivacore-core", "rust/ivacore-py", "src/ivacore"',
                             f'"rust/{new}-core", "rust/{new}-py", "src/{new}"'))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
