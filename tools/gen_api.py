"""Write docs/api.md, the reference of the public Python API, from the signatures and docstrings.

    python tools/gen_api.py            # rewrite docs/api.md
    python tools/gen_api.py --check    # fail if docs/api.md is out of date (CI)

Needs the package installed (with the Rust core or without; the signatures are the same) and
PyTorch for the ivacore.torch section.
"""
import argparse
import inspect
import pathlib
import sys

import ivacore
import ivacore.torch

PAGE = pathlib.Path(__file__).resolve().parents[1] / "docs" / "api.md"
INTRO = """# 🔤 Python API reference

Every public name of `ivacore` and `ivacore.torch`, with its signature and its docstring. Shapes
are written `(samples, channels)` for waveforms and `(freqs, channels, frames)` for STFT arrays;
the guide with examples is [usage.md](usage.md). This page is made by `tools/gen_api.py` (CI
checks that it is up to date).
"""


def doc(obj):
    text = inspect.getdoc(obj) or ""
    return text.strip()


def signature(obj, drop_self=False):
    sig = inspect.signature(obj)
    if drop_self:
        sig = sig.replace(parameters=list(sig.parameters.values())[1:])
    return str(sig.replace(return_annotation=inspect.Signature.empty))


def entry(module, name):
    obj = getattr(module, name)
    full = f"{module.__name__}.{name}"
    if inspect.isclass(obj):
        lines = [f"### `{full}{signature(obj)}`", "", doc(obj)]
        for attr in sorted(vars(obj)):
            member = inspect.getattr_static(obj, attr)
            if attr.startswith("_") or attr in getattr(obj, "_fields", ()):
                continue
            if isinstance(member, property):
                lines += ["", f"- `{attr}` (property): {doc(member)}"]
            elif isinstance(member, (classmethod, staticmethod)):
                kind, bound = type(member).__name__, getattr(obj, attr)
                lines += ["", f"- `{attr}{signature(bound)}` ({kind}): {doc(bound)}"]
            elif inspect.isfunction(member):
                lines += ["", f"- `{attr}{signature(member, drop_self=True)}`: {doc(member)}"]
        return "\n".join(lines).rstrip()
    if callable(obj):
        return f"### `{full}{signature(obj)}`\n\n{doc(obj)}".rstrip()
    return f"### `{full}`\n\n`{obj!r}`"


def render():
    parts = [INTRO]
    for module in (ivacore, ivacore.torch):
        parts.append(f"## `{module.__name__}`\n\n{doc(module)}")
        parts += [entry(module, name) for name in sorted(module.__all__, key=str.lower)]
    return "\n\n".join(p.rstrip() for p in parts) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check", action="store_true")
    text = render()
    if p.parse_args().check:
        if PAGE.read_text(encoding="utf-8") != text:
            sys.exit(f"{PAGE} is out of date: run python tools/gen_api.py")
        return
    PAGE.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
