# Building and packaging

A Rust toolchain (1.87 or later) is needed. The `make` targets also use [uv](https://docs.astral.sh/uv/).

| command | result |
|---|---|
| `make dev` | virtual environment in `.venv` with the library (editable) and the test tools |
| `make test` / `make lint` | tests (about 15 minutes) / ruff, rustfmt, clippy and Rust tests |
| `make dist` | manylinux wheels for x86_64 and aarch64, and the source distribution, in `dist/` |
| `make deb` | Debian packages for amd64 and arm64 in `dist/` |
| `make clean` | remove build results |

## pip
```sh
pip install ".[io]"                      # from a clone
pip install dist/ivacore-*.whl           # a wheel made by `make dist`
```
To install only the command line tool in its own environment: `uv tool install ".[io]"` or
`pipx install ".[io]"`.

## Wheels
`make dist` cross-compiles with [zig](https://ziglang.org), fetched automatically, so either machine
type can build both and no Docker is needed. The wheels are `manylinux2014` (glibc 2.17 or later) and
use Python's stable ABI, so one wheel per machine type covers Python 3.10 and later. They are in the
form PyPI accepts; nothing has been uploaded. Wheels for macOS, Windows and musl-based Linux are not
built here.

## Debian / Ubuntu package
```sh
make deb
sudo apt install ./dist/ivacore_*_$(dpkg --print-architecture).deb    # also installs python3-numpy and python3-soundfile
ivacore mix.wav out
```
The package installs the library for the system `python3` (3.10 or later, NumPy 1.24 or later) and
the `ivacore` command. It does not pull in PyTorch.
