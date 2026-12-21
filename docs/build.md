# Building and packaging

A Rust toolchain (1.87 or later) is needed. The `make` targets also use [uv](https://docs.astral.sh/uv/).

| command | result |
|---|---|
| `make dev` | virtual environment in `.venv` with the library (editable) and the test tools |
| `make test` / `make lint` | tests (about 15 minutes) / ruff, rustfmt, clippy and Rust tests |
| `make dist` | wheel and source distribution in `dist/` |
| `make deb` | Debian package in `dist/` |
| `make clean` | remove build results |

## pip
```sh
pip install ".[io]"                      # from a clone
pip install dist/ivacore-*.whl           # a wheel made by `make dist`
```
To install only the command line tool in its own environment: `uv tool install ".[io]"` or
`pipx install ".[io]"`.

A wheel made this way is for the machine type it was built on. It is not a `manylinux` wheel, so it
is not suitable for PyPI as it is.

## Debian / Ubuntu package
```sh
make deb
sudo apt install ./dist/ivacore_*.deb    # also installs python3-numpy and python3-soundfile
ivacore mix.wav out
```
The package installs the library for the system `python3` (3.10 or later, NumPy 1.24 or later) and
the `ivacore` command. It does not include PyTorch support dependencies. It is built for the
architecture of the build machine.
