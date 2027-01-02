# 🛠️ Building and packaging

A Rust toolchain (1.87 or later) is needed. The `make` targets also use [uv](https://docs.astral.sh/uv/).

| command | result |
|---|---|
| `make dev` | virtual environment in `.venv` with the library (editable) and the test tools |
| `make test` / `make lint` | tests (about 15 minutes) / ruff, rustfmt, clippy and Rust tests |
| `make dist` | manylinux wheels for x86_64 and aarch64, and the source distribution, in `dist/` |
| `make deb` | Debian packages for amd64 and arm64 in `dist/` |
| `make cli` | the standalone command: a static binary as `.tar.gz` and `.deb` for x86_64 and aarch64, in `dist/` |
| `make clean` | remove build results |

## 🐍 pip
```sh
pip install ".[io]"                      # from a clone
pip install dist/ivacore-*.whl           # a wheel made by `make dist`
```
To install only the command line tool in its own environment: `uv tool install ".[io]"` or
`pipx install ".[io]"`.

## 🛞 Wheels
`make dist` cross-compiles with [zig](https://ziglang.org), fetched automatically, so either machine
type can build both and no Docker is needed. The wheels are `manylinux2014` (glibc 2.17 or later) and
use Python's stable ABI, so one wheel per machine type covers Python 3.10 and later. They are in the
form PyPI accepts; nothing has been uploaded. Wheels for macOS and Windows are built by the release
workflow (below); musl-based Linux has none.

## 🐧 Debian / Ubuntu package
```sh
make deb
sudo apt install ./dist/ivacore_*_$(dpkg --print-architecture).deb    # also installs python3-numpy and python3-soundfile
ivacore mix.wav out
```
The package installs the library for the system `python3` (3.10 or later, NumPy 1.24 or later) and
the `ivacore` command. It does not pull in PyTorch.

## ⚡ Standalone command (no Python, no libraries)
`make cli` builds the `ivacore` command as a single static binary (musl, cross-compiled with zig, so no
Docker and no C library is needed on either machine type). It takes the same options as the Python
command and gives the same output (checked bit for bit on aarch64 and to 2e-17 on x86_64 under
emulation); it reads WAV files only (16, 24 or 32-bit integer, or 32-bit float) and writes 32-bit float
WAV files, and always uses the Rust implementation.
```sh
tar xzf dist/ivacore-*-$(uname -m)-linux.tar.gz && ./ivacore-*/ivacore mix.wav out      # unpack and run
sudo apt install ./dist/ivacore-cli_*_$(dpkg --print-architecture).deb                 # no dependencies
sh install.sh --from dist                                                              # to ~/.local/bin, checks SHA256SUMS
```
The package `ivacore-cli` conflicts with the Python package `ivacore` because both provide `/usr/bin/ivacore`.
Nothing has been uploaded: `install.sh` without `--from` downloads from the GitHub release page and works only
once a release with these files exists.

## 🚀 Releasing
`.github/workflows/release.yml` builds and tests everything a release publishes: wheels for Linux
(x86_64, aarch64; manylinux2014), macOS (universal2) and Windows (x86_64), the source
distribution, the static command with `install.sh`, and a `cargo publish --dry-run` of
`ivacore-core`. Each wheel is installed on its own (no package index) with Python 3.10 and 3.13
and checked by `tools/smoke_test.py`. Run by hand (Actions > release > Run workflow) it stops
there and publishes nothing.

A release is a pull request that sets the version: merging it publishes. The workflow then sees a
push to `main` whose `pyproject.toml` has a final version (no `.devN`) without a tag, and uploads to
PyPI, then to crates.io, and makes the GitHub release with the command files and the CHANGELOG
section as notes; the release also creates the tag `vX.Y.Z` on the merged commit. The release pull
request runs the same workflow as a dry run first. What it changes:

1. The version without `.devN` in `pyproject.toml`, `src/ivacore/__init__.py` and `rust/Cargo.toml`,
   and the date in place of "(unreleased)" in CHANGELOG.md; `python tools/check_release.py --tag
   vX.Y.Z` must pass.
2. The README's install lines, where they still say that nothing is released.

After the release, a pull request that sets the next `.dev0` version starts the next cycle.

Once, before the first release:
- PyPI: add a trusted publisher for the project `ivacore` (owner `Kimitea`, repository `ivacore`,
  workflow `release.yml`, environment `pypi`). No token is stored.
- crates.io: make an API token with the publish scope and store it as the repository secret
  `CARGO_REGISTRY_TOKEN` (used in the environment `crates-io`).
- Optional: in Settings > Environments > `pypi`, add yourself as a required reviewer. The upload
  then waits for your approval in the run, even when someone else merged the release pull request.

