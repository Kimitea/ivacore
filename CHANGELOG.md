# Changelog

Versions follow `MAJOR.MINOR.PATCH` (`.devN` while there is no PyPI release). Before 1.0 a change of
the command line's behaviour raises the MINOR number.

## 0.2.0 (2027-01-03)

First release on PyPI (wheels for Linux, macOS and Windows), crates.io (`ivacore-core`) and GitHub
(the static command for Linux).

**Breaking (command line only):** `ivacore` now counts the sources by default. It separates into
`min(channels, 6)` outputs and writes only those that look like sources (weak outputs, copies of a
stronger output and steady noise are dropped), so **the number of files depends on the recording**
and can be fewer than the number of channels. For the old behaviour (one file per channel) use
`--no-drop-weak`. `--sources N`, `--noise-outputs N` and `--online` switch the counting off
automatically; `--drop-weak` together with one of them is an error. The library defaults are
unchanged: `ivacore.separate(x, fs)` is still standard IVA with one output per microphone.

Added
- `drop_weak=True` in `separate` / `estimate`, `ivacore.source_outputs`, `ivacore.drop_weak_outputs`:
  separate into more outputs than sources and keep those that look like sources. The count was right
  in about 70% of the cases in simulated and measured rooms with 3 to 8 microphones and 1 to 5
  talkers; the separation quality hardly depends on the count. Rust: `separate_counting`,
  `source_outputs`, `drop_weak_outputs`.
- `ivacore.estimate_noise` (noise floor and SNR of a recording, steady tones), `n_noise` /
  `--noise-outputs` (drop strong point-noise outputs), `--noise-info`.
- Usage guide: which of standard IVA, `n_src`, `drop_weak` and `n_noise` to use (docs/usage.md).
- Logo and favicon (docs/assets). The README links the listening page on GitHub Pages.
- Consistency table (docs/consistency.md): every comparison between the NumPy, Rust, command line
  and PyTorch versions, with its tolerance and the largest difference measured on each CI
  platform. CI makes it again on every push.
- Shared test files (tests/golden): a recording and its expected outputs, which the Python tests,
  `cargo test` (without Python) and the command must reproduce.
- Documentation index (docs/README.md).
- Python API reference (docs/api.md), made from the docstrings; CI checks it is up to date.
- Release workflow: wheels for Linux, macOS and Windows, the source distribution, the static command
  and `ivacore-core` for crates.io, each tested before anything is published (docs/build.md).
- `ivacore-core` has the metadata and documentation crates.io and docs.rs need.

Changed
- CI now builds the command on every platform and compares it with the Python command; before,
  that comparison was skipped in CI. The README states the tested platforms as CI runs them.

## 0.1.0.dev0
First release: batch and block-online IVA/ISS methods, Rust core and NumPy reference, PyTorch version,
command line tool.
