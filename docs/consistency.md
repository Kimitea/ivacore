# ⚖️ Consistency between the implementations

ivacore has a NumPy reference, a Rust core (used from Python, as a Rust library and by the
command), a Python and a Rust command line tool and a PyTorch version. They are meant to give the
same results. This table lists every comparison the tests make, the tolerance each test allows
and the largest difference measured on each platform. A test fails when a difference is above its
tolerance, so each cell is also a passed check.

| compared | what | measure | tolerance | Linux x86_64 | Linux aarch64 | macOS arm64 | Windows x86_64 |
|---|---|---|---|---|---|---|---|
| NumPy ↔ expected files | tests/golden: every case (Python command) | ‖a − b‖ / ‖b‖ | 1e-3 | 2e-5 | 2e-5 | 5e-4 | 2e-6 |
| Rust from Python ↔ expected files | tests/golden: every case (Python command) | ‖a − b‖ / ‖b‖ | 1e-3 | 1e-4 | 1e-4 | 1e-4 | 1e-4 |
| Rust ↔ expected files | tests/golden: every case (`cargo test`, no Python) | ‖a − b‖ / ‖b‖ | 1e-3 | 1e-4 | 1e-4 | 1e-4 | 1e-4 |
| command ↔ expected files | tests/golden: every case (`cargo test`, no Python) | ‖a − b‖ / ‖b‖ | 1e-3 | 1e-4 | 1e-4 | 1e-4 | 1e-4 |
| Rust ↔ NumPy | STFT and inverse STFT (white noise, std 1) | max \|a − b\| | 1e-12 | 3e-15 | 4e-15 | 3e-15 | 3e-15 |
| Rust ↔ NumPy | projection back to microphone 0 | ‖a − b‖ / ‖b‖ | 1e-5 | 3e-6 | 3e-6 | 3e-6 | 3e-6 |
| Rust ↔ NumPy in complex128 | one ISS sweep (TVG, Laplace, band-wise) | max \|a − b\| / max \|b\| | 1e-5 | 3e-7 | 3e-7 | 3e-7 | 3e-7 |
| NumPy ↔ NumPy in complex128 | one ISS sweep (TVG, Laplace, band-wise) | max \|a − b\| / max \|b\| | 2e-4 | 5e-5 | 5e-5 | 5e-5 | 5e-5 |
| Rust ↔ NumPy | subband splitting, band-wise refinement, AuxIVA-IP (separated images) | ‖a − b‖ / ‖b‖ | 2e-4 | 1e-7 | 1e-7 | 1e-7 | 1e-7 |
| Rust ↔ NumPy | `estimate`, every method, cold and warm start (separated images) | ‖a − b‖ / ‖b‖ | 1e-3 | 3e-7 | 2e-7 | 2e-7 | 3e-7 |
| Rust ↔ NumPy | `separate`, every method, 2 to 4 channels | ‖a − b‖ / ‖b‖ | 1e-3 | 5e-5 | 2e-6 | 5e-5 | 5e-4 |
| Rust ↔ NumPy | `OnlineSeparator`, every method and mode, 2 to 4 channels | ‖a − b‖ / ‖b‖ | 1e-3 | 4e-6 | 5e-6 | 7e-4 | 7e-4 |
| Rust ↔ NumPy | more microphones than sources (`n_src`, `n_noise`) | ‖a − b‖ / ‖b‖ | 2e-2 | 5e-7 | 6e-7 | 1e-3 | 5e-7 |
| Rust ↔ NumPy | `estimate_noise` (noise floor); the same outputs kept | max of \|a − b\| / \|b\| over the elements | 1e-8 | 8e-13 | 6e-13 | 9e-13 | 2e-13 |
| Rust command ↔ Python command | output files for each group of options | max \|a − b\| / max \|b\| | 1e-6 | 0 | 0 | 0 | 0 |
| Rust command ↔ Python command | `--noise-outputs` files; `--noise-info` text identical | max \|a − b\| / max \|b\| | 1e-5 | 0 | 0 | 0 | 0 |
| PyTorch ↔ NumPy | STFT | ‖a − b‖ / ‖b‖ | 1e-12 | 3e-16 | – | – | – |
| PyTorch ↔ NumPy | `separate`, every method, 2 of 2, 3 of 3, 2 of 4 | ‖a − b‖ / ‖b‖ | 1e-2 | 2e-7 | – | – | – |
| NumPy ↔ research code | each stage and the default methods (frozen copy in tests/reference) | ‖a − b‖ / ‖b‖ | 1e-4 | 2e-7 | 2e-7 | 2e-7 | 2e-7 |
| NumPy ↔ research code | block-online processing | ‖a − b‖ / ‖b‖ | 5e-2 | 2e-7 | 2e-7 | 2e-7 | 2e-7 |
| NumPy ↔ pyroomacoustics | AuxIVA (Laplace and Gauss), 10 iterations | ‖a − b‖ / ‖b‖ | 1e-4 | 8e-8 | 8e-8 | 8e-8 | 8e-8 |
| NumPy, Rust ↔ pyroomacoustics | projection back, 2 to 4 channels | ‖a − b‖ / ‖b‖ | 1e-8 | 9e-11 | 9e-11 | 9e-11 | 9e-11 |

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

Made by `tools/consistency_table.py` from [this CI run](https://github.com/Kimitea/ivacore/actions/runs/53283656298). CI makes this table again on every push: it is
the check "consistency table" of each commit on `main` and in pull requests.
<!-- checks: 8528189d46db0124 -->

