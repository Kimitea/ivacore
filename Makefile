# `make help` lists the targets. uv and a Rust toolchain are needed (docs/build.md).
PYTHON ?= 3.12
VENV_PY = .venv/bin/python

.PHONY: help dev test lint dist deb cli clean

help:
	@echo "make dev    - .venv with the library (editable) and the test tools"
	@echo "make test   - run the tests (about 15 minutes)"
	@echo "make lint   - ruff, rustfmt, clippy and the Rust tests"
	@echo "make dist   - manylinux wheels (x86_64, aarch64) and source distribution in dist/"
	@echo "make deb    - Debian packages (amd64, arm64) in dist/"
	@echo "make cli    - standalone static command (no Python): .tar.gz and .deb for x86_64 and aarch64 in dist/"
	@echo "make clean  - remove build results"

$(VENV_PY):
	uv venv --python $(PYTHON)

dev: $(VENV_PY)
	uv pip install -e ".[io,test]" ruff

test: dev
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(VENV_PY) -m pytest -q

lint: dev
	.venv/bin/ruff check .
	cd rust && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test -p ivacore-core

dist:
	uv build --sdist --out-dir dist
	tools/build_wheel.sh x86_64 dist
	tools/build_wheel.sh aarch64 dist
	uvx twine check --strict dist/*.whl dist/*.tar.gz

deb:
	tools/build_deb.sh amd64
	tools/build_deb.sh arm64

cli:
	tools/build_cli.sh

clean:
	rm -rf dist build rust/target
