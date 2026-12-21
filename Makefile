# `make help` lists the targets. uv and a Rust toolchain are needed (docs/build.md).
PYTHON ?= 3.12
VENV_PY = .venv/bin/python

.PHONY: help dev test lint dist deb clean

help:
	@echo "make dev    - .venv with the library (editable) and the test tools"
	@echo "make test   - run the tests (about 15 minutes)"
	@echo "make lint   - ruff, rustfmt, clippy and the Rust tests"
	@echo "make dist   - wheel and source distribution in dist/"
	@echo "make deb    - Debian package in dist/"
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
	uv build --out-dir dist

deb:
	tools/build_deb.sh

clean:
	rm -rf dist build rust/target
