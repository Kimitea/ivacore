#!/bin/sh
# tools/build_wheel.sh x86_64|aarch64 OUTDIR
# manylinux2014 (glibc 2.17) wheel for either machine type, cross-compiled with zig; no Docker needed.
set -eu
arch=$1
out=$2
cd "$(dirname "$0")/.."
target="$arch-unknown-linux-gnu"
if command -v rustup >/dev/null; then
    (cd rust && rustup target add "$target")
fi
uvx --from 'maturin[zig]>=1.7,<2' maturin build --release --target "$target" --zig \
    --compatibility manylinux2014 --out "$out"
