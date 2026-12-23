#!/bin/sh
# Install the ivacore command (a static binary: no Python, no libraries).
#   curl -fsSL https://github.com/Kimitea/ivacore/releases/latest/download/install.sh | sh
#   sh install.sh [--prefix DIR] [--version X.Y.Z] [--from DIR]
# Installs DIR/bin/ivacore (default prefix: ~/.local). --from DIR takes the .tar.gz and SHA256SUMS
# from a directory (for example dist/ after `make cli`) instead of downloading them.
set -eu
repo=https://github.com/Kimitea/ivacore
prefix=$HOME/.local
version=
from=
while [ $# -gt 0 ]; do
    case $1 in
        --prefix) prefix=$2; shift 2 ;;
        --version) version=$2; shift 2 ;;
        --from) from=$2; shift 2 ;;
        -h|--help) sed -n '2,6p' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
[ "$(uname -s)" = Linux ] || { echo "ivacore: only Linux builds exist so far" >&2; exit 1; }
case $(uname -m) in
    x86_64|amd64) arch=x86_64 ;;
    aarch64|arm64) arch=aarch64 ;;
    *) echo "ivacore: unsupported machine type $(uname -m)" >&2; exit 1 ;;
esac
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

if [ -n "$from" ]; then
    archive=
    for f in "$from"/ivacore-*-"$arch"-linux.tar.gz; do [ -f "$f" ] && archive=$f; done
    [ -n "$archive" ] || { echo "ivacore: no $arch archive in $from" >&2; exit 1; }
    sums=$from/SHA256SUMS
else
    if [ -n "$version" ]; then base=$repo/releases/download/v$version; else base=$repo/releases/latest/download; fi
    fetch() { if command -v curl >/dev/null; then curl -fsSL "$1" -o "$2"; else wget -qO "$2" "$1"; fi; }
    fetch "$base/SHA256SUMS" "$work/SHA256SUMS"
    file=$(grep -o "ivacore-[^ ]*-$arch-linux.tar.gz" "$work/SHA256SUMS" | head -n 1)
    [ -n "$file" ] || { echo "ivacore: no $arch build in this release" >&2; exit 1; }
    fetch "$base/$file" "$work/$file"
    archive=$work/$file
    sums=$work/SHA256SUMS
fi

file=$(basename "$archive")
want=$(grep " $file\$" "$sums" | cut -d' ' -f1)
have=$(sha256sum "$archive" | cut -d' ' -f1)
if [ -z "$want" ] || [ "$want" != "$have" ]; then echo "ivacore: checksum mismatch for $file" >&2; exit 1; fi
tar -xzf "$archive" -C "$work"
mkdir -p "$prefix/bin"
install -m 755 "$work"/ivacore-*/ivacore "$prefix/bin/ivacore"
echo "installed $prefix/bin/ivacore ($("$prefix/bin/ivacore" --version))"
case :$PATH: in
    *:"$prefix/bin":*) ;;
    *)
        echo
        echo "$prefix/bin is not in your PATH, so 'ivacore' will not be found yet."
        echo "Add it (for example to ~/.bashrc or ~/.zshrc) and open a new shell:"
        echo "    export PATH=\"$prefix/bin:\$PATH\""
        echo "(this script does not edit your shell settings)"
        ;;
esac
