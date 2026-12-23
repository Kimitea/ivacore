#!/bin/sh
# tools/build_cli.sh [x86_64|aarch64|all]   (default: all)
# The standalone command: one static binary (musl, no Python, no libraries). Cross-compiled with zig,
# so either machine type can build both. Writes to dist/:
#   ivacore-VERSION-ARCH-linux.tar.gz    unpack and run
#   ivacore-cli_VERSION_DEBARCH.deb      no dependencies; conflicts with the Python package `ivacore`
#   SHA256SUMS                           checked by install.sh
set -eu
cd "$(dirname "$0")/.."
version=$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml)
debversion=$(echo "$version" | sed 's/\.dev/~dev/')
case ${1:-all} in
    all) archs="x86_64 aarch64" ;;
    x86_64|aarch64) archs=$1 ;;
    *) echo "usage: $0 [x86_64|aarch64|all]" >&2; exit 1 ;;
esac
mkdir -p dist
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

for arch in $archs; do
    target="$arch-unknown-linux-musl"
    case $arch in x86_64) debarch=amd64 ;; aarch64) debarch=arm64 ;; esac
    if command -v rustup >/dev/null; then rustup target add "$target"; fi
    (cd rust && IVACORE_VERSION=$version uvx --from cargo-zigbuild --with ziglang \
        cargo-zigbuild build --release --locked -p ivacore-cli --target "$target")
    bin=rust/target/$target/release/ivacore

    name=ivacore-$version-$arch-linux
    mkdir -p "$work/$name"
    cp "$bin" README.md LICENSE NOTICE "$work/$name/"
    tar -C "$work" --owner=0 --group=0 -czf "dist/$name.tar.gz" "$name"

    root="$work/deb-$arch"
    mkdir -p "$root/usr/bin" "$root/usr/share/doc/ivacore-cli" "$root/DEBIAN"
    install -m 755 "$bin" "$root/usr/bin/ivacore"
    cp README.md NOTICE "$root/usr/share/doc/ivacore-cli/"
    cp LICENSE "$root/usr/share/doc/ivacore-cli/copyright"
    cat > "$root/DEBIAN/control" <<CONTROL
Package: ivacore-cli
Version: $debversion
Architecture: $debarch
Maintainer: Kimitea <129931698+Kimitea@users.noreply.github.com>
Conflicts: ivacore
Replaces: ivacore
Section: sound
Priority: optional
Homepage: https://github.com/Kimitea/ivacore
Description: blind source separation by independent vector analysis (standalone command)
 Separates a multichannel WAV recording of several speakers, batch or block-online.
 A single static program: needs neither Python nor any library. Provides the ivacore command.
CONTROL
    dpkg-deb --root-owner-group --build "$root" "dist/ivacore-cli_${debversion}_${debarch}.deb"
done
(cd dist && sha256sum ivacore-"$version"-*-linux.tar.gz ivacore-cli_*.deb > SHA256SUMS)
