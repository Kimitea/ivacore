#!/bin/sh
# tools/build_deb.sh [amd64|arm64]   (default: this machine)
# Build dist/ivacore_VERSION_ARCH.deb from a manylinux wheel. The Rust extension uses the stable ABI
# (abi3), so one package serves every system python3 from 3.10 on.
set -eu
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

arch=${1:-$(dpkg --print-architecture)}
case $arch in
    amd64) machine=x86_64 ;;
    arm64) machine=aarch64 ;;
    *) echo "unknown architecture: $arch (amd64 or arm64)" >&2; exit 1 ;;
esac
tools/build_wheel.sh "$machine" "$work/wheel"
root="$work/root"
site="$root/usr/lib/python3/dist-packages"
mkdir -p "$site" "$root/usr/bin" "$root/usr/share/doc/ivacore" "$root/DEBIAN" dist
python3 -m zipfile -e "$work"/wheel/*.whl "$site"
find "$site" -name '*.so' -exec chmod 755 {} +

cat > "$root/usr/bin/ivacore" <<'SCRIPT'
#!/usr/bin/python3
import sys

from ivacore.cli import main

sys.exit(main())
SCRIPT
chmod 755 "$root/usr/bin/ivacore"
cp README.md NOTICE "$root/usr/share/doc/ivacore/"
cp LICENSE "$root/usr/share/doc/ivacore/copyright"

version=$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml | sed 's/\.dev/~dev/')
# readelf, unlike objdump, also reads binaries of the other architecture
glibc=$(readelf -V "$site"/ivacore/_core*.so | grep -o 'GLIBC_[0-9.]*' | cut -d_ -f2 | sort -uV | tail -1)
cat > "$root/DEBIAN/control" <<CONTROL
Package: ivacore
Version: $version
Architecture: $arch
Maintainer: Kimitea <129931698+Kimitea@users.noreply.github.com>
Conflicts: ivacore-cli
Depends: libc6 (>= $glibc), python3 (>= 3.10), python3-numpy (>= 1:1.24), python3-soundfile
Section: sound
Priority: optional
Homepage: https://github.com/Kimitea/ivacore
Description: blind source separation by independent vector analysis
 Separates a multichannel recording of several speakers, batch or block-online.
 Provides the ivacore Python module and command.
CONTROL

dpkg-deb --root-owner-group --build "$root" "dist/ivacore_${version}_${arch}.deb"
