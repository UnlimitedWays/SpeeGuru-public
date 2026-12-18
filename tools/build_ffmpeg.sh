#!/bin/bash
# Build standalone FFmpeg tools for SpeeGuru's Apple Silicon/macOS 26 release.
# The source digest was checked against FFmpeg's signed release.
set -euo pipefail

VERSION=8.1.2
SHA256=464beb5e7bf0c311e68b45ae2f04e9cc2af88851abb4082231742a74d97b524c
ROOT="${1:-/tmp/speeguru-ffmpeg}"
case "$ROOT" in /*) ;; *) ROOT="$PWD/$ROOT" ;; esac
SOURCE_ARCHIVE="ffmpeg-$VERSION.tar.xz"
SOURCE_DIR="$ROOT/ffmpeg-$VERSION"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
    echo 'Build this release on an Apple Silicon Mac with the macOS 26 SDK.' >&2
    exit 1
fi
/usr/bin/xcrun --find clang >/dev/null
mkdir -p "$ROOT/sources" "$ROOT/bin" "$ROOT/licenses" "$ROOT/evidence"
for name in "$SOURCE_ARCHIVE" "$SOURCE_ARCHIVE.asc" ffmpeg-devel.asc; do
    if [[ ! -f "$ROOT/sources/$name" ]]; then
        if [[ "$name" == ffmpeg-devel.asc ]]; then
            url="https://ffmpeg.org/$name"
        else
            url="https://ffmpeg.org/releases/$name"
        fi
        /usr/bin/curl --fail --location --proto '=https' --tlsv1.2 --retry 3 \
            "$url" --output "$ROOT/sources/$name.part"
        mv "$ROOT/sources/$name.part" "$ROOT/sources/$name"
    fi
done
actual="$(/usr/bin/shasum -a 256 "$ROOT/sources/$SOURCE_ARCHIVE" | /usr/bin/awk '{print $1}')"
if [[ "$actual" != "$SHA256" ]]; then
    echo "FFmpeg source checksum mismatch: $actual" >&2
    exit 1
fi
printf '%s  %s\n' "$SHA256" "$SOURCE_ARCHIVE" > "$ROOT/sources/SHA256SUMS"
# Refuse to reuse potentially modified or previously configured source.
if [[ -e "$SOURCE_DIR" ]]; then
    echo "Source directory already exists: $SOURCE_DIR" >&2
    echo 'Choose a fresh output directory, or remove that generated source directory and rerun.' >&2
    exit 1
fi
/usr/bin/tar -xJf "$ROOT/sources/$SOURCE_ARCHIVE" -C "$ROOT"
cd "$SOURCE_DIR"
BUILD_ENV=(/usr/bin/env -i PATH=/usr/bin:/bin:/usr/sbin:/sbin LC_ALL=C)
"${BUILD_ENV[@]}" ./configure \
    --prefix="$ROOT" \
    --cc=/usr/bin/clang --arch=arm64 --target-os=darwin \
    --enable-static --disable-shared \
    --disable-gpl --disable-nonfree --disable-version3 --disable-autodetect \
    --disable-network --disable-devices --disable-avdevice --disable-ffplay \
    --disable-doc --disable-debug \
    --extra-cflags=-mmacosx-version-min=26.0 \
    --extra-ldflags=-mmacosx-version-min=26.0 \
    > "$ROOT/evidence/configure.log" 2>&1
"${BUILD_ENV[@]}" /usr/bin/make -j"${SPEEGURU_BUILD_JOBS:-8}" \
    > "$ROOT/evidence/build.log" 2>&1
"${BUILD_ENV[@]}" /usr/bin/make install-progs \
    > "$ROOT/evidence/install.log" 2>&1
cp COPYING.LGPLv2.1 LICENSE.md "$ROOT/licenses/"
cp ffbuild/config.mak config.h "$ROOT/evidence/"
mkdir -p "$ROOT/sources/tools"
if [[ "$SCRIPT_DIR/build_ffmpeg.sh" != "$ROOT/sources/tools/build_ffmpeg.sh" ]]; then
    cp "$SCRIPT_DIR/build_ffmpeg.sh" "$ROOT/sources/tools/"
fi

for tool in ffmpeg ffprobe; do
    /usr/bin/file "$ROOT/bin/$tool" > "$ROOT/evidence/$tool.file.txt"
    /usr/bin/otool -L "$ROOT/bin/$tool" > "$ROOT/evidence/$tool.otool.txt"
    /usr/bin/otool -l "$ROOT/bin/$tool" > "$ROOT/evidence/$tool.load-commands.txt"
    "$ROOT/bin/$tool" -version > "$ROOT/evidence/$tool.version.txt"
    while IFS= read -r dependency; do
        case "$dependency" in
            /usr/lib/*|/System/Library/*) ;;
            *) echo "Non-system dependency in $tool: $dependency" >&2; exit 1 ;;
        esac
    done < <(/usr/bin/awk 'NR > 1 {print $1}' "$ROOT/evidence/$tool.otool.txt")
done
"$ROOT/bin/ffmpeg" -hide_banner -protocols > "$ROOT/evidence/protocols.txt" 2>&1
"$ROOT/bin/ffmpeg" -hide_banner -decoders > "$ROOT/evidence/decoders.txt" 2>&1
"$ROOT/bin/ffmpeg" -hide_banner -L > "$ROOT/evidence/license.txt" 2>&1
echo "Portable FFmpeg $VERSION: $ROOT/bin"
echo "Ship matching source, build script and licenses from $ROOT/sources and $ROOT/licenses."
