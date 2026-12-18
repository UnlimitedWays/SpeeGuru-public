#!/bin/bash
# Build atomically. --release includes the independently prepared runtime.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NAME=SpeeGuru
TESTMODE=()
RELEASE=0
RUNTIME=""
MEDIA_BIN="$HERE/bin"
APP=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --test) TESTMODE=(-D SPEEGURU_TESTMODE); shift ;;
        --release) RELEASE=1; shift ;;
        --runtime) RUNTIME="$2"; shift 2 ;;
        --media-bin) MEDIA_BIN="$2"; shift 2 ;;
        --help) echo 'build.sh [--test | --release --runtime PYTHON_ROOT --media-bin BIN_DIR] [DEST.app]'; exit 0 ;;
        --*) echo "unknown option: $1" >&2; exit 1 ;;
        *) [ -z "$APP" ] || { echo 'only one destination is allowed' >&2; exit 1; }; APP="$1"; shift ;;
    esac
done
APP="${APP:-$HOME/Applications/SpeeGuru.app}"
case "$APP" in */*.app) ;; *) echo 'destination must be a path ending in .app' >&2; exit 1 ;; esac
if [ -L "$APP" ] || { [ -e "$APP" ] && [ ! -d "$APP/Contents" ]; }; then
    echo 'refusing to replace a symlink or a non-bundle destination' >&2; exit 1
fi
for tool in ffmpeg ffprobe; do
    [ -x "$MEDIA_BIN/$tool" ] || {
        echo "missing $tool: pass --media-bin with both media helpers; see README.md" >&2
        exit 1
    }
done
(cd "$HERE" && shasum -a 256 -c distribution/language-id-SHA256SUMS)
if [ "$RELEASE" = 1 ]; then
    [ "${#TESTMODE[@]}" = 0 ] || { echo 'release cannot include the test channel' >&2; exit 1; }
    [ -x "$RUNTIME/bin/python3.12" ] || { echo '--runtime must contain a standalone bin/python3.12' >&2; exit 1; }
fi
PARENT="$(dirname "$APP")"
mkdir -p "$PARENT"
PARENT="$(cd "$PARENT" && pwd)"
APP="$PARENT/$(basename "$APP")"
STAGE="$(mktemp -d "$PARENT/.speeguru-build.XXXXXX")"
BUNDLE="$STAGE/$NAME.app"
BACKUP="$STAGE/previous.app"
cleanup() {
    if [ -d "$BACKUP" ] && [ ! -e "$APP" ]; then mv "$BACKUP" "$APP"; fi
    rm -rf "$STAGE"
}
trap cleanup EXIT
mkdir -p "$BUNDLE/Contents/MacOS" "$BUNDLE/Contents/Resources/backend/bin" "$BUNDLE/Contents/Resources/backend/models"
MINIMUM=13.0
[ "$RELEASE" != 1 ] || MINIMUM=26.0
BUILDTYPE=development
[ "$RELEASE" != 1 ] || BUILDTYPE=release
[ "${#TESTMODE[@]}" = 0 ] || BUILDTYPE=test
REVISION="$(git -C "$HERE" describe --always --dirty 2>/dev/null || echo source)"
cat > "$BUNDLE/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>$NAME</string>
<key>CFBundleDisplayName</key><string>$NAME</string>
<key>CFBundleIdentifier</key><string>local.speeguru.app</string>
<key>CFBundleVersion</key><string>1.1.0</string>
<key>CFBundleShortVersionString</key><string>1.1</string>
<key>SpeeGuruBuildType</key><string>$BUILDTYPE</string>
<key>SpeeGuruSourceRevision</key><string>$REVISION</string>
<key>SpeeGuruSourceRepository</key><string>https://github.com/UnlimitedWays/SpeeGuru-public</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleExecutable</key><string>SpeeGuru</string>
<key>LSMinimumSystemVersion</key><string>$MINIMUM</string>
<key>LSUIElement</key><true/>
<key>NSHighResolutionCapable</key><true/>
<key>NSMicrophoneUsageDescription</key><string>Record speech only while you dictate or record a call.</string>
<key>NSSpeechRecognitionUsageDescription</key><string>Transcribe speech with Apple's on-device model.</string>
<key>NSInputMonitoringUsageDescription</key><string>Detect Right Command to start and stop push-to-talk dictation.</string>
</dict></plist>
PLIST
swiftc -O ${TESTMODE[@]+"${TESTMODE[@]}"} -target "arm64-apple-macos$MINIMUM" \
    -module-cache-path "${SWIFT_MODULECACHE_PATH:-$STAGE/modules}" \
    -framework AppKit -framework ApplicationServices -framework AVFoundation \
    -framework Carbon -framework Speech -framework ScreenCaptureKit \
    -framework CoreMedia -framework CoreGraphics \
    -o "$BUNDLE/Contents/MacOS/SpeeGuru" \
    "$HERE/src/main.swift" "$HERE/src/dictation.swift" "$HERE/src/recording_hud.swift" \
    "$HERE/src/focus.swift" "$HERE/src/testchannel.swift" "$HERE/src/shortcuts.swift" \
    "$HERE/src/call_recorder.swift" "$HERE/src/setup.swift" \
    "$HERE/src/window_screenshot.swift" \
    "$HERE/src/live_transcript.swift" "$HERE/src/speed_reader_engine.swift" \
    "$HERE/src/speed_reader.swift" "$HERE/src/event_model.swift" "$HERE/src/event_window.swift"
BACKEND="$BUNDLE/Contents/Resources/backend"
cp "$HERE/wa_voice.py" "$HERE/cloud_stt.py" "$HERE/nemo_mlx.py" "$HERE/echo_cancel.py" "$HERE/live_stt.py" "$HERE/tidy.py" "$HERE/speakers.py" "$BACKEND/"
# Transcribe Event: diarisation (transcribe_local.py is copied unmodified), naming, YouTube.
# speakers.py splits call tracks into voices with the same two diarisation files.
cp "$HERE/transcribe_meeting.py" "$HERE/transcribe_local.py" "$HERE/diarise_event.py" "$HERE/events.py" "$HERE/naming.py" "$HERE/programme.py" "$HERE/youtube.py" "$BACKEND/"
cp "$MEDIA_BIN/ffmpeg" "$MEDIA_BIN/ffprobe" "$BACKEND/bin/"
for model in tiny-encoder.int8.onnx tiny-decoder.int8.onnx; do
    cp "$HERE/models/$model" "$BACKEND/models/"
done
if swiftc -O -parse-as-library -target arm64-apple-macos26.0 \
    -module-cache-path "${SWIFT_MODULECACHE_PATH:-$STAGE/modules}" \
    -o "$BACKEND/bin/apple-stt" "$HERE/src/apple_stt.swift"; then
    echo 'built: bundled apple-stt'
else
    echo 'Apple file helper compilation failed; keeping the existing app' >&2
    exit 1
fi
if [ "$RELEASE" = 1 ]; then
    cp -R "$RUNTIME" "$BUNDLE/Contents/Resources/python"
    cp -R "$HERE/distribution/licenses" "$BUNDLE/Contents/Resources/Third-party-notices"
    (cd "$HERE" && shasum -a 256 src/*.swift wa_voice.py cloud_stt.py nemo_mlx.py echo_cancel.py live_stt.py tidy.py speakers.py transcribe_meeting.py transcribe_local.py diarise_event.py events.py naming.py programme.py youtube.py build.sh distribution/requirements-runtime.lock) > "$BUNDLE/Contents/Resources/SOURCE-SHA256SUMS"
    cp "$HERE/distribution/requirements-runtime.lock" "$BUNDLE/Contents/Resources/"
    python3 "$HERE/tools/sign_bundle.py" "$BUNDLE"
else
    codesign --force --deep --sign "$(python3 "$HERE/tools/signing_identity.py")" \
        --identifier local.speeguru.app "$BUNDLE"
fi
python3 "$HERE/tools/check_bundle.py" "$BUNDLE"
plutil -lint "$BUNDLE/Contents/Info.plist"
codesign --verify --deep --strict "$BUNDLE"
[ ! -e "$APP" ] || mv "$APP" "$BACKUP"
mv "$BUNDLE" "$APP"
echo "signed: $(python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); from signing_identity import describe; print(describe(sys.argv[2]))' "$HERE/tools" "$APP")"
echo "built: $APP"
