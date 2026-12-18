# SpeeGuru

A menu bar app that turns speech into text on your Mac. Transcription runs
locally: your audio stays on the Mac unless you turn on a cloud provider
yourself, with your own key.

Needs an Apple Silicon Mac with macOS 26.

## What it does

- **Dictation:** hold Right Command, speak, release. The text goes into the app
  you are using.
- **Call recording:** Option-Command-R records your microphone and the Mac's
  sound as two tracks, shows live text, then writes a transcript that says who
  spoke.
- **WhatsApp voice notes:** Option-Command-V lists your voice notes and
  transcribes the one you pick.
- **Files and events:** transcribes audio and video files, folders, and long
  recordings with many speakers, including YouTube links.
- **Clean-up and summaries:** removes fillers, follows your own vocabulary, and
  can summarise calls with an optional local model.
- **Speed reader:** Control-Option-R shows the selected text one word at a time.

It handles English, Romanian and other European languages.

## Build and run

There is no ready-made download. You need the Xcode Command Line Tools with the
macOS 26 SDK, and [uv](https://docs.astral.sh/uv/). From this folder:

```sh
# 1. Language detection model (about 100 MB)
mkdir -p models
BASE=https://huggingface.co/csukuangfj/sherpa-onnx-whisper-tiny/resolve/65176e2deb88badc814a94058666cadccc29b61c
curl -fL "$BASE/tiny-encoder.int8.onnx" -o models/tiny-encoder.int8.onnx
curl -fL "$BASE/tiny-decoder.int8.onnx" -o models/tiny-decoder.int8.onnx

# 2. Python runtime
uv python install 3.12.13 --install-dir /tmp/speeguru-python
RUNTIME=/tmp/speeguru-python/cpython-3.12.13-macos-aarch64-none
uv pip install --python "$RUNTIME/bin/python3.12" \
  --target "$RUNTIME/lib/python3.12/site-packages" \
  --require-hashes --only-binary :all: -r distribution/requirements-runtime.lock

# 3. FFmpeg, built from source
./tools/build_ffmpeg.sh /tmp/speeguru-media

# 4. Optional, once per Mac: a local signing identity, so macOS keeps the
#    app's permissions when you rebuild it
./tools/make_signing_identity.sh

# 5. The app
./build.sh --release --runtime "$RUNTIME" --media-bin /tmp/speeguru-media/bin
open ~/Applications/SpeeGuru.app
```

On first launch, Set Up SpeeGuru downloads the speech models and checks
permissions. Grant only what you use:

| Feature | macOS permission |
| --- | --- |
| Dictation | Microphone, Accessibility, Input Monitoring |
| Call recording | Microphone, Screen & System Audio Recording |
| WhatsApp voice notes | Full Disk Access |

Get everyone's consent before you record a call.

## Model licences

The speech models are downloaded separately and have their own licences. The
default Romanian model,
[Jackrabbit 110M](https://huggingface.co/surogate/jackrabbit-110m-ro), is
CC-BY-NC-4.0: non-commercial use only. You can switch to the multilingual
Parakeet model in Settings & Model.
