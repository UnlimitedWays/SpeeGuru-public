"""Live call transcript: stream both call tracks through Parakeet as they record.

The recorder writes `mic.wav` and `system.wav` as before; this runs beside it,
only to put words on screen while the call is happening. Nothing here is saved.
The full transcript is still made after the call from the two files, with echo
cancellation, by `wa_voice.py call`.

Input on stdin is a stream of frames, one per piece of audio:

    1 byte   track: 0 = microphone (Me), 1 = Mac audio (Other)
    4 bytes  sample count, little-endian unsigned
    N * 4    samples, 16 kHz mono float32, little-endian

End of input ends the session: whatever is still a draft is committed and the
process exits. Output on stdout is one JSON object per line:

    {"type": "ready", "model": "Parakeet 0.6B multilingual"}
    {"type": "text", "track": "me", "final": " new settled words", "draft": " still changing"}
    {"type": "error", "message": "..."}

`final` is only what settled since the previous line, so the reader appends it.
`draft` replaces the previous draft for that track.

Both tracks share one model. Parakeet's streaming mode normally swaps the
encoder to local attention on enter and back on exit, rebuilding the attention
layers from their weights. That rebuild cannot read an encoder that has
already been quantised, so the swap is done here once, before quantising, and
both streams are opened with `keep_original_attention` so neither swaps again.
The process exits when the call ends, so the encoder is never swapped back.
"""

import json
import os
import struct
import sys
from contextlib import contextmanager

import numpy as np

SAMPLE_RATE = 16000
# Decode once this much new audio has arrived on a track. Shorter feels livelier
# but costs battery for a preview: every step re-decodes the draft region.
STEP_SECONDS = 1.5
# Encoder frames of left and right attention context (80 ms each). The right
# context is how long a word stays a draft before it settles: about 5 s.
CONTEXT_SIZE = (256, 64)
# A single frame larger than this is a broken writer, not audio.
MAX_FRAME_SAMPLES = SAMPLE_RATE * 10
# Below this RMS a chunk is silence (about -50 dBFS).
SILENCE_RMS = 0.003
# Silence is still fed for this long, so the last words of a sentence settle;
# after that the model is not run at all until someone speaks again. A side of
# the call that never makes a sound then costs nothing.
SILENCE_FLUSH_SECONDS = 8.0
TRACKS = {0: "me", 1: "other"}
HEADER = struct.Struct("<BI")


class LiveUnavailable(RuntimeError):
    """The live transcript cannot run; the recording itself is unaffected."""


def _read_exact(stream, size):
    data = b""
    while len(data) < size:
        chunk = stream.read(size - len(data))
        if not chunk:
            return None
        data += chunk
    return data


def read_frames(stream):
    """Yield (track, samples) until end of input. A frame cut short by the
    writer closing is dropped rather than decoded as half a buffer."""
    while True:
        head = _read_exact(stream, HEADER.size)
        if head is None:
            return
        track, count = HEADER.unpack(head)
        if count > MAX_FRAME_SAMPLES:
            raise ValueError(f"audio frame of {count} samples is too large")
        body = _read_exact(stream, count * 4) if count else b""
        if body is None:
            return
        yield track, np.frombuffer(body, dtype="<f4")


def _text(tokens):
    return "".join(getattr(t, "text", "") for t in tokens)


class TrackStream:
    """One call track's streaming decoder, and what has been reported of it."""

    def __init__(self, name, stream, emit, to_array=lambda a: a,
                 step=int(STEP_SECONDS * SAMPLE_RATE)):
        self.name = name
        self.stream = stream
        self.emit = emit
        self.to_array = to_array
        self.step = step
        self.pending = []
        self.pending_samples = 0
        self.draft = ""
        self.silent_samples = 0
        self.skipped_samples = 0

    def add(self, samples):
        if not len(samples):
            return
        self.pending.append(samples)
        self.pending_samples += len(samples)
        if self.pending_samples >= self.step:
            self.flush()

    def flush(self, last=False):
        if self.pending:
            audio = np.concatenate(self.pending).astype(np.float32, copy=False)
            self.pending = []
            self.pending_samples = 0
            quiet = float(np.sqrt(np.mean(np.square(audio)))) < SILENCE_RMS
            self.silent_samples = self.silent_samples + len(audio) if quiet else 0
            if (not last and quiet
                    and self.silent_samples > SILENCE_FLUSH_SECONDS * SAMPLE_RATE):
                # The battery saver: long silence is not decoded at all.
                self.skipped_samples += len(audio)
                return
            self.stream.add_audio(self.to_array(audio))
        # Settled tokens are reported once and dropped: the stream only ever
        # extends this list, and an hour-long call should not keep every token.
        final = _text(self.stream.finalized_tokens)
        self.stream.finalized_tokens.clear()
        draft = _text(self.stream.draft_tokens)
        if final or draft != self.draft:
            self.draft = draft
            self.emit({"type": "text", "track": self.name,
                       "final": final, "draft": draft})

    def finish(self):
        """Commit everything: no more audio is coming to revise the draft."""
        self.flush(last=True)
        if self.draft:
            self.emit({"type": "text", "track": self.name,
                       "final": self.draft, "draft": ""})
            self.draft = ""


def run(inp, out, open_streams):
    """Decode framed audio from `inp` until it ends, reporting text to `out`.

    `open_streams` is a context manager factory yielding ((mic, system), label).
    """
    def emit(obj):
        out.write(json.dumps(obj, ensure_ascii=False) + "\n")
        out.flush()

    with open_streams() as (streams, label, to_array):
        emit({"type": "ready", "model": label})
        tracks = {index: TrackStream(TRACKS[index], stream, emit, to_array)
                  for index, stream in zip(sorted(TRACKS), streams)}
        for track, samples in read_frames(inp):
            target = tracks.get(track)
            if target is not None:
                target.add(samples)
        for target in tracks.values():
            target.finish()


@contextmanager
def parakeet_streams(voice):
    """Both streams on the multilingual model, which writes English and
    Romanian alike, so a call that switches language mid-sentence still reads.

    Never downloads: a 2.4 GB transfer must not start because a call did.
    """
    repo = voice.PARAKEET_MULTILINGUAL_REPO
    if not voice.model_is_cached(repo):
        raise LiveUnavailable(
            "Live text needs the multilingual Parakeet model. "
            "Download it in Settings & Model > Local models.")
    import mlx.core as mx
    model = voice.load_parakeet(repo)
    model.encoder.set_attention_model("rel_pos_local_attn", CONTEXT_SIZE)
    model = voice.quantize_encoder(model, bits=voice.engine_config()["quantize"])
    m = voice.model_for_repo(repo)
    label = m.label if m else "Parakeet"
    mic = model.transcribe_stream(context_size=CONTEXT_SIZE,
                                  keep_original_attention=True)
    system = model.transcribe_stream(context_size=CONTEXT_SIZE,
                                     keep_original_attention=True)
    with mic, system:
        yield (mic, system), label, mx.array


def one_line(error, limit=140):
    """An error as one short sentence for a panel, never a dump."""
    text = " ".join(str(error).split()) or error.__class__.__name__
    return text if len(text) <= limit else text[:limit - 1].rstrip(" ,:;") + "…"


def main(voice):
    # A preview must never compete with the call it is previewing.
    try:
        os.nice(5)
    except OSError:
        pass
    out = sys.stdout
    try:
        run(sys.stdin.buffer, out, lambda: parakeet_streams(voice))
    except LiveUnavailable as error:
        out.write(json.dumps({"type": "error", "message": str(error)}) + "\n")
        out.flush()
        return 2
    except Exception as error:  # reported as one line, never a traceback
        out.write(json.dumps({"type": "error",
                              "message": f"Live text stopped: {one_line(error)}"}) + "\n")
        out.flush()
        return 1
    return 0
