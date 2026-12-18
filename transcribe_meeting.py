#!/usr/bin/env python
"""Diarised transcription of a call, routed to the best local engine. No cloud.

Identifies the language, then picks the ASR:

    Apple SpeechAnalyzer   en de es fr it pt ja ko zh yue, when the locale is
                           installed. Around 90x realtime on a real call, more
                           accurate than Parakeet on English, and it holds
                           nothing in memory.
    Parakeet TDT v3        everything else it covers, and the fallback whenever
                           Apple has no model for the language.

The diarisation *code* is unchanged either way: this imports transcribe_local.py
and reuses its TitaNet clustering verbatim, and that file is never modified here.
Its behaviour is not guaranteed identical, though, and the distinction matters.
The chunker picks boundaries at token ends and measures gaps between adjacent
tokens; it was tuned on Parakeet's subword stream, while Apple emits whole words.
Fewer candidate boundaries can move a chunk edge, so a short backchannel or a
fast speaker change may be clustered differently. Measured agreement on a real
two-person call was 94.2% with identical turn structure, which is close but is
not proof of equivalence. Re-check speaker accuracy against a labelled call
before relying on it for anything where a mislabel matters.

Measured on a 15:22 two-person call, Apple against Parakeet: 1.6x faster end to
end, 67s more speech transcribed, half the filler words, 94.2% speaker-label
agreement with identical turn structure.

Usage:
    transcribe_meeting.py AUDIO [-o OUTDIR] [-n SPEAKERS] [--names "A,B"]
                          [--host NAME] [--guest NAME] [--me NAME]
                          [--no-voice-profile]
                          [--engine auto|apple|parakeet] [--event]

Voice profile: when SpeeGuru has learnt the user's voice
(~/Library/Application Support/SpeeGuru/voice-profile.json, read only, never
written here), the speaker whose cluster centroid has the highest cosine with
the profile centroid, if it reaches 0.60 (SpeeGuru's PROFILE_MATCH), is named
--me ("Me" by default), or --host when given. With exactly one other speaker,
--guest names that one; anyone else keeps "Speaker N". --names overrides the
profile; with no profile or no match, --host/--guest fall back to talk time.
--no-voice-profile skips the profile entirely.

--event is for long recordings with many speakers (panels, conferences,
livestreams): diarise_event.py splits chunks at long silences, estimates the
speaker count unless -n is given, and clusters for long turns. Speakers are
numbered by first appearance, so --names goes in speaking order. With
--engine auto it uses Parakeet, which follows a change of language mid-file;
Apple is locked to the one locale detected in the first 30 seconds.
"""

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
WA = HERE          # helper and models live beside this file
APPLE_STT = WA / "bin" / "apple-stt"
LID_ENCODER = WA / "models" / "tiny-encoder.int8.onnx"
LID_DECODER = WA / "models" / "tiny-decoder.int8.onnx"

# The user's voice, learnt by SpeeGuru (speakers.py, PROFILE). Read only.
PROFILE_PATH = (Path.home() / "Library" / "Application Support" / "SpeeGuru"
                / "voice-profile.json")
PROFILE_VERSION = 1
# SpeeGuru's PROFILE_MATCH. Measured there: the user 0.69 to 0.98 against the
# profile, strangers 0.01 to 0.18, so the gap either side is wide.
PROFILE_MATCH = 0.60


def load_original():
    """Import the Parakeet pipeline so its diarisation is reused exactly as-is."""
    spec = importlib.util.spec_from_file_location(
        "transcribe_local", HERE / "transcribe_local.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tl = load_original()


def load_event():
    spec = importlib.util.spec_from_file_location(
        "diarise_event", HERE / "diarise_event.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


de = load_event()


# ------------------------------------------------------------------- routing

def identify_language(wav: Path):
    """Two-letter language code, or None. A Whisper-tiny encoder pass."""
    if not (LID_ENCODER.exists() and LID_DECODER.exists()):
        return None
    try:
        import numpy as np
        import sherpa_onnx
        cfg = sherpa_onnx.SpokenLanguageIdentificationConfig(
            whisper=sherpa_onnx.SpokenLanguageIdentificationWhisperConfig(
                encoder=str(LID_ENCODER), decoder=str(LID_DECODER)),
            num_threads=2)
        lid = sherpa_onnx.SpokenLanguageIdentification(cfg)
        # The identifier only ever looks at the first 30 seconds, so read just
        # that rather than pulling a whole hour-long call into memory to
        # discard it.
        audio, sr = sf.read(str(wav), dtype="float32", always_2d=False,
                            frames=29 * 16000)
        if getattr(audio, "ndim", 1) > 1:
            audio = audio[:, 0]
        s = lid.create_stream()
        s.accept_waveform(sample_rate=sr, waveform=np.asarray(audio))
        return (lid.compute(s) or "").strip().lower() or None
    except Exception:
        return None


# Parakeet's 25 European languages. Anything outside both this and Apple's list
# has no local engine, and must be refused rather than fed to a model that has
# never seen it: Parakeet would return fluent-looking European text for Arabic
# or Hindi rather than failing.
PARAKEET_LANGS = {
    "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu",
    "it", "lv", "lt", "mt", "pl", "pt", "ro", "sk", "sl", "es", "sv", "ru", "uk",
}


def apple_locale_for(lang):
    """The exact installed Apple locale for a language, or None.

    Returns the full locale rather than a yes/no, so the helper is told
    precisely which model to use. Asking it for a bare "en" makes it pick a
    region of its own, which can be one that is not installed even though
    another English locale is; routing would then choose Apple and the helper
    would fail.
    """
    if not lang or not APPLE_STT.exists():
        return None
    try:
        out = subprocess.run([str(APPLE_STT), "--locales"],
                             capture_output=True, text=True, timeout=30)
        installed = json.loads(out.stdout).get("installed", [])
    except (subprocess.SubprocessError, ValueError):
        return None
    exact = [loc for loc in installed if loc.lower().startswith(lang.lower() + "-")]
    if not exact:
        return None
    preferred = {"en": "en-US", "de": "de-DE", "es": "es-ES", "fr": "fr-FR",
                 "it": "it-IT", "pt": "pt-PT", "zh": "zh-CN", "ja": "ja-JP",
                 "ko": "ko-KR", "yue": "yue-CN"}.get(lang.lower())
    return next((l for l in exact if l == preferred), exact[0])


# ------------------------------------------------------------------- engines

def asr_apple(wav: Path, lang: str):
    """Word timings from Apple's engine, shaped like the Parakeet path.

    Parakeet emits subword tokens, Apple whole words; the chunker only reads
    start/end/text, so both shapes work without touching it.
    """
    out = subprocess.run([str(APPLE_STT), str(wav), lang],
                         capture_output=True, text=True, timeout=3600)
    try:
        data = json.loads(out.stdout)
    except ValueError:
        raise RuntimeError(f"apple-stt gave no JSON (exit {out.returncode})")
    if "error" in data:
        raise RuntimeError(data["error"])
    raw = [w for w in data.get("words", []) if w.get("text", "").strip()]
    # group() concatenates token text with no separator, relying on each token
    # carrying its own leading space, which is how Parakeet emits them. Apple's
    # runs usually do too, but a run that does not would silently glue two words
    # together in the labelled output, so normalise rather than assume.
    words = []
    for i, w in enumerate(raw):
        text = w["text"]
        if i and not text[:1].isspace() and text[:1].isalnum():
            text = " " + text
        words.append({"start": float(w["start"]), "end": float(w["end"]),
                      "text": text})
    return words, (data.get("text") or "").strip()


def parakeet_cached():
    """True when the Parakeet weights are already in the Hugging Face cache."""
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface"), "hub")
    repo = Path(hub) / ("models--" + tl.ASR_REPO.replace("/", "--")) / "snapshots"
    return repo.is_dir() and any(repo.iterdir())


def asr_parakeet(wav: Path, progress=None):
    # With the weights cached, loading them still asks the Hub for updates, and a
    # stalled connection there once hung a run for an hour at 3% CPU. Offline
    # mode must be set before huggingface_hub is first imported.
    if parakeet_cached() and "huggingface_hub" not in sys.modules:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if progress is None:
        return tl.transcribe(wav)
    return _with_chunk_progress(lambda: tl.transcribe(wav), progress)


def _with_chunk_progress(run, progress):
    """Run the protected transcribe() with Parakeet reporting each chunk.

    transcribe_local.transcribe builds its model with parakeet_mlx's
    from_pretrained and calls model.transcribe without a callback. Wrapping
    from_pretrained for the length of the call adds parakeet's own
    chunk_callback, so the model, its settings and its output stay exactly as
    the protected module chose them.
    """
    import parakeet_mlx
    original = parakeet_mlx.from_pretrained

    def loading(*args, **kwargs):
        model = original(*args, **kwargs)
        inner = model.transcribe

        def transcribe(path, **options):
            options.setdefault(
                "chunk_callback",
                lambda done, total: progress(min(1.0, done / max(total, 1))))
            return inner(path, **options)
        model.transcribe = transcribe
        return model

    parakeet_mlx.from_pretrained = loading
    try:
        return run()
    finally:
        parakeet_mlx.from_pretrained = original


def srt_ts(t):
    """SRT timestamp, carrying correctly at the second boundary.

    The upstream formatter rounds the fractional part independently, so 1.9996
    becomes "00:00:01,1000", which is not a valid millisecond field. Rounding to
    whole milliseconds first and dividing avoids the carry being lost. Fixed
    here rather than in the protected module.
    """
    ms = int(round(t * 1000))
    s_, ms = divmod(ms, 1000)
    m_, s_ = divmod(s_, 60)
    h_, m_ = divmod(m_, 60)
    return f"{h_:02d}:{m_:02d}:{s_:02d},{ms:03d}"


# ------------------------------------------------------------- voice profile

def load_voice_profile(path=None):
    """The unit centroid of the user's voice profile, or None.

    path defaults to the module's PROFILE_PATH, read at call time so tests can
    redirect it. Read only: never writes, creates or locks anything, so a run
    here cannot disturb SpeeGuru. None for anything short of a usable profile:
    a missing, symlinked, unreadable or malformed file, another version, or a
    centroid that is absent, empty, non-numeric, non-finite or all zeros.
    """
    path = Path(PROFILE_PATH if path is None else path).expanduser()
    try:
        if path.is_symlink() or not path.is_file():
            return None
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    version = data.get("version")
    if isinstance(version, bool) or version != PROFILE_VERSION:
        return None
    centroid = data.get("centroid")
    if not isinstance(centroid, list) or not centroid:
        return None
    try:
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool)
                   and math.isfinite(x) for x in centroid):
            return None
        v = np.asarray(centroid, dtype=float)
    except (OverflowError, ValueError):
        return None
    n = float(np.linalg.norm(v))
    if not (n > 0 and math.isfinite(n)):
        return None
    return v / n


def match_voice(X, labels, centroid, threshold=PROFILE_MATCH):
    """Which speaker label is the profile's voice: (label or None, scores).

    Each label's centroid is the mean of its rows of X, compared with the
    profile by cosine, as SpeeGuru does. Only the single best label can match,
    and only when it reaches `threshold`. Scores are {label: cosine to 2 dp}.
    A profile whose length does not fit the embeddings matches nothing.
    """
    if centroid is None or labels is None or len(labels) == 0:
        return None, {}
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    c = np.asarray(centroid, dtype=float)
    if (X.ndim != 2 or len(X) != len(labels) or c.ndim != 1
            or X.shape[1] != c.shape[0]):
        return None, {}
    norm = float(np.linalg.norm(c))
    if not norm > 0:
        return None, {}
    c = c / norm
    raw = {}
    for label in sorted({int(v) for v in labels}):
        mean = X[labels == label].mean(0)
        m = float(np.linalg.norm(mean))
        raw[label] = float(mean @ c) / m if m > 0 else 0.0
    best = max(raw, key=raw.get)           # first in label order on a tie
    scores = {label: round(s, 2) for label, s in raw.items()}
    return (best if raw[best] >= threshold else None), scores


def speaker_names(talk, matched, me="Me", host="", guest="", names=()):
    """Names by cluster label; anything past the end prints as "Speaker N".

    talk is {label: seconds spoken}, matched the label the voice profile picked
    (or None). Precedence: explicit --names, then the profile match, then the
    talk-time --host/--guest fallback, which raises ValueError with more than
    two speakers. With a match, --guest names the other speaker only when there
    is exactly one; everyone else keeps their "Speaker N" number.
    """
    names = list(names)
    if matched is not None and not names:
        by_cluster = {matched: host or me}
        others = [k for k in talk if k != matched]
        if guest and len(others) == 1:
            by_cluster[others[0]] = guest
        size = max([*talk, matched]) + 1
        return [by_cluster.get(i, f"Speaker {i + 1}") for i in range(size)]
    if host or guest:
        if len(talk) > 2:
            raise ValueError("--host/--guest name exactly two speakers; "
                             "use --names for more")
        # Assign by who actually speaks most rather than by cluster index, which
        # is arbitrary and comes out reversed about half the time.
        order = sorted(talk, key=lambda k: -talk[k])
        by_cluster = {}
        if order:
            by_cluster[order[0]] = host or "Host"
        for k in order[1:]:
            by_cluster[k] = guest or "Guest"
        return [by_cluster.get(i, f"Speaker {i + 1}")
                for i in range(max(talk) + 1 if talk else 0)]
    return names


def voice_status(state, matched, scores, who, explicit=False):
    """The text after "voice      : " for the run summary.

    state is "off", "no profile" or "loaded"; who(label) gives the name used in
    the transcript. explicit is True when --names took precedence.
    """
    if state != "loaded":
        return state
    if not scores:
        return "no match (profile does not fit these embeddings)"
    if matched is None:
        return f"no match (best {max(scores.values()):.2f})"
    rest = ", ".join(f"Speaker {k + 1} {s:.2f}"
                     for k, s in sorted(scores.items(), key=lambda x: -x[1])
                     if k != matched)
    if explicit:
        head = (f"Speaker {matched + 1} matches ({scores[matched]:.2f}), "
                f"--names takes precedence")
    else:
        head = f"{who(matched)} = Speaker {matched + 1} ({scores[matched]:.2f})"
    return head + (f"; {rest}" if rest else "")


# ---------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", type=Path)
    ap.add_argument("-o", "--outdir", type=Path, default=Path.cwd())
    ap.add_argument("-n", "--speakers", type=int, default=None,
                    help="speaker count; default 2, or estimated with --event")
    ap.add_argument("--names", default="", help="comma-separated, in cluster order")
    ap.add_argument("--event", action="store_true",
                    help="long many-speaker recording (panel, conference, "
                         "livestream): see diarise_event.py")
    ap.add_argument("--host", default="",
                    help="name for the speaker the voice profile identifies as "
                         "you; --guest names the other. With no profile or no "
                         "match, the host is whoever speaks most: clusters come "
                         "out in arbitrary order, so naming them positionally "
                         "is a coin flip, and on these calls the host runs the "
                         "pitch and reliably talks more.")
    ap.add_argument("--guest", default="")
    ap.add_argument("--me", default="Me",
                    help="name for the speaker matching the voice profile when "
                         "--host is not given (default: Me)")
    ap.add_argument("--no-voice-profile", action="store_true",
                    help="ignore the SpeeGuru voice profile entirely")
    ap.add_argument("--engine", default="auto",
                    choices=["auto", "apple", "parakeet"])
    ap.add_argument("--language", default="",
                    help="skip detection and use this language code (e.g. en, de)")
    ap.add_argument("--reuse-asr", type=Path, default=None,
                    help="reuse word timings from a previous run's .json")
    ap.add_argument("--embedding-model", type=Path, default=None,
                    help="TitaNet ONNX file to use instead of the default location")
    ap.add_argument("--progress-json", action="store_true",
                    help="also print one JSON progress object per line, for SpeeGuru")
    args = ap.parse_args()

    def progress(stage, fraction, message=""):
        if args.progress_json:
            print(json.dumps({"stage": stage, "fraction": round(float(fraction), 4),
                              "message": message}), flush=True)

    if args.embedding_model:
        # embed_chunks reads the module global at call time, so pointing it at
        # another copy of the same model needs no change to the protected file.
        tl.EMB_MODEL = args.embedding_model.expanduser()

    src = args.audio.expanduser()
    if not src.exists():
        sys.exit(f"no such file: {src}")
    if args.speakers is None and not args.event:
        args.speakers = 2
    if args.speakers is not None and args.speakers < 1:
        # agglomerative() merges until `k` clusters remain; with 0 it can never
        # get there and spins forever on the same pair.
        sys.exit("--speakers must be at least 1")
    if not tl.EMB_MODEL.exists():
        sys.exit(f"missing embedding model: {tl.EMB_MODEL}")
    args.outdir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "audio.wav"
        tl.to_wav(src, wav)
        audio, sr = sf.read(str(wav), dtype="float32")
        dur = len(audio) / sr
        print(f"audio      : {src.name}  ({tl.hms(dur)})", flush=True)

        if args.reuse_asr:
            words = json.loads(args.reuse_asr.read_text())["words"]
            plain = " ".join(w["text"] for w in words).strip()
            engine = "reused"
            print(f"asr        : reused {len(words)} words", flush=True)
        else:
            # Identify regardless of the forced engine: forcing Apple used to
            # assume English, so a forced French or German call was sent to the
            # English model and came back as plausible nonsense.
            lang = args.language or identify_language(wav)
            locale = apple_locale_for(lang)

            if args.engine == "apple":
                if not locale:
                    sys.exit(f"Apple has no installed model for '{lang or 'unknown'}'; "
                             f"install one with 'apple-stt --install {lang or 'LANG'}' "
                             f"or use --engine parakeet")
                engine = "apple"
            elif args.engine == "parakeet" or args.event:
                engine = "parakeet"
            elif locale:
                engine = "apple"
            elif lang in PARAKEET_LANGS:
                engine = "parakeet"
            else:
                sys.exit(f"no local engine covers '{lang or 'unknown'}'. Apple has no "
                         f"model installed for it and Parakeet does not support it; "
                         f"force one with --engine if you disagree")

            t = time.time()
            progress("transcribe", 0.0, engine)
            if engine == "apple":
                words, plain = asr_apple(wav, locale)
            else:
                words, plain = asr_parakeet(
                    wav, (lambda f: progress("transcribe", f, engine))
                    if args.progress_json else None)
            progress("transcribe", 1.0, f"{len(words)} words")
            el = time.time() - t
            print(f"asr        : {len(words)} words, {el:.0f}s "
                  f"({dur / max(el, 1e-9):.1f}x realtime)  "
                  f"[{engine}{'/' + lang if lang else ''}]", flush=True)
        if not words:
            sys.exit("no speech recognised")

        t = time.time()
        progress("diarise", 0.0, "speaker embeddings")
        if args.event:
            chunks = de.chunk_words(words, tl.chunk_words)
        else:
            chunks = tl.chunk_words(words)
        X, keep = tl.embed_chunks(audio, sr, chunks)
        if len(X) < max(2, args.speakers or 2):
            sys.exit("not enough speech to diarise")
        unsure = []         # chunks of a voice too small to be a speaker: never named
        if args.event:
            dissolved = []
            raw, k = de.cluster(X, args.speakers,
                                durations=[c["end"] - c["start"] for c in keep],
                                dissolved=dissolved)
            unsure = [[keep[i]["start"], keep[i]["end"]] for i in dissolved]
            print(f"speakers   : {k} ({'given' if args.speakers else 'estimated'})",
                  flush=True)
            lab = tl.smooth_runs(raw, keep)
        else:
            lab = tl.smooth_runs(tl.agglomerative(X, args.speakers), keep)
        el = time.time() - t
        progress("diarise", 1.0, f"{len(set(lab))} speakers")
        print(f"diarisation: {len(keep)} chunks -> {len(set(lab))} speakers, {el:.0f}s "
              f"({dur / max(el, 1e-9):.0f}x realtime)", flush=True)

    spans = [(c["start"], c["end"], int(l)) for c, l in zip(keep, lab)]
    blocks = tl.group(words, tl.snap_boundaries(words, tl.label_words(words, spans)))

    # Sum the words actually spoken. A block spans from its first word to its
    # last and swallows every pause inside it, so block spans overstate whoever
    # pauses most and can hand them the host name.
    label_of = {}
    for b in blocks:
        for w in words:
            if b["start"] <= w["start"] <= b["end"]:
                label_of[id(w)] = b["speaker"]
    talk = {}
    for w in words:
        spk = label_of.get(id(w))
        if spk is None:
            continue
        talk[spk] = talk.get(spk, 0.0) + max(0.0, w["end"] - w["start"])
    for b in blocks:                       # ensure every speaker appears
        talk.setdefault(b["speaker"], 0.0)

    explicit = [n.strip() for n in args.names.split(",") if n.strip()]
    if args.no_voice_profile:
        voice_state, matched, scores = "off", None, {}
    else:
        centroid = load_voice_profile()
        voice_state = "no profile" if centroid is None else "loaded"
        matched, scores = match_voice(X, lab, centroid)
        # A cluster can survive smoothing yet win no words in the blocks; then
        # the user is not in the transcript and talk time decides as before.
        if matched is not None and matched not in talk:
            matched = None
    try:
        names = speaker_names(talk, matched, args.me, args.host, args.guest,
                              explicit)
    except ValueError as e:
        sys.exit(str(e))

    def who(i):
        return names[i] if i < len(names) else f"Speaker {i + 1}"
    print("voice      : " + voice_status(voice_state, matched, scores, who,
                                         explicit=bool(explicit)), flush=True)
    others = [k for k in talk if k != matched]
    if matched is not None and not explicit and args.guest and len(others) != 1:
        print(f"note       : --guest ignored, {len(others)} other speakers; "
              f"use --names to name them", flush=True)
    print("speaking   : " + "  ".join(
        f"{who(k)} {v / 60:.1f}m ({v / dur * 100:.0f}%)"
        for k, v in sorted(talk.items(), key=lambda x: -x[1])), flush=True)

    engine_label = {"apple": "apple SpeechAnalyzer",
                    "parakeet": "parakeet-tdt-0.6b-v3"}.get(engine, engine)

    stem = src.stem
    txt = args.outdir / f"{stem}.txt"
    with txt.open("w") as f:
        f.write(f"{src.name}\n")
        f.write(f"Duration {tl.hms(dur)} | {len(talk)} speakers | fully local: "
                f"{engine_label} + titanet-large\n")
        f.write("=" * 72 + "\n\n")
        for b in blocks:
            f.write(f"[{tl.hms(b['start'])}] {who(b['speaker'])}: {b['text']}\n\n")

    srt = args.outdir / f"{stem}.srt"
    with srt.open("w") as f:
        for i, b in enumerate(blocks, 1):
            f.write(f"{i}\n{srt_ts(b['start'])} --> {srt_ts(b['end'])}\n"
                    f"{who(b['speaker'])}: {b['text']}\n\n")

    (args.outdir / f"{stem} (plain).txt").write_text(plain.strip() + "\n")

    (args.outdir / f"{stem}.json").write_text(json.dumps({
        "source": str(src),
        "duration_sec": dur,
        "asr_model": engine_label,
        "embedding_model": tl.EMB_MODEL.name,
        "speakers": {str(k): who(k) for k in sorted(talk)},
        "voice_profile": {
            "used": voice_state == "loaded" and bool(scores),
            "matched": who(matched) if matched is not None else None,
            "scores": {who(k): s for k, s in scores.items()},
        },
        "chunks": spans,
        **({"unsure": unsure} if args.event else {}),
        "blocks": blocks,
        "words": words,
    }, indent=2))

    print(f"total      : {time.time() - t0:.0f}s")
    for p in (txt, srt, args.outdir / f"{stem} (plain).txt",
              args.outdir / f"{stem}.json"):
        print(f"wrote      : {p}")


if __name__ == "__main__":
    main()
