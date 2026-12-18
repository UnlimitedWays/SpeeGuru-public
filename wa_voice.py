#!/usr/bin/env python
"""WhatsApp voice notes, transcribed locally on demand. Nothing leaves the Mac.

Never runs on its own. There is no watcher and no auto-transcription: a note is
read only when a command below names it. Listing touches metadata only (who,
when, how long) and never decodes audio.

What it does keep is the transcript, in plain text, in a folder of the user's
choosing. That is on by default and can be switched off. Dictation is transient
input and is never saved. See `wa_voice.py history`.

The language is identified first, then the note is routed to whichever local
engine is best for it, because no single one covers everything:

    Apple SpeechAnalyzer   en de es fr it pt ja ko zh yue. Around 60x realtime
                           from a file (live dictation is realtime because it
                           follows a microphone; this does not), the most
                           accurate of the three on its languages, and it holds
                           nothing in memory between calls.
    Parakeet TDT v3        the other 19 European languages. Always resident
                           while warm, so it is only loaded when actually used.
    Cloud                  optional, off unless a key is configured, for
                           languages neither of the above covers well.

WhatsApp Desktop writes each downloaded voice note to its group container as a
plain Opus file, in a directory named after the chat's LID. That LID is not the
chat's JID, so names come from ZWACHATSESSION via ZCONTACTIDENTIFIER; groups key
on ZCONTACTJID instead, hence the two-column lookup in chat_names(). A folder
names the chat and not the speaker, so who sent a group note comes from its
message record, in group_senders().

Commands:
    wa_voice.py list [-n N] [--json]
    wa_voice.py transcribe (INDEX | PATH) [--engine E] [--json] [--progress-json]
    wa_voice.py call FOLDER [--engine E] [--json] [--progress-json]
    wa_voice.py call-speakers FOLDER [--json] [--rename ID=NAME ...] [--allow-incomplete]
    wa_voice.py voice-profile [--reset] [--json]
    wa_voice.py describe PATH... [--json]
    wa_voice.py history [on | off | folder PATH | note-days (N | off) | count-old N | upkeep]
    wa_voice.py model [CHOICE] [--download KEY...] [--remove KEY...]
    wa_voice.py engines
    wa_voice.py event SOURCE [--agenda FILE | --agenda-text TEXT | --agenda-text-file FILE]
                [--naming off|local|cloud] [--speakers N] [--out DIR] [--json] [--progress-json]
    wa_voice.py naming status|set ENGINE|install|remove|key|forget|upgrade-youtube [--json]
"""

import argparse
import contextlib
import ctypes
import fcntl
import gc
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import stat
import tempfile
import time
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

# Imported backend modules and runtime packages live in a signed app bundle.
# Bytecode is optional, and must never turn a read into a bundle modification.
sys.dont_write_bytecode = True

GROUP = Path.home() / "Library/Group Containers/group.net.whatsapp.WhatsApp.shared"
MEDIA = GROUP / "Message/Media"
CHATDB = GROUP / "ChatStorage.sqlite"
PARAKEET_CHUNK_SECONDS = 120.0
PARAKEET_OVERLAP_SECONDS = 15.0

# Parakeet TDT v3's 25 European languages. This is the widest local coverage
# available, and anything outside both it and Apple's list has no local engine
# at all unless another model below is downloaded for it.
EUROPEAN_LANGS = ("bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de",
                  "el", "hu", "it", "lv", "lt", "mt", "pl", "pt", "ro", "sk",
                  "sl", "es", "sv", "ru", "uk")


@dataclass(frozen=True)
class LocalModel:
    """One downloadable local model, and the disk it costs to keep it.

    `download` is the size of exactly the files the loader fetches, read from
    the repository's metadata rather than estimated, so the menu can put a real
    number in front of someone before they spend the bandwidth. What ends up on
    disk matches it; what ends up in memory is smaller, because the encoder is
    quantised at load.

    A model published only as a NeMo checkpoint names that file in `nemo`. It
    is fetched at a pinned `revision`, checked against `sha256`, converted into
    the MLX form parakeet-mlx reads, and then deleted: the converted directory
    is the same size, and keeping both would double the disk for nothing.
    """
    key: str
    repo: str
    label: str
    languages: tuple      # what it can transcribe, as ISO codes
    download: int         # bytes of config.json + model.safetensors, or the .nemo
    note: str             # the one line the menu shows
    nemo: str = None      # the .nemo file to convert, when there is no MLX form
    revision: str = None  # the commit that file is pinned to
    sha256: str = None    # and its content, checked before conversion

    @property
    def download_gb(self):
        return self.download / 1e9

    def covers(self, lang):
        return lang in self.languages


# Every local model this tool will load. All of them are Parakeets in MLX form,
# because parakeet-mlx is the loader and Parakeet checkpoints are what it reads.
#
# mlx-community also mirrors parakeet-ctc-0.6b, parakeet-ctc-1.1b,
# parakeet-rnnt-0.6b, parakeet-rnnt-1.1b and parakeet-tdt_ctc-1.1b. None are
# listed here: they are the same weight classes as the TDT entries below with an
# older decoder, so they cost the same gigabytes for nothing. Listing a model is
# a row in this table and nothing else, and only a row that is genuinely a
# different choice belongs in it.
LOCAL_MODELS = {
    m.key: m for m in (
        LocalModel(
            key="slim",
            repo="mlx-community/parakeet-tdt_ctc-110m",
            label="Parakeet TDT-CTC 110M",
            languages=("en",),
            download=458_690_629,
            note="110M, English",
        ),
        LocalModel(
            key="accurate",
            repo="mlx-community/parakeet-tdt-0.6b-v3",
            label="Parakeet TDT 0.6B v3",
            languages=EUROPEAN_LANGS,
            download=2_508_532_829,
            note="0.6B, English and 24 other European languages",
        ),
        LocalModel(
            key="large",
            repo="mlx-community/parakeet-tdt-1.1b",
            label="Parakeet TDT 1.1B",
            languages=("en",),
            download=4_282_297_109,
            note="1.1B English, not benchmarked here",
        ),
        LocalModel(
            key="japanese",
            repo="mlx-community/parakeet-tdt_ctc-0.6b-ja",
            label="Parakeet TDT-CTC 0.6B Japanese",
            languages=("ja",),
            download=2_490_326_644,
            note="0.6B Japanese, for when Apple's Japanese is not installed",
        ),
        # A Romanian fine-tune of the English 110M above, same architecture,
        # 2,048-piece Romanian vocabulary. Published as .nemo only, so it is
        # converted on this Mac; the conversion is exact.
        # CC-BY-NC-4.0: non-commercial use only, which the note says.
        LocalModel(
            key="romanian",
            repo="surogate/jackrabbit-110m-ro",
            label="Jackrabbit 110M Romanian",
            languages=("ro",),
            download=466_401_280,
            note="110M Romanian, non-commercial licence",
            nemo="jackrabbit-110m-ro.nemo",
            revision="ad5437c325ed7cec485bd478e3de2dfc91df719e",
            sha256="a259093d812ec5046de6f6555a1b8b49"
                   "22108f34d299aa78a6cc592b69370577",
        ),
    )
}

# The roles the router fills by itself: English, Romanian, and every other
# language. Everything else in the catalogue is an extra: downloaded
# deliberately, and used only for a language these cannot reach.
PARAKEET_ENGLISH = LOCAL_MODELS["slim"]
PARAKEET_MULTILINGUAL = LOCAL_MODELS["accurate"]
PARAKEET_ENGLISH_REPO = PARAKEET_ENGLISH.repo
PARAKEET_MULTILINGUAL_REPO = PARAKEET_MULTILINGUAL.repo
PARAKEET_REPOS = {m.repo for m in LOCAL_MODELS.values()}

# Quantisation is applied here, at load, rather than pulled from a pre-quantised
# repository. parakeet-mlx 0.5.2, the current release, cannot read one: handed
# `sonic-speech/parakeet-tdt-0.6b-v2-int8` it stops with "Received 434
# parameters not in model" and lists the `scales` and `biases` tensors it does
# not expect. Quantising the weights we already have avoids the dependency
# entirely and works on every Parakeet in the table above.
#
# Only the Conformer encoder is quantised, which is about 85% of the parameters.
# The decoder and joint network stay at full precision because they generate
# tokens, where a rounding error becomes a wrong word rather than a slightly
# different activation. Measured on this Mac, over the same sentence, output
# identical in every case:
#
#     110m english   bf16   0.25 GB weights / 0.42 GB peak / 0.27s
#     110m english   int8   0.16 GB weights / 0.28 GB peak / 0.24s
#     v3 multilingual bf16  1.30 GB weights / 1.95 GB peak / 0.74s
#     v3 multilingual int8  0.80 GB weights / 1.35 GB peak / 0.56s
#     v3 multilingual int4  0.53 GB weights / 1.17 GB peak / 0.67s
#
# int8 is the default: it is smaller and faster than bf16 with no observed
# change in output. int4 saves another 0.27 GB, runs slower than int8, and puts
# more pressure on accuracy than a dictation tool should accept by default.
PARAKEET_QUANT_BITS = 8
PARAKEET_QUANT_GROUP = 64

ENGINE_CONFIG = Path.home() / ".config" / "speeguru" / "engine.json"
HISTORY_CONFIG = Path.home() / ".config" / "speeguru" / "history.json"
DEFAULT_TRANSCRIPT_FOLDER = Path.home() / "Documents" / "SpeeGuru Transcripts"

# Which model English goes to. English is the language with the real choice:
# three of the four models can transcribe it, and they differ by a factor of
# nine in what they cost on disk.
ENGLISH_MODELS = {m.key: m for m in LOCAL_MODELS.values() if m.covers("en")}
DEFAULT_ENGLISH_MODEL = "slim"

# Which model Romanian goes to. Jackrabbit by default: on the 883-clip FLEURS
# Romanian test, run through this tool's own int8 path on this Mac, it made 26%
# fewer word errors than the multilingual 0.6B (10.94% against 14.69% WER), ran
# 1.6 times as fast, and downloads a fifth as much. The 0.6B stays a choice because it is
# the Romanian model whose licence allows commercial use.
ROMANIAN_MODELS = {m.key: m for m in LOCAL_MODELS.values() if m.covers("ro")}
DEFAULT_ROMANIAN_MODEL = "romanian"

# Dictation always uses the multilingual model, whatever the menu language.
# People switch languages mid-sentence, and only this model writes English and
# Romanian both; a single-language model given the other language writes
# nonsense. The English and Romanian choices above apply to voice notes, files
# and calls.
DICTATION_REPO = PARAKEET_MULTILINGUAL_REPO

# Where converted .nemo models live. Beside the Hugging Face cache rather than
# inside it: that cache belongs to huggingface_hub, which is free to prune or
# reorganise what it did not write.
CONVERTED_MODELS = Path.home() / ".cache" / "speeguru" / "models"

HERE = Path(__file__).resolve().parent


def backend_runtime_key(here=HERE):
    """Separate installations, Python runtimes and changed backend protocols."""
    digest = hashlib.sha256()
    digest.update(str(here.resolve()).encode())
    digest.update(str(Path(sys.executable).resolve()).encode())
    for name in ("wa_voice.py", "cloud_stt.py", "nemo_mlx.py"):
        path = here / name
        digest.update(name.encode())
        if path.is_file():
            digest.update(path.read_bytes())
    return digest.hexdigest()[:20]


# macOS sockaddr_un allows only 104 bytes. A fixed short per-user directory
# works even when the app or home folder has a very long name. It is created
# only when a transcription needs the daemon, never on app startup or doctor.
RUNTIME_DIRECTORY = Path("/private/tmp") / f"speeguru-{os.getuid()}"
RUNTIME_KEY = backend_runtime_key()
SOCK = RUNTIME_DIRECTORY / f"asrd-{RUNTIME_KEY}.sock"
LOCKFILE = RUNTIME_DIRECTORY / f"asrd-{RUNTIME_KEY}.lock"
IDLE_EXIT = 2700.0       # daemon quits after 45 idle minutes; it holds ~1.2GB.
                         # Long enough that dictating now and then stays warm.

MODELS = HERE / "models"
LID_ENCODER = MODELS / "tiny-encoder.int8.onnx"
LID_DECODER = MODELS / "tiny-decoder.int8.onnx"
APPLE_STT = HERE / "bin" / "apple-stt"

# What Parakeet covers without downloading anything new: the 25 European
# languages of the multilingual model. A language outside both this and Apple's
# list needs either the cloud or a catalogue model downloaded for it, which is
# what `parakeet_langs()` accounts for.
PARAKEET_LANGS = set(EUROPEAN_LANGS)

# Named here so `--provider` can be validated without importing the cloud module
# on every run. The list is short and changing it is a deliberate act; a stale
# entry is caught by the check below rather than reaching a user as a traceback.
CLOUD_PROVIDER_IDS = ("assemblyai", "deepgram", "elevenlabs",
                      "groq", "mistral", "openai")


def engine_config():
    """Which English and Romanian models to use, and at what precision.
    Read, never cached.

    A long-lived daemon must notice the setting changing under it, for the same
    reason `apple_locales` is only cached briefly: otherwise choosing a better
    model in the menu would do nothing until the machine was restarted.
    """
    cfg = {"english": DEFAULT_ENGLISH_MODEL,
           "romanian": DEFAULT_ROMANIAN_MODEL,
           "quantize": PARAKEET_QUANT_BITS}
    try:
        cfg.update(json.loads(ENGINE_CONFIG.read_text()))
    except (OSError, ValueError):
        pass
    if cfg.get("english") not in ENGLISH_MODELS:
        cfg["english"] = DEFAULT_ENGLISH_MODEL
    if cfg.get("romanian") not in ROMANIAN_MODELS:
        cfg["romanian"] = DEFAULT_ROMANIAN_MODEL
    if cfg.get("quantize") not in (None, 4, 8):
        cfg["quantize"] = PARAKEET_QUANT_BITS
    return cfg


def _write_config(path, cfg):
    """Whole file or nothing. A half-written settings file read by the daemon
    mid-write would be a setting nobody chose."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def save_engine_config(cfg):
    _write_config(ENGINE_CONFIG, cfg)


# ------------------------------------------------------------------- history

def history_config():
    """Whether transcripts are kept, where they go, and what counts as one.

    Kept by default. A transcript you cannot find again is work done twice, and
    the audio it came from is usually gone or unplayable by the time you want
    the words back.

    Dictation has its own switch, `save_dictation`, on by default. Dictations
    go into one file per day under Dictations/, not a file each: a running
    log is the useful form for many short pieces, and it keeps the main
    folder for notes, files and calls.

    `note_days` is how many days after it was sent a WhatsApp note's transcript
    is deleted. None, the default, keeps them: deleting has to be asked for.
    """
    cfg = {"enabled": True, "folder": str(DEFAULT_TRANSCRIPT_FOLDER),
           "save_dictation": True, "note_days": None}
    try:
        cfg.update(json.loads(HISTORY_CONFIG.read_text()))
    except (OSError, ValueError):
        pass
    cfg["enabled"] = bool(cfg.get("enabled"))
    cfg.pop("dictation", None)  # remove the retired setting from old configs
    cfg["save_dictation"] = bool(cfg.get("save_dictation", True))
    days = cfg.get("note_days")
    # Anything but a whole number of days keeps everything: a damaged setting
    # must never be what deletes a transcript.
    cfg["note_days"] = days if type(days) is int and days > 0 else None
    cfg["folder"] = str(Path(str(cfg.get("folder")
                                 or DEFAULT_TRANSCRIPT_FOLDER)).expanduser())
    return cfg


def save_history_config(cfg):
    _write_config(HISTORY_CONFIG, cfg)


def transcript_filename(label, when):
    """A name that sorts by time and still says what it was.

    The label comes from a chat name or a file name, so it can hold anything a
    person can type. Everything a path cannot carry is dropped rather than
    replaced, and the result is capped: a filename is not the place to store a
    sentence.
    """
    stem = "".join(c for c in str(label)
                   if c.isprintable() and c not in '/:\\').strip()[:80].strip()
    stamp = time.strftime("%Y-%m-%d %H%M", time.localtime(when))
    return f"{stamp} {stem or 'transcript'}.txt"


def _create_transcript(folder, label, when, content):
    """Write a new transcript file under the first free name for it."""
    target = folder / transcript_filename(label, when)
    n = 2
    while True:
        try:
            # Different notes can finish in the same chat and minute.
            # Exclusive creation prevents their separate content locks
            # from publishing over the same human-readable filename.
            with target.open("x") as stream:
                stream.write(content)
            return target
        except FileExistsError:
            target = target.with_name(f"{transcript_filename(label, when)[:-4]} {n}.txt")
            n += 1


def save_transcript(text, label, source="file", language=None, engine=None,
                    seconds=None, origin=None, when=None, force=False, preamble=None):
    """Write one transcript where it can be found again.

    Plain text in a folder, one file per transcription, rather than a database
    the app owns: Spotlight already indexes text files, every editor opens them,
    and deleting one is deleting one. The header says where the words came from
    and which engine produced them, because a transcript with no provenance
    invites more trust than an ASR transcript has earned.

    Returns `(path, error)`. Both are None when saving is simply off, which is
    not a failure and must not read like one.
    """
    cfg = history_config()
    if not (cfg["enabled"] or force) or not (text or "").strip():
        return None, None
    if source == "dictation":
        return None, None

    when = when or time.time()
    header = [str(label)]
    stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(when))
    detail = [stamp]
    if seconds is not None:
        detail.append(f"{int(seconds) // 60}:{int(seconds) % 60:02d} of audio")
    if language or engine:
        detail.append(f"{language or '?'} via {engine or '?'}")
    header.append("  ·  ".join(detail))
    if origin:
        header.append(str(origin))
    if preamble and preamble.strip():
        # A call's summary, above the words it summarises.
        header.append("")
        header.append(preamble.strip())
        header.append("")
        header.append("———")

    try:
        folder = Path(cfg["folder"])
        folder.mkdir(parents=True, exist_ok=True)
        target = _create_transcript(folder, label, when,
                                    "\n".join(header) + "\n\n" + text.rstrip() + "\n")
        return str(target), None
    except OSError as e:
        # Never fatal. The transcript is already in hand and on screen; failing
        # to file it is worth reporting, not worth losing the words over.
        return None, str(e)


def dictation_log_path(folder, when):
    """One file per day: Dictations/2026-10-12 Dictations.txt."""
    day = time.strftime("%Y-%m-%d", time.localtime(when))
    return Path(folder) / "Dictations" / f"{day} Dictations.txt"


def save_dictation(text, app=None, engine=None, when=None):
    """Append one dictation to today's log. Returns `(path, error)`.

    Both are None when saving is off. Kept even when the words could not be
    typed into the app, which is exactly when they are worth having. The file
    is readable by this user only, and appends are locked so two dictations
    finishing together cannot interleave.
    """
    cfg = history_config()
    if not (cfg["enabled"] and cfg.get("save_dictation", True)) or not (text or "").strip():
        return None, None
    when = when or time.time()
    target = dictation_log_path(cfg["folder"], when)
    detail = [time.strftime("%H:%M", time.localtime(when))]
    if app:
        detail.append(f"into {''.join(c for c in str(app) if c.isprintable())[:60]}")
    if engine:
        detail.append(str(engine)[:60])
    entry = "  ·  ".join(detail) + "\n" + text.strip() + "\n\n"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.write(entry)
            stream.flush()
        return str(target), None
    except OSError as e:
        return None, str(e)


def audio_fingerprint(path):
    """Content identity survives renaming and never confuses two notes in a chat."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as audio:
        for chunk in iter(lambda: audio.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# Between the person and the group in a group note's label, as the app writes it.
SENDER_MARK = " · "

FINGERPRINT_CACHE = Path.home() / "Library" / "Caches" / "SpeeGuru" / "file-fingerprints.json"
FINGERPRINT_CACHE_LIMIT = 2000


def file_fingerprint(path):
    """audio_fingerprint, remembered by path, size and modification time.

    Opening a file's transcript, listing files and transcribing them each
    hashed the whole file, several times over for one transcription. The
    cache lives in SpeeGuru's own Caches folder, never beside the user's file,
    and a file whose size or mtime changed is hashed again. Paths are stored
    only as a hash, so the cache is not a list of what was transcribed.
    """
    path = Path(path).resolve()
    try:
        info = path.stat()
    except OSError:
        return audio_fingerprint(path)
    key = hashlib.sha256(str(path).encode("utf-8", "surrogateescape")).hexdigest()
    known = {}
    try:
        known = json.loads(FINGERPRINT_CACHE.read_text())
        entry = known.get(key) if isinstance(known, dict) else None
        if (isinstance(entry, dict) and entry.get("size") == info.st_size
                and entry.get("mtime_ns") == info.st_mtime_ns
                and re.fullmatch(r"[0-9a-f]{64}", str(entry.get("sha256")))):
            return entry["sha256"]
    except (OSError, ValueError):
        known = {}
    digest = audio_fingerprint(path)
    if not isinstance(known, dict):
        known = {}
    known.pop(key, None)
    known[key] = {"size": info.st_size, "mtime_ns": info.st_mtime_ns, "sha256": digest}
    while len(known) > FINGERPRINT_CACHE_LIMIT:      # oldest first: dicts keep order
        known.pop(next(iter(known)))
    try:
        FINGERPRINT_CACHE.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".fingerprints-", suffix=".json",
                                   dir=FINGERPRINT_CACHE.parent)
        with os.fdopen(fd, "w") as stream:
            json.dump(known, stream)
        os.replace(tmp, FINGERPRINT_CACHE)
    except OSError:
        pass
    return digest


def has_saved_transcript(path):
    """True when this file's transcript is already in the transcripts folder."""
    try:
        folder = Path(history_config()["folder"])
        if not (folder / ".speeguru-cache").is_dir():
            return False
        return _read_saved_result(folder, file_fingerprint(path)) is not None
    except Exception:
        return False


def _read_saved_result(folder, fingerprint):
    try:
        entry = json.loads((folder / ".speeguru-cache" /
                            f"{fingerprint}.json").read_text())
        if not isinstance(entry, dict) or entry.get("version") != 1 or entry.get("audio_sha256") != fingerprint:
            return None
        result = entry["result"]
        if not isinstance(result, dict):
            return None
        if not isinstance(result.get("engine"), str) or not result["engine"]:
            return None
        for key in ("language", "language_override", "language_warning", "model", "summary"):
            if result.get(key) is not None and not isinstance(result[key], str):
                return None
        tidied = result.get("tidied")
        if tidied is not None and not (isinstance(tidied, list)
                                       and all(isinstance(step, str) for step in tidied)):
            return None
        if not isinstance(entry.get("empty"), bool):
            return None
        if entry.get("empty") is True:
            result["text"] = ""
            result["saved"] = None
        else:
            name = entry["saved_name"]
            if not isinstance(name, str) or Path(name).name != name:
                return None
            saved = folder / name
            if saved.is_symlink():
                return None
            content = saved.read_text()
            prefix = entry["prefix"]
            if not isinstance(prefix, str) or not prefix.endswith("\n\n") or not content.startswith(prefix):
                return None
            result["text"] = content[len(prefix):].rstrip("\n")
            result["saved"] = str(saved)
        result.update(cached=True, save_error=None)
        return result
    except (OSError, ValueError, TypeError, KeyError):
        return None


def _legacy_saved_result(folder, path):
    """Recover unindexed exports only when their origin and age agree.

    Legacy files have no audio digest. Require an exact absolute origin and
    source modification/change times strictly before the export's minute, so
    recently replaced audio and ambiguous same-minute exports are not reused.
    Report this weaker provenance instead of claiming a historical hash match.
    """
    matches = []
    try:
        stat = path.stat()
        changed = max(stat.st_mtime, stat.st_ctime)
    except OSError:
        return None
    for saved in folder.glob("*.txt"):
        try:
            if saved.is_symlink():
                continue
            with saved.open() as stream:
                header = [stream.readline(8192) for _ in range(4)]
                origin = Path(header[2].rstrip("\n"))
                if not origin.is_absolute() or origin.resolve() != path or header[3] != "\n":
                    continue
                detail = header[1].rstrip("\n").split("  ·  ")
                when = time.mktime(time.strptime(detail[0], "%Y-%m-%d %H:%M"))
                if changed >= when:
                    continue
                provenance = re.fullmatch(r"([a-z]{2,3}|\?) via ([a-z0-9_:-]+|\?)",
                                          detail[-1])
                if not provenance:
                    continue
                text = stream.read().rstrip("\n")
            if not text.strip():
                continue
            matches.append((when, saved.stat().st_mtime_ns, saved.name,
                           {"text": text, "saved": str(saved), "save_error": None,
                            "language": None if provenance[1] == "?" else provenance[1],
                            "engine": provenance[2], "language_override": None,
                            "cached": True, "cache_origin": "legacy-path-and-time"}))
        except (OSError, ValueError, OverflowError):
            continue
    # The old app repeatedly exported the same note. The newest valid export
    # is the user's latest result; older numbered files remain untouched.
    return max(matches, key=lambda item: item[:3])[3] if matches else None


def _write_saved_result(folder, fingerprint, result):
    cache = folder / ".speeguru-cache"
    metadata = {k: v for k, v in result.items()
                if k not in ("text", "turns", "saved", "cached", "save_error")}
    entry = {"version": 1, "audio_sha256": fingerprint, "result": metadata,
             "empty": not bool(result["text"].strip())}
    if not entry["empty"]:
        saved = Path(result["saved"])
        if saved.parent.resolve() != folder.resolve():
            raise OSError("the transcript folder changed during transcription")
        content = saved.read_text()
        suffix = result["text"].rstrip() + "\n"
        if not content.endswith(suffix):
            raise OSError("saved transcript changed before it could be indexed")
        entry.update(saved_name=saved.name, prefix=content[:-len(suffix)])
    _write_cache_entry(cache / f"{fingerprint}.json", entry)


def _write_cache_entry(target, entry):
    with tempfile.NamedTemporaryFile(mode="w", dir=target.parent, prefix=".entry-",
                                     delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(entry, stream, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


# ------------------------------------------------ saved WhatsApp transcripts

class SavedNote:
    """One saved transcript of a WhatsApp voice note, as its header describes it."""

    def __init__(self, path, label, when, origin):
        self.path, self.label, self.when, self.origin = path, label, when, origin

    @property
    def chat_id(self):
        return self.origin.relative_to(MEDIA.resolve()).parts[0]

    @property
    def sent(self):
        """When the note was sent: its audio's time, as the list shows it.

        Once WhatsApp has dropped the audio, when it was transcribed. That is
        never before it was sent, so such a transcript is only kept longer.
        """
        try:
            return min(self.origin.stat().st_mtime, self.when)
        except OSError:
            return self.when


def saved_notes(folder):
    """Every saved transcript that came from WhatsApp's own voice note folder.

    Decided by the header SpeeGuru wrote and nothing looser, because what is
    listed here can be deleted. Calls, files, dictations, events and anything
    else somebody put in the folder do not match.
    """
    media = MEDIA.resolve()
    found = []
    for path in sorted(folder.glob("*.txt")):
        try:
            if path.is_symlink():
                continue
            with path.open() as stream:
                header = [stream.readline(8192) for _ in range(4)]
            origin = Path(header[2].rstrip("\n"))
            if header[3] != "\n" or origin.suffix != ".opus" or media not in origin.parents \
                    or ".." in origin.parts:
                continue
            when = time.mktime(time.strptime(header[1].split("  ·  ")[0].strip(), "%Y-%m-%d %H:%M"))
        except (OSError, ValueError, OverflowError):
            continue
        found.append(SavedNote(path, header[0].rstrip("\n"), when, origin))
    return found


def _cache_entries(folder):
    """The index entry of each saved transcript: {file name: path of the entry}."""
    entries = {}
    for path in (folder / ".speeguru-cache").glob("*.json"):
        try:
            entries[json.loads(path.read_text())["saved_name"]] = path
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return entries


@contextlib.contextmanager
def _note_lock(entry):
    """Hold the lock transcribe_saved() takes on this note. False when it is in use."""
    if entry is None:
        yield True
        return
    with entry.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True


def old_notes(folder, days, now=None):
    """The saved notes sent more than `days` days ago."""
    limit = (now or time.time()) - days * 86400
    return [note for note in saved_notes(folder) if note.sent < limit]


def delete_old_notes(folder, days, now=None):
    """Delete them, with their index entries. Returns how many went.

    For good and not to the Trash: the point is that the words are gone. One
    that cannot be deleted now is tried again at the next upkeep.
    """
    entries, deleted = _cache_entries(folder), 0
    for note in old_notes(folder, days, now):
        entry = entries.get(note.path.name)
        try:
            with _note_lock(entry) as free:
                if not free:
                    continue
                note.path.unlink()
                if entry is not None:
                    entry.unlink(missing_ok=True)
                deleted += 1
        except OSError:
            continue
    return deleted


def add_note_senders(folder):
    """Name the sender in group transcripts saved before SpeeGuru did.

    Only the label changes, in the first line and the file name; the words and
    the file's date stay. One whose sender WhatsApp does not say is left alone.
    Returns how many were renamed.
    """
    unnamed = [note for note in saved_notes(folder)
               if note.chat_id.endswith("@g.us") and SENDER_MARK not in note.label]
    if not unnamed:
        return 0
    senders = group_senders([note.origin.name for note in unnamed], chat_names())
    entries, renamed = _cache_entries(folder), 0
    for note in unnamed:
        sender = senders.get(note.origin.name)
        if not sender:
            continue
        label = f"{sender}{SENDER_MARK}{note.label}"
        entry = entries.get(note.path.name)
        try:
            with _note_lock(entry) as free:
                if not free:
                    continue
                content = note.path.read_text()
                if not content.startswith(note.label + "\n"):
                    continue
                info = note.path.stat()
                target = _create_transcript(folder, label, note.when,
                                            label + content[len(note.label):])
                try:
                    os.utime(target, ns=(info.st_atime_ns, info.st_mtime_ns))
                    if entry is not None:
                        known = json.loads(entry.read_text())
                        known["prefix"] = label + known["prefix"][len(note.label):]
                        known["saved_name"] = target.name
                        _write_cache_entry(entry, known)
                except BaseException:
                    target.unlink(missing_ok=True)      # the old one still stands
                    raise
                note.path.unlink()
                renamed += 1
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return renamed


# ------------------------------------------------------------------ progress

# What each step of a transcription costs next to the others, so the bar moves
# at an even pace. Seconds on an 80-minute call: 12 to compress it, 11 to check
# for echo, about 170 to transcribe both tracks and 50 to tell the voices
# apart, 67 for the summary. AI clean-up is one model answer per turn, so it
# depends on how the call was spoken; this is a middling guess.
STEP_WEIGHTS = {"prepare": 12, "echo": 11, "transcribe": 170, "speakers": 50,
                "cleanup": 100, "summary": 67}
# The echo step starts as a check only. When there is echo it goes on as the
# removal, which took 215 s on the same call, and the check becomes the first
# ECHO_CHECK_SHARE of the step.
ECHO_REMOVAL_WEIGHT = 215
ECHO_CHECK_SHARE = 0.05


class StepReporter:
    """A run's progress as JSON lines: its plan, then each step as it moves.

    The app decodes these lines in src/event_model.swift. A step
    gets its share of the bar when it starts: its weight over the weights of
    all the steps still to run, applied to what is left of the bar. So a step
    that turns out short gives the rest of the run more room, a skipped one
    leaves no gap, and the bar never goes back.

    Progress is advisory. A line that cannot be written, because the reader
    is gone, is dropped and the transcription goes on. Without a plan, and in
    a step the plan does not have, nothing is printed at all.
    """

    def __init__(self, stream=None):
        self.stream = stream
        self.steps = []
        self.stage = None
        self.message = ""
        self.span = (0.0, 1.0)      # the part of the step's fraction reported now
        self.overall = 0.0
        self.base = 0.0
        self.share = 0.0
        self.last = None            # the last step line, and when it was printed

    def _print(self, line):
        with contextlib.suppress(OSError, ValueError):     # closed pipe, closed file
            print(json.dumps(line), file=self.stream or sys.stdout, flush=True)

    def plan(self, steps):
        """Say which steps this run has; sent again only when they changed."""
        steps = list(steps)
        if steps != self.steps:
            self.steps = steps
            self._print({"stage": "plan", "steps": steps})

    def start(self, stage, message="", weight=None, span=(0.0, 1.0)):
        """Begin a step, finishing the one before it.

        Its fraction is null until something is measured. Starting the same
        step again continues it, with a new message, weight and part of its
        fraction.
        """
        if stage == self.stage:
            self.overall = max(self.overall, self.base + self.share)
        else:
            self.finish()
        if stage not in self.steps:
            return
        weight = weight or STEP_WEIGHTS.get(stage, 1)
        later = sum(STEP_WEIGHTS.get(name, 1)
                    for name in self.steps[self.steps.index(stage) + 1:])
        self.stage, self.message, self.span = stage, message, span
        self.base = self.overall
        self.share = (1.0 - self.base) * weight / (weight + later)
        self._line(span[0] if span[0] > 0 else None)

    def report(self, fraction, message=None):
        """How much of the running step is done, or None when it cannot be said."""
        if self.stage is None:
            return
        if message is not None:
            self.message = message
        if fraction is not None:
            fraction = max(0.0, min(1.0, float(fraction)))
            self.overall = max(self.overall, self.base + self.share * fraction)
            low, high = self.span
            fraction = low + (high - low) * fraction
        self._line(fraction)

    def finish(self):
        """The running step is done, however much of it was needed."""
        if self.stage is None:
            return
        self.overall = max(self.overall, self.base + self.share)
        self._line(1.0)
        self.stage = None

    def complete(self):
        """The whole run is done: the bar is full, whatever was skipped."""
        self.finish()
        if self.last is not None and self.last[0]["overall"] < 1.0:
            self._print(dict(self.last[0], fraction=1.0, overall=1.0))

    def error(self, message):
        self._print({"stage": "error", "message": message})

    def _line(self, fraction):
        line = {"stage": self.stage,
                "fraction": None if fraction is None else round(fraction, 4),
                "overall": round(min(1.0, self.overall), 4), "message": self.message}
        now = time.monotonic()
        if self.last is not None:
            before, then = self.last
            if line == before:
                return
            # As events.Reporter: a line for every half percent or half second.
            if (fraction is not None and before["fraction"] is not None
                    and (line["stage"], line["message"])
                    == (before["stage"], before["message"])
                    and 0.0 < fraction < 1.0
                    and fraction - before["fraction"] < 0.005 and now - then < 0.5):
                return
        self.last = (line, now)
        self._print(line)


def part_of(progress, before, size, total):
    """A callback for one part of a step, from that part's 0 to 1 to the step's."""
    def tell(fraction):
        progress(None if fraction is None or total <= 0
                 else (before + size * fraction) / total)
    return tell


def tell_unmeasured(progress):
    """Say that from here on nothing can be measured."""
    if progress is not None:
        with contextlib.suppress(Exception):
            progress(None)


@contextlib.contextmanager
def progress_lines(wanted):
    """The StepReporter of a --progress-json run, or None without the flag.

    While it runs, standard output belongs to the JSON lines: whatever a
    library prints goes to standard error. Anything that stops the run becomes
    one error line and exit code 1, never a traceback where the app expects
    JSON. Without the flag nothing is changed or caught.
    """
    if not wanted:
        yield None
        return
    report = StepReporter(stream=sys.stdout)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            yield report
        return
    except RuntimeError as error:        # already a sentence the user can act on
        message = " ".join(str(error).split()) or "The transcription failed."
    except SystemExit as stopped:
        if not isinstance(stopped.code, str):
            raise
        message = stopped.code
    except Exception as error:
        detail = " ".join(str(error).split())
        message = f"The recording could not be transcribed: {type(error).__name__}" \
            + (f": {detail}" if detail else "")
        message = message[:300]
    report.error(message)
    sys.exit(1)


def transcribe_saved(path, *, engine="auto", use_daemon=True, language=None,
                     fallback_apple=False, provider=None, label=None, source="file",
                     save=True, retranscribe=False, force_save=False, progress=None):
    """Open a saved result first; only an explicit refresh replaces it.

    Dictation never reads or writes history. A per-audio lock covers lookup,
    inference and publication so simultaneous opens share one completed result.
    Disabling saving still permits reading earlier exports, without new files.
    `progress` is a StepReporter; a result that is only reopened reports nothing.
    """
    path = Path(path).resolve()
    if language is not None:
        language = language.strip().lower()
        if language != "auto" and not re.fullmatch(r"[a-z]{2,3}", language):
            raise RuntimeError("language must be a two- or three-letter code, or auto")
    cfg = history_config()
    folder = Path(cfg["folder"])
    # `force_save` is a batch the user asked to keep: saved even with the
    # history switch off.
    keep = save and (cfg["enabled"] or force_save) and source != "dictation"
    fingerprint = file_fingerprint(path) if source != "dictation" else None

    def run_locked():
        if fingerprint and file_fingerprint(path) != fingerprint:
            raise RuntimeError("the audio changed while opening its history; reopen the note")
        previous = None
        if fingerprint:
            previous = _read_saved_result(folder, fingerprint)
            if previous is None:
                previous = _legacy_saved_result(folder, path)
        if previous is not None and not retranscribe:
            if keep and previous.get("cache_origin") == "legacy-path-and-time":
                try:
                    _write_saved_result(folder, fingerprint, previous)
                except OSError as error:
                    previous["save_error"] = f"transcript index could not be saved: {error}"
            return previous
        override = (previous or {}).get("language_override") if language is None else language
        if override == "auto":
            override = None
        import tidy
        told = {}
        if progress is not None:
            progress.plan(["transcribe"] + (["cleanup"] if tidy.ai_applies(source) else []))
            progress.start("transcribe", "Transcribing")
            told["progress"] = progress.report
        result = transcribe(path, engine=engine, use_daemon=use_daemon,
                            language=override, fallback_apple=fallback_apple,
                            provider=provider,
                            repo=DICTATION_REPO if source == "dictation" else None, **told)
        result.update(cached=False, language_override=override,
                      language_warning=("This Parakeet model detects its own output language; "
                                        "your choice selects the recognition route."
                                        if override and result.get("engine") == "parakeet"
                                        and result.get("model") == PARAKEET_MULTILINGUAL_REPO
                                        else None), saved=None, save_error=None)
        if fingerprint and file_fingerprint(path) != fingerprint:
            raise RuntimeError("the audio changed during transcription; reopen the note")
        if progress is not None:
            progress.start("cleanup", "Cleaning up the text")
        result["text"], result["tidied"] = tidy.tidy_text(result["text"], source=source, **told)
        if keep:
            result["saved"], result["save_error"] = save_transcript(
                result["text"], label or path.stem, source=source,
                language=result.get("language"), engine=result.get("engine"),
                seconds=duration(path), origin=str(path), force=force_save)
            if result["saved"] or (not result["text"].strip()
                                   and (history_config()["enabled"] or force_save)):
                try:
                    _write_saved_result(folder, fingerprint, result)
                except OSError as error:
                    result["save_error"] = f"transcript index could not be saved: {error}"
        if progress is not None:
            progress.complete()
        return result

    if not keep:
        return run_locked()
    try:
        cache = folder / ".speeguru-cache"
        cache.mkdir(parents=True, exist_ok=True, mode=0o700)
        lock = (cache / f"{fingerprint}.lock").open("a")
    except OSError as error:
        # Preserve the existing contract: a history failure cannot lose words.
        keep = False
        result = run_locked()
        result["save_error"] = f"transcript history could not be opened: {error}"
        return result
    with lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return run_locked()


def _track_seconds(path):
    """Length of one track from its header, or 0 when it cannot be read."""
    try:
        import soundfile as sf
        return float(sf.info(str(path)).duration)
    except Exception:
        return 0.0


SILENT_PEAK = 4          # in 16-bit steps: a few LSB of dither is still silence
COMPACT_VERSION = "flac-v1"


def _call_manifest(folder):
    path = Path(folder) / "manifest.json"
    if path.is_symlink():
        raise RuntimeError("the saved call has no readable manifest")
    manifest = json.loads(path.read_text())
    if not isinstance(manifest, dict) or manifest.get("schema") != "speeguru.call-recording/1":
        raise RuntimeError("the saved call has no readable manifest")
    return manifest


def _write_call_manifest(folder, manifest):
    fd, tmp = tempfile.mkstemp(prefix=".manifest-", suffix=".json", dir=folder)
    with os.fdopen(fd, "w") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
    os.replace(tmp, Path(folder) / "manifest.json")


def microphone_only_folder(folder):
    """Recorded without the Mac's sound, per its manifest."""
    try:
        return _call_manifest(folder).get("mode") == "microphone"
    except (OSError, ValueError, RuntimeError):
        return False


def silent_roles(folder):
    """The sides of a call that recorded nothing at all, from its manifest."""
    try:
        tracks = _call_manifest(folder).get("tracks") or {}
    except (OSError, ValueError, RuntimeError):
        return set()
    roles = {"mic": "me", "system": "other"}
    return {roles[name] for name, info in tracks.items()
            if name in roles and isinstance(info, dict) and info.get("silent") is True}


def _flac_copy(source, target, progress=None):
    """Copy one 16-bit WAV to FLAC losslessly. Returns (frames, peak).

    `progress` is called with the share copied, 0 to 1.
    """
    import numpy as np
    import soundfile as sf
    peak = 0
    frames = 0
    with sf.SoundFile(str(source)) as src, sf.SoundFile(
            str(target), "w", samplerate=src.samplerate, channels=src.channels,
            format="FLAC", subtype="PCM_16") as dst:
        for block in src.blocks(blocksize=1 << 16, dtype="int16", always_2d=True):
            if len(block):
                peak = max(peak, int(np.abs(block.astype(np.int32)).max()))
                frames += len(block)
                dst.write(block)
                if progress is not None:
                    with contextlib.suppress(Exception):
                        progress(frames / max(src.frames, 1))
    return frames, peak


def compaction_pending(folder):
    """True when compact_call has a WAV track of this call to compress."""
    folder = Path(folder).expanduser()
    try:
        if _call_manifest(folder).get("compacted") == COMPACT_VERSION:
            return False
    except (OSError, ValueError, RuntimeError):
        return False
    return any((folder / name).is_file() and not (folder / name).is_symlink()
               for name in ("mic.wav", "system.wav"))


def compact_call(folder, history_folder=None, progress=None):
    """Shrink a finished call's tracks without losing a sample.

    The recorder writes 48 kHz 16-bit WAV, about 0.7 GB an hour for stereo
    Mac audio, and the same whether anyone spoke or not: a call where only
    the microphone was used left a gigabyte of silence. Each track is
    rewritten as FLAC, which is lossless, a fraction of the size for speech
    and next to nothing for silence; a side that recorded nothing is marked
    silent so it is never transcribed. The echo-cancelled copy was made from
    the old files, so it is removed and rebuilt from the FLAC tracks. A transcript already saved for this call stays attached to
    it. Safe to run twice, and on a call still being transcribed elsewhere:
    a lock in the folder serialises the two. `progress` is called with the
    share of both tracks compressed, 0 to 1.
    """
    folder = Path(folder).expanduser().resolve()
    lock_path = folder / ".compact.lock"
    with open(lock_path, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = _call_manifest(folder)
        if manifest.get("compacted") == COMPACT_VERSION:
            return {"compacted": False, "reason": "already compacted"}
        if not any((folder / name).is_file() for name in ("mic.wav", "system.wav")):
            return {"compacted": False, "reason": "no WAV tracks"}

        old_fingerprint = None
        try:
            _, old_tracks, _ = call_recording(folder, allow_incomplete=True)
            old_fingerprint = call_fingerprint(old_tracks)
        except Exception:
            pass

        before = 0
        after = 0
        tracks = manifest.get("tracks") if isinstance(manifest.get("tracks"), dict) else {}
        manifest["tracks"] = tracks
        sizes = {name: (folder / f"{name}.wav").stat().st_size for name in ("mic", "system")
                 if (folder / f"{name}.wav").is_file()
                 and not (folder / f"{name}.wav").is_symlink()}
        copied = 0
        for name in ("mic", "system"):
            wav = folder / f"{name}.wav"
            if wav.is_symlink() or not wav.is_file():
                continue
            told = None if progress is None else part_of(
                progress, copied, sizes.get(name, 0), sum(sizes.values()))
            copied += sizes.get(name, 0)
            flac = folder / f"{name}.flac"
            fd, tmp = tempfile.mkstemp(prefix=f".{name}-", suffix=".flac", dir=folder)
            os.close(fd)
            try:
                frames, peak = _flac_copy(wav, tmp, told)
                import soundfile as sf
                if sf.info(tmp).frames != frames or sf.info(str(wav)).frames != frames:
                    raise RuntimeError(f"{name} track did not convert completely")
                before += wav.stat().st_size
                os.replace(tmp, flac)
            except Exception:
                # An unreadable track stays exactly as recorded; the other
                # one is still compacted.
                Path(tmp).unlink(missing_ok=True)
                continue
            except BaseException:
                Path(tmp).unlink(missing_ok=True)
                raise
            after += flac.stat().st_size
            wav.unlink()
            info = tracks.get(name) if isinstance(tracks.get(name), dict) else {}
            info.update(file=flac.name, encoding="FLAC, 16-bit, lossless",
                        silent=peak <= SILENT_PEAK)
            tracks[name] = info

        import echo_cancel
        for cache_name in (echo_cancel.OUTPUT_NAME, echo_cancel.LEGACY_OUTPUT_NAME,
                           echo_cancel.SIDECAR_NAME):
            cached = folder / cache_name
            if cached.is_file() and not cached.is_symlink():
                before += cached.stat().st_size
                cached.unlink()
        (folder / DIGEST_CACHE_NAME).unlink(missing_ok=True)
        # Re-read before writing: only the track entries and the marker are
        # ours to change. Marked compacted only once no WAV is left, so a
        # track that failed is tried again next time.
        fresh = _call_manifest(folder)
        fresh_tracks = fresh.get("tracks") if isinstance(fresh.get("tracks"), dict) else {}
        fresh_tracks.update(tracks)
        fresh["tracks"] = fresh_tracks
        if not any((folder / name).exists() for name in ("mic.wav", "system.wav")):
            fresh["compacted"] = COMPACT_VERSION
        _write_call_manifest(folder, fresh)

        moved = False
        if old_fingerprint:
            moved = _move_saved_result(old_fingerprint, folder, history_folder)
        return {"compacted": True, "bytes_before": before, "bytes_after": after,
                "silent": sorted(silent_roles(folder)), "transcript_kept": moved}


def _move_saved_result(old_fingerprint, folder, history_folder=None):
    """Re-key a saved call transcript after its audio was re-encoded."""
    try:
        history = Path(history_folder or history_config()["folder"])
        cache = history / ".speeguru-cache"
        entry_path = cache / f"{old_fingerprint}.json"
        if not entry_path.is_file():
            return False
        _, tracks, _ = call_recording(folder, allow_incomplete=True)
        new_fingerprint = call_fingerprint(tracks)
        entry = json.loads(entry_path.read_text())
        entry["audio_sha256"] = new_fingerprint
        fd, tmp = tempfile.mkstemp(prefix=".entry-", dir=cache)
        with os.fdopen(fd, "w") as stream:
            json.dump(entry, stream, ensure_ascii=False)
            stream.write("\n")
        os.replace(tmp, cache / f"{new_fingerprint}.json")
        return True
    except Exception:
        return False


def compact_all_calls(root=None):
    """Compact every finished recording that still has WAV tracks."""
    root = Path(root or Path.home() / "Documents" / "SpeeGuru Recordings")
    results = {}
    if not root.is_dir():
        return results
    for folder in sorted(root.iterdir()):
        if folder.is_symlink() or not folder.is_dir():
            continue
        if not (folder / "manifest.json").is_file():
            continue                       # still recording, or not ours
        try:
            results[folder.name] = compact_call(folder)
        except Exception as error:
            results[folder.name] = {"compacted": False, "reason": f"{type(error).__name__}: {error}"}
    return results


def call_problem(folder):
    """Why a saved call is marked incomplete, in one line, or None."""
    try:
        manifest = json.loads((Path(folder) / "manifest.json").read_text())
    except (OSError, ValueError):
        return "its manifest is unreadable"
    if not isinstance(manifest, dict):
        return "its manifest is unreadable"
    errors = manifest.get("errors")
    if errors:
        first = errors[0] if isinstance(errors, list) else errors
        return str(first)[:160]
    if manifest.get("complete") is not True:
        return "the recording did not finish cleanly"
    return None


def call_recording(folder, allow_incomplete=False):
    """Validate one recorder-owned folder without following track symlinks.

    An incomplete recording is refused unless `allow_incomplete`: then
    whatever track has audio is used, so an hour of a call is never lost to a
    glitch at the end of it.
    """
    folder = Path(folder).expanduser()
    if folder.is_symlink() or not folder.is_dir():
        raise RuntimeError("the saved call folder is missing or unsafe")
    manifest_path = folder / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise RuntimeError("the saved call has no readable manifest")
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, ValueError) as error:
        raise RuntimeError(f"the saved call manifest is unreadable: {error}") from error
    if (not isinstance(manifest, dict)
            or manifest.get("schema") != "speeguru.call-recording/1"):
        raise RuntimeError("the saved call is incomplete and cannot be merged")
    incomplete = manifest.get("complete") is not True or bool(manifest.get("errors"))
    if incomplete and not allow_incomplete:
        raise RuntimeError("the saved call is incomplete and cannot be merged")
    tracks = []
    # A microphone-only recording has one track and never had a system.wav.
    roles = (("me", "mic"),) if manifest.get("mode") == "microphone" \
        else (("me", "mic"), ("other", "system"))
    for role, stem in roles:
        # A compacted call keeps FLAC; an older one, or one not compacted yet,
        # the recorder's WAV.
        flac = folder / f"{stem}.flac"
        filename = flac.name if flac.is_file() and not flac.is_symlink() else f"{stem}.wav"
        path = folder / filename
        if path.is_symlink():
            raise RuntimeError(f"the saved call is missing {filename}")
        if not path.is_file() or (incomplete and _track_seconds(path) < 0.5):
            if incomplete:
                continue
            raise RuntimeError(f"the saved call is missing {filename}")
        tracks.append((role, path))
    if not tracks:
        raise RuntimeError("neither side of this call has audio to transcribe")
    seconds = manifest.get("duration_seconds")
    if (not isinstance(seconds, (int, float)) or isinstance(seconds, bool)
            or not math.isfinite(seconds) or seconds <= 0):
        if not incomplete:
            raise RuntimeError("the saved call duration is invalid")
        seconds = max(_track_seconds(path) for _, path in tracks)
    return folder.resolve(), tracks, float(seconds)


DIGEST_CACHE_NAME = ".speeguru-digests.json"


def cached_audio_fingerprint(path):
    """SHA-256 of one call track, remembered beside it by size and mtime.

    Reopening a saved call used to read every byte of both tracks two or
    three times, which for an hour-long call is seconds of "Opening…" before
    a transcript that is already on disk. A track whose size and modification
    time are unchanged is not re-read. The recorder never rewrites a finished
    track, so the shortcut only skips work, never a real change.
    """
    path = Path(path)
    cache = path.parent / DIGEST_CACHE_NAME
    try:
        stat = path.stat()
    except OSError:
        return audio_fingerprint(path)
    key = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    known = {}
    try:
        if not cache.is_symlink():
            known = json.loads(cache.read_text())
        entry = known.get(path.name) if isinstance(known, dict) else None
        if (isinstance(entry, dict) and entry.get("size") == key["size"]
                and entry.get("mtime_ns") == key["mtime_ns"]
                and re.fullmatch(r"[0-9a-f]{64}", str(entry.get("sha256")))):
            return entry["sha256"]
    except (OSError, ValueError):
        known = {}
    digest = audio_fingerprint(path)
    if not isinstance(known, dict):
        known = {}
    known[path.name] = dict(key, sha256=digest)
    try:
        fd, tmp = tempfile.mkstemp(prefix=".digests-", suffix=".json", dir=path.parent)
        with os.fdopen(fd, "w") as stream:
            json.dump(known, stream)
        os.replace(tmp, cache)
    except OSError:
        pass
    return digest


def call_digests(tracks):
    """SHA-256 of each track by role; hours of audio, so computed sparingly."""
    return {role: cached_audio_fingerprint(path) for role, path in tracks}


def call_screenshots(folder, manifest):
    """The pictures taken during a call: `[{"seconds", "path"}]`, in time order.

    `seconds` is on the tracks' clock and `path` the full path the transcript
    shows. An entry that is malformed, names anything but a file of the
    call's own folder, or whose picture was deleted since, is left out: a
    line that opens nothing is worse than none.
    """
    folder = Path(folder).resolve()
    listed = manifest.get("screenshots")
    found = []
    for entry in listed if isinstance(listed, list) else []:
        if not isinstance(entry, dict):
            continue
        name, seconds = entry.get("file"), entry.get("seconds")
        if (not isinstance(name, str) or Path(name).name != name
                or not isinstance(seconds, (int, float)) or isinstance(seconds, bool)
                or not math.isfinite(seconds)):
            continue
        path = folder / name
        if path.is_symlink() or not path.is_file():
            continue
        found.append({"seconds": float(seconds), "path": str(path)})
    return sorted(found, key=lambda shot: shot["seconds"])


def call_fingerprint(tracks, digests=None):
    # v2: the far side's echo is removed from the microphone before Me is
    # transcribed, so a transcript saved before that, with the far side's
    # words given to Me, is not reused. Screenshots are not part of it: they
    # are taken while the call is recorded and never change after it, and
    # every transcript saved before there were any must still open.
    import echo_cancel
    digests = digests or call_digests(tracks)
    digest = hashlib.sha256(b"speeguru-labelled-call-v2\0"
                            + echo_cancel.VERSION.encode() + b"\0")
    for role, _ in tracks:
        digest.update(role.encode() + b"\0")
        digest.update(bytes.fromhex(digests[role]))
    return digest.hexdigest()


def merge_call_segments(mic_segments, system_segments, join_gap=0.75, transform=None,
                        labels=True, progress=None, screenshots=None):
    """Merge aligned track sentences into chronological Me and Other turns.

    `screenshots` are call_screenshots', placed as merge_spans describes.
    """
    spans = []
    for speaker, priority, segments in (("Me", 0, mic_segments),
                                        ("Other", 1, system_segments)):
        for segment in clean_segments(segments):
            spans.append({"speaker": speaker, "start": segment["start"],
                          "end": segment["end"], "text": segment["text"],
                          "priority": priority})
    return merge_spans(spans, join_gap=join_gap, transform=transform, labels=labels,
                       progress=progress, screenshots=screenshots)


def call_stamp(seconds):
    """A turn's start as the transcript shows it: 04:05, or 1:02:03."""
    whole = max(0, int(seconds))
    if whole >= 3600:
        return f"{whole // 3600}:{(whole // 60) % 60:02d}:{whole % 60:02d}"
    return f"{whole // 60:02d}:{whole % 60:02d}"


def turn_header(turn, labels=True):
    """The line above a turn's words: its start, and who speaks when that is known."""
    stamp = f"[{call_stamp(turn['start'])}]"
    # One microphone in a room hears everyone: no Me or Other to name.
    return f"{stamp} {turn['speaker']}" if labels else stamp


def turns_text(turns, labels=True):
    """The turns as a transcript of words only, without any screenshot."""
    return "\n\n".join(f"{turn_header(turn, labels)}\n{turn['text']}" for turn in turns)


def screenshot_line(shot):
    """A picture as the transcript shows it: when, and the full path to open."""
    return f"[Screenshot {call_stamp(shot['seconds'])}: {shot['path']}]"


def _around_screenshots(spans, shots):
    """One turn's words cut at its screenshots: strings and shots, in order.

    A picture goes after the last sentence that had started when it was
    taken, so the sentence spoken over it stays whole.
    """
    pieces = []
    rest = list(spans)                   # by start, as the turn was made
    for shot in shots:
        started = sum(1 for span in rest if span["start"] <= shot["seconds"])
        if started:
            pieces.append(" ".join(span["text"] for span in rest[:started]))
            rest = rest[started:]
        pieces.append(shot)
    if rest:
        pieces.append(" ".join(span["text"] for span in rest))
    return pieces


def merge_spans(spans, join_gap=0.75, transform=None, labels=True, progress=None,
                screenshots=None):
    """Labelled spans of speech as chronological turns and their text.

    Each span has speaker, start, end, text and priority (the microphone
    first when two start together). A span split by voice also has `voice`,
    the id of who said it: neighbouring spans join into one turn only within
    one voice, and the turn keeps that id so its label can be renamed later.
    `progress` is called with the share of turns `transform` has done, 0 to 1.

    `screenshots` ([{seconds, path}]) appear in the text only, never in the
    turns: those are what the speaker list and its renames walk. A picture is
    a line of its own inside the turn that spans its moment, the longest one
    when several do, since a "yes" does not own the slide. `transform` is
    given the words before and after it separately and never the line itself.
    With nobody speaking then, or once clean-up has emptied that turn, the
    picture is a block of its own between its neighbours.
    """
    spans = sorted(spans, key=lambda item: (item["start"], item["priority"], item["end"]))
    turns = []
    said = []                            # the spans each turn is made of
    for span in spans:
        if (turns and turns[-1]["speaker"] == span["speaker"]
                and turns[-1].get("voice") == span.get("voice")
                and span["start"] <= turns[-1]["end"] + join_gap):
            turns[-1]["text"] = f"{turns[-1]['text']} {span['text']}".strip()
            turns[-1]["end"] = max(turns[-1]["end"], span["end"])
            said[-1].append(span)
        else:
            turns.append({key: span[key] for key in ("speaker", "start", "end", "text")})
            if span.get("voice") is not None:
                turns[-1]["voice"] = span["voice"]
            said.append([span])

    inside = [[] for _ in turns]
    alone = []
    for shot in sorted(screenshots or [], key=lambda shot: shot["seconds"]):
        around = [i for i, turn in enumerate(turns)
                  if turn["start"] <= shot["seconds"] <= turn["end"]]
        if around:
            inside[max(around, key=lambda i: turns[i]["end"] - turns[i]["start"])].append(shot)
        else:
            alone.append(shot)
    # Every turn as its pieces: strings of words, and shots between them.
    pieces = [_around_screenshots(spoken, shots) if shots else [turn["text"]]
              for turn, spoken, shots in zip(turns, said, inside)]

    if transform:
        total = sum(isinstance(piece, str) for parts in pieces for piece in parts)
        done = 0
        for parts in pieces:
            for i, piece in enumerate(parts):
                if not isinstance(piece, str):
                    continue
                parts[i] = transform(piece)
                done += 1
                if progress is not None:
                    with contextlib.suppress(Exception):
                        progress(done / total)

    kept = []
    blocks = []                          # (when, text), the pictures alone among them
    for turn, parts, shots in zip(turns, pieces, inside):
        if shots:
            # No blank line inside a block: renaming a speaker finds the next
            # header by the blank line before it.
            parts = [part.strip() if isinstance(part, str) else part for part in parts]
            parts = [part for part in parts if part]
        turn["text"] = " ".join(part for part in parts if isinstance(part, str))
        if transform and not turn["text"].strip():
            alone.extend(shots)
            continue
        kept.append(turn)
        lines = [part if isinstance(part, str) else screenshot_line(part) for part in parts]
        blocks.append((turn["start"], "\n".join([turn_header(turn, labels), *lines])))
    blocks += [(shot["seconds"], screenshot_line(shot)) for shot in alone]
    blocks.sort(key=lambda block: block[0])
    return kept, "\n\n".join(block for _, block in blocks)


def microphone_for_me(folder, mic, system, digests, report):
    """`(path, cleaned)`: the microphone track that Me is transcribed from.

    A copy already cleaned of echo is used at once. Otherwise the far side is
    looked for in the microphone, and only a call that has it there goes
    through the canceller, minutes of work that on headphones change nothing.
    Without echo it is the track as recorded, and `cleaned` is None. A check
    that fails decides nothing: the canceller runs, as it always did.
    """
    import echo_cancel
    sources = {"mic": digests["me"], "system": digests["other"]}
    kept = echo_cancel.kept_mic(folder, sources)
    if kept is not None:
        return kept
    try:
        echo = echo_cancel.has_speaker_echo(mic, system, progress=report.report)
    except Exception:
        echo = True
    if not echo:
        return mic, None
    report.start("echo", "Removing speaker echo", weight=ECHO_REMOVAL_WEIGHT,
                 span=(ECHO_CHECK_SHARE, 1.0))
    return echo_cancel.cleaned_mic(folder, mic, system, sources=sources,
                                   progress=report.report)


def call_steps(folder, tracks, summarize=True):
    """The steps transcribing this call takes, in order, as it stands now."""
    import tidy
    audible = {role for role, _ in tracks} - silent_roles(folder)
    steps = ["echo"] if audible == {"me", "other"} else []
    steps.append("transcribe")
    try:
        import speakers
        if speakers.locate_model(sys.modules[__name__]) is not None:
            steps.append("speakers")
    except Exception:
        pass                # the split itself is skipped the same way
    if tidy.ai_applies("call"):
        steps.append("cleanup")
    if summarize and tidy.summaries_ready():
        steps.append("summary")
    return steps


def transcribe_call(folder, *, engine="parakeet", use_daemon=True,
                    language=None, fallback_apple=True, provider=None,
                    transcriber=None, digests=None, allow_incomplete=False,
                    progress=None):
    """Transcribe and merge a saved pair in memory without caching its words.

    `digests` are the tracks' SHA-256 when the caller has just verified them.
    `progress` is a StepReporter whose plan the caller has made. With
    screenshots in the text, the result also has `_words`, the transcript
    without them, for the summary; the caller removes it.
    """
    folder, tracks, audio_seconds = call_recording(folder, allow_incomplete)
    if language is not None:
        language = language.strip().lower()
        if language != "auto" and not re.fullmatch(r"[a-z]{2,3}", language):
            raise RuntimeError("language must be a two- or three-letter code, or auto")
        if language == "auto":
            language = None
    digests = digests or call_digests(tracks)
    fingerprint = call_fingerprint(tracks, digests)
    run_track = transcriber or transcribe_timed
    # The microphone also hears the far side through the Mac's speakers.
    # Transcribed as recorded, their words would come back a second time as Me.
    import echo_cancel
    report = progress or StepReporter()      # without a plan it prints nothing
    paths = dict(tracks)
    # A side that recorded nothing has nothing to say, and with silent Mac
    # audio there is no echo to remove either.
    for role in silent_roles(folder):
        if len(paths) > 1:
            paths.pop(role, None)
    cleaned = None
    warning = None
    if "me" in paths and "other" in paths:
        report.start("echo", "Checking for speaker echo", span=(0.0, ECHO_CHECK_SHARE))
        try:
            paths["me"], cleaned = microphone_for_me(
                folder, paths["me"], paths["other"], digests, report)
        except Exception:
            # A complete call must be cancelled; a damaged one is still worth
            # reading, with the far side possibly repeated under Me.
            if not allow_incomplete:
                raise
            warning = "Echo could not be removed, so some of Other may also appear as Me."
    results = {}
    report.start("transcribe", "Transcribing")
    # Recognition takes as long as the audio is, so each track's part of the
    # step is its length.
    lengths = {role: _track_seconds(path) or 1.0 for role, path in paths.items()}
    heard = 0.0
    for role, path in paths.items():
        part = part_of(report.report, heard, lengths[role], sum(lengths.values()))
        told = {} if progress is None else {"progress": part}
        results[role] = run_track(
            path, engine=engine, use_daemon=use_daemon, language=language,
            fallback_apple=fallback_apple, provider=provider, **told)
        part(1.0)
        heard += lengths[role]
    if (call_fingerprint(tracks) != fingerprint
            or (cleaned is not None
                and echo_cancel.file_digest(paths["me"]) != cleaned["output"])):
        raise RuntimeError("the call audio changed during transcription")
    import tidy
    steps = set()

    def tidy_turn(words):
        tidied, done = tidy.tidy_text(words, source="call")
        steps.update(done)
        return tidied

    try:
        manifest = _call_manifest(folder)
    except (OSError, ValueError, RuntimeError):
        manifest = {}
    microphone_only = manifest.get("mode") == "microphone"
    screenshots = call_screenshots(folder, manifest)
    # Each track is split into voices: a room heard by the microphone, or a
    # group on the call, is more than one Me and one Other. Anything that
    # stops the split leaves the transcript as it always was.
    split, listing, token = None, None, None
    report.start("speakers", "Telling the speakers apart")
    told = {} if progress is None else {"progress": report.report}
    try:
        import speakers
        split = speakers.split_call(sys.modules[__name__], folder, paths, results,
                                    manifest=manifest, **told)
    except Exception as error:
        print(f"[speakers not told apart: {type(error).__name__}: {error}]", file=sys.stderr)
        split = None
    report.start("cleanup", "Cleaning up the text")
    if split:
        turns, text = merge_spans(split["spans"], transform=tidy_turn,
                                  progress=report.report, screenshots=screenshots)
        listing = speakers.describe(split, turns)
        if len(listing) < 2:
            # Clean-up emptied every turn of all voices but one.
            split, listing = None, None
    if split:
        try:
            token = speakers.save_split(folder, split, turns)
        except OSError as error:
            print(f"[speaker split not kept: {error}]", file=sys.stderr)
    else:
        try:
            import speakers
            speakers.remove_split(folder)
        except Exception:
            pass
        turns, text = merge_call_segments(
            (results.get("me") or {}).get("segments"),
            (results.get("other") or {}).get("segments"), transform=tidy_turn,
            labels=not microphone_only, progress=report.report,
            screenshots=screenshots)
    if split and split.get("note"):
        warning = split["note"] + (" " + warning if warning else "")
    problem = call_problem(folder) if allow_incomplete else None
    if problem:
        sides = (("me", "your microphone"),) if microphone_only_folder(folder) \
            else (("me", "your microphone"), ("other", "the Mac audio"))
        missing = [name for role, name in sides if role not in paths]
        note = f"This recording is incomplete ({problem})."
        if missing:
            note += f" Nothing was recorded from {' or '.join(missing)}."
        warning = note + (" " + warning if warning else "")
    engines = list(dict.fromkeys(result.get("engine") or "?"
                                 for result in results.values()))
    languages = list(dict.fromkeys(result.get("language")
                                   for result in results.values()
                                   if result.get("language")))
    result = {
        "text": text, "turns": turns, "audio_seconds": audio_seconds,
        "engine": "call:" + "+".join(engines),
        "language": languages[0] if len(languages) == 1 else "mixed",
        "language_override": language, "language_warning": warning,
        "cached": False, "saved": None, "save_error": None,
        "tidied": sorted(steps),
    }
    if screenshots:
        result["_words"] = turns_text(turns, labels=bool(split) or not microphone_only)
    if listing and token:
        # Only a split kept beside the tracks can be renamed later; the token
        # ties the saved transcript to it.
        result["speakers"] = listing
        result["speaker_split"] = token
    return result


def transcribe_saved_call(folder, *, engine="parakeet", use_daemon=True,
                          language=None, fallback_apple=True, provider=None,
                          label=None, save=True, retranscribe=False,
                          transcriber=None, allow_incomplete=False, summarize=True,
                          progress=None):
    """Reuse or save one labelled call transcript under the history policy.

    `progress` is a StepReporter; a transcript that is only reopened reports
    nothing.
    """
    told = {}
    prepared = []
    # Compressing the tracks takes seconds, so it is a step of its own, but
    # only of a run that goes on to transcribe. Whether a saved transcript
    # would be reopened instead is known by the tracks' digests, which are
    # kept beside them: compact_call uses the same ones, not a second read.
    if (progress is not None and compaction_pending(folder)
            and (retranscribe or not has_saved_call_transcript(folder))):
        try:
            found, recorded, _ = call_recording(folder, allow_incomplete)
        except RuntimeError:
            pass                # refused below, with the reason
        else:
            planned = call_steps(found, recorded, summarize)

            def preparing(fraction):
                # Said only once the compressing is really happening here. When
                # this call is already being compressed and transcribed by
                # another run, this one waits for it, and a step of its own
                # would hide the other's from the window.
                if not prepared:
                    prepared.append("prepare")
                    progress.plan(prepared + planned)
                    progress.start("prepare", "Preparing the audio")
                progress.report(fraction)
            told["progress"] = preparing
    try:
        compact_call(folder, **told)
    except Exception:
        pass        # a call that cannot be compacted is still transcribed as it is
    folder, tracks, audio_seconds = call_recording(folder, allow_incomplete)
    fingerprint = call_fingerprint(tracks)
    cfg = history_config()
    history_folder = Path(cfg["folder"])
    keep = save and cfg["enabled"]

    def run_locked():
        digests = call_digests(tracks)
        if call_fingerprint(tracks, digests) != fingerprint:
            raise RuntimeError("the call audio changed while opening its transcript")
        previous = _read_saved_result(history_folder, fingerprint)
        if previous is not None and not retranscribe:
            return previous
        if progress is not None:
            # Compressing also finds a side that recorded nothing, so the plan
            # made before it can have changed.
            progress.plan(prepared + call_steps(folder, tracks, summarize))
        result = transcribe_call(
            folder, engine=engine, use_daemon=use_daemon, language=language,
            fallback_apple=fallback_apple, provider=provider,
            transcriber=transcriber, digests=digests,
            allow_incomplete=allow_incomplete, progress=progress)
        # A summary is made from what was said: file paths are not words, and a
        # recording with nothing but pictures has nothing to sum up. Taken out
        # here, before the result is saved or printed.
        words = result.pop("_words", result["text"])
        # An echo-cancelled microphone stays beside the tracks as FLAC, so
        # transcribing this call again skips rebuilding it.
        result["summary"] = None
        if summarize and words.strip():
            import tidy
            if tidy.summaries_ready():
                summary_told = {}
                if progress is not None:
                    progress.start("summary", "Writing the summary")
                    summary_told["progress"] = progress.report
                try:
                    result["summary"] = tidy.summarize_call(
                        words, result.get("language"), **summary_told)
                except Exception:
                    result["summary"] = None    # a transcript without one is still a transcript
        if keep:
            result["saved"], result["save_error"] = save_transcript(
                result["text"], label or folder.name, source="file",
                language=result.get("language"), engine=result.get("engine"),
                seconds=audio_seconds, origin=str(folder),
                preamble=result.get("summary"))
        if not (result.get("saved") and result.get("speaker_split")):
            # The speaker list offers renaming, which needs the saved
            # transcript and its split; without both it is left out.
            result.pop("speakers", None)
            result.pop("speaker_split", None)
        if keep:
            if result["saved"] or (not result["text"].strip()
                                   and history_config()["enabled"]):
                try:
                    _write_saved_result(history_folder, fingerprint, result)
                except OSError as error:
                    result["save_error"] = f"transcript index could not be saved: {error}"
                    result.pop("speakers", None)    # not renamable without the index
                    result.pop("speaker_split", None)
        if progress is not None:
            progress.complete()
        return result

    if not keep:
        return run_locked()
    try:
        cache = history_folder / ".speeguru-cache"
        cache.mkdir(parents=True, exist_ok=True, mode=0o700)
        lock = (cache / f"{fingerprint}.lock").open("a")
    except OSError as error:
        keep = False
        result = run_locked()
        result["save_error"] = f"transcript history could not be opened: {error}"
        return result
    with lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return run_locked()




def parakeet_repo_for(lang, english=None, romanian=None):
    """The local model for one selected language.

    Dictation supplies its menu language explicitly, so English can use a model
    chosen for English rather than the multilingual one, and Romanian likewise.
    Unknown language is deliberately sent to the multilingual model: forced
    command-line comparisons may not run language identification first, and a
    single-language model must never receive another language.

    The multilingual 0.6B covers English and Romanian too, making it a
    comparison option for both without downloading another model.

    A language the multilingual model does not have goes to a catalogue model
    that does, but only once that model is on disk. Routing never fetches one of
    those extras: choosing to spend gigabytes on Japanese is a decision made in
    the menu, in advance, not one taken by speaking a sentence. The two models
    named above are the exception, and the only download this tool starts by
    itself, because without them there is no local engine at all. Romanian's
    chosen model is treated the same way: it is a default, not an extra.
    """
    if lang == "en":
        choice = english or engine_config()["english"]
        return ENGLISH_MODELS.get(choice,
                                  ENGLISH_MODELS[DEFAULT_ENGLISH_MODEL]).repo
    if lang == "ro":
        choice = romanian or engine_config()["romanian"]
        return ROMANIAN_MODELS.get(choice,
                                   ROMANIAN_MODELS[DEFAULT_ROMANIAN_MODEL]).repo
    if lang and lang not in PARAKEET_LANGS:
        extra = downloaded_model_for(lang)
        if extra:
            return extra.repo
    return PARAKEET_MULTILINGUAL_REPO


def downloaded_model_for(lang):
    """The smallest model on disk that covers this language, or None.

    Smallest rather than best, because these are the extras: one model per
    language in practice, and where there is ever a choice the cheap one is the
    honest default for something the router reached on its own.
    """
    have = [m for m in LOCAL_MODELS.values()
            if m.covers(lang) and model_is_cached(m.repo)]
    return min(have, key=lambda m: m.download) if have else None


def parakeet_langs():
    """Every language the local engine can actually handle right now.

    The European set is always in it: the multilingual model is the one the
    router falls back to, and it is downloaded on first use. Anything else is in
    the set only while its model is on disk, so a language cannot appear in the
    menu as locally supported and then fail because nothing was downloaded.
    """
    langs = set(PARAKEET_LANGS)
    for m in LOCAL_MODELS.values():
        if model_is_cached(m.repo):
            langs.update(m.languages)
    return langs


def _release_mlx_memory():
    """Ask both Python and MLX to release weights no longer referenced."""
    gc.collect()
    try:
        import mlx.core as mx
        mx.clear_cache()
    except Exception:
        pass


def hf_cache_dir(repo):
    """Where Hugging Face keeps this repository on this Mac.

    Resolved the way huggingface_hub resolves it, variable by variable, so a
    cache moved with HF_HUB_CACHE is the one counted and removed rather than
    an empty default beside it. Read from the environment on every call
    instead of from huggingface_hub.constants, which fixes the answer at import.
    """
    env = os.environ
    hub = env.get("HF_HUB_CACHE") or env.get("HUGGINGFACE_HUB_CACHE")
    if hub:
        hub = Path(hub).expanduser()
    else:
        root = env.get("HF_HOME") or Path(
            env.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "huggingface"
        root = Path(root).expanduser()
        hub = root / "hub" if (root / "hub").exists() else root
    return hub / f"models--{repo.replace('/', '--')}"


def model_for_repo(repo):
    return next((m for m in LOCAL_MODELS.values() if m.repo == repo), None)


def converted_root(repo):
    """Every converted revision of one .nemo repository."""
    return CONVERTED_MODELS / repo.replace("/", "--")


def converted_dir(m):
    """The MLX directory for the pinned revision of a .nemo model.

    Named by revision so that moving the pin converts afresh instead of loading
    weights that no longer match the catalogue's hash.
    """
    return converted_root(m.repo) / m.revision


def model_source(repo):
    """What `parakeet_mlx.from_pretrained` should be handed for this model:
    the repository for an MLX one, the converted directory for a .nemo one."""
    m = model_for_repo(repo)
    return str(converted_dir(m)) if m and m.nemo else repo


class ModelBusy(RuntimeError):
    """Another process is downloading, converting or loading this model."""


class model_lock:
    """One model, one writer: download, conversion, loading and removal of a
    repository are serialised across every SpeeGuru process.

    The daemon converts a .nemo on first use while the menu may be downloading
    the same model, and removal may be asked for in the middle of either. The
    lock file lives outside the model's own directories, so deleting a model
    never deletes the lock that is protecting the deletion.
    """

    def __init__(self, repo, wait=True):
        self.path = CONVERTED_MODELS.parent / "locks" / \
            f"{repo.replace('/', '--')}.lock"
        self.wait = wait
        self.stream = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a")
        try:
            fcntl.flock(self.stream, fcntl.LOCK_EX |
                        (0 if self.wait else fcntl.LOCK_NB))
        except BlockingIOError:
            self.stream.close()
            raise ModelBusy("the model is being downloaded or loaded; "
                            "try again when that finishes") from None
        return self

    def __exit__(self, *exc):
        fcntl.flock(self.stream, fcntl.LOCK_UN)
        self.stream.close()


def model_is_cached(repo):
    """Whether a model is already downloaded, checked without downloading it.

    The menu has to say which choices are free and which one costs gigabytes of
    somebody's connection, and asking Hugging Face would defeat the purpose.
    A snapshot directory holding at least one weights file is the test; an
    interrupted download leaves the directory but not the weights. A .nemo
    model counts only once converted, since the .nemo alone cannot be loaded.
    """
    m = model_for_repo(repo)
    if m and m.nemo:
        target = converted_dir(m)
        return (target / "config.json").is_file() and \
            (target / "model.safetensors").is_file()
    snapshots = hf_cache_dir(repo) / "snapshots"
    if not snapshots.is_dir():
        return False
    return any(any(s.glob("*.safetensors")) or any(s.glob("*.npz"))
               for s in snapshots.iterdir() if s.is_dir())


def model_disk_bytes(repo):
    """What this model actually occupies, counted once.

    Hugging Face stores the file in `blobs/` and points at it from `snapshots/`
    with a symlink, so walking the whole directory and adding up what `stat`
    reports would count every weight twice. Only real files are counted, and a
    half-finished download is counted too: those bytes are on the disk whatever
    the state of the download that left them there.
    """
    total = 0
    for root in (hf_cache_dir(repo), converted_root(repo)):
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if path.is_symlink() or not path.is_file():
                continue
            try:
                total += path.stat().st_size
            except OSError:
                pass
    return total


def gb(n):
    """Bytes as the menu says them. Two digits: 0.46 GB is a real difference."""
    return f"{n / 1e9:.2f} GB"


def catalogue():
    """Every model, what it costs, and what it is doing right now.

    One structure, used by the table this prints, by the JSON the app reads and
    by `--download`, so all three can never disagree about what is on disk.
    """
    cfg = engine_config()
    reconcile_nemo_models()
    rows = []
    for m in LOCAL_MODELS.values():
        on_disk = model_disk_bytes(m.repo)
        cached = model_is_cached(m.repo)
        if m.covers("en") and cfg["english"] == m.key:
            role = "english"
        elif m.covers("ro") and cfg["romanian"] == m.key \
                and m.repo != PARAKEET_MULTILINGUAL_REPO:
            role = "romanian"
        elif m.repo == PARAKEET_MULTILINGUAL_REPO:
            role = "other languages"
        elif cached:
            role = "extra"
        else:
            role = ""
        rows.append({"key": m.key, "repo": m.repo, "label": m.label,
                     "note": m.note, "languages": list(m.languages),
                     "download_bytes": m.download, "download_gb": m.download_gb,
                     "on_disk": cached, "disk_bytes": on_disk,
                     "disk_gb": on_disk / 1e9, "role": role,
                     "partial": bool(on_disk) and not cached,
                     # Stated separately from `role`, which says what a model is
                     # doing: the multilingual model is still what every other
                     # language uses even in the moment English is set to it.
                     "multilingual": m.repo == PARAKEET_MULTILINGUAL_REPO,
                     "selected": cfg["english"] == m.key,
                     "romanian_selected": cfg["romanian"] == m.key})
    return rows


def download_model(key, progress=None, poll=0.5):
    """Fetch one catalogue model now, deliberately, rather than mid-sentence.

    Only the two files the loader opens are fetched, so what lands on disk is
    what the menu quoted and nothing else. Progress is measured by watching the
    cache directory grow rather than by reading a progress bar: huggingface_hub
    has changed how it stores a part-finished file more than once, and the size
    of the directory is true whichever way it stores it.

    A failed or interrupted download leaves its partial blob in place, because
    the next attempt resumes from it. It is not left invisible: `catalogue()`
    reports those bytes, and `remove_model` frees them.
    """
    m = LOCAL_MODELS[key]
    if model_is_cached(m.repo):
        return {"key": key, "repo": m.repo, "state": "already",
                "bytes": model_disk_bytes(m.repo)}
    with model_lock(m.repo):
        # Checked again under the lock: another process may have finished the
        # same download while this one waited for it.
        if model_is_cached(m.repo):
            return {"key": key, "repo": m.repo, "state": "already",
                    "bytes": model_disk_bytes(m.repo)}
        return _download_locked(m, progress, poll)


def _drop_nemo_source(m):
    """Delete the downloaded .nemo once its converted form exists."""
    root = hf_cache_dir(m.repo)
    shutil.rmtree(root, ignore_errors=True)
    shutil.rmtree(root.parent / ".locks" / root.name, ignore_errors=True)


def reconcile_nemo_models():
    """Finish what a crash between conversion and cleanup left undone.

    The converted model is complete at that point, so it counts as downloaded
    and nothing would ever revisit the .nemo still sitting beside it. Run where
    the catalogue is read, under each model's lock and without waiting on one
    that is busy.
    """
    for m in LOCAL_MODELS.values():
        if not (m.nemo and model_is_cached(m.repo)
                and hf_cache_dir(m.repo).exists()):
            continue
        try:
            with model_lock(m.repo, wait=False):
                if model_is_cached(m.repo):
                    _drop_nemo_source(m)
        except (ModelBusy, OSError):
            pass


# The share of a .nemo model's progress bar that the download fills. The rest
# is conversion, reported as done only once the converted model is in place, so
# a bar at 100% always means usable and never "still converting".
NEMO_DOWNLOAD_SHARE = 0.95


def _download_locked(m, progress, poll):
    key = m.key
    import threading
    from huggingface_hub import hf_hub_download

    stop = threading.Event()
    share = NEMO_DOWNLOAD_SHARE if m.nemo else 1.0

    def watch():
        # Capped, because converting a .nemo briefly holds both forms at once
        # and a bar reading 190% is a bar nobody believes afterwards.
        while not stop.wait(poll):
            done = min(model_disk_bytes(m.repo), m.download)
            progress(int(done * share), m.download)

    watcher = None
    if progress:
        # The bar and the JSON would be writing to the same stream.
        try:
            from huggingface_hub.utils import disable_progress_bars
            disable_progress_bars()
        except ImportError:
            pass
        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
    try:
        if m.nemo:
            _fetch_and_convert(m)
        else:
            for filename in ("config.json", "model.safetensors"):
                hf_hub_download(m.repo, filename)
    finally:
        stop.set()
        if watcher:
            watcher.join(timeout=poll * 4)
    done = model_disk_bytes(m.repo)
    if progress:
        # Finished is 100%, even where the converted form of a .nemo comes out
        # a few hundred kilobytes smaller than the file that was fetched.
        progress(m.download if m.nemo else min(done, m.download), m.download)
    return {"key": key, "repo": m.repo, "state": "downloaded", "bytes": done}


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fetch_and_convert(m):
    """Download a .nemo at its pinned revision, check it, convert it, drop it.

    The hash is checked before anything is unpacked: a pinned revision already
    fixes what Hugging Face should serve, and the hash makes sure it did. On a
    mismatch the download is deleted rather than resumed, since resuming a file
    that is wrong only finishes it wrong. The .nemo is removed once the
    converted directory is in place, and only then.
    """
    from huggingface_hub import hf_hub_download
    import nemo_mlx

    # A conversion killed part-way leaves its hidden staging directory behind.
    # Only a lock holder converts, so any staging directory seen here is dead.
    root = converted_root(m.repo)
    if root.is_dir():
        for stage in root.iterdir():
            if stage.is_dir() and stage.name.startswith("."):
                shutil.rmtree(stage, ignore_errors=True)
    nemo = Path(hf_hub_download(m.repo, m.nemo, revision=m.revision))
    actual = _file_sha256(nemo)
    if actual != m.sha256:
        shutil.rmtree(hf_cache_dir(m.repo), ignore_errors=True)
        raise RuntimeError(f"{m.nemo} does not match its published hash "
                           f"(got {actual[:12]}, expected {m.sha256[:12]}); "
                           "it was deleted, try the download again")
    nemo_mlx.convert_nemo(nemo, converted_dir(m),
                          metadata={"source": f"{m.repo}@{m.revision}/{m.nemo}",
                                    "source_sha256": m.sha256})
    # Older revisions of the same model, left behind when the pin moved.
    for stale in converted_root(m.repo).iterdir():
        if stale.is_dir() and stale.name != m.revision \
                and not stale.name.startswith("."):
            shutil.rmtree(stale, ignore_errors=True)
    _drop_nemo_source(m)


def load_parakeet(repo):
    """Load one catalogue model, converting a .nemo one first if it is missing.

    MLX repositories download on first use inside `from_pretrained`; a .nemo
    one has no MLX form to download, so the same first use runs the conversion
    instead, with the same result: the chosen model, on disk, then loaded.
    """
    from parakeet_mlx import from_pretrained
    m = model_for_repo(repo)
    if m and m.nemo and not model_is_cached(repo):
        download_model(m.key)
    # Held while the weights are read, so a removal cannot delete the config
    # between the loader opening it and opening the weights beside it.
    with model_lock(repo):
        return from_pretrained(model_source(repo))


def remove_model(key):
    """Give the disk back, and leave the settings pointing at something real.

    The daemon may still have these weights mapped, so it is asked to quit
    before the files go: unmapping by deletion is how a warm model turns into a
    crash. If the model being removed was the one English or Romanian had been
    set to, that setting goes back to its default rather than being left naming
    files that are no longer there.
    """
    m = LOCAL_MODELS[key]
    freed = model_disk_bytes(m.repo)
    if not freed:
        return {"key": key, "repo": m.repo, "state": "absent", "freed": 0}
    # A daemon that did not answer but is still listening is busy
    # transcribing, possibly with these weights: removal waits for it.
    if _send({"cmd": "quit"}, timeout=5.0) is None and daemon_alive():
        raise ModelBusy("a transcription is running; remove the model "
                        "when it finishes")
    with model_lock(m.repo, wait=False):
        return _remove_locked(m, freed)


def _remove_locked(m, freed):
    key = m.key
    root = hf_cache_dir(m.repo)
    shutil.rmtree(root, ignore_errors=True)
    shutil.rmtree(root.parent / ".locks" / root.name, ignore_errors=True)
    shutil.rmtree(converted_root(m.repo), ignore_errors=True)
    cfg = engine_config()
    reset = cfg["english"] == key and key != DEFAULT_ENGLISH_MODEL
    if reset:
        cfg["english"] = DEFAULT_ENGLISH_MODEL
    reset_romanian = cfg["romanian"] == key and key != DEFAULT_ROMANIAN_MODEL
    if reset_romanian:
        cfg["romanian"] = DEFAULT_ROMANIAN_MODEL
    if reset or reset_romanian:
        save_engine_config(cfg)
    return {"key": key, "repo": m.repo, "state": "removed", "freed": freed,
            "reset_english": reset, "reset_romanian": reset_romanian}


def quantize_encoder(model, bits=PARAKEET_QUANT_BITS,
                     group_size=PARAKEET_QUANT_GROUP):
    """Quantise the Conformer encoder in place, leaving the decoder alone.

    Returns the model so callers can treat it as a transform. A failure here is
    not fatal: an unquantised model is heavier, not wrong, so the caller keeps
    the full-precision weights rather than losing the transcription.
    """
    if not bits:
        return model
    try:
        import mlx.core as mx
        import mlx.nn as nn
        nn.quantize(model.encoder, group_size=group_size, bits=bits)
        mx.eval(model.encoder.parameters())
    except Exception:
        pass
    return model


class ParakeetModelSlot:
    """One warm-model slot; switching languages replaces rather than adds."""

    def __init__(self, loader=None, release=None, quantizer=None):
        self._loader = loader
        self._release = release or _release_mlx_memory
        self._quantizer = quantizer or quantize_encoder
        self.repo = None
        self.bits = None
        self.model = None

    def get(self, repo, bits=PARAKEET_QUANT_BITS):
        if repo not in PARAKEET_REPOS:
            raise ValueError(f"unsupported Parakeet model: {repo}")
        # Precision is part of the identity of what is loaded. Reusing an
        # int8 slot for a request that asked for full precision would silently
        # answer a different question than the one that was put.
        if self.repo == repo and self.bits == bits and self.model is not None:
            return self.model

        # Drop the only strong reference before asking MLX to empty its allocator
        # cache. The daemon is single-threaded, so no transcription can still be
        # using this slot when the next request switches it.
        self.model = None
        self.repo = None
        self.bits = None
        self._release()
        loader = self._loader or load_parakeet
        self.model = self._quantizer(loader(repo), bits=bits)
        self.repo = repo
        self.bits = bits
        return self.model

REQUEST_TIMEOUT = 60.0   # a connected client must finish its line
MAX_FRAME = 1 << 20      # refuse absurd requests rather than buffer them

DEFAULT_LIMIT = 12

# Homebrew is not on the PATH of a process launched from Finder, so the menu bar
# app would otherwise fail on every note while the terminal worked fine. Resolve
# the binaries once, by absolute path, rather than trusting the environment.
_BREW_BINS = ("/opt/homebrew/bin", "/usr/local/bin")


def _tool(name):
    # Bundle resources take precedence over a Finder or terminal PATH. If a
    # packaged tool is damaged, report it instead of running a same-named file
    # supplied by the environment. Homebrew remains a development fallback.
    bundled = HERE / "bin" / name
    if bundled.exists() or HERE.name == "backend":
        return str(bundled)
    for d in _BREW_BINS:
        p = Path(d) / name
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    for d in ("/usr/bin", "/bin"):
        p = Path(d) / name
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return str(bundled)  # an actionable missing path, never untrusted PATH


FFMPEG = _tool("ffmpeg")
FFPROBE = _tool("ffprobe")


def _fix_path():
    """Put ffmpeg's directory on PATH for libraries that shell out blindly.

    parakeet_mlx invokes ffmpeg by bare name, so resolving our own calls is not
    enough: the environment itself has to be right before the model loads.
    """
    d = str(Path(FFMPEG).parent)
    if d in ("", "."):
        return
    parts = os.environ.get("PATH", "").split(os.pathsep)
    os.environ["PATH"] = os.pathsep.join([d] + [p for p in parts if p and p != d])


_fix_path()


# ------------------------------------------------------------------ discovery

def read_chats(query):
    """Run `query(connection)` on WhatsApp's chat database, or None if it cannot.

    Read-only either way. mode=ro comes first because it also sees what WhatsApp
    has written lately and not yet folded into the main file, which is where the
    newest notes are. immutable=1 cannot see that, but works where the first is
    refused, so it is the fallback.
    """
    if not CHATDB.exists():
        return None
    for mode in ("mode=ro", "immutable=1"):
        try:
            with contextlib.closing(
                    sqlite3.connect(f"file:{CHATDB}?{mode}", uri=True, timeout=1)) as con:
                return query(con)
        except sqlite3.Error:
            continue
    return None


def chat_names():
    """Map every chat identifier WhatsApp might name a media folder after."""
    rows = read_chats(lambda con: con.execute(
        "SELECT ZCONTACTJID, ZCONTACTIDENTIFIER, ZPARTNERNAME FROM ZWACHATSESSION"
    ).fetchall())
    names = {}
    for jid, ident, name in rows or []:
        if not name:
            continue
        for key in (jid, ident):
            if key:
                names.setdefault(key, name.strip())
    return names


def group_senders(filenames, names):
    """Who sent each of these group notes: {file name: name}.

    Reads the message records of these notes only, and of those only the file
    path, the sender and whether it was sent from this account. Never the text.
    A note whose sender WhatsApp does not say is left out, not guessed.

    `names` is chat_names(): somebody with a chat of their own is called what
    that chat is called, where the group's member list has no contact name.
    """
    wanted = set(filenames)
    if not wanted:
        return {}

    def query(con):
        marks = ",".join("?" * len(wanted))
        # A note's file name is a UUID, so it names one message by itself.
        con.create_function("file_name", 1, lambda path: Path(path).name if path else None)
        records = con.execute(
            "SELECT i.ZMEDIALOCALPATH, m.ZISFROMME, m.ZGROUPMEMBER"
            " FROM ZWAMEDIAITEM i JOIN ZWAMESSAGE m ON m.Z_PK = i.ZMESSAGE"
            " WHERE i.ZMEDIALOCALPATH LIKE '%.opus'"
            f" AND file_name(i.ZMEDIALOCALPATH) IN ({marks})",
            sorted(wanted)).fetchall()
        members, pushed = {}, {}
        for pk in {member for _, _, member in records if member is not None}:
            # Every column, looked up by name: a WhatsApp update that drops one
            # of the names must not lose the others.
            cursor = con.execute("SELECT * FROM ZWAGROUPMEMBER WHERE Z_PK = ?", (pk,))
            found = cursor.fetchone()
            if found:
                members[pk] = dict(zip((c[0] for c in cursor.description), found))
        try:
            for jid in {m.get("ZMEMBERJID") for m in members.values()} - {None}:
                found = con.execute("SELECT ZPUSHNAME FROM ZWAPROFILEPUSHNAME"
                                    " WHERE ZJID = ?", (jid,)).fetchone()
                if found:
                    pushed[jid] = found[0]
        except sqlite3.Error:
            pass                    # the other names still stand without these
        return records, members, pushed

    records, members, pushed = read_chats(query) or ([], {}, {})
    senders = {}
    for path, from_me, member in records:
        if from_me:
            senders[Path(path).name] = "You"
            continue
        found = members.get(member, {})
        jid = found.get("ZMEMBERJID")
        phone = None
        if jid and jid.endswith("@s.whatsapp.net"):
            phone = "+" + jid.split("@")[0]
        for name in (found.get("ZCONTACTNAME"), names.get(jid), pushed.get(jid),
                     found.get("ZFIRSTNAME"), phone):
            if name and name.strip():
                senders[Path(path).name] = name.strip()
                break
    return senders


def duration(path: Path):
    """Seconds of audio, or None. Reads the container header, not the samples."""
    try:
        out = subprocess.run(
            [FFPROBE, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, timeout=10,
        )
        return float(out.stdout.strip())
    except (subprocess.SubprocessError, ValueError):
        return None


def require_decodable_audio(path: Path):
    """Reject empty conversion output before any recognizer or fallback starts."""
    seconds = duration(path)
    if seconds is None or seconds <= 0:
        raise RuntimeError("audio contains no decodable frames")
    return seconds


# However many notes do not count, a list is never longer than this many times
# its limit: every note listed costs an ffprobe.
LIST_CEILING = 5


def within_limit(chats, limit, group_share=None):
    """How many notes to list, given the chat of each, newest first.

    With `group_share`, a group's notes past that many are listed but not
    counted, so one busy group cannot push every other chat off the list. They
    stop at LIST_CEILING, or a few busy groups would bring in months of notes.
    """
    if group_share is None:
        return min(limit, len(chats))
    counted, per_group = 0, {}
    for place, chat in enumerate(chats):
        if counted >= limit or place >= limit * LIST_CEILING:
            return place
        per_group[chat] = per_group.get(chat, 0) + 1
        if not chat.endswith("@g.us") or per_group[chat] <= group_share:
            counted += 1
    return len(chats)


def list_notes(limit=DEFAULT_LIMIT, group_share=None):
    """Recent voice notes, newest first. within_limit() says how many.

    Voice notes are the only .opus WhatsApp writes; sent audio files keep their
    own container (.mp3/.m4a), so the extension alone separates them.
    """
    if not MEDIA.exists():
        return []
    found = []
    for p in MEDIA.rglob("*.opus"):
        try:
            found.append((p.stat().st_mtime, p))
        except OSError:
            continue
    found.sort(reverse=True)
    chats = [p.relative_to(MEDIA).parts[0] for _, p in found]
    shown = within_limit(chats, limit, group_share)
    found, chats = found[:shown], chats[:shown]     # probe only what we will show

    names = chat_names()
    senders = group_senders([p.name for (_, p), chat in zip(found, chats)
                             if chat.endswith("@g.us")], names)
    # Each length is its own ffprobe, so a long list is read several at a time.
    with ThreadPoolExecutor(max_workers=8) as pool:
        lengths = list(pool.map(duration, [p for _, p in found]))
    notes = []
    for (mtime, p), chat_id, length in zip(found, chats, lengths):
        notes.append({
            "path": str(p),
            "chat_id": chat_id,
            "name": names.get(chat_id) or chat_id.split("@")[0] or "Unknown",
            "is_group": chat_id.endswith("@g.us"),
            # Groups only, and None when WhatsApp does not say: in any other
            # chat the name above is already the person.
            "sender": senders.get(p.name) if chat_id.endswith("@g.us") else None,
            "mtime": mtime,
            "duration": length,
        })
    return notes


# What a folder is searched for. A file chosen on its own is accepted whatever
# it is called; inside a folder, only names that say audio or video are taken,
# so a folder of documents with one recording in it lists the recording.
MEDIA_SUFFIXES = {
    ".aac", ".aif", ".aifc", ".aiff", ".amr", ".caf", ".flac", ".m4a", ".m4b",
    ".mp3", ".mp4", ".m4v", ".mov", ".mkv", ".oga", ".ogg", ".opus", ".wav",
    ".weba", ".webm", ".wma", ".3gp", ".3g2",
}
# Folders that Finder shows as one file. Their insides are not recordings.
PACKAGE_SUFFIXES = {
    ".app", ".bundle", ".framework", ".photoslibrary", ".musiclibrary", ".tvlibrary",
    ".imovielibrary", ".fcpbundle", ".logicx", ".band", ".pkg", ".rtfd", ".key",
    ".pages", ".numbers", ".xcodeproj", ".xcworkspace",
}
DESCRIBE_LIMIT = 500


def is_call_folder(path):
    """A folder the call recorder made: its manifest, not its name, says so."""
    path = Path(path)
    manifest = path / "manifest.json"
    try:
        if path.is_symlink() or not path.is_dir() or manifest.is_symlink() or not manifest.is_file():
            return False
        data = json.loads(manifest.read_text())
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("schema") == "speeguru.call-recording/1"


def has_saved_call_transcript(folder):
    """True when this call's labelled transcript is already saved.

    The same test `call` makes before deciding to transcribe: the tracks'
    fingerprint in the transcripts folder's index. Read only; the digests are
    cached beside the tracks, as opening the call caches them.
    """
    try:
        history = Path(history_config()["folder"])
        if not (history / ".speeguru-cache").is_dir():
            return False
        _, tracks, _ = call_recording(folder, allow_incomplete=True)
        return _read_saved_result(history, call_fingerprint(tracks)) is not None
    except Exception:
        return False


def describe_call(folder):
    """One saved call as a row. The app names it, as Call Recordings does."""
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    try:
        created = datetime.fromisoformat(str(manifest.get("created"))).timestamp()
    except ValueError:
        created = folder.stat().st_mtime
    seconds = manifest.get("duration_seconds")
    if (not isinstance(seconds, (int, float)) or isinstance(seconds, bool)
            or not math.isfinite(seconds) or seconds < 0):
        seconds = None
    name = manifest.get("name")
    return {
        "path": str(folder.resolve()),
        "chat_id": "",
        "name": name.strip() if isinstance(name, str) and name.strip() else folder.name,
        "is_group": False,
        "mtime": created,
        "duration": seconds,
        "transcribed": has_saved_call_transcript(folder),
        "kind": "call",
        "complete": manifest.get("complete") is True and not manifest.get("errors"),
    }


def _media_in(folder):
    """Recordings anywhere under a folder: saved calls whole, never their
    tracks one by one, and audio or video by name. Hidden files, symlinks and
    packages are skipped. Newest first. A folder as big as a home folder is
    searched only so far: DESCRIBE_LIMIT recordings or 5,000 folders."""
    calls, files = [], []
    for visited, (root, dirs, names) in enumerate(os.walk(folder)):
        if visited >= 5000:
            break
        here = Path(root)
        walk_on = []
        for d in sorted(dirs):
            sub = here / d
            if d.startswith(".") or sub.is_symlink() or sub.suffix.lower() in PACKAGE_SUFFIXES:
                continue
            if is_call_folder(sub):
                calls.append(sub)
            else:
                walk_on.append(d)
        dirs[:] = walk_on
        for n in names:
            f = here / n
            if (not n.startswith(".") and f.suffix.lower() in MEDIA_SUFFIXES
                    and not f.is_symlink() and f.is_file()):
                files.append(f)
        if len(calls) + len(files) >= DESCRIBE_LIMIT:
            break

    def newest(p):
        try:
            return p.stat().st_mtime
        except OSError:
            return 0
    # A call folder is named for when it started: "Call 2026-10-12 1430-05 …".
    return (sorted(calls, key=lambda p: p.name, reverse=True)
            + sorted(files, key=newest, reverse=True))


def describe_files(paths):
    """The same rows `list` returns, for files the user chose themselves.

    Shaped exactly like a voice note so that a file dropped on the panel lands
    in the same table, the same row view, the same transcript view and the same
    keyboard path. The app gains a source, not a second implementation.

    A folder stands for the recordings in it, at any depth. A folder the call
    recorder made is one row, `kind` "call", because its tracks are one
    conversation: the app transcribes it as Me and Other with `call`.

    A path that has gone away between the picker and here is dropped rather
    than reported: the list is of things that can be transcribed, and something
    that no longer exists is not one of them. `duration` is None when ffprobe
    cannot read the container, which the row shows as `?` rather than hiding.
    """
    rows, seen = [], set()
    candidates = []
    for raw in paths:
        p = Path(raw).expanduser()
        if is_call_folder(p):
            candidates.append(p)
        elif p.is_dir() and not p.is_symlink():
            candidates.extend(_media_in(p))
        else:
            candidates.append(p)
    for p in candidates:
        if len(rows) >= DESCRIBE_LIMIT:
            break
        try:
            resolved = str(p.resolve())
            if resolved in seen:
                continue
            if is_call_folder(p):
                row = describe_call(p)
            elif p.is_file():
                row = {
                    "path": resolved,
                    "chat_id": "",
                    "name": p.name,
                    "is_group": False,
                    "mtime": p.stat().st_mtime,
                    "duration": duration(p),
                    "transcribed": has_saved_transcript(p),
                }
            else:
                continue
        except (OSError, ValueError):
            continue
        seen.add(resolved)
        rows.append(row)
    return rows


# -------------------------------------------------------------------- format

def ago(ts):
    d = max(0.0, time.time() - ts)
    if d < 90:
        return "just now"
    if d < 3600:
        return f"{int(d // 60)} min ago"
    if d < 86400:
        h = int(d // 3600)
        return f"{h} hr ago" if h == 1 else f"{h} hrs ago"
    days = int(d // 86400)
    if days == 1:
        return "yesterday"
    if days < 7:
        return f"{days} days ago"
    return time.strftime("%d %b", time.localtime(ts))


def clock(sec):
    if sec is None:
        return "  ?  "
    return f"{int(sec) // 60}:{int(sec) % 60:02d}"


def row(n, i=None):
    """One line per note. A group note names its sender first, then the group."""
    lead = f"{i}. " if i is not None else ""
    name = n["name"]
    if n["is_group"]:
        name = f"{n.get('sender') or 'Unknown sender'}  in {name} (group)"
    return f"{lead}{ago(n['mtime']):<12} {clock(n['duration']):>5}  {name}"


# ---------------------------------------------------------------- transcribe

def to_wav(src: Path, dst: Path):
    subprocess.run(
        [FFMPEG, "-y", "-v", "error", "-i", str(src),
         "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst)],
        check=True,
    )


PARA_GAP = 0.45          # silence between sentences that starts a new paragraph
PARA_MAX_CHARS = 340     # force a break so a pause-less monologue still breaks up


def paragraphs(segments):
    """Group segments into paragraphs where the speaker actually paused.

    Both engines punctuate but return one unbroken run of sentences, which is
    unreadable for a three-minute note. A real silence shows up as a gap of
    roughly half a second between segments (the rest is absorbed into token
    durations) while back-to-back sentences report ~0.00, so the two cases
    separate cleanly. Length is capped as well, for speakers who never pause.

    Segments are dicts so that both engines can feed the same function.
    """
    out, cur, prev_end = [], [], None
    for s in segments:
        text = (s.get("text") or "").strip()
        if not text:
            continue
        start, end = s.get("start"), s.get("end")
        paused = (prev_end is not None and start is not None
                  and (start - prev_end) >= PARA_GAP)
        overlong = cur and sum(len(c) + 1 for c in cur) + len(text) > PARA_MAX_CHARS
        if cur and (paused or overlong):
            out.append(" ".join(cur))
            cur = []
        cur.append(text)
        if end is not None:
            prev_end = end
    if cur:
        out.append(" ".join(cur))
    return "\n\n".join(out)


# ------------------------------------------------------------- language routing

_lid = None


def _lid_model():
    """Build the identifier once; in the daemon it is reused for every note."""
    global _lid
    if _lid is None:
        import sherpa_onnx
        cfg = sherpa_onnx.SpokenLanguageIdentificationConfig(
            whisper=sherpa_onnx.SpokenLanguageIdentificationWhisperConfig(
                encoder=str(LID_ENCODER), decoder=str(LID_DECODER),
            ),
            num_threads=2,
        )
        _lid = sherpa_onnx.SpokenLanguageIdentification(cfg)
    return _lid


# The language model inspects 30 seconds, and one guess on call audio is often
# wrong. A call's echo-cancelled microphone is also mostly silence while the
# other person talks, so its first 30 seconds can hold almost no speech. So:
# the whole recording is scanned (streamed, a quarter second at a time), split
# into LID_VOTES stretches of time, and the speech of each stretch votes once,
# so no single loud moment can outvote the rest of the call.
LID_SECONDS = 29
LID_VOTES = 9
LID_FRAME_SECONDS = 0.25
LID_MIN_PIECE_SECONDS = 5
# Speech moves by several dB between quarter-second frames; silence and steady
# noise stay within a dB or two.
LID_STEADY_DB = 2.0
LID_DIGITAL_SILENCE_DB = -190.0     # _frame_levels gives -200 for nothing but zeros


def lid_frame_groups(level, frame_seconds=LID_FRAME_SECONDS,
                     seconds=LID_SECONDS, votes=LID_VOTES):
    """Which frames (by index) each vote hears, given per-frame levels in dB.

    Frames 10 dB above the quietest tenth count as speech when the quieter
    half of the recording is steady (silence, or constant noise such as a fan):
    then the loud frames are the speech, however few. When the quieter half
    itself jumps from frame to frame, it is speech too (a monologue, a dense
    call track), so every frame counts and loudness alone never picks a
    piece. Each stretch of time gives at most one piece, of its first speech.

    Digital silence, a muted microphone above all, is never speech and says
    nothing about the room. Counted, it would be the quietest tenth, and the
    noise of the room would vote on the language. With too little speech to
    vote, the first sound is judged, not the silence of a call opened muted.
    """
    import numpy as np
    level = np.asarray(level)
    count = len(level)
    per_piece = max(1, int(seconds / frame_seconds))
    least = int(LID_MIN_PIECE_SECONDS / frame_seconds)
    if count == 0:
        return []
    sound = level > LID_DIGITAL_SILENCE_DB
    if not sound.any():
        sound = np.ones(count, bool)
    floor = np.percentile(level[sound], 10)
    quiet = sound & (level <= np.median(level[sound]))
    both = quiet[:-1] & quiet[1:]
    steps = np.abs(np.diff(level))[both]
    steady = not steps.size or np.median(steps) < LID_STEADY_DB
    speech = level > floor + 10 if steady else sound
    groups = []
    for stretch in np.array_split(np.arange(count), votes):
        heard = stretch[speech[stretch]]
        if len(heard) >= least:
            groups.append(heard[:per_piece])
    if not groups:
        heard = np.flatnonzero(speech)
        groups = [heard[:per_piece] if len(heard) * frame_seconds >= 3
                  else np.flatnonzero(sound)[:per_piece]]
    return groups


def _frame_levels(blocks, frame):
    """dB level of each whole frame, from blocks that are multiples of `frame`."""
    import numpy as np
    levels = []
    for block in blocks:
        whole = len(block) // frame * frame
        if whole:
            frames = np.asarray(block[:whole], dtype=np.float64).reshape(-1, frame)
            levels.append(10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-20))
    return np.concatenate(levels) if levels else np.zeros(0)


def voiced_chunks(audio, sr, seconds=LID_SECONDS, votes=LID_VOTES,
                  frame_seconds=LID_FRAME_SECONDS):
    """The float32 pieces the language model would hear from `audio` (float,
    or int16). Audio no longer than one piece is returned whole, unchanged,
    so a voice note is judged exactly as before."""
    import numpy as np
    audio = np.asarray(audio)
    scale = 1 / 32768 if audio.dtype == np.int16 else 1.0
    if len(audio) <= int(seconds * sr):
        return [audio.astype(np.float32) * np.float32(scale)]
    frame = max(1, int(sr * frame_seconds))
    batch = frame * 256
    level = _frame_levels((audio[i:i + batch] * scale
                           for i in range(0, len(audio), batch)), frame)
    return [np.concatenate([audio[j * frame:(j + 1) * frame] for j in group])
            .astype(np.float32) * np.float32(scale)
            for group in lid_frame_groups(level, frame_seconds, seconds, votes)]


def _file_pieces(wav):
    """`voiced_chunks` for a file, reading only levels and the chosen spans."""
    import numpy as np
    import soundfile as sf
    with sf.SoundFile(str(wav)) as f:
        sr = f.samplerate
        if f.frames <= int(LID_SECONDS * sr):
            audio = f.read(dtype="float32", always_2d=True)[:, 0]
            return [audio], sr
        frame = max(1, int(sr * LID_FRAME_SECONDS))
        level = _frame_levels((b[:, 0] for b in f.blocks(
            blocksize=frame * 256, dtype="float32", always_2d=True)), frame)
        pieces = []
        for group in lid_frame_groups(level):
            parts = []
            # Chosen frames come in runs; read each run in one seek.
            runs = np.split(group, np.flatnonzero(np.diff(group) != 1) + 1)
            for run in runs:
                f.seek(int(run[0]) * frame)
                parts.append(f.read(len(run) * frame, dtype="float32",
                                    always_2d=True)[:, 0])
            pieces.append(np.concatenate(parts))
        return pieces, sr


def identify_language(wav: Path):
    """Return a two-letter language code, or None if it cannot be determined.

    A Whisper-tiny encoder pass, about 50 to 180ms, which is far cheaper than
    running a full model just to discover what language it is. Correct on real
    WhatsApp audio, which is what matters: the clean-speech case is easy.
    """
    if not (LID_ENCODER.exists() and LID_DECODER.exists()):
        return None
    try:
        import numpy as np
        import soundfile as sf
    except ImportError:
        return None
    try:
        lid = _lid_model()
        pieces, sr = _file_pieces(wav)
        votes = []
        for piece in pieces:
            s = lid.create_stream()
            s.accept_waveform(sample_rate=sr, waveform=piece)
            lang = (lid.compute(s) or "").strip().lower()
            if lang:
                votes.append(lang)
        # Most votes wins; a tie goes to the language heard first.
        return max(votes, key=votes.count) if votes else None
    except Exception:
        return None                      # routing falls back, never hard-fails


_apple_cache = None
_apple_cache_at = 0.0
APPLE_CACHE_TTL = 30.0     # so a newly installed language is picked up promptly


def apple_locales():
    """Which locales Apple's engine supports and which are downloaded.

    Cached, but only briefly: a long-lived daemon must notice a language
    installed after it started, or it would keep routing that language to the
    fallback engine forever.
    """
    global _apple_cache, _apple_cache_at
    if _apple_cache is not None and (time.time() - _apple_cache_at) < APPLE_CACHE_TTL:
        return _apple_cache
    empty = {"supported": [], "installed": []}
    if not APPLE_STT.exists():
        _apple_cache, _apple_cache_at = empty, time.time()
        return empty
    try:
        out = subprocess.run([str(APPLE_STT), "--locales"],
                             capture_output=True, text=True, timeout=30)
        _apple_cache = json.loads(out.stdout) if out.returncode == 0 else empty
    except (subprocess.SubprocessError, ValueError):
        _apple_cache = empty
    _apple_cache_at = time.time()
    return _apple_cache


def apple_locale_for(lang):
    """The exact installed Apple locale for a language, or None.

    Returns the locale rather than a yes/no so the helper is told precisely
    which model to use. Given a bare "en" it picks a region itself, which can be
    one that is not installed even when another English locale is; routing would
    then choose Apple and the helper would fail on a language it can handle.
    """
    if not lang:
        return None
    installed = apple_locales().get("installed", [])
    exact = [loc for loc in installed if loc.lower().startswith(lang.lower() + "-")]
    if not exact:
        return None
    preferred = {"en": "en-US", "de": "de-DE", "es": "es-ES", "fr": "fr-FR",
                 "it": "it-IT", "pt": "pt-PT", "zh": "zh-CN", "ja": "ja-JP",
                 "ko": "ko-KR", "yue": "yue-CN"}.get(lang.lower())
    return next((l for l in exact if l == preferred), exact[0])


def apple_can_handle(lang):
    """True when Apple has that language downloaded and ready."""
    return apple_locale_for(lang) is not None


def cloud_opt_in(lang):
    """Whether the user has put this language on the cloud route.

    Off for every language until said otherwise, and asked per language rather
    than once: enabling Romanian must not start sending English.
    """
    try:
        import cloud_stt
        return cloud_stt.cloud_allowed_for(lang)
    except Exception:
        return False


def pick_engine(lang):
    """Best engine for a language, preferring the more accurate one.

    A language the user has explicitly opted into the cloud goes there first,
    which is the whole point of that setting: Romanian has a local engine, it
    is simply not a good one, and the choice to pay for a better one is the
    user's to make. Everything else stays on the Mac. Apple wins where it has
    the language: better output than Parakeet on the same audio, and no
    resident memory. Parakeet covers the rest of Europe. Anything neither
    covers has no local answer and needs the cloud whether or not one is set
    up, which is what the last line reports.
    """
    if cloud_opt_in(lang):
        return "cloud"
    if apple_can_handle(lang):
        return "apple"
    if lang is None or lang in parakeet_langs():
        return "parakeet"
    return "cloud"


# ---------------------------------------------------------------- the engines

def _timed_span(item):
    """(text, start, end) of a sentence, word or token, dict or object, or None."""
    if isinstance(item, dict):
        text, start, end = item.get("text"), item.get("start"), item.get("end")
    else:
        text = getattr(item, "text", None)
        start = getattr(item, "start", None)
        end = getattr(item, "end", None)
    try:
        start, end = float(start), float(end)
    except (TypeError, ValueError):
        return None
    if not isinstance(text, str) or not math.isfinite(start) or not math.isfinite(end):
        return None
    if start < 0 or end < start:
        return None
    return text, start, end


def sentence_words(tokens):
    """Parakeet's subword tokens joined into whole words, each with its times.

    Parakeet emits pieces of words ("under", "stand"), and a piece that starts
    a word carries a leading space. Speaker changes are found per word, so a
    piece without that space continues the word before it, and a token of
    punctuation alone belongs to the word it follows, never to whoever speaks
    next. Word text is stored without the leading space.
    """
    words = []
    for token in tokens or []:
        span = _timed_span(token)
        if span is None or not span[0].strip():
            continue
        text, start, end = span
        bare = text.strip()
        continues = words and (not text[:1].isspace()
                               or not any(c.isalnum() for c in bare))
        if continues:
            words[-1]["text"] += bare
            words[-1]["end"] = max(words[-1]["end"], end)
        else:
            words.append({"start": start, "end": end, "text": bare})
    return words


def clean_segments(segments):
    """Return finite, ordered speech spans shared by every timed engine.

    A segment keeps its `words` ([{start, end, text}]) when the engine gave
    them, Parakeet does and Apple does not, so a speaker change can be found
    inside a sentence. Callers that only read text and times are unaffected.
    """
    cleaned = []
    for segment in segments or []:
        span = _timed_span(segment)
        if span is None:
            continue
        text, start, end = span
        text = text.strip()
        if not text:
            continue
        item = {"text": text, "start": start, "end": end}
        raw = segment.get("words") if isinstance(segment, dict) else None
        if isinstance(raw, list):
            words = []
            for word in raw:
                found = _timed_span(word)
                if found is not None and found[0].strip():
                    words.append({"start": found[1], "end": found[2],
                                  "text": found[0].strip()})
            if words:
                item["words"] = sorted(words, key=lambda w: (w["start"], w["end"]))
        cleaned.append(item)
    return sorted(cleaned, key=lambda item: (item["start"], item["end"]))


def transcribe_apple_timed(wav: Path, lang: str):
    out = subprocess.run([str(APPLE_STT), str(wav), lang],
                         capture_output=True, text=True, timeout=600)
    try:
        data = json.loads(out.stdout)
    except ValueError:
        raise RuntimeError(f"apple-stt returned nothing (exit {out.returncode})")
    if "error" in data:
        raise RuntimeError(data["error"])
    segments = clean_segments(data.get("segments"))
    text = paragraphs(segments) or (data.get("text") or "").strip()
    return {"text": text, "segments": segments}


def transcribe_apple(wav: Path, lang: str):
    return transcribe_apple_timed(wav, lang)["text"]


def chunk_progress(progress, chunk_duration, overlap_duration):
    """parakeet-mlx's chunk_callback, reporting the share already recognised.

    It is called as each chunk begins, with the sample that chunk ends at, so
    passing that on would show a chunk as done while it is still running, and
    the last one as the whole recording. What is done is where the chunk
    starts: every chunk starts one chunk less the overlap after the one
    before, and the first one, never the last when there are several, ends one
    whole chunk in.
    """
    begun, step = 0, None

    def chunk(end, total):
        nonlocal begun, step
        with contextlib.suppress(Exception):
            if step is None:
                step = end * (1 - overlap_duration / chunk_duration)
            begun += 1
            progress(min(1.0, (begun - 1) * step / max(total, 1)))
    return chunk


def transcribe_parakeet_timed(wav: Path, model=None, model_repo=None,
                              chunk_duration=PARAKEET_CHUNK_SECONDS,
                              overlap_duration=PARAKEET_OVERLAP_SECONDS,
                              bits=PARAKEET_QUANT_BITS, progress=None):
    """Sentences with their words and times. `progress` is called with the
    share of the recording recognised, 0 to 1, from when the model is loaded."""
    repo = model_repo or PARAKEET_MULTILINGUAL_REPO
    if model is None:
        model = quantize_encoder(load_parakeet(repo), bits=bits)
    # parakeet-mlx returns one merged AlignedResult. Recordings shorter than the
    # chunk size still take the single-pass path; longer ones use overlapped
    # chunks and token-aware stitching, so the caller never receives only the
    # final chunk.
    told = {}
    if progress is not None:
        told["chunk_callback"] = chunk_progress(progress, chunk_duration, overlap_duration)
        with contextlib.suppress(Exception):
            progress(0.0)
    result = model.transcribe(
        str(wav),
        chunk_duration=chunk_duration,
        overlap_duration=overlap_duration,
        **told,
    )
    if progress is not None:
        with contextlib.suppress(Exception):
            progress(1.0)
    # Each sentence keeps its words with their times: a call's voices are told
    # apart word by word, so a reply inside one sentence is not lost.
    sentences = []
    for sentence in getattr(result, "sentences", None) or []:
        span = _timed_span(sentence)
        if span is None:
            continue
        sentences.append({"text": span[0], "start": span[1], "end": span[2],
                          "words": sentence_words(getattr(sentence, "tokens", None))})
    segments = clean_segments(sentences)
    return {"text": paragraphs(segments) or (result.text or "").strip(),
            "segments": segments}


def transcribe_parakeet(wav: Path, model=None, model_repo=None,
                        chunk_duration=PARAKEET_CHUNK_SECONDS,
                        overlap_duration=PARAKEET_OVERLAP_SECONDS,
                        bits=PARAKEET_QUANT_BITS, progress=None):
    return transcribe_parakeet_timed(
        wav, model=model, model_repo=model_repo,
        chunk_duration=chunk_duration, overlap_duration=overlap_duration,
        bits=bits, progress=progress)["text"]


def _apple_backup(wav: Path, lang: str, primary_error: Exception):
    """Use an installed on-device Apple model after a definite local failure."""
    locale = apple_locale_for(lang)
    if not locale:
        raise RuntimeError(
            f"Parakeet failed ({primary_error}); Apple on-device backup is not "
            f"installed for '{lang or 'unknown'}'") from primary_error
    try:
        text = transcribe_apple(wav, locale)
    except Exception as apple_error:
        raise RuntimeError(
            f"Parakeet failed ({primary_error}); Apple backup also failed "
            f"({apple_error})") from apple_error
    return {"text": text, "engine": "apple-fallback", "language": lang}


def _cloud(wav: Path, lang: str, provider=None, forced=False):
    """Hand one file to a configured cloud provider, or explain why not.

    `forced` marks the request as an explicit instruction rather than routing.
    Automatic routing is only allowed to send a language the user has listed;
    typing `--engine cloud` is the user saying it about this file, so it does
    not need the list, but it still needs a key and still obeys strict mode.

    Local failure never arrives here. There is deliberately no path from a
    Parakeet error to the network: an engine that breaks is a bug to fix, not a
    reason to post private audio somewhere it was never meant to go.
    """
    try:
        import cloud_stt
    except ImportError as e:
        raise RuntimeError(f"the cloud route is not installed: {e}") from e
    try:
        r = cloud_stt.transcribe(wav, lang=lang, provider_id=provider,
                                 require_opt_in=not forced)
    except cloud_stt.NotConfigured as e:
        raise RuntimeError(str(e)) from e
    except cloud_stt.CloudError as e:
        raise RuntimeError(str(e)) from e
    return {"text": r["text"], "engine": r["engine"], "language": r["language"],
            "model": r["model"], "usd": r["usd"]}


def transcribe_file(path: Path, engine="auto", model=None, model_provider=None,
                    language=None, fallback_apple=False, provider=None):
    """Identify, route, transcribe. Returns a dict with the text and how.

    `model_provider` lets the daemon hand over its warm Parakeet only once the
    routing has decided Parakeet is needed, so an inbox handled entirely by
    Apple's engine never loads the 1.2GB at all.
    """
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "a.wav"
        to_wav(path, wav)
        require_decodable_audio(wav)

        lang = language or identify_language(wav)
        chosen = engine if engine != "auto" else pick_engine(lang)

        if chosen == "apple":
            locale = apple_locale_for(lang)
            if not locale:
                raise RuntimeError(
                    f"Apple has no installed model for '{lang or 'unknown'}'; "
                    f"install one with 'bin/apple-stt --install {lang or 'LANG'}'")
            return {"text": transcribe_apple(wav, locale),
                    "engine": "apple", "language": lang}
        if chosen == "cloud":
            return _cloud(wav, lang, provider=provider,
                          forced=engine == "cloud")

        repo = parakeet_repo_for(lang)
        bits = engine_config()["quantize"]
        m = model if model is not None else (
            model_provider(repo, bits) if model_provider else None)
        try:
            text = transcribe_parakeet(wav, m, model_repo=repo, bits=bits)
        except Exception as primary_error:
            if fallback_apple:
                return _apple_backup(wav, lang, primary_error)
            raise
        return {"text": text, "engine": "parakeet", "language": lang,
                "model": repo, "bits": bits}


# ------------------------------------------------------------------- daemon
#
# Loading the model costs ~3.4s and the first pass another ~2s, against ~0.2s
# once warm. The daemon exists only to skip that on the second and later notes.
# It is started by a transcribe request and never by anything else, and it lets
# itself expire after IDLE_EXIT so an idle Mac is not holding the weights.

def runtime_directory_ready(create=False):
    """Validate private ownership before touching the shared temporary area."""
    directory = SOCK.parent
    if directory != LOCKFILE.parent or len(os.fsencode(str(SOCK))) >= 104:
        raise RuntimeError("the local model runtime path is invalid")
    if create:
        try:
            directory.mkdir(mode=0o700)
        except FileExistsError:
            pass
    try:
        info = directory.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
        raise RuntimeError(f"the local model runtime directory is not privately owned: {directory}")
    if stat.S_IMODE(info.st_mode) != 0o700:
        if not create:
            raise RuntimeError(f"the local model runtime directory needs private permissions: {directory}")
        directory.chmod(0o700)
    return True


def _send(payload, timeout=600.0, progress=None):
    """One request over the unix socket. Returns None if no daemon is up.

    The answer is one JSON line. A request that asks for progress may get
    {"progress": 0.42} lines before it, each passed to `progress`; a daemon
    that does not know the question sends the answer alone. `timeout` is the
    longest silence, so every line starts it again.
    """
    try:
        if not runtime_directory_ready():
            return None
    except RuntimeError:
        return None
    c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        c.settimeout(timeout)
        c.connect(str(SOCK))
    except (OSError, socket.timeout):
        c.close()
        return None
    try:
        c.sendall((json.dumps(payload) + "\n").encode())
        with c.makefile("rb") as lines:
            for line in lines:
                if not line.strip():
                    continue
                reply = json.loads(line.decode())
                if (progress is not None and isinstance(reply, dict)
                        and set(reply) == {"progress"}):
                    with contextlib.suppress(Exception):
                        progress(reply["progress"])
                    continue
                return reply
        return None
    except (OSError, socket.timeout, ValueError):
        return None
    finally:
        c.close()


def _ask_model(request, progress=None):
    """One recognition request to the daemon, with its progress when wanted."""
    if progress is None:
        return _send(request)
    return _send(dict(request, progress=True), progress=progress)


def daemon_alive():
    """True if a daemon is listening, whether or not it is busy right now.

    Liveness must be decided by whether the connect succeeds, not by whether a
    ping is answered promptly. The server is single-threaded, so while it is
    transcribing it does not call accept() and a ping times out even though the
    daemon is perfectly healthy. Treating that as death used to start a second
    daemon, which then took over the socket and left two resident models behind.
    A listening socket still completes connect() from the backlog, so this
    distinguishes busy from dead.
    """
    try:
        if not runtime_directory_ready():
            return False
    except RuntimeError:
        return False
    c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        c.settimeout(2.0)
        c.connect(str(SOCK))
        return True
    except OSError:
        return False
    finally:
        c.close()


def daemon_up():
    """Alive and answering. Only for reporting; never gate spawning on this."""
    return _send({"cmd": "ping"}, timeout=2.0) is not None


class _RusageInfo(ctypes.Structure):
    """rusage_info_v0 from <sys/resource.h>."""
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in (
        "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins",
        "wired_size", "resident_size", "phys_footprint", "start_abstime", "exit_abstime")]


def memory_mb(pid=None):
    """Physical footprint of a process in MB, or None when it cannot be read.

    What Activity Monitor calls Memory. Not the resident size, which leaves
    out GPU memory, where MLX keeps the model and everything it computes: it
    said 277 MB for a helper that was using 7.2 GB.
    """
    info = _RusageInfo()
    try:
        failed = ctypes.CDLL(None).proc_pid_rusage(pid or os.getpid(), 0, ctypes.byref(info))
    except (OSError, AttributeError):
        return None
    return None if failed else round(info.phys_footprint / 1024 / 1024, 1)


# Activity Monitor labels a process by the executable it was launched from, so
# the daemon is started through a symlink named after the app. Without this it
# appears as a bare "Python" with nothing tying it to anything.
#
# macOS truncates a process name to 16 characters, so this is exactly 16 and
# still begins with the app's name: searching Activity Monitor for
# "SpeeGuru" then finds the app and the model together. Renaming via a
# symlinked interpreter does not work here, because macOS reports the resolved
# binary and the daemon would still read as a bare "Python".
HELPER_NAME = "SpeeGuru-ML"


def name_process(title=HELPER_NAME):
    """Label this process so it is identifiable in Activity Monitor."""
    try:
        import setproctitle
        setproctitle.setproctitle(title)
    except Exception:
        pass                                  # naming is cosmetic, never fatal


def live_processes():
    """Every process belonging to this tool, with its physical footprint.

    The same list Activity Monitor shows when its search box is given
    "SpeeGuru"; printed here so the total is visible without leaving the
    terminal or the menu.
    """
    # Match on the full command line, not just the executable: a helper that
    # somehow started under the wrong name must still be visible here, since
    # the whole point is that nothing belonging to this tool stays hidden.
    # Match and label from the full command line. `comm` is both truncated and
    # resolved to the real binary, and app paths contain spaces, so parsing it
    # positionally gives nonsense like "App" and "Ce".
    try:
        out = subprocess.run(["ps", "-axo", "pid=,args="],
                             capture_output=True, text=True, timeout=10)
    except subprocess.SubprocessError:
        return []
    me = os.getpid()
    found = []
    for line in out.stdout.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) < 2:
            continue
        pid, args = parts
        if int(pid) == me or "ps -axo" in args or "wa_voice.py status" in args:
            continue
        if "SpeeGuru.app" in args:
            name = "SpeeGuru (app)"
        elif "wa_voice.py serve" in args or HELPER_NAME in args:
            name = "SpeeGuru-ML (model)"
        elif "apple-stt" in args:
            name = "apple-stt (transient)"
        elif "wa_voice.py" in args:
            name = "wa_voice.py (transient)"
        else:
            continue
        size = memory_mb(int(pid))
        if size is not None:                 # None: it ended since the list was made
            found.append({"pid": int(pid), "name": name, "memory_mb": size})
    return sorted(found, key=lambda p: -p["memory_mb"])


def spawn_daemon(wait=25.0):
    """Start the daemon if none is listening, and wait until it is.

    Waits on liveness rather than on a ping being answered: a daemon that comes
    up and immediately starts work for another client is up, and spawning a
    second one because it did not reply in time is exactly the failure this
    avoids. The daemon itself also holds a lock, so a redundant spawn exits
    harmlessly rather than seizing the socket.
    """
    runtime_directory_ready(create=True)
    if daemon_alive():
        return True
    subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "serve"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    deadline = time.time() + wait
    while time.time() < deadline:
        if daemon_alive():
            return True
        time.sleep(0.25)
    return False


def warm_dictation_model(send=None, spawn=None, alive=None, up=None):
    """Have the daemon load the dictation model while the user is speaking.

    Never downloads: a model that is not on disk is left for the normal path,
    which says so. Returns a small dict for the app's log, never raises.
    """
    send = send or _send
    spawn = spawn or spawn_daemon
    alive = alive or daemon_alive
    up = up or daemon_up
    try:
        if not model_is_cached(DICTATION_REPO):
            return {"skipped": "model not downloaded"}
        # Busy with a call or a batch: a warm-up queued behind it would only
        # run after its caller gave up, and could swap that job's model out.
        if alive() and not up():
            return {"skipped": "model daemon is busy"}
        if not spawn():
            return {"skipped": "model daemon did not start"}
        bits = engine_config()["quantize"]
        reply = send({"cmd": "warm", "model": DICTATION_REPO, "bits": bits},
                     timeout=180.0)
        return reply or {"skipped": "model daemon did not answer"}
    except Exception as error:  # a warm-up must never become an error
        return {"skipped": f"{type(error).__name__}: {error}"}


def transcribe(path: Path, engine="auto", use_daemon=True, language=None,
               fallback_apple=False, provider=None, repo=None, progress=None):
    """Route first, and only wake the resident model if the route needs it.

    Apple's engine holds nothing between calls, so a note it can handle is done
    entirely by short-lived processes: nothing is left running afterwards. The
    daemon exists solely to keep Parakeet warm, so it is started only when a
    note actually routes to Parakeet, which for most inboxes is never.

    `repo` names the local model outright instead of choosing it by language,
    as dictation does. `progress` is called with the share recognised, 0 to 1,
    which only Parakeet can tell; with None when Apple takes over from it.
    """
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "a.wav"
        to_wav(path, wav)
        require_decodable_audio(wav)

        lang = language or identify_language(wav)
        chosen = engine if engine != "auto" else pick_engine(lang)

        if chosen == "apple":
            locale = apple_locale_for(lang)
            if not locale:
                raise RuntimeError(
                    f"Apple has no installed model for '{lang or 'unknown'}'; "
                    f"install one with 'bin/apple-stt --install {lang or 'LANG'}'")
            return {"text": transcribe_apple(wav, locale),
                    "engine": "apple", "language": lang}
        if chosen == "cloud":
            return _cloud(wav, lang, provider=provider,
                          forced=engine == "cloud")

        repo = repo or parakeet_repo_for(lang)
        bits = engine_config()["quantize"]
        if use_daemon and spawn_daemon():
            r = _ask_model({"cmd": "parakeet", "wav": str(wav),
                            "language": lang, "model": repo, "bits": bits,
                            "chunk_duration": PARAKEET_CHUNK_SECONDS,
                            "overlap_duration": PARAKEET_OVERLAP_SECONDS}, progress)
            if r and "text" in r:
                return {"text": r["text"], "engine": "parakeet",
                        "language": lang, "model": repo, "bits": bits}
            if r and "error" in r:
                primary_error = RuntimeError(r["error"])
                if fallback_apple:
                    tell_unmeasured(progress)
                    return _apple_backup(wav, lang, primary_error)
                raise primary_error
            # An ambiguous timeout is not a licence to redo the work locally:
            # the daemon may still be running it, and the wav this process owns
            # would be deleted from under it. Fail loudly instead.
            raise RuntimeError("The local model did not answer in time. "
                               "Try again in a moment.")
        told = {} if progress is None else {"progress": progress}
        try:
            text = transcribe_parakeet(wav, model_repo=repo, bits=bits, **told)
        except Exception as primary_error:
            if fallback_apple:
                tell_unmeasured(progress)
                return _apple_backup(wav, lang, primary_error)
            raise
        return {"text": text, "engine": "parakeet", "language": lang,
                "model": repo, "bits": bits}


def model_label(result):
    """The model that actually wrote a transcript, named for a person."""
    engine = result.get("engine")
    if engine == "parakeet":
        m = model_for_repo(result.get("model") or "")
        return m.label if m else (result.get("model") or "Parakeet")
    if engine == "apple":
        return "Apple on-device"
    if engine and engine.startswith("cloud"):
        model = result.get("model")
        return f"{engine} ({model})" if model else engine
    return engine or "unknown"


def transcribe_timed(path: Path, engine="parakeet", use_daemon=True,
                     language=None, fallback_apple=True, provider=None, progress=None):
    """Transcribe one aligned call track without discarding sentence times.

    `progress` is transcribe's.
    """
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "a.wav"
        to_wav(path, wav)
        require_decodable_audio(wav)

        lang = language or identify_language(wav)
        chosen = engine if engine != "auto" else pick_engine(lang)
        if chosen == "cloud":
            raise RuntimeError(
                "Labelled call transcripts need sentence timestamps. "
                "Choose Local model for this call; the configured cloud route "
                "does not return the timing SpeeGuru needs to merge both sides.")
        if chosen == "apple":
            locale = apple_locale_for(lang)
            if not locale:
                raise RuntimeError(
                    f"Apple has no installed model for '{lang or 'unknown'}'; "
                    "choose Local model for this call")
            result = transcribe_apple_timed(wav, locale)
            result.update(engine="apple", language=lang)
            return result

        repo = parakeet_repo_for(lang)
        bits = engine_config()["quantize"]
        if use_daemon and spawn_daemon():
            result = _ask_model({"cmd": "parakeet-timed", "wav": str(wav),
                                 "language": lang, "model": repo, "bits": bits,
                                 "chunk_duration": PARAKEET_CHUNK_SECONDS,
                                 "overlap_duration": PARAKEET_OVERLAP_SECONDS}, progress)
            if result and "text" in result and isinstance(result.get("segments"), list):
                result.update(engine="parakeet", language=lang,
                              model=repo, bits=bits)
                return result
            if result and "error" in result:
                primary_error = RuntimeError(result["error"])
                if fallback_apple:
                    locale = apple_locale_for(lang)
                    if locale:
                        tell_unmeasured(progress)
                        backup = transcribe_apple_timed(wav, locale)
                        backup.update(engine="apple-fallback", language=lang)
                        return backup
                raise primary_error
            raise RuntimeError("the model daemon did not return timed speech; try again")
        told = {} if progress is None else {"progress": progress}
        try:
            result = transcribe_parakeet_timed(wav, model_repo=repo, bits=bits, **told)
        except Exception as primary_error:
            if fallback_apple:
                locale = apple_locale_for(lang)
                if locale:
                    tell_unmeasured(progress)
                    backup = transcribe_apple_timed(wav, locale)
                    backup.update(engine="apple-fallback", language=lang)
                    return backup
            raise primary_error
        result.update(engine="parakeet", language=lang, model=repo, bits=bits)
        return result


def progress_sender(conn):
    """A callback writing {"progress": 0.42} lines to one client.

    Nobody reads them once the client is gone, and that must not stop the
    work or the daemon: the first line that cannot be written is the last one
    tried.
    """
    gone = False

    def send(fraction):
        nonlocal gone
        if gone:
            return
        try:
            conn.sendall((json.dumps({"progress": round(fraction, 4)}) + "\n").encode())
        except OSError:
            gone = True
    return send


def serve():
    """Answer transcription requests until idle, holding Parakeet only if used.

    The model is loaded on the first note that actually routes to Parakeet, not
    at startup: an inbox handled entirely by Apple's engine never pays for it.
    """
    # Singleton by lock, not by probing. Probing cannot tell a busy daemon from
    # a dead one, so two daemons could each conclude they were alone: the second
    # would rebind the socket and the first would unlink it on the way out,
    # leaving two resident models and an unreachable socket. Whoever holds this
    # lock is the only process allowed to bind or remove the socket.
    runtime_directory_ready(create=True)
    lock_fd = os.open(LOCKFILE, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    lock = os.fdopen(lock_fd, "r+")
    info = os.fstat(lock.fileno())
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
        lock.close()
        raise RuntimeError("the local model lock is not privately owned")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock.close()
        return                                  # another daemon owns the socket

    name_process()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        SOCK.unlink(missing_ok=True)            # safe: the lock says it is ours
        srv.bind(str(SOCK))
        os.chmod(SOCK, 0o600)                   # this socket transcribes audio
        srv.listen(8)
        srv.settimeout(IDLE_EXIT)
    except OSError:
        srv.close()
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
        raise

    models = ParakeetModelSlot()

    try:
        while True:
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                return                          # idled out
            transcribed = False
            with conn:
                try:
                    # A connected client that never finishes its line would
                    # otherwise block the single-threaded loop forever, which
                    # also defeats the idle timeout and pins the model in memory.
                    conn.settimeout(REQUEST_TIMEOUT)
                    buf = b""
                    while not buf.endswith(b"\n"):
                        chunk = conn.recv(65536)
                        if not chunk:
                            break
                        buf += chunk
                        if len(buf) > MAX_FRAME:
                            raise ValueError("request too large")
                    req = json.loads(buf.decode())
                    cmd = req.get("cmd")
                    if cmd == "ping":
                        out = {"ok": True}
                    elif cmd == "memory":
                        out = {"memory_mb": memory_mb(),
                               "loaded": models.model is not None,
                               "model": models.repo,
                               "bits": models.bits}
                    elif cmd == "quit":
                        conn.sendall(b'{"ok": true}\n')
                        return
                    elif cmd == "warm":
                        # Load now, transcribe nothing: sent the moment a
                        # dictation starts, so the model is ready when it ends.
                        repo = req.get("model") or DICTATION_REPO
                        bits = req.get("bits", engine_config()["quantize"])
                        models.get(repo, bits)
                        out = {"ok": True, "model": repo, "bits": bits}
                    elif cmd in ("parakeet", "parakeet-timed"):
                        transcribed = True
                        # Already converted by the caller, which also did the
                        # routing; the daemon is nothing but a warm model.
                        repo = req.get("model") or PARAKEET_MULTILINGUAL_REPO
                        # Absent rather than null means an old client; default to
                        # the configured precision instead of full weights, or a
                        # stale caller would quietly cost 0.5 GB more.
                        bits = req.get("bits", engine_config()["quantize"])
                        # Only a client that asks gets progress lines before
                        # the answer; an older one reads exactly one line.
                        told = {"progress": progress_sender(conn)} \
                            if req.get("progress") else {}
                        timed = transcribe_parakeet_timed(
                            Path(req["wav"]), models.get(repo, bits), model_repo=repo,
                            chunk_duration=float(req.get(
                                "chunk_duration", PARAKEET_CHUNK_SECONDS)),
                            overlap_duration=float(req.get(
                                "overlap_duration", PARAKEET_OVERLAP_SECONDS)),
                            **told)
                        # The timed answer keeps each sentence's words, which
                        # a call's speaker split needs; plain text drops them.
                        out = timed if cmd == "parakeet-timed" else {"text": timed["text"]}
                    else:
                        transcribed = True
                        out = transcribe_file(
                            Path(req["path"]),
                            engine=req.get("engine", "auto"),
                            model_provider=models.get,
                            language=req.get("language"),
                            fallback_apple=bool(req.get("fallback_apple")))
                except Exception as e:                       # never kill the daemon
                    out = {"error": f"{type(e).__name__}: {e}"}
                try:
                    conn.sendall((json.dumps(out) + "\n").encode())
                except OSError:
                    pass
            if transcribed and models.model is not None:
                # MLX keeps every buffer a transcription used for the next one,
                # gigabytes after a long recording, until this process ends.
                # The model itself stays loaded. After the answer has gone, so
                # nobody waits for it.
                _release_mlx_memory()
    finally:
        srv.close()
        SOCK.unlink(missing_ok=True)        # ours to remove: we hold the lock
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()


# -------------------------------------------------------------------- driver

def doctor_report():
    """Inspect installation metadata without importing models or using a GPU."""
    checks = []

    def check(identifier, label, okay, detail, action=None, required=True):
        row = {"id": identifier, "label": label, "ok": bool(okay),
               "required": required, "detail": detail}
        if not okay and action:
            row["action"] = action
        checks.append(row)

    system, architecture = platform.system(), platform.machine()
    macos = platform.mac_ver()[0]
    try:
        supported_os = system == "Darwin" and architecture == "arm64" and int(macos.split(".")[0]) >= 26
    except ValueError:
        supported_os = False
    check("platform", "Apple Silicon and macOS 26", supported_os,
          f"{system} {macos} {architecture}".strip(),
          "Use SpeeGuru on an Apple Silicon Mac running macOS 26 or later.")
    supported_python = sys.version_info >= (3, 10)
    check("python", "Python runtime", supported_python, platform.python_version(),
          "Reinstall the complete SpeeGuru app; its bundled Python runtime is required.")
    for package in ("parakeet-mlx", "mlx", "mlx-metal", "numpy", "soundfile",
                    "sherpa-onnx", "huggingface-hub", "pyyaml", "requests",
                    "setproctitle"):
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version = None
        check(f"package:{package}", package, version is not None,
              version or "Not installed",
              "Reinstall the complete SpeeGuru app; a runtime package is missing.",
              required=package != "setproctitle")
    for name, path in (("ffmpeg", Path(FFMPEG)), ("ffprobe", Path(FFPROBE)),
                       ("apple-stt", APPLE_STT)):
        present = path.is_file() and os.access(path, os.X_OK)
        check(f"binary:{name}", name, present,
              f"Present and executable: {path}" if present else f"Missing executable: {path}",
              "Reinstall the complete SpeeGuru app; an audio helper is missing.")
    for name, path in (("language-encoder", LID_ENCODER), ("language-decoder", LID_DECODER)):
        present = path.is_file() and path.stat().st_size > 0
        check(f"resource:{name}", name, present, str(path),
              "Reinstall the complete SpeeGuru app to restore automatic language detection.")
    for name in ("wa_voice.py", "cloud_stt.py", "nemo_mlx.py", "echo_cancel.py",
                 "live_stt.py", "tidy.py", "speakers.py"):
        path = HERE / name
        check(f"backend:{name}", name, path.is_file(), str(path),
              "Reinstall the complete SpeeGuru app; a recognition backend file is missing.")
    try:
        existing = runtime_directory_ready()
        runtime_ok = True
        runtime_detail = str(SOCK.parent) + (" (private)" if existing else " (created only on demand)")
    except (OSError, RuntimeError) as error:
        runtime_ok, runtime_detail = False, str(error)
    check("runtime-directory", "Local model runtime directory", runtime_ok, runtime_detail,
          "Quit SpeeGuru and repair or remove only the reported SpeeGuru runtime directory.")
    english = ENGLISH_MODELS[engine_config()["english"]]
    romanian = ROMANIAN_MODELS[engine_config()["romanian"]]
    models = {"english": model_is_cached(english.repo),
              "romanian": model_is_cached(romanian.repo),
              "multilingual": model_is_cached(PARAKEET_MULTILINGUAL_REPO)}
    for name, present in models.items():
        check(f"model:{name}", f"{name.title()} local model", present,
              "Downloaded" if present else "Not downloaded",
              "Open Local models and download the model before offline use.", required=False)
    return {
        "ok": all(row["ok"] for row in checks if row["required"]),
        "python": {"version": platform.python_version(), "executable": sys.executable,
                   "supported": supported_python},
        "platform": {"system": system, "architecture": architecture, "macos": macos},
        "checks": checks, "models": models,
        "runtime": {"directory": str(SOCK.parent), "socket": str(SOCK), "isolated": True},
        "whatsapp": {"data_present": GROUP.exists(), "media_exists": MEDIA.exists(),
                     "readable": os.access(MEDIA, os.R_OK | os.X_OK)},
    }


def resolve(target, notes):
    """A list index (1-based, as shown) or an explicit path."""
    if target.isdigit():
        i = int(target)
        if not 1 <= i <= len(notes):
            sys.exit(f"no note {i}; {len(notes)} listed")
        return Path(notes[i - 1]["path"])
    p = Path(target).expanduser()
    if not p.exists():
        sys.exit(f"no such file: {p}")
    return p


def cloud_command(args):
    """Everything under `wa-transcribe cloud`: keys, languages, price, receipts.

    Kept out of main() because it is the one part of this tool that can send
    audio off the Mac, and a setting with that consequence should be read in one
    place rather than found among the list and status handlers.
    """
    import cloud_stt as C
    cfg = C.load_config()
    action = getattr(args, "action", None) or "status"

    def on_for(langs):
        return ", ".join(langs) if langs else "no language"

    if action == "status":
        keys = [p.id for p in C.configured_providers()]
        pref = cfg.get("provider")
        if getattr(args, "json", False):
            print(json.dumps({"enabled": bool(cfg.get("enabled")),
                              "languages": cfg["languages"],
                              "provider": pref,
                              "strict": bool(cfg.get("strict", True)),
                              "keys": keys,
                              "acknowledged": sorted(cfg.get("acknowledged") or {})}))
            return
        print(f"  route      {'on' if cfg.get('enabled') else 'off'}")
        print(f"  languages  {on_for(cfg['languages'])}")
        print(f"  provider   {pref or '(cheapest configured that fits)'}")
        print(f"  strict     {'on' if cfg.get('strict', True) else 'OFF'}"
              f"   {'only providers with a control you can exercise' if cfg.get('strict', True) else 'any provider, including ones you cannot enforce'}")
        print(f"  keys       {', '.join(keys) if keys else 'none stored'}")
        if not cfg.get("enabled"):
            print("\n  Nothing is sent anywhere. Enable one language to change that:")
            print("    wa-transcribe cloud key elevenlabs")
            print("    wa-transcribe cloud enable ro")
        return

    if action == "providers":
        if getattr(args, "json", False):
            print(json.dumps([
                {"id": p.id, "label": p.label, "usd_per_hour": p.usd_per_hour,
                 "control": p.retention.control, "strict_ok": C.strict_ok(p),
                 "needs_confirm": p.retention.control == "account-toggle",
                 "confirmed": bool((cfg.get("acknowledged") or {}).get(p.id)),
                 "has_key": bool(C.get_key(p.id)), "romanian": p.romanian_wer,
                 "key_hint": p.key_hint, "summary": p.retention.summary}
                for p in sorted(C.PROVIDERS.values(), key=lambda p: p.usd_per_hour)]))
            return
        print(f"  {'provider':<12} {'$/hour':>7}  {'strict':<7} {'control':<15} Romanian")
        for p in sorted(C.PROVIDERS.values(), key=lambda p: p.usd_per_hour):
            mark = "yes" if C.strict_ok(p) else "no"
            have = "*" if C.get_key(p.id) else " "
            print(f"{have} {p.id:<12} {p.usd_per_hour:>7.3f}  {mark:<7} "
                  f"{p.retention.control:<15} {p.romanian_wer}")
        print("\n  * = key stored.  strict = the retention control is one this "
              "key can actually use.")
        for p in sorted(C.PROVIDERS.values(), key=lambda p: p.usd_per_hour):
            print(f"\n  {p.label}  ({p.key_hint})")
            print(f"    {p.retention.summary}")
            print(f"    {p.notes}")
        return

    if action == "key":
        p = C.PROVIDERS[args.provider]
        # A key is always typed or pasted by the person who owns it, and it is
        # never taken from an argument: argv is world-readable in `ps`. From a
        # terminal it is read unechoed; from the app it arrives on stdin, which
        # is the same promise through a pipe rather than a tty.
        if sys.stdin.isatty():
            import getpass
            print(f"{p.label} - key from {p.key_hint}")
            key = getpass.getpass("paste key (not echoed): ")
        else:
            key = sys.stdin.readline()
        C.set_key(p.id, key)
        print(f"stored in the login keychain as {C.KEYCHAIN_SERVICE}/{p.id}")
        if p.retention.control == "account-toggle":
            print(f"\n  {p.retention.summary}")
            print(f"  Switch it on, then run: wa-transcribe cloud confirm {p.id}")
        if not cfg.get("provider"):
            cfg["provider"] = p.id
            C.save_config(cfg)
            print(f"set as the preferred provider")
        return

    if action == "forget":
        print("removed" if C.forget_key(args.provider) else "no key was stored")
        return

    if action == "use":
        cfg["provider"] = args.provider
        C.save_config(cfg)
        print(f"preferred provider is now {C.PROVIDERS[args.provider].label}")
        return

    if action == "confirm":
        p = C.PROVIDERS[args.provider]
        if p.retention.control != "account-toggle":
            print(f"{p.label} has nothing to confirm: its control is "
                  f"{p.retention.control}, which this client exercises per request")
            return
        cfg.setdefault("acknowledged", {})[p.id] = time.strftime("%Y-%m-%d")
        C.save_config(cfg)
        print(f"recorded: zero data retention is on for {p.label}")
        return

    if action == "enable":
        langs = sorted({l.lower() for l in args.languages})
        unknown = [l for l in langs if not (2 <= len(l) <= 3 and l.isalpha())]
        if unknown:
            print(f"not language codes: {' '.join(unknown)}", file=sys.stderr)
            sys.exit(2)
        cfg["languages"] = sorted(set(cfg["languages"]) | set(langs))
        cfg["enabled"] = True
        C.save_config(cfg)
        print(f"cloud route on for: {on_for(cfg['languages'])}")
        print("every other language stays on this Mac")
        return

    if action == "toggle":
        cfg["enabled"] = args.state == "on"
        C.save_config(cfg)
        print(f"cloud API {'on' if cfg['enabled'] else 'off'}")
        if cfg["enabled"] and not cfg["languages"]:
            print("no language is allowed yet; nothing will be uploaded")
        return

    if action == "disable":
        if "all" in {l.lower() for l in args.languages}:
            cfg["languages"], cfg["enabled"] = [], False
        else:
            cfg["languages"] = sorted(set(cfg["languages"])
                                      - {l.lower() for l in args.languages})
            cfg["enabled"] = bool(cfg["languages"])
        C.save_config(cfg)
        print(f"cloud route on for: {on_for(cfg['languages'])}")
        return

    if action == "strict":
        cfg["strict"] = args.state == "on"
        C.save_config(cfg)
        if cfg["strict"]:
            print("strict on: only providers with a control you can exercise")
        else:
            print("strict OFF: providers whose retention is a promise only are "
                  "now allowed. Nothing else changed.")
        return

    if action == "costs":
        rows = C.monthly_estimate(args.hours, minutes_per_clip=args.clip_minutes)
        clip = (f", average clip {args.clip_minutes:g} min"
                if args.clip_minutes else "")
        print(f"  {args.hours:g} hours of audio a month{clip}\n")
        print(f"  {'provider':<12} {'$/hour':>7} {'$/month':>8}  {'strict':<7} Romanian")
        for r in rows:
            print(f"  {r['provider']:<12} {r['usd_per_hour']:>7.3f} "
                  f"{r['usd_per_month']:>8.2f}  "
                  f"{'yes' if r['strict_ok'] else 'no':<7} {r['romanian']}")
        return

    if action == "receipts":
        rows = C.read_receipts(args.n)
        if not rows:
            print("no cloud transcription has run")
            return
        for r in rows:
            steps = " ".join(f"{s.get('step')}={s.get('state')}"
                             for s in r.get("retention_steps") or [])
            # A failed call is listed too, and looks different. The audio was
            # uploaded before the refusal came back, so leaving it out would
            # make the log say something untrue.
            note = f"FAILED {r.get('error', '')[:60]}" if r.get("outcome") == "failed" else steps
            print(f"  {r.get('at')}  {r.get('provider'):<11} "
                  f"{r.get('language') or '?':<4} {r.get('audio_seconds'):>6.1f}s "
                  f"${r.get('usd', 0):.4f}  {note}")
        failed = sum(1 for r in rows if r.get("outcome") == "failed")
        print(f"\n  total ${sum(r.get('usd', 0) for r in rows):.4f} over "
              f"{len(rows)} calls"
              f"{f', {failed} failed after upload' if failed else ''}. "
              f"Receipts hold no transcript and no filename.")
        return


def lang_summary(model):
    """The language column: a code when there is one, a phrase when there are 25."""
    if model.languages == EUROPEAN_LANGS:
        return f"{len(model.languages)} European"
    return " ".join(model.languages)


def resolve_model_keys(names, mode="missing"):
    """Turn what was typed into catalogue keys, refusing anything unknown.

    `all` is accepted because both things it can mean are useful, and they are
    not each other's opposite: every model not yet usable, and every model
    currently taking up room. A half-finished download is in both sets at once,
    which is exactly how those bytes stop being the kind nobody ever finds.
    """
    def wanted(m):
        if mode == "present":
            return model_disk_bytes(m.repo) > 0
        return not model_is_cached(m.repo)

    keys = []
    for name in names:
        if name == "all":
            keys += [m.key for m in LOCAL_MODELS.values() if wanted(m)]
            continue
        if name not in LOCAL_MODELS:
            sys.exit(f"no such model: {name}   "
                     f"(known: {' '.join(sorted(LOCAL_MODELS))})")
        keys.append(name)
    return list(dict.fromkeys(keys))


def fetch_models(keys, progress_json=False):
    """Download each named model, reporting as it goes, and stop at the first
    failure rather than starting the next multi-gigabyte transfer regardless."""
    def emit(key):
        if not progress_json:
            return None
        last = None

        def report(done, total):
            # Only when it moves. A stalled transfer would otherwise write the
            # same line twice a second for as long as it is stuck, which tells
            # the reader nothing and buries the line that does.
            nonlocal last
            if done == last:
                return
            last = done
            print(json.dumps({"model": key, "done": done, "total": total,
                              "fraction": min(1.0, done / total) if total else 0.0}),
                  flush=True)
        return report

    for key in keys:
        m = LOCAL_MODELS[key]
        if not progress_json:
            state = "already on disk" if model_is_cached(m.repo) else \
                    f"downloading {gb(m.download)}"
            print(f"  {key:<9} {m.label}   {state}", file=sys.stderr)
        try:
            r = download_model(key, progress=emit(key))
        except Exception as e:
            # Whatever arrived stays: the next attempt resumes from it, and the
            # table now shows those bytes rather than hiding them.
            left = model_disk_bytes(m.repo)
            msg = f"{key}: download failed: {e}"
            if left:
                msg += (f"\n  {gb(left)} of it is on disk and will be resumed; "
                        f"`wa-transcribe model --remove {key}` frees it")
            if progress_json:
                print(json.dumps({"model": key, "error": str(e),
                                  "partial": left}), flush=True)
            sys.exit(msg)
        if not progress_json:
            print(f"  {key:<9} {r['state']}, {gb(r['bytes'])} on disk",
                  file=sys.stderr)


def still_routed(key):
    """Whether routing would reach for this model again on its own.

    True of the multilingual model every other language falls back to, and of
    whichever models English and Romanian are set to. Removing one of those
    frees the disk now and spends it again on the next sentence, which is worth
    saying out loud at the moment of removal.
    """
    repo = LOCAL_MODELS[key].repo
    cfg = engine_config()
    english = ENGLISH_MODELS.get(cfg["english"])
    romanian = ROMANIAN_MODELS.get(cfg["romanian"])
    return bool(repo == PARAKEET_MULTILINGUAL_REPO
                or (english and english.repo == repo)
                or (romanian and romanian.repo == repo))


def history_command(args):
    """Everything under `wa-transcribe history`: keep them or don't, and where.

    Kept out of main() for the same reason `cloud_command` is: this is the part
    of the tool that writes what was said to disk, and a setting with that
    consequence should be read in one place.
    """
    cfg = history_config()
    action = getattr(args, "action", None) or "status"

    if action == "save":
        text = sys.stdin.read()
        if args.source == "dictation":
            path, error = save_dictation(text, app=args.label, engine=args.engine)
        else:
            path, error = save_transcript(text, args.label, source=args.source,
                                          language=args.language, engine=args.engine)
        if getattr(args, "json", False):
            print(json.dumps({"saved": path, "error": error}))
            return
        if error:
            sys.exit(f"not saved: {error}")
        print(path or "saving is off")
        return

    if action == "upkeep":
        # Deleting first: what is about to go needs no sender.
        folder = Path(cfg["folder"])
        deleted = delete_old_notes(folder, cfg["note_days"]) if cfg["note_days"] else 0
        renamed = add_note_senders(folder)
        if args.json:
            print(json.dumps({"deleted": deleted, "renamed": renamed}))
        else:
            print(f"{deleted} WhatsApp transcripts deleted, {renamed} given their sender")
        return

    if action == "count-old":
        due = len(old_notes(Path(cfg["folder"]), args.days))
        print(json.dumps({"count": due}) if args.json
              else f"{due} WhatsApp transcripts were sent more than {args.days} days ago")
        return

    if action in ("on", "off"):
        cfg["enabled"] = action == "on"
        save_history_config(cfg)
    elif action == "note-days":
        cfg["note_days"] = args.days
        save_history_config(cfg)
    elif action == "dictation":
        cfg["save_dictation"] = args.state == "on"
        save_history_config(cfg)
    elif action == "folder":
        folder = Path(args.path).expanduser()
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            sys.exit(f"cannot use that folder: {e}")
        cfg["folder"] = str(folder)
        save_history_config(cfg)

    folder = Path(cfg["folder"])
    kept = sorted(folder.glob("*.txt")) if folder.is_dir() else []
    if getattr(args, "json", False):
        print(json.dumps({"enabled": cfg["enabled"],
                          "folder": cfg["folder"], "kept": len(kept),
                          "exists": folder.is_dir(),
                          "save_dictation": cfg["save_dictation"],
                          "note_days": cfg["note_days"]}))
        return
    where = f"{len(kept)} kept" if folder.is_dir() else "not created yet"
    print(f"  saving     {'on' if cfg['enabled'] else 'off'}")
    print(f"  folder     {cfg['folder']}   ({where})")
    print(f"  dictation  {'saved daily in Dictations/' if cfg['save_dictation'] else 'not saved'}")
    print(f"  WhatsApp   {'deleted %d days after they were sent' % cfg['note_days'] if cfg['note_days'] else 'kept'}")
    if not cfg["enabled"]:
        print("\n  Nothing is written. Turn it back on with:")
        print("    wa-transcribe history on")
    return


def model_command(args):
    """Everything under `wa-transcribe model`: the choice, the precision, and
    the gigabytes.

    Kept out of main() because it is the one command that spends disk and
    bandwidth, and because all three of its jobs read the same catalogue.
    """
    if args.remove:
        for key in resolve_model_keys(args.remove, mode="present"):
            try:
                r = remove_model(key)
            except ModelBusy as busy:
                sys.exit(f"{key}: not removed: {busy}")
            if r["state"] == "absent":
                print(f"  {key:<9} nothing on disk")
                continue
            print(f"  {key:<9} removed, {gb(r['freed'])} freed"
                  + ("   English is back on the default model"
                     if r["reset_english"] else "")
                  + ("   Romanian is back on the default model"
                     if r["reset_romanian"] else ""))
            if still_routed(key):
                print("            it is one of the two the router falls back "
                      "to, so it downloads again on the next dictation "
                      "in that language")
        return

    if args.download:
        fetch_models(resolve_model_keys(args.download, mode="missing"),
                     progress_json=args.progress_json)
        return

    cfg = engine_config()
    if args.choice:
        # The setting is saved only once the weights are there, so it can never
        # name a model that is not on this Mac. `--no-download` opts out of that
        # and accepts a download at the moment of the next dictation instead.
        chosen = ENGLISH_MODELS[args.choice]
        if not args.no_download and not model_is_cached(chosen.repo):
            fetch_models([args.choice], progress_json=args.progress_json)
        cfg["english"] = args.choice
    if args.romanian:
        chosen = ROMANIAN_MODELS[args.romanian]
        if not args.no_download and not model_is_cached(chosen.repo):
            fetch_models([args.romanian], progress_json=args.progress_json)
        cfg["romanian"] = args.romanian
    if args.precision:
        cfg["quantize"] = {"int4": 4, "int8": 8, "full": None}[args.precision]
    if args.choice or args.romanian or args.precision:
        save_engine_config(cfg)

    rows = catalogue()
    precision = {4: "int4", 8: "int8", None: "full"}[cfg["quantize"]]
    total = sum(r["disk_bytes"] for r in rows)
    if args.json:
        print(json.dumps({
            "english": cfg["english"], "precision": precision,
            "repo": ENGLISH_MODELS[cfg["english"]].repo,
            "romanian": cfg["romanian"],
            "romanian_repo": ROMANIAN_MODELS[cfg["romanian"]].repo,
            "choices": {k: m.note for k, m in ENGLISH_MODELS.items()},
            "cached": {k: model_is_cached(m.repo)
                       for k, m in ENGLISH_MODELS.items()},
            "models": rows, "disk_bytes": total, "disk_gb": total / 1e9,
            "multilingual": PARAKEET_MULTILINGUAL_REPO,
        }))
        return

    english = ENGLISH_MODELS[cfg["english"]]
    romanian = ROMANIAN_MODELS[cfg["romanian"]]
    print(f"  English    {cfg['english']:<9} {english.label}   {english.note}")
    print(f"  Romanian   {cfg['romanian']:<9} {romanian.label}   {romanian.note}")
    print(f"  precision  {precision:<9} "
          f"(encoder only; the decoder stays at full precision)")
    print(f"  other languages     {PARAKEET_MULTILINGUAL.label}")
    print()
    print(f"    {'key':<10} {'model':<32} {'languages':<13} "
          f"{'on disk':>9}  {'download':>9}")
    for r in rows:
        m = LOCAL_MODELS[r["key"]]
        mark = "*" if r["selected"] else ("r" if r["romanian_selected"] else " ")
        if r["on_disk"]:
            disk, get = gb(r["disk_bytes"]), "-"
        elif r["partial"]:
            disk, get = f"{gb(r['disk_bytes'])}?", gb(r["download_bytes"])
        else:
            disk, get = "-", gb(r["download_bytes"])
        print(f"  {mark} {r['key']:<10} {m.label:<32} "
              f"{lang_summary(m):<13} {disk:>9}  {get:>9}")
    print(f"\n  {gb(total)} on disk in total."
          f"   * = the model English uses, r = the model Romanian uses.")
    if any(r["partial"] for r in rows):
        print("  ? = an unfinished download; downloading again resumes it, "
              "--remove frees it.")
    print("  wa-transcribe model --download large    fetch one")
    print("  wa-transcribe model --remove japanese   free the disk again")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("list", help="recent voice notes, newest first")
    pl.add_argument("-n", type=int, default=DEFAULT_LIMIT)
    pl.add_argument("--group-share", type=int, metavar="N",
                    help="count at most N notes of each group towards -n, and list the rest too")
    pl.add_argument("--json", action="store_true")

    pd_ = sub.add_parser("describe",
                         help="list chosen files in the same shape as `list`")
    pd_.add_argument("paths", nargs="+", metavar="PATH")
    pd_.add_argument("--json", action="store_true")

    pt = sub.add_parser("transcribe", help="transcribe one note by index or path")
    pt.add_argument("target")
    pt.add_argument("--json", action="store_true")
    pt.add_argument("--progress-json", action="store_true",
                    help="one JSON line per progress update, then the result; "
                         "implies --json")
    pt.add_argument("--engine", default="auto",
                    choices=["auto", "apple", "parakeet", "cloud"],
                    help="override the language-based routing")
    pt.add_argument("--provider", choices=sorted(CLOUD_PROVIDER_IDS),
                    help="which cloud provider, when the route is cloud")
    # Not restricted to the Parakeet set any more: the cloud route reaches
    # languages no local engine has, and refusing to name them here would make
    # the one route that can handle them unreachable.
    pt.add_argument("--language", metavar="CODE",
                    help="known language code, or auto; used for new transcripts or --retranscribe")
    pt.add_argument("--retranscribe", action="store_true",
                    help="replace the saved result with a new transcription")
    pt.add_argument("--fallback-apple", action="store_true",
                    help="use an installed on-device Apple model if Parakeet fails")
    pt.add_argument("--no-daemon", action="store_true",
                    help="load the model in-process instead of keeping it warm")
    pt.add_argument("--label", metavar="NAME",
                    help="what to call this in the saved transcript")
    pt.add_argument("--source", choices=["note", "file", "dictation"],
                    default="file",
                    help="dictation is never saved by this command; the app "
                         "logs it with `history save --source dictation`")
    pt.add_argument("--no-save", action="store_true",
                    help="do not keep a copy, whatever the history setting says")
    pt.add_argument("--keep", action="store_true",
                    help="keep a copy even when saving transcripts is off")

    pcall = sub.add_parser("call", help="merge a saved two-track call as Me and Other")
    pcall.add_argument("folder")
    pcall.add_argument("--json", action="store_true")
    pcall.add_argument("--progress-json", action="store_true",
                       help="one JSON line per progress update, then the result; "
                            "implies --json")
    pcall.add_argument("--engine", default="parakeet",
                       choices=["auto", "apple", "parakeet", "cloud"])
    pcall.add_argument("--provider", choices=sorted(CLOUD_PROVIDER_IDS))
    pcall.add_argument("--language", metavar="CODE")
    pcall.add_argument("--retranscribe", action="store_true")
    pcall.add_argument("--fallback-apple", action="store_true")
    pcall.add_argument("--no-daemon", action="store_true")
    pcall.add_argument("--label", default="Call conversation")
    pcall.add_argument("--no-save", action="store_true")
    pcall.add_argument("--allow-incomplete", action="store_true",
                       help="transcribe whatever was recorded of a damaged call")
    pspk = sub.add_parser("call-speakers",
                          help="the voices of a saved call transcript; rename them")
    pspk.add_argument("folder")
    pspk.add_argument("--json", action="store_true")
    # extend: the app passes one --rename per voice, and each must count.
    pspk.add_argument("--rename", nargs="*", action="extend", metavar="ID=NAME",
                      help="name a voice (an empty NAME clears it); labels always "
                           "follow the call's current name and earlier names")
    pspk.add_argument("--allow-incomplete", action="store_true",
                      help="open the transcript of a damaged call")
    pvp = sub.add_parser("voice-profile",
                         help="whether your voice is known from calls; forget it")
    pvp.add_argument("--reset", action="store_true",
                     help="forget the learned voice; later calls learn it again")
    pvp.add_argument("--json", action="store_true")

    ps_ = sub.add_parser("status", help="what is running and what it costs in memory")
    ps_.add_argument("--json", action="store_true")
    doctor = sub.add_parser("doctor", help="check this installation without loading models or downloading")
    doctor.add_argument("--json", action="store_true")

    pc = sub.add_parser("cloud", help="the optional bring-your-own-key route")
    csub = pc.add_subparsers(dest="action")
    cst = csub.add_parser("status", help="what is on, for which languages")
    cst.add_argument("--json", action="store_true")
    cpr = csub.add_parser("providers", help="price, Romanian quality, retention control")
    cpr.add_argument("--json", action="store_true")
    for name, helptext in (("key", "store an API key in the login keychain"),
                           ("forget", "remove a stored key"),
                           ("use", "prefer this provider"),
                           ("confirm", "record that the account-level control is on")):
        p = csub.add_parser(name, help=helptext)
        p.add_argument("provider", choices=sorted(CLOUD_PROVIDER_IDS))
    pe = csub.add_parser("enable", help="allow a language to leave the Mac")
    pe.add_argument("languages", nargs="+", metavar="LANG")
    pto = csub.add_parser("toggle", help="show or hide the cloud route without forgetting it")
    pto.add_argument("state", choices=["on", "off"])
    pd = csub.add_parser("disable", help="stop sending a language, or all of them")
    pd.add_argument("languages", nargs="+", metavar="LANG")
    pst = csub.add_parser("strict", help="refuse providers with no usable control")
    pst.add_argument("state", choices=["on", "off"])
    pco = csub.add_parser("costs", help="what a month costs at a given volume")
    pco.add_argument("--hours", type=float, default=4.0)
    pco.add_argument("--clip-minutes", type=float, default=None,
                     help="average clip length, for providers with a billing floor")
    pr = csub.add_parser("receipts", help="what was sent, and what was deleted")
    pr.add_argument("-n", type=int, default=20)

    pm = sub.add_parser("model", help="the local models: which are on disk, "
                                      "which English and Romanian use, "
                                      "at what precision")
    pm.add_argument("choice", nargs="?", choices=sorted(ENGLISH_MODELS),
                    help="the English model; omit to show the current one")
    pm.add_argument("--romanian", choices=sorted(ROMANIAN_MODELS),
                    help="the Romanian model; downloaded first if missing")
    pm.add_argument("--precision", choices=["int4", "int8", "full"],
                    help="how the encoder is quantised at load")
    pm.add_argument("--download", nargs="+", metavar="KEY",
                    help="fetch models from Hugging Face now; "
                         "'all' fetches every one not yet on disk")
    pm.add_argument("--remove", nargs="+", metavar="KEY",
                    help="delete downloaded weights and free the disk; "
                         "'all' removes every one")
    pm.add_argument("--no-download", action="store_true",
                    help="record the choice without fetching the model first")
    pm.add_argument("--progress-json", action="store_true",
                    help="one JSON line per progress update, for the app")
    pm.add_argument("--json", action="store_true")

    ph = sub.add_parser("history",
                        help="keep transcripts as text files, and where they go")
    ph.add_argument("--json", action="store_true")
    hsub = ph.add_subparsers(dest="action")
    hsub.add_parser("status", help="what is kept, and where").add_argument(
        "--json", action="store_true")
    hsub.add_parser("on", help="keep every transcript from now on")
    hsub.add_parser("off", help="stop keeping them; what is written stays")
    hfolder = hsub.add_parser("folder", help="where transcripts are written")
    hfolder.add_argument("path")
    hdict = hsub.add_parser("dictation", help="keep dictations in a daily log, or not")
    hdict.add_argument("state", choices=["on", "off"])
    def days(text):
        if text == "off":
            return None
        if not text.isdigit() or int(text) < 1:
            raise argparse.ArgumentTypeError("a number of days, or off")
        return int(text)
    hdays = hsub.add_parser("note-days", help="delete WhatsApp transcripts this many days "
                                              "after they were sent, at each upkeep; or off")
    hdays.add_argument("days", type=days)
    hold = hsub.add_parser("count-old", help="how many WhatsApp transcripts are older than that")
    hold.add_argument("days", type=int)
    hold.add_argument("--json", action="store_true")
    hsub.add_parser("upkeep", help="delete the WhatsApp transcripts that are due, and "
                                   "name senders in older ones").add_argument(
        "--json", action="store_true")
    hsave = hsub.add_parser("save", help="write one transcript read from stdin")
    hsave.add_argument("--source", choices=["note", "file", "dictation"],
                       default="file")
    hsave.add_argument("--label", default="Transcript")
    hsave.add_argument("--language")
    hsave.add_argument("--engine")
    hsave.add_argument("--json", action="store_true")

    sub.add_parser("engines", help="which engine handles which language")
    sub.add_parser("serve", help="hold the model warm until idle (started on demand)")
    sub.add_parser("stop", help="shut the warm model down now")
    sub.add_parser("warm", help="load the dictation model now, without transcribing")
    ptidy = sub.add_parser("tidy", help="vocabulary, clean-up and summaries")
    tsub = ptidy.add_subparsers(dest="action")
    tsub.add_parser("status", help="settings, vocabulary and the local model")
    tset = tsub.add_parser("set", help="turn one setting on or off")
    tset.add_argument("key", choices=["rules", "ai_notes", "ai_calls", "summaries"])
    tset.add_argument("state", choices=["on", "off"])
    tsub.add_parser("vocabulary", help="create the vocabulary file if needed; print its path")
    tsub.add_parser("install", help="download the local clean-up model (~5 GB)")
    tsub.add_parser("remove", help="delete the local clean-up model")
    ttext = tsub.add_parser("text", help="tidy text read from stdin")
    ttext.add_argument("--source", default="dictation",
                       choices=["dictation", "note", "file", "call"])
    pcompact = sub.add_parser("compact-calls",
                              help="store finished call recordings as lossless FLAC")
    pcompact.add_argument("folder", nargs="?", help="one call folder; default all")
    sub.add_parser("live", help="stream framed call audio from stdin and print live text (used by the app while a call records)")

    pev = sub.add_parser("event", help="transcribe a long many-speaker recording or a "
                                       "YouTube link, with speakers named from the agenda")
    pev.add_argument("source", help="an audio or video file, or an http(s) YouTube link")
    pev.add_argument("--agenda", metavar="FILE", help="the agenda as a text file")
    pev.add_argument("--agenda-text", metavar="TEXT", help="the agenda as text")
    pev.add_argument("--agenda-text-file", metavar="FILE",
                     help="the agenda as pasted text, saved to a file to keep it off the "
                          "command line")
    pev.add_argument("--naming", choices=["off", "local", "cloud"],
                     help="who names the speakers; default the saved choice")
    pev.add_argument("--speakers", type=int, metavar="N",
                     help="number of speakers; estimated when omitted")
    pev.add_argument("--out", metavar="DIR", help="folder for the audio and transcript")
    pev.add_argument("--json", action="store_true")
    pev.add_argument("--progress-json", action="store_true",
                     help="one JSON line per progress update, then the result")

    pnm = sub.add_parser("naming", help="speaker naming for events: engine, model, key")
    nsub = pnm.add_subparsers(dest="action")
    nst = nsub.add_parser("status", help="engine, local model, Anthropic key, YouTube")
    nst.add_argument("--json", action="store_true")
    nse = nsub.add_parser("set", help="choose the naming engine")
    nse.add_argument("engine", choices=["off", "local", "cloud"])
    nse.add_argument("--json", action="store_true")
    nin = nsub.add_parser("install", help="download the local naming model "
                                          "(reuses LM Studio's copy when present)")
    nin.add_argument("--progress-json", action="store_true")
    nin.add_argument("--json", action="store_true")
    nrm = nsub.add_parser("remove", help="delete the naming model SpeeGuru downloaded "
                                         "(LM Studio's copy is never deleted)")
    nrm.add_argument("--json", action="store_true")
    nke = nsub.add_parser("key", help="store an Anthropic API key read from stdin")
    nke.add_argument("--json", action="store_true")
    nfo = nsub.add_parser("forget", help="remove the stored Anthropic key")
    nfo.add_argument("--json", action="store_true")
    nyu = nsub.add_parser("upgrade-youtube", help="upgrade yt-dlp, beside the app, to its "
                                                  "newest release")
    nyu.add_argument("--json", action="store_true")

    args = ap.parse_args()

    if args.cmd == "event":
        import events
        events.event_command(args, sys.modules[__name__])
        return

    if args.cmd == "naming":
        import events
        events.naming_command(args, sys.modules[__name__])
        return

    if args.cmd == "doctor":
        report = doctor_report()
        if args.json:
            print(json.dumps(report))
        else:
            print("Installation checks passed" if report["ok"] else "Installation needs attention")
            for row in report["checks"]:
                print(f"  {'OK' if row['ok'] else 'Missing'}: {row['label']} - {row['detail']}")
                if row.get("action"):
                    print(f"    {row['action']}")
        return

    if args.cmd == "serve":
        serve()
        return

    if args.cmd == "live":
        import live_stt
        sys.exit(live_stt.main(sys.modules[__name__]))

    if args.cmd == "tidy":
        import tidy
        tidy.command(args)
        return

    if args.cmd == "compact-calls":
        result = compact_call(args.folder) if args.folder else compact_all_calls()
        print(json.dumps(result))
        return

    if args.cmd == "warm":
        print(json.dumps(warm_dictation_model()))
        return

    if args.cmd == "stop":
        print("stopped" if _send({"cmd": "quit"}, timeout=5.0) else "not running")
        return

    if args.cmd == "status":
        procs = live_processes()
        if args.json:
            print(json.dumps({"processes": procs,
                              "total_mb": round(sum(p["memory_mb"] for p in procs), 1)}))
            return
        if not procs:
            print("nothing running")
            return
        for p in procs:
            print(f"  {p['name']:<22} {p['memory_mb']:>8.1f} MB   pid {p['pid']}")
        print(f"  {'total':<22} {sum(p['memory_mb'] for p in procs):>8.1f} MB")
        return

    if args.cmd == "cloud":
        cloud_command(args)
        return

    if args.cmd == "history":
        history_command(args)
        return

    if args.cmd == "model":
        model_command(args)
        return

    if args.cmd == "engines":
        loc = apple_locales()
        ready = sorted({l.split("-")[0] for l in loc.get("installed", [])})
        avail = sorted({l.split("-")[0] for l in loc.get("supported", [])})
        not_yet = [l for l in avail if l not in ready]
        print(f"apple    ready      {' '.join(ready) or '(none)'}")
        if not_yet:
            print(f"apple    downloadable  {' '.join(not_yet)}"
                  f"   (bin/apple-stt --install LANG)")
        print(f"parakeet fallback  "
              f"{' '.join(sorted(parakeet_langs() - set(ready)))}")
        disk = sum(model_disk_bytes(m.repo) for m in LOCAL_MODELS.values())
        print(f"parakeet on disk   {gb(disk)}"
              f"   (wa-transcribe model)")
        try:
            import cloud_stt as C
            ccfg = C.load_config()
            if ccfg.get("enabled") and ccfg["languages"]:
                who = ccfg.get("provider") or "cheapest configured"
                print(f"cloud    on for    {' '.join(ccfg['languages'])}"
                      f"   via {who}")
            else:
                print("cloud    off       "
                      "(wa-transcribe cloud providers)")
        except Exception:
            print("cloud    unavailable")
        return

    if args.cmd == "describe":
        rows = describe_files(args.paths)
        if args.json:
            print(json.dumps(rows, indent=2))
            return
        if not rows:
            print("nothing to transcribe: no readable file among those paths")
            return
        for i, n in enumerate(rows, 1):
            print(row(n, i))
        return

    if args.cmd == "list":
        notes = list_notes(args.n, args.group_share)
        if args.json:
            print(json.dumps(notes, indent=2))
            return
        if not notes:
            print("no voice notes found in WhatsApp's local cache")
            return
        for i, n in enumerate(notes, 1):
            print(row(n, i))
        return

    if args.cmd == "call":
        t0 = time.time()
        try:
            with progress_lines(args.progress_json) as progress:
                result = transcribe_saved_call(
                    Path(args.folder), engine=args.engine,
                    use_daemon=not args.no_daemon, language=args.language,
                    fallback_apple=args.fallback_apple, provider=args.provider,
                    label=args.label, save=not args.no_save,
                    retranscribe=args.retranscribe,
                    allow_incomplete=args.allow_incomplete, progress=progress)
        except RuntimeError as error:
            print(str(error), file=sys.stderr)
            sys.exit(1)
        elapsed = time.time() - t0
        if args.json or args.progress_json:
            output = dict(result)
            output["seconds"] = elapsed
            if args.progress_json:
                output = {"stage": "result", **output}
            print(json.dumps(output), flush=args.progress_json)
        else:
            print(result["text"])
            if result.get("saved"):
                print(f"[saved {result['saved']}]", file=sys.stderr)
            elif result.get("save_error"):
                print(f"[not saved: {result['save_error']}]", file=sys.stderr)
        return

    if args.cmd == "call-speakers":
        t0 = time.time()
        try:
            renames = None
            if args.rename is not None:
                renames = {}
                for pair in args.rename:
                    voice_id, equals, name = pair.partition("=")
                    if not equals or not voice_id.strip():
                        raise RuntimeError(f"rename as ID=NAME, not {pair!r}")
                    renames[voice_id.strip()] = name
            import speakers
            result = speakers.call_speakers(
                sys.modules[__name__], Path(args.folder), renames=renames,
                allow_incomplete=args.allow_incomplete)
        except RuntimeError as error:
            print(str(error), file=sys.stderr)
            sys.exit(1)
        except OSError as error:
            print(f"The call's speakers could not be read or renamed: {error}",
                  file=sys.stderr)
            sys.exit(1)
        if args.json:
            output = dict(result)
            output["seconds"] = time.time() - t0
            print(json.dumps(output))
        else:
            print(result["text"])
        return

    if args.cmd == "voice-profile":
        import speakers
        try:
            result = speakers.reset_profile() if args.reset else speakers.profile_status()
        except OSError as error:
            print(f"The voice profile could not be read or reset: {error}", file=sys.stderr)
            sys.exit(1)
        if args.json:
            print(json.dumps(result))
        elif args.reset:
            print("Your voice is forgotten; it is learned again from your next calls.")
        else:
            print(f"Your voice is known from {result['calls']} calls." if result["known"]
                  else "Your voice is not known yet; it is learned from calls.")
        return

    try:
        with progress_lines(args.progress_json) as progress:
            notes = list_notes(max(DEFAULT_LIMIT, 50)) if args.target.isdigit() else []
            path = resolve(args.target, notes)
            t0 = time.time()
            r = transcribe_saved(path, engine=args.engine, use_daemon=not args.no_daemon,
                                 language=args.language, fallback_apple=args.fallback_apple,
                                 provider=getattr(args, "provider", None),
                                 label=args.label, source=args.source,
                                 save=not args.no_save, retranscribe=args.retranscribe,
                                 force_save=args.keep, progress=progress)
    except RuntimeError as e:
        # These are the expected refusals - no key, language not opted in, a
        # provider that would not honour zero retention - and every one of them
        # has already been written as a sentence the user can act on. A
        # traceback on top of that just buries the sentence.
        print(str(e), file=sys.stderr)
        sys.exit(1)
    el = time.time() - t0
    saved, error = r.get("saved"), r.get("save_error")
    if args.json or args.progress_json:
        output = {"path": str(path), "text": r["text"], "seconds": el,
                  "engine": r.get("engine"), "language": r.get("language"),
                  "model": r.get("model"), "bits": r.get("bits"),
                  "model_label": model_label(r),
                  "cached": r.get("cached", False),
                  "cache_origin": r.get("cache_origin"),
                  "language_override": r.get("language_override"),
                  "language_warning": r.get("language_warning"),
                  "usd": r.get("usd"), "saved": saved,
                  "save_error": error, "tidied": r.get("tidied"),
                  "summary": r.get("summary")}
        if args.progress_json:
            output = {"stage": "result", **output}
        print(json.dumps(output), flush=args.progress_json)
    else:
        print(r["text"])
        # The price is on stderr with the rest of the provenance. A cloud
        # transcription that cost money should say so on the spot, not only in
        # a receipts file nobody opens.
        cost = f"  ${r['usd']:.4f}" if r.get("usd") is not None else ""
        print(f"\n[{el:.1f}s  {r.get('language') or '?'} via {model_label(r)}{cost}]",
              file=sys.stderr)
        if saved:
            print(f"[saved {saved}]", file=sys.stderr)
        elif error:
            print(f"[not saved: {error}]", file=sys.stderr)


if __name__ == "__main__":
    main()
