"""Transcribe Event: a long many-speaker recording, or a YouTube link, in full.

    wa_voice.py event SOURCE [--agenda FILE] [--agenda-text TEXT] [--agenda-text-file FILE]
        [--naming off|local|cloud] [--speakers N] [--out DIR] [--json] [--progress-json]
    wa_voice.py naming status|set ENGINE|install|remove|key|forget|upgrade-youtube
        [--json] [--progress-json]

SOURCE is an audio or video file, or a YouTube link (audio only is
downloaded; see youtube.py). Recognition and diarisation run in a separate
process (transcribe_meeting.py --event), so the memory they used is returned
to the system before a local naming model is loaded. As soon as recognition
is done the transcript is written with Speaker N labels (and the recogniser's
own JSON kept beside it as "(diarised).json"), so stopping during naming
loses nothing; speakers are then named from the agenda (naming.py) and the
files are written again with the names: .txt, .srt, (plain).txt and .json,
in the same formats as transcribe_meeting. When the same event was
transcribed before, the unnamed files are written as "... (naming
unfinished)" beside the earlier transcript, which they replace only once
this run's names are written.

Files are named "Title [video id]" for a YouTube link and "Name [hash of the
file's path]" for a local file, so two events with one title never share
audio or overwrite each other's transcripts. One event runs at a time, and
one naming install (lock files in the SpeeGuru support folder); an event with
local naming holds the install lock while it names, and is refused at once
while an install runs.

With --progress-json every update is one line on stdout:
    {"stage": "download|transcribe|diarise|naming|write|done", "fraction": 0-1, "message": "..."}
`fraction` is the progress within that stage. A failure is
{"stage": "error", "message": "..."} and exit code 1; on success the last
line is the result object with "stage": "result".
"""

import contextlib
import errno
import hashlib
import itertools
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import naming
import youtube

HERE = Path(__file__).resolve().parent
SUPPORT = naming.SUPPORT
MODELS_SUPPORT = SUPPORT / "models"
TITANET_NAME = "nemo_en_titanet_large.onnx"
TITANET_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/"
               "speaker-recongition-models/nemo_en_titanet_large.onnx")
TITANET_SHA256 = "d51abcf31717ef28162f26acb9d44dd4127c3d44c9b8624f699f3425daca8e77"
TITANET_BYTES = 101405493
DEV_MODELS = Path.home() / ".local" / "share" / "local-stt" / "models"
AGENDA_LIMIT = 1_000_000
AUDIO_SUFFIXES = (".webm", ".m4a", ".opus", ".ogg", ".mp3", ".aac", ".wav", ".flac")
STAGES = ("download", "transcribe", "diarise", "naming", "write", "done")
LIVE_REFUSED = {"is_live": "this video is still live; transcribe it once the stream has ended",
                "is_upcoming": "this video has not started yet",
                "post_live": "YouTube is still processing this stream; try again later"}
EVENT_LOCK = "event.lock"
INSTALL_LOCK = "naming-install.lock"
EVENT_BUSY = "Another event is already running"
INSTALL_BUSY = "The naming model is already being installed, or an event is using it"
NAMING_BUSY = ("The local naming model is being installed; "
               "start the event when that has finished")
UNFINISHED = " (naming unfinished)"
OUTPUT_SUFFIXES = (".txt", ".srt", " (plain).txt", ".json", " (diarised).json")

_CHILDREN = set()


class EventError(RuntimeError):
    """A refusal or failure with a sentence the user can act on."""


@contextlib.contextmanager
def exclusive(name, busy):
    """Hold an exclusive lock file in the support folder, or raise EventError(busy).

    The lock is released when the process ends, however it ends."""
    import fcntl
    SUPPORT.mkdir(parents=True, exist_ok=True)
    handle = open(SUPPORT / name, "a+")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
                raise EventError(busy)
            raise EventError(f"the lock file cannot be used: {error.strerror or error}")
        yield
    finally:
        handle.close()


def _short(error, what):
    """One line for an unexpected failure: what failed, and why."""
    text = str(error).strip().splitlines()[0] if str(error).strip() else ""
    line = f"{what}: {type(error).__name__}" + (f": {text}" if text else "")
    return line[:300]


# --------------------------------------------------------------- progress

class Reporter:
    """Progress as JSON lines on stdout, or as short lines on stderr."""

    def __init__(self, json_lines=False, stream=None):
        self.json_lines = json_lines
        self.stream = stream
        self.last = None

    def __call__(self, stage, fraction, message=""):
        fraction = round(max(0.0, min(1.0, float(fraction))), 4)
        now = time.monotonic()
        if self.last and self.last[0] == stage and fraction < 1.0 and fraction > 0.0 \
                and fraction - self.last[1] < 0.005 and now - self.last[2] < 0.5:
            return
        self.last = (stage, fraction, now)
        if self.json_lines:
            print(json.dumps({"stage": stage, "fraction": fraction, "message": message}),
                  file=self.stream or sys.stdout, flush=True)
        else:
            print(f"{stage:<10} {fraction * 100:5.1f}%  {message}",
                  file=self.stream or sys.stderr, flush=True)

    def error(self, message):
        if self.json_lines:
            print(json.dumps({"stage": "error", "message": message}),
                  file=self.stream or sys.stdout, flush=True)
        else:
            print(message, file=sys.stderr, flush=True)


# ----------------------------------------------------------------- inputs

def read_agenda(path=None, text=None, description=None, text_path=None):
    """`(agenda, source)`: a file, pasted text, the video description, or none.

    `text_path` is pasted text the app saved to a file, so it never goes on
    the command line: read as a file, reported as text."""
    if sum(1 for given in (path, text, text_path) if given) > 1:
        raise EventError("give the agenda as a file or as text, not both")
    if text_path:
        agenda, source = read_agenda(text_path)
        return agenda, ("text" if agenda else source)
    if path:
        file = Path(path).expanduser()
        try:
            data = file.read_bytes()
        except OSError as error:
            raise EventError(f"the agenda file cannot be read: {error.strerror or error}")
        if len(data) > AGENDA_LIMIT:
            raise EventError("the agenda file is too large; an agenda is a page or two of text")
        try:
            agenda = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise EventError("the agenda must be a plain text file (UTF-8)")
        return (agenda.strip(), "file") if agenda.strip() else ("", "none")
    if text is not None and text.strip():
        if len(text.encode("utf-8")) > AGENDA_LIMIT:
            raise EventError("the agenda text is too long")
        return text.strip(), "text"
    if description and description.strip():
        return description.strip(), "youtube"
    return "", "none"


def referenced_model(voice):
    """The local naming model `naming install` recorded, or None."""
    return voice.engine_config().get("naming_model")


def configured_engine(voice):
    engine = voice.engine_config().get("naming", "off")
    return engine if engine in naming.ENGINES else "off"


def embedding_model(voice, report=None, fetch=None):
    """TitaNet: bundled, beside the app, or the developer copy; else downloaded."""
    candidates = [Path(voice.MODELS) / TITANET_NAME, MODELS_SUPPORT / TITANET_NAME,
                  DEV_MODELS / TITANET_NAME]
    for candidate in candidates:
        try:
            if candidate.is_file() and candidate.stat().st_size == TITANET_BYTES:
                return candidate
        except OSError:
            continue
    target = MODELS_SUPPORT / TITANET_NAME
    MODELS_SUPPORT.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    (fetch or _fetch)(TITANET_URL, partial,
                      lambda f: report and report("download", f, "speaker model"))
    digest = hashlib.sha256()
    with partial.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != TITANET_SHA256:
        partial.unlink(missing_ok=True)
        raise EventError("the speaker model download is damaged; try again")
    partial.replace(target)
    return target


def _fetch(url, target, progress):
    import requests
    try:
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length") or TITANET_BYTES)
            done = 0
            with open(target, "wb") as handle:
                for block in response.iter_content(1 << 20):
                    handle.write(block)
                    done += len(block)
                    progress(min(1.0, done / max(total, 1)))
    except requests.RequestException as error:
        raise EventError(f"the speaker model could not be downloaded: {error}")


def source_tag(path):
    """Eight hex digits of the file's full path: two files with one name are
    two events."""
    full = str(Path(path).expanduser().resolve())
    return hashlib.sha256(full.encode("utf-8", "surrogateescape")).hexdigest()[:8]


def event_name(title, url=None, path=None):
    """"Title [video id]" for a YouTube link, "Name [path hash]" for a file."""
    tag = youtube.video_id(url) if url else source_tag(path)
    return f"{youtube.safe_name(title)} [{tag}]"


def _stored(folder, stem):
    """The event JSON written for `stem` in `folder`, or None."""
    try:
        data = json.loads((Path(folder) / f"{stem}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _same_event(data, source=None, url=None):
    """True when an event JSON was written for this link, or this file."""
    if not data.get("speeguru_event"):
        return False
    if url:
        return data.get("url") == url
    return not data.get("url") and source is not None and \
        data.get("source") == str(Path(source).expanduser().resolve())


def existing_audio(folder, name, ffprobe, url=None):
    """An earlier complete download of this event in `folder`, or None.

    With `url`, only a file whose name carries that video's id, and whose
    transcript, when there is one, records that same link: a title alone is
    never taken for the same video.
    """
    if url:
        if f"[{youtube.video_id(url)}]" not in name:
            return None
        stored = _stored(folder, name)
        if stored is not None and stored.get("url") != url:
            return None
    for suffix in AUDIO_SUFFIXES:
        candidate = Path(folder) / f"{name}{suffix}"
        if candidate.is_file() and not Path(str(candidate) + ".part").exists():
            try:
                audio, video = youtube.streams(candidate, ffprobe)
            except (youtube.YouTubeError, OSError, ValueError, subprocess.SubprocessError):
                continue
            if audio and not video:
                return candidate
    return None


def free_stem(folder, stem, source=None, url=None):
    """`stem`, or "stem (2)" and so on: never a name whose files are someone
    else's or another event's. Only this same event's earlier transcript
    (the same link, or the same file) is replaced."""
    for n in range(1, 100):
        candidate = stem if n == 1 else f"{stem} ({n})"
        paths = [Path(folder) / f"{candidate}{s}" for s in OUTPUT_SUFFIXES]
        if not any(p.exists() for p in paths):
            return candidate
        stored = _stored(folder, candidate)
        if stored is not None and _same_event(stored, source, url):
            return candidate                # this event's own earlier output: replace it
    raise EventError("too many transcripts with this name in the folder")


# ------------------------------------------------------------- transcribe

def _stop_children(signum, frame):
    for child in list(_CHILDREN) + list(youtube.ACTIVE):
        try:
            child.terminate()
        except Exception:
            pass
    raise SystemExit(128 + signum)


def transcribe(audio, speakers, titanet, report, python=None, script=None):
    """Run transcribe_meeting.py --event in its own process; return its JSON."""
    with tempfile.TemporaryDirectory(prefix="speeguru-event-") as folder:
        # -I: nothing from the current directory or PYTHONPATH; started in
        # its own temporary folder.
        argv = [python or sys.executable, "-I", str(script or HERE / "transcribe_meeting.py"),
                str(Path(audio).resolve()), "-o", folder, "--event", "--engine", "auto",
                "--embedding-model", str(Path(titanet).resolve()), "--progress-json"]
        if speakers:
            argv += ["-n", str(int(speakers))]
        child = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 text=True, bufsize=1, cwd=folder)
        _CHILDREN.add(child)
        errors = []
        reader = threading.Thread(target=lambda: errors.append(child.stderr.read()), daemon=True)
        reader.start()
        try:
            for line in child.stdout:
                line = line.strip()
                if line.startswith("{"):
                    try:
                        update = json.loads(line)
                    except ValueError:
                        continue
                    if update.get("stage") in ("transcribe", "diarise"):
                        report(update["stage"], update.get("fraction", 0.0),
                               update.get("message", ""))
            child.wait()
        finally:
            _CHILDREN.discard(child)
            if child.poll() is None:
                child.terminate()
        reader.join(timeout=5)
        for pipe in (child.stdout, child.stderr):
            pipe.close()
        if child.returncode != 0:
            lines = [l for l in "".join(errors).splitlines() if l.strip()]
            raise EventError(f"transcription failed: {lines[-1].strip() if lines else 'exit ' + str(child.returncode)}")
        outputs = list(Path(folder).glob("*.json"))
        if not outputs:
            raise EventError("transcription produced no result")
        data = json.loads(outputs[0].read_text())
        plain = list(Path(folder).glob("* (plain).txt"))
        data["plain"] = plain[0].read_text() if plain else ""
        return data


def turns_from(data):
    """Diarised blocks as naming turns, each with its own words.

    Stretches that diarisation could not give a voice of their own ("unsure":
    a cluster with too little speech, folded into the nearest voice) become
    turns of their own marked `unsure`: they keep that voice's label, but
    naming never gives them its name.
    """
    words = sorted(data.get("words") or [], key=lambda w: w["start"])
    unsure = [(float(s), float(e)) for s, e in (data.get("unsure") or [])]

    def doubtful(word):
        middle = (float(word["start"]) + float(word["end"])) / 2
        return any(s <= middle <= e for s, e in unsure)

    turns, k = [], 0
    for block in data.get("blocks") or []:
        own = []
        while k < len(words) and words[k]["start"] < block["start"]:
            k += 1
        j = k
        while j < len(words) and words[j]["start"] <= block["end"]:
            own.append(words[j])
            j += 1
        k = j
        label = f"Speaker {int(block['speaker']) + 1}"
        if not unsure or not any(doubtful(w) for w in own):
            turns.append({"label": label, "start": block["start"], "end": block["end"],
                          "text": block["text"], "words": own})
            continue
        for flag, group in itertools.groupby(own, key=doubtful):
            group = list(group)
            text = "".join(str(w.get("text") or "") for w in group).strip()
            if not text:
                continue
            turn = {"label": label, "start": group[0]["start"], "end": group[-1]["end"],
                    "text": text, "words": group}
            if flag:
                turn["unsure"] = True
            turns.append(turn)
    return turns


# ----------------------------------------------------------------- output

def srt_ts(t):
    ms = int(round(t * 1000))
    s_, ms = divmod(ms, 1000)
    m_, s_ = divmod(s_, 60)
    h_, m_ = divmod(m_, 60)
    return f"{h_:02d}:{m_:02d}:{s_:02d},{ms:03d}"


def _replace_text(path, text):
    """Write `text` to `path` in one step: a reader (or a stop halfway) sees
    the old file or the new one, never half of one."""
    path = Path(path)
    partial = path.with_name(f".{path.name}.partial")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, path)


def keep_recognition(folder, stem, data):
    """The recogniser's own result beside the transcript, as "(diarised).json"."""
    out = Path(folder) / f"{stem} (diarised).json"
    _replace_text(out, json.dumps({k: v for k, v in data.items() if k != "plain"},
                                  indent=2, ensure_ascii=False))
    return out


def write_outputs(folder, stem, title, source, data, turns, result, agenda, agenda_source,
                  url=None, pending=False):
    """The four transcript files with names applied; returns their paths.

    `pending` writes them before naming has finished: every speaker keeps
    its label and the header says names are still to come."""
    folder = Path(folder)
    names = {}
    for entry in result["speakers"]:
        for ti in entry["turns"]:
            names[ti] = entry["name"]
    ordered = sorted(range(len(turns)), key=lambda i: turns[i]["start"])
    shown = {}
    for rank, i in enumerate(ordered):
        shown[i] = names.get(rank) or turns[i]["label"]

    duration = float(data.get("duration_sec") or 0.0)
    labels = list(dict.fromkeys(t["label"] for t in turns))
    asr = data.get("asr_model") or "parakeet"
    engine = result["engine"]
    if engine == "cloud" and result.get("model"):
        where = (f"transcribed on this Mac: {asr} + titanet-large; speaker names by "
                 f"{result['model']} (transcript text sent to Anthropic)")
    elif engine == "local" and result.get("model"):
        where = f"fully local: {asr} + titanet-large; speaker names by {result['model']}"
    else:
        where = f"fully local: {asr} + titanet-large"
    if pending and engine != "off" and agenda:
        naming_line = "Speaker names: not named yet (saved before speaker naming finished)"
    else:
        naming_line = (f"Speaker names from the agenda ({agenda_source}), each proven by the "
                       f"transcript or the programme: "
                       f"{result['named']} named, {result['unnamed']} unnamed"
                       if engine != "off" and agenda else "Speaker names: not named")
    if result.get("error"):
        naming_line += f" (naming failed: {result['error']})"

    def hms(t):
        return naming.hms(t)

    txt = folder / f"{stem}.txt"
    lines = [f"{title}\n",
             f"Duration {hms(duration)} | {len(labels)} speakers | {where}\n",
             naming_line + "\n",
             "=" * 72 + "\n\n"]
    lines += [f"[{hms(turns[i]['start'])}] {shown[i]}: {turns[i]['text']}\n\n" for i in ordered]
    _replace_text(txt, "".join(lines))

    srt = folder / f"{stem}.srt"
    _replace_text(srt, "".join(
        f"{n}\n{srt_ts(turns[i]['start'])} --> {srt_ts(turns[i]['end'])}\n"
        f"{shown[i]}: {turns[i]['text']}\n\n" for n, i in enumerate(ordered, 1)))

    plain = folder / f"{stem} (plain).txt"
    _replace_text(plain, (data.get("plain") or "").strip() + "\n")

    public = [{k: v for k, v in s.items() if k != "turns"} for s in result["speakers"]]
    by_label = {}
    for entry in result["speakers"]:
        by_label.setdefault(entry["label"], set()).add(entry["name"] or entry["label"])
    out = folder / f"{stem}.json"
    blocks = []
    for rank, i in enumerate(ordered):
        block = {"speaker": int(turns[i]["label"].split()[-1]) - 1,
                 "label": turns[i]["label"], "name": names.get(rank),
                 "start": turns[i]["start"], "end": turns[i]["end"],
                 "text": turns[i]["text"]}
        if turns[i].get("unsure"):
            block["unsure"] = True
        blocks.append(block)
    summary = {"engine": engine, "model": result.get("model"),
               "named": result["named"], "unnamed": result["unnamed"],
               "excerpt": result.get("excerpt", False), "error": result.get("error"),
               "note": result.get("note"), "agenda_source": agenda_source,
               "agenda": agenda, "speakers": public, "rejected": result.get("rejected", [])}
    if pending:
        summary["pending"] = True
    _replace_text(out, json.dumps({
        "speeguru_event": 1,
        "title": title,
        "source": str(source),
        "url": url,
        "duration_sec": duration,
        "asr_model": asr,
        "embedding_model": data.get("embedding_model"),
        "speakers": {label: " / ".join(sorted(v)) for label, v in by_label.items()},
        "naming": summary,
        "chunks": data.get("chunks"),
        "unsure": data.get("unsure") or [],
        "blocks": blocks,
        "words": data.get("words"),
    }, indent=2, ensure_ascii=False))
    return txt, srt, plain, out


@contextlib.contextmanager
def _signals_held():
    """SIGTERM and SIGINT wait until the block is done, then act as they
    would have (Cancel stops the run): a few renames are never cut in two.
    Outside the main thread, where Python cannot set handlers, nothing is held."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    caught = []
    previous = {sig: signal.signal(sig, lambda signum, frame: caught.append((signum, frame)))
                for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        for signum, frame in caught[:1]:
            handler = previous[signum]
            if callable(handler):
                handler(signum, frame)
            elif handler == signal.SIG_DFL:
                signal.raise_signal(signum)


def promote(folder, work, stem):
    """Move this run's finished files from `work` onto `stem`, replacing the
    earlier transcript file by file; returns the four transcript paths. The
    JSON goes last: until then the event's own record is the earlier one. A
    stop meanwhile waits until every file is moved, so it never leaves the
    earlier transcript's files mixed with this run's."""
    folder = Path(folder)
    with _signals_held():
        for suffix in (" (diarised).json", ".txt", ".srt", " (plain).txt", ".json"):
            source = folder / f"{work}{suffix}"
            if source.exists():
                os.replace(source, folder / f"{stem}{suffix}")
    return tuple(folder / f"{stem}{s}" for s in (".txt", ".srt", " (plain).txt", ".json"))


def drop_unfinished(folder, stem, source=None, url=None):
    """Remove what stopped runs of this event left as "stem (naming
    unfinished)", once a run has written its names: files whose JSON says
    they are this event's, or half-written ones without a readable JSON
    (the stem carries this event's video id or path hash). Another event's
    files stay."""
    folder = Path(folder)
    for n in range(1, 100):
        candidate = stem + UNFINISHED + ("" if n == 1 else f" ({n})")
        paths = [folder / f"{candidate}{s}" for s in OUTPUT_SUFFIXES]
        paths += [p.with_name(f".{p.name}.partial") for p in paths]
        if not any(p.exists() for p in paths):
            continue
        stored = _stored(folder, candidate)
        if stored is not None and not _same_event(stored, source, url):
            continue
        for p in paths:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass                      # left as it is; the transcript itself is written


# ------------------------------------------------------------------ event

def run_event(voice, source, agenda_file=None, agenda_text=None, engine_name=None,
              speakers=None, out=None, report=None, downloader=None, transcriber=None,
              engine_factory=None, titanet=None, agenda_text_file=None):
    """Download if needed, transcribe, diarise, name and write. Returns the result."""
    report = report or Reporter()
    engine_name = engine_name or configured_engine(voice)
    if engine_name not in naming.ENGINES:
        raise EventError(f"unknown naming engine '{engine_name}'")
    if speakers is not None and int(speakers) < 1:
        raise EventError("--speakers must be at least 1")

    url = meta = None
    if youtube.looks_like_url(source):
        try:
            url = youtube.canonical_url(source)
        except youtube.YouTubeError as error:
            raise EventError(str(error))
        downloader = downloader or youtube.Downloader()
        report("download", 0.0, "reading the video details")
        try:
            meta = downloader.metadata(url)
        except youtube.YouTubeError as error:
            raise EventError(str(error))
        if meta.get("live_status") in LIVE_REFUSED:
            raise EventError(LIVE_REFUSED[meta["live_status"]])
        title = meta.get("title") or meta.get("id") or "YouTube event"
    else:
        path = Path(str(source)).expanduser()
        if not path.is_file():
            raise EventError(f"no such file: {path}")
        path = path.resolve()
        title = path.stem

    agenda, agenda_source = read_agenda(agenda_file, agenda_text,
                                        meta.get("description") if meta else None,
                                        text_path=agenda_text_file)

    engine = None
    if engine_name != "off" and agenda:
        engine = (engine_factory(engine_name) if engine_factory else
                  naming.engine_for(engine_name, referenced_model(voice)))
        if engine_name == "cloud":
            # The first cloud run installs the Anthropic SDK: a line first,
            # so the window does not sit silent while pip runs.
            report("naming", 0.0, "preparing the cloud client")
        try:
            engine.check()
        except naming.NamingError as error:
            raise EventError(str(error))
    # Local naming runs on the packages in llm-site: never while `naming
    # install` is upgrading them. Checked now, before hours of recognition,
    # and held while naming runs.
    local = engine is not None and engine_name == "local"
    if local:
        with exclusive(INSTALL_LOCK, NAMING_BUSY):
            pass

    name = event_name(title, url=url, path=None if url else path)
    folder = Path(out).expanduser() if out else Path(voice.history_config()["folder"]) / name
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise EventError(f"the output folder cannot be created: {error.strerror or error}")
    stem = free_stem(folder, name, source=None if url else path, url=url)

    titanet = titanet or embedding_model(voice, report)

    if url:
        audio = existing_audio(folder, name, voice.FFPROBE, url=url)
        if audio:
            report("download", 1.0, "already downloaded")
        else:
            try:
                audio = downloader.download(url, folder, name,
                                            progress=lambda f, m: report("download", f, m),
                                            ffmpeg=voice.FFMPEG)
                youtube.require_audio_only(audio, voice.FFPROBE)
            except youtube.YouTubeError as error:
                raise EventError(str(error))
    else:
        audio = path

    report("transcribe", 0.0, "starting")
    data = (transcriber or transcribe)(audio, speakers, titanet, report)
    turns = turns_from(data)
    if not turns:
        raise EventError("no speech was recognised")

    # Hours of recognition are on disk before naming starts: a stop or a
    # crash during naming leaves the transcript with Speaker N labels. When
    # this event was transcribed before, those files go under a stem of
    # their own, so the earlier named transcript stays until this run's
    # names are written.
    earlier = any((folder / f"{stem}{s}").exists() for s in OUTPUT_SUFFIXES)
    work = free_stem(folder, stem + UNFINISHED, source=None if url else path,
                     url=url) if earlier else stem
    try:
        keep_recognition(folder, work, data)
        unnamed = naming.name_speakers(agenda, turns, None)
        unnamed["engine"] = engine_name
        write_outputs(folder, work, title, audio, data, turns, unnamed,
                      agenda, agenda_source, url, pending=True)
    except OSError as error:
        raise EventError(f"the transcript cannot be written: {error.strerror or error}")

    report("naming", 0.0, "reading the agenda" if engine else "speaker naming is off")
    with contextlib.ExitStack() as held:
        busy = None
        if local:
            try:
                held.enter_context(exclusive(INSTALL_LOCK, NAMING_BUSY))
            except EventError as error:
                busy = str(error)         # an install began meanwhile: never wait on it
        if busy:
            result = naming.name_speakers(agenda, turns, None)
            result["error"] = busy
        else:
            result = naming.name_speakers(agenda, turns, engine,
                                          lambda f, m="": report("naming", f, m))
    if engine is None or busy:
        result["engine"] = engine_name
        if engine_name != "off" and not agenda:
            result["note"] = "no agenda: speakers keep their labels"
    report("naming", 1.0, f"{result['named']} named")

    report("write", 0.0, "writing the transcript")
    # A failure from here on leaves this run's files, unnamed or partly
    # named, beside any earlier transcript: the message says where.
    kept = f'; the files written so far are kept as "{work}" in {folder}'
    try:
        txt, srt, plain, js = write_outputs(folder, work, title, audio, data, turns, result,
                                            agenda, agenda_source, url)
        if work != stem:
            txt, srt, plain, js = promote(folder, work, stem)
    except OSError as error:
        raise EventError(f"the transcript cannot be written: {error.strerror or error}" + kept)
    except Exception as error:
        raise EventError(_short(error, "the transcript could not be written") + kept) from error
    drop_unfinished(folder, stem, source=None if url else path, url=url)
    report("write", 1.0, str(txt))
    output = {
        "title": title,
        "audio": str(audio),
        "transcript": str(txt),
        "srt": str(srt),
        "json": str(js),
        "duration": float(data.get("duration_sec") or 0.0),
        "agenda_source": agenda_source,
        "naming": {"engine": result["engine"], "model": result.get("model"),
                   "named": result["named"], "unnamed": result["unnamed"]},
        "speakers": [{"label": s["label"], "name": s["name"], "seconds": s["seconds"],
                      "evidence": s["evidence"]} for s in result["speakers"]],
    }
    if result.get("error"):
        output["naming"]["error"] = result["error"]
    if result.get("note"):
        output["naming"]["note"] = result["note"]
    report("done", 1.0, "finished")
    return output


def event_command(args, voice):
    report = Reporter(json_lines=args.progress_json)
    previous = {sig: signal.signal(sig, _stop_children) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        with exclusive(EVENT_LOCK, EVENT_BUSY):
            result = run_event(voice, args.source, agenda_file=args.agenda,
                               agenda_text=args.agenda_text, engine_name=args.naming,
                               speakers=args.speakers, out=args.out, report=report,
                               agenda_text_file=getattr(args, "agenda_text_file", None))
    except (EventError, naming.NamingError, youtube.YouTubeError) as error:
        report.error(str(error))
        sys.exit(1)
    except Exception as error:           # never a traceback where the app expects JSON
        report.error(_short(error, "the event could not be transcribed"))
        sys.exit(1)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    if args.progress_json:
        print(json.dumps({"stage": "result", **result}, ensure_ascii=False), flush=True)
    elif args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(result["transcript"])
        n = result["naming"]
        print(f"[{n['engine']}: {n['named']} named, {n['unnamed']} unnamed; "
              f"agenda: {result['agenda_source']}]", file=sys.stderr)


# ----------------------------------------------------------------- naming

def naming_status(voice):
    return {"engine": configured_engine(voice),
            "local": naming.local_status(referenced_model(voice)),
            "cloud": {"key": bool(naming.get_key()), "model": naming.CLOUD_MODEL},
            "youtube": youtube.status()}


def naming_command(args, voice):
    """`naming ...`: any unexpected failure is one error line and exit 1."""
    try:
        _naming_command(args, voice)
    except Exception as error:           # SystemExit passes through untouched
        message = _short(error, "speaker naming settings failed")
        if getattr(args, "progress_json", False) or getattr(args, "json", False):
            print(json.dumps({"stage": "error", "message": message}), flush=True)
        else:
            print(message, file=sys.stderr, flush=True)
        sys.exit(1)


def _naming_command(args, voice):
    action = args.action or "status"
    as_json = getattr(args, "json", False)

    def emit(obj, text):
        print(json.dumps(obj) if as_json else text)

    if action == "status":
        status = naming_status(voice)
        local, cloud, yt = status["local"], status["cloud"], status["youtube"]
        emit(status, "\n".join([
            f"  engine    {status['engine']}",
            f"  local     {'installed' if local['installed'] else 'not installed'}"
            f"  {local['path'] or local['model'] or naming.LOCAL_REPO}  ({local['size_gb']:.1f} GB)",
            f"  cloud     {'key stored' if cloud['key'] else 'no key'}  ({cloud['model']})",
            f"  youtube   {'yt-dlp ' + (yt['version'] or '') if yt['available'] else 'installed on first use'}"]))
        return
    if action == "set":
        cfg = voice.engine_config()
        cfg["naming"] = args.engine
        voice.save_engine_config(cfg)
        emit({"engine": args.engine}, f"speaker naming: {args.engine}")
        return
    if action == "install":
        report = Reporter(json_lines=getattr(args, "progress_json", False))
        outcome = {}
        try:
            with exclusive(INSTALL_LOCK, INSTALL_BUSY):
                path = naming.install_local(
                    lambda stage, fraction, message="": report(stage, fraction, message),
                    outcome=outcome)
        except (naming.NamingError, EventError) as error:
            report.error(str(error))
            sys.exit(1)
        cfg = voice.engine_config()
        # Recorded either way, so that `naming remove` deletes only a copy
        # SpeeGuru downloaded (now, or by an earlier install).
        cfg["naming_downloaded"] = bool(outcome.get("downloaded")) or naming.downloaded_by_install(
            cfg.get("naming_model"), cfg.get("naming_downloaded"))
        cfg["naming_model"] = str(path)
        voice.save_engine_config(cfg)
        if args.progress_json:
            report("done", 1.0, str(path))
        else:
            emit({"installed": True, "path": str(path)}, f"installed: {path}")
        return
    if action == "remove":
        referenced = referenced_model(voice)
        # An install made before the flag was recorded has none: its model
        # counts as downloaded when it is in SpeeGuru's Hub cache folder.
        downloaded = naming.downloaded_by_install(
            referenced, voice.engine_config().get("naming_downloaded"))
        try:
            with exclusive(INSTALL_LOCK, INSTALL_BUSY + "; remove it when that has finished"):
                removed = naming.remove_local(referenced, downloaded=downloaded)
        except (naming.NamingError, EventError) as error:
            if as_json:
                print(json.dumps({"error": str(error)}))
            print(str(error), file=sys.stderr)
            sys.exit(1)
        cfg = voice.engine_config()
        cfg.pop("naming_model", None)           # LM Studio's copy is only forgotten
        if removed["removed"]:
            cfg.pop("naming_downloaded", None)
        if cfg.get("naming") == "local":
            cfg["naming"] = "off"
        voice.save_engine_config(cfg)
        output = {**removed, "engine": configured_engine(voice),
                  "lmstudio_kept": bool(naming._complete_model(naming.LMSTUDIO_COPY))}
        emit(output, (f"removed the naming model ({removed['freed_gb']:.1f} GB)"
                      if removed["removed"] else "no downloaded naming model to remove")
             + ("; LM Studio's copy is kept" if output["lmstudio_kept"] else ""))
        return
    if action == "key":
        import cloud_stt
        if sys.stdin.isatty():
            import getpass
            key = getpass.getpass("Anthropic API key (not echoed): ")
        else:
            key = sys.stdin.readline()
        try:
            cloud_stt.set_secret(naming.KEY_ACCOUNT, key)
        except cloud_stt.CloudError as error:
            print(str(error), file=sys.stderr)
            sys.exit(1)
        emit({"key": True}, f"stored in the login keychain as "
                            f"{cloud_stt.KEYCHAIN_SERVICE}/{naming.KEY_ACCOUNT}")
        return
    if action == "forget":
        import cloud_stt
        forgotten = cloud_stt.forget_key(naming.KEY_ACCOUNT)
        cfg = voice.engine_config()
        if cfg.get("naming") == "cloud":
            cfg["naming"] = "off"
            voice.save_engine_config(cfg)
        emit({"forgotten": forgotten, "engine": configured_engine(voice)},
             "removed" if forgotten else "no key was stored")
        return
    if action == "upgrade-youtube":
        # The only way yt-dlp moves past its pinned version, other than an
        # error that says its extractor is out of date. Not during an event.
        try:
            with exclusive(EVENT_LOCK, "An event is running; upgrade when it has finished"):
                version = youtube.upgrade()
        except (youtube.YouTubeError, EventError) as error:
            if as_json:
                print(json.dumps({"error": str(error)}))
            print(str(error), file=sys.stderr)
            sys.exit(1)
        emit({"youtube": {"available": True, "version": version}}, f"yt-dlp {version}")
        return
    raise EventError(f"unknown naming action '{action}'")
