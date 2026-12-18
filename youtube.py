"""YouTube audio for Transcribe Event: the sound only, never the picture.

A YouTube link is checked, reduced to its video id and rebuilt as a plain
watch URL, so nothing the user pasted reaches yt-dlp except eleven
characters of id. yt-dlp is always given `--ignore-config` (a user's own
config could ask for video, or run a command after download) and the URL
comes after `--`, so it can never be read as an option.

yt-dlp is not part of the signed app. It is installed with pip on first use
into `~/Library/Application Support/SpeeGuru/yt-dlp-site`, beside the app,
the same way the clean-up model's packages go into llm-site: one exact
version, from a wheel only. Only if that install fails is a `yt-dlp` found on
PATH or in Homebrew used instead. yt-dlp is upgraded to its newest release
only when asked (`naming upgrade-youtube`), or once when a download fails
with an error that says the extractor is out of date (YouTube changes often);
never on other errors, such as a format that is not available.

The download is `-f bestaudio`: an audio-only stream, with no fallback to a
format that carries video. The file is then checked with ffprobe and refused
if it holds a video stream after all.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

SUPPORT = Path.home() / "Library" / "Application Support" / "SpeeGuru"
YTDLP_SITE = SUPPORT / "yt-dlp-site"
YTDLP_STAGING = SUPPORT / "downloads"       # for output folders yt-dlp cannot be told
YTDLP_VERSION = "2026.8.19"                 # the version installed beside the app on 2026-10-21
YTDLP_REQUIREMENT = f"yt-dlp=={YTDLP_VERSION}"
YTDLP_UPGRADE = "yt-dlp"                    # an upgrade takes the newest release
PIP_OPTIONS = ["--disable-pip-version-check", "--no-input", "--only-binary=:all:"]
SAFE_NAME_BYTES = 120   # a file name may be 255 bytes; room for " [id] (2) (plain).txt" and more

YOUTUBE_HOSTS = {
    "youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com",
    "youtu.be", "www.youtu.be",
    "youtube-nocookie.com", "www.youtube-nocookie.com",
}
VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
_PATH_IDS = ("live", "shorts", "embed", "v", "e")

# Runs the yt-dlp in yt-dlp-site with this Python, in isolated mode (-I: no
# current directory, PYTHONPATH or user site-packages on sys.path), started in
# the site directory. Any '' or '.' entry is removed again before the import,
# so a yt_dlp.py planted in a working directory can never be the one loaded.
_BOOT = ("import sys; sys.path[:] = [p for p in sys.path if p not in ('', '.')]; "
         "sys.path.insert(0, sys.argv[1]); "
         "sys.argv = ['yt-dlp'] + sys.argv[2:]; "
         "import yt_dlp; yt_dlp.main()")


def _site_prefix():
    return [sys.executable, "-I", "-c", _BOOT, str(YTDLP_SITE)]

_BREW_BINS = ("/opt/homebrew/bin", "/usr/local/bin")

# Failures that mean the extractor is out of date; only these upgrade yt-dlp.
# Not a missing format, a 403 or any other error.
_EXTRACTOR_ERROR = re.compile(
    r"Sign in to confirm|nsig extraction failed|Unable to extract|"
    r"[Ss]ignature extraction failed")
# Failures an upgrade cannot fix.
_FINAL_ERROR = re.compile(
    r"Private video|Video unavailable|This video has been removed|"
    r"members-only|Sign in to confirm your age|live event will begin|"
    r"Premieres in", re.IGNORECASE)
# A connection that keeps failing: yt-dlp retries each request and each
# fragment this many times, then stops, so a dead network ends the run with
# a message instead of retrying for ever.
DOWNLOAD_RETRIES = 10
_NETWORK_ERROR = re.compile(
    r"Giving up after|timed out|connection|network|urlopen error|IncompleteRead|"
    r"\[Errno|unable to download video data|HTTP Error 5\d\d", re.IGNORECASE)

_PROGRESS = "SPEEGURU-PROGRESS"
ACTIVE = set()          # running yt-dlp processes, stopped when an event is cancelled
_PATH_LINE = "SPEEGURU-FILE "


class YouTubeError(RuntimeError):
    """A refusal or failure with a sentence the user can act on."""


# ------------------------------------------------------------------ links

def looks_like_url(source):
    return bool(re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", str(source or "").strip()))


def video_id(url):
    """The video id of a YouTube link, or a YouTubeError saying what is wrong.

    Only http(s) links on YouTube's own hosts are taken, without a user name,
    password or unusual port, and only when they point at one video.
    """
    text = str(url or "").strip()
    if not text or any(ch.isspace() or not ch.isprintable() for ch in text):
        raise YouTubeError("not a link: it is empty or has spaces in it")
    if text.startswith("-"):
        raise YouTubeError("not a link: it starts with '-'")
    try:
        parts = urlsplit(text)
        port = parts.port
    except ValueError:
        raise YouTubeError("not a valid link")
    if parts.scheme.lower() not in ("http", "https"):
        raise YouTubeError("only http and https links are accepted")
    host = (parts.hostname or "").lower().rstrip(".")
    if host not in YOUTUBE_HOSTS:
        raise YouTubeError("only YouTube links are supported for now")
    if parts.username or parts.password:
        raise YouTubeError("a link with a user name or password is not accepted")
    if port not in (None, 80, 443):
        raise YouTubeError("a YouTube link on an unusual port is not accepted")

    segments = [s for s in parts.path.split("/") if s]
    candidate = None
    if host.endswith("youtu.be"):
        candidate = segments[0] if segments else None
    elif segments[:1] == ["watch"]:
        candidate = (parse_qs(parts.query).get("v") or [None])[0]
    elif len(segments) >= 2 and segments[0] in _PATH_IDS:
        candidate = segments[1]
    if not candidate:
        if "list" in parse_qs(parts.query) or segments[:1] == ["playlist"]:
            raise YouTubeError("a playlist link: open one video and copy its link")
        raise YouTubeError("this YouTube link does not point at one video")
    if not VIDEO_ID.fullmatch(candidate):
        raise YouTubeError("this YouTube link has no valid video id")
    return candidate


def canonical_url(url):
    """The plain watch URL for a YouTube link; nothing else of it is kept."""
    return f"https://www.youtube.com/watch?v={video_id(url)}"


def safe_name(title, fallback="Event", limit=SAFE_NAME_BYTES):
    """A folder or file name from a video title: what a path can carry, capped.

    Capped at `limit` bytes of UTF-8 (a file name is limited in bytes, and
    one Romanian letter is two), leaving room for the suffixes added to it.
    `%` and `$` are dropped: yt-dlp reads them in an output path as a
    template and as environment variables.
    """
    stem = "".join(c for c in str(title or "")
                   if c.isprintable() and c not in '/:\\%$').strip()
    stem = re.sub(r"\s+", " ", stem).strip().lstrip(".").strip()
    stem = stem.encode("utf-8")[:limit].decode("utf-8", "ignore").strip()
    return stem or fallback


# ----------------------------------------------------------------- yt-dlp

def _pip():
    import tidy
    return tidy._pip()


def site_version(site=None):
    """The yt-dlp version installed beside the app, without importing it."""
    site = Path(site or YTDLP_SITE)
    try:
        text = (site / "yt_dlp" / "version.py").read_text(encoding="utf-8")
    except OSError:
        return None
    match = re.search(r"__version__\s*=\s*['\"]([^'\"]+)['\"]", text)
    return match.group(1) if match else None


def path_ytdlp():
    """A yt-dlp executable on PATH or in Homebrew, or None."""
    found = shutil.which("yt-dlp")
    if found:
        return found
    for folder in _BREW_BINS:
        candidate = Path(folder) / "yt-dlp"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _path_version(executable):
    try:
        done = subprocess.run([executable, "--version"], capture_output=True,
                              text=True, timeout=30, cwd=str(Path.home()))
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() or None if done.returncode == 0 else None


def status():
    """`{"available", "version"}` for `naming status`; installs nothing."""
    version = site_version()
    if version:
        return {"available": True, "version": version}
    executable = path_ytdlp()
    if executable:
        return {"available": True, "version": _path_version(executable)}
    return {"available": False, "version": None}


def install(requirement=None, runner=None):
    """pip-install yt-dlp into yt-dlp-site, from a wheel; returns its version.

    The pinned version unless `requirement` says otherwise (`upgrade`)."""
    YTDLP_SITE.mkdir(parents=True, exist_ok=True)
    command = _pip() + ["install", "--target", str(YTDLP_SITE), "--upgrade"] + PIP_OPTIONS \
        + [requirement or YTDLP_REQUIREMENT]
    done = (runner or (lambda c: subprocess.run(c, capture_output=True, text=True,
                                                cwd=str(YTDLP_SITE))))(command)
    version = site_version()
    if done.returncode != 0 or not version:
        tail = (done.stderr or done.stdout or "pip failed").strip().splitlines()[-1:]
        raise YouTubeError(f"yt-dlp could not be installed: {tail[0] if tail else 'pip failed'}")
    return version


def upgrade(runner=None):
    """yt-dlp's newest release into yt-dlp-site (`naming upgrade-youtube`)."""
    return install(YTDLP_UPGRADE, runner)


def command_prefix(installer=None):
    """How to run yt-dlp: the copy beside the app, installed now if missing.

    Falls back to a yt-dlp on PATH or in Homebrew only when the install fails.
    Returns `(argv_prefix, origin)` with origin "site" or "path".
    """
    if site_version():
        return _site_prefix(), "site"
    try:
        (installer or install)()
        return _site_prefix(), "site"
    except Exception as error:
        executable = path_ytdlp()
        if executable:
            return [executable], "path"
        raise YouTubeError(f"YouTube download is unavailable: {error}")


def _js_runtime_options():
    """Hand yt-dlp a JavaScript runtime when one is installed.

    YouTube extraction without one is deprecated in yt-dlp and may miss
    formats. The app's PATH does not include Homebrew, so name it exactly.
    """
    for folder in _BREW_BINS:
        deno = Path(folder) / "deno"
        if deno.is_file() and os.access(deno, os.X_OK):
            return ["--js-runtimes", f"deno:{deno}"]
    return []


def _base_options(origin="site"):
    # The yt-dlp installed beside the app also ignores plugin folders; an
    # older yt-dlp found on PATH may not know that option.
    plugins = ["--no-plugin-dirs"] if origin == "site" else []
    return ["--ignore-config", "--no-playlist", "--no-warnings"] + plugins + _js_runtime_options()


def _run(prefix, options, url, on_line=None, timeout=None):
    """Run yt-dlp; stream stdout lines to `on_line`; return (code, stdout, stderr).

    It runs in yt-dlp-site (or the home folder when that does not exist yet),
    never in whatever directory SpeeGuru happened to be started from.
    """
    argv = prefix + options + ["--", url]
    cwd = YTDLP_SITE if YTDLP_SITE.is_dir() else Path.home()
    process = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, bufsize=1, cwd=str(cwd))
    ACTIVE.add(process)
    out_lines, errors = [], []
    reader = threading.Thread(target=lambda: errors.append(process.stderr.read()),
                              daemon=True)
    reader.start()
    try:
        for line in process.stdout:
            out_lines.append(line)
            if on_line:
                on_line(line.rstrip("\n"))
        process.wait(timeout=timeout)
    finally:
        ACTIVE.discard(process)
        if process.poll() is None:
            process.terminate()
    reader.join(timeout=5)
    for pipe in (process.stdout, process.stderr):
        close = getattr(pipe, "close", None)
        if close:
            close()
    return process.returncode, "".join(out_lines), "".join(errors)


def _last_error(stderr):
    lines = [l.strip() for l in (stderr or "").splitlines() if l.strip()]
    errors = [l for l in lines if l.startswith("ERROR")]
    return (errors or lines or ["yt-dlp failed"])[-1]


def _is_extractor_error(stderr):
    return bool(_EXTRACTOR_ERROR.search(stderr or "")) and not _FINAL_ERROR.search(stderr or "")


class Downloader:
    """yt-dlp for one event: metadata, then the audio, with one upgrade retry
    when the extractor is out of date."""

    def __init__(self, installer=None, runner=None, upgrader=None):
        self.installer = installer or install
        self.upgrader = upgrader or upgrade
        self.runner = runner or _run
        self.prefix = None
        self.origin = None
        self.upgraded = False

    def _ensure(self):
        if self.prefix is None:
            self.prefix, self.origin = command_prefix(self.installer)

    def _upgrade(self):
        """Upgrade once; a PATH yt-dlp is swapped for a fresh copy beside the app."""
        if self.upgraded:
            return False
        self.upgraded = True
        try:
            self.upgrader()
        except Exception:
            return False
        self.prefix = _site_prefix()
        self.origin = "site"
        return True

    def _call(self, options, url, on_line=None):
        self._ensure()
        code, out, err = self.runner(self.prefix, options, url, on_line)
        if code != 0 and _is_extractor_error(err) and self._upgrade():
            code, out, err = self.runner(self.prefix, options, url, on_line)
        if code != 0:
            raise YouTubeError(f"YouTube: {_last_error(err)}")
        return out

    def metadata(self, url):
        """Title, description, duration and live state of one video."""
        url = canonical_url(url)
        self._ensure()
        out = self._call(_base_options(self.origin) + ["--skip-download", "-J"], url)
        try:
            info = json.loads(out)
        except ValueError:
            raise YouTubeError("YouTube: yt-dlp returned no video details")
        live = info.get("live_status") or ("is_live" if info.get("is_live") else None)
        return {"id": info.get("id"), "url": url,
                "title": (info.get("title") or "").strip(),
                "description": (info.get("description") or "").strip(),
                "duration": info.get("duration"),
                "live_status": live,
                "channel": info.get("channel") or info.get("uploader")}

    def download(self, url, folder, name, progress=None, ffmpeg=None):
        """Download the best audio-only stream into `folder`; return its path.

        `progress(fraction, message)` is called as bytes arrive. A partial
        file from an interrupted run is continued, not restarted; `name`
        carries the video id, so a partial file is only ever this video's.

        yt-dlp reads `%` in its output template and expands `$NAME` in paths.
        The folder is given with -P and the name with `%` doubled; a folder
        whose path holds `%` or `$` is not handed to yt-dlp at all: the audio
        goes to a private staging folder for this video and is moved over
        once complete.
        """
        url = canonical_url(url)
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        target = folder
        if any(ch in str(folder.resolve()) for ch in "%$"):
            target = YTDLP_STAGING / video_id(url)
            target.mkdir(parents=True, exist_ok=True)
        if "$" in name or "/" in name:
            raise YouTubeError("the file name for the download is not usable")
        template = name.replace("%", "%%") + ".%(ext)s"
        self._ensure()
        options = _base_options(self.origin) + [
            "-f", "bestaudio",
            "--continue", "--retries", str(DOWNLOAD_RETRIES),
            "--fragment-retries", str(DOWNLOAD_RETRIES),
            "--socket-timeout", "60",
            "--part",
            "-P", str(target),
            "-o", template,
            "--newline", "--progress",
            "--progress-template",
            f"download:{_PROGRESS} %(progress.downloaded_bytes)s "
            f"%(progress.total_bytes)s %(progress.total_bytes_estimate)s",
            "--print", f"after_move:{_PATH_LINE}%(filepath)s",
        ]
        if ffmpeg:
            options[0:0] = ["--ffmpeg-location", str(Path(ffmpeg).parent)]
        found = []

        def on_line(line):
            if line.startswith(_PATH_LINE):
                found.append(line[len(_PATH_LINE):].strip())
                return
            if _PROGRESS in line and progress:
                fraction = parse_progress(line)
                if fraction is not None:
                    progress(fraction, "audio")

        try:
            self._call(options, url, on_line)
        except YouTubeError as error:
            if _NETWORK_ERROR.search(str(error)) and not _FINAL_ERROR.search(str(error)):
                raise YouTubeError(
                    f"{error} (gave up after {DOWNLOAD_RETRIES} retries). Check the "
                    f"connection and start again: the download continues where it stopped") from error
            raise
        if not found:
            raise YouTubeError("YouTube: the download finished but no file was reported")
        path = Path(found[-1])
        if not path.is_file():
            raise YouTubeError(f"YouTube: the downloaded file is missing: {path.name}")
        if target != folder:
            moved = folder / path.name
            try:
                shutil.move(str(path), str(moved))
            except OSError as error:
                raise YouTubeError(f"the download could not be moved into the folder: "
                                   f"{error.strerror or error}")
            path = moved
        if progress:
            progress(1.0, "audio")
        return path


def parse_progress(line):
    """Fraction downloaded from one progress-template line, or None."""
    try:
        fields = line.split(_PROGRESS, 1)[1].split()
    except IndexError:
        return None

    def number(text):
        try:
            value = float(text)
        except (TypeError, ValueError):
            return None
        return value if value > 0 else None

    done = number(fields[0]) if fields else None
    total = None
    for text in fields[1:3]:
        total = total or number(text)
    if done is None or not total:
        return None
    return max(0.0, min(1.0, done / total))


def streams(path, ffprobe):
    """`(audio_streams, video_streams)` in a media file, from ffprobe.

    Cover art attached to an audio file is a picture, not video, and is not
    counted.
    """
    done = subprocess.run(
        [str(ffprobe), "-v", "error", "-show_entries",
         "stream=codec_type:stream_disposition=attached_pic", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=120)
    if done.returncode != 0:
        raise YouTubeError(f"the downloaded file cannot be read: {done.stderr.strip()[-200:]}")
    audio = video = 0
    for stream in json.loads(done.stdout or "{}").get("streams", []):
        kind = stream.get("codec_type")
        if kind == "audio":
            audio += 1
        elif kind == "video" and not (stream.get("disposition") or {}).get("attached_pic"):
            video += 1
    return audio, video


def require_audio_only(path, ffprobe):
    audio, video = streams(path, ffprobe)
    if video:
        try:
            Path(path).unlink()
        except OSError:
            pass
        raise YouTubeError("YouTube sent a file with video in it; it was deleted")
    if not audio:
        raise YouTubeError("the downloaded file has no sound in it")
    return audio
