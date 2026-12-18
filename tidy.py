"""Tidy transcripts: your vocabulary, a rule pass, and an optional local model.

Three layers, each one opt-out, applied after recognition:

1. Vocabulary. A plain text file the user edits: one name or term per line,
   spelled the way it should be written, and `heard => written` corrections.
   Terms are matched ignoring case and Romanian diacritics, so "ioana" and
   "Stefan" become "Ioana" and "Ștefan" when the file says so.
2. Rules. Filler words (ăăă, îîî, um, uh), an accidentally doubled word, and
   cedilla ş/ţ written as the correct comma-below ș/ț. Fast, deterministic,
   on by default, and the only layer dictation gets: a model would add
   seconds to every dictation.
3. A local language model, installed on request: clean-up for notes, files
   and calls, and a summary of each call. It runs on this Mac through
   mlx-lm. Its output is checked before it is used: if it changes too much,
   drops a number or adds commentary, the rule-tidied text is kept instead.

Nothing here sends anything anywhere except the one-time download of the
model and its Python packages, which the user starts.
"""

import contextlib
import difflib
import json
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

CONFIG = Path.home() / ".config" / "speeguru" / "tidy.json"
SUPPORT = Path.home() / "Library" / "Application Support" / "SpeeGuru"
VOCABULARY = SUPPORT / "vocabulary.txt"
LLM_SITE = SUPPORT / "llm-site"

# Tried in order: the first that downloads is used. Gemma 4 E4B is the
# recommendation (multilingual, Apache-2.0); the others are fallbacks should
# a repository move.
MODEL_CANDIDATES = (
    "mlx-community/gemma-4-e4b-it-4bit",
    "mlx-community/gemma-3-4b-it-4bit",
    "mlx-community/Qwen3-4B-Instruct-2507-4bit",
)
# The newest mlx-lm that runs on the app's bundled MLX 0.32.0 and still
# knows Gemma 4 (0.32 needs MLX 0.32.2).
MLX_LM_REQUIREMENT = "mlx-lm==0.31.3"
MODEL_FILES = ["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "tokenizer*"]

DEFAULTS = {
    "rules": True,           # fillers, doubled words, ș/ț
    "ai_notes": False,       # local model clean-up of voice notes and files
    "ai_calls": False,       # ... and of call transcripts, turn by turn
    "summaries": True,       # summary of each call, once the model is installed
    "model": None,           # the repository that was installed
}

VOCABULARY_TEMPLATE = """\
# SpeeGuru vocabulary
#
# One name or term per line, spelled exactly as it should be written.
# Matching ignores capitals and Romanian diacritics, so "ioana" becomes
# "Ioana" and "Stefan" becomes "Ștefan".
#
# A correction for something the model keeps mishearing:
#     heard => written
#
# Lines starting with # are ignored. Examples (remove the # to use them):
# Ioana
# Ștefan
# SpeeGuru
# speak guru => SpeeGuru
"""


# ---------------------------------------------------------------- settings

def config():
    cfg = dict(DEFAULTS)
    try:
        stored = json.loads(CONFIG.read_text())
        if isinstance(stored, dict):
            cfg.update({k: v for k, v in stored.items() if k in DEFAULTS})
    except (OSError, ValueError):
        pass
    for key in ("rules", "ai_notes", "ai_calls", "summaries"):
        cfg[key] = bool(cfg[key])
    return cfg


def save_config(cfg):
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    tmp = CONFIG.with_suffix(".tmp")
    tmp.write_text(json.dumps({k: cfg.get(k) for k in DEFAULTS}, indent=2, sort_keys=True) + "\n")
    tmp.replace(CONFIG)


# -------------------------------------------------------------- vocabulary

def ensure_vocabulary_file(path=None):
    """Create the vocabulary file with its explanation, if it is missing."""
    path = Path(path or VOCABULARY)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(VOCABULARY_TEMPLATE, encoding="utf-8")
    return path


def read_vocabulary(path=None):
    """`(terms, corrections)` from the file; empty when there is none."""
    path = Path(path or VOCABULARY)
    terms, corrections = [], []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return terms, corrections
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=>" in line:
            heard, written = (part.strip() for part in line.split("=>", 1))
            if heard and written:
                corrections.append((heard, written))
        else:
            terms.append(line)
    return terms, corrections


# Letters that recognition writes with or without their Romanian diacritics.
_FOLD = {"a": "aăâ", "i": "iî", "s": "sșş", "t": "tțţ"}


def _strip_marks(text):
    return "".join(c for c in unicodedata.normalize("NFD", text)
                   if not unicodedata.combining(c))


def _loose_pattern(phrase):
    """Match `phrase` ignoring case, diacritics and the spacing between words."""
    parts = []
    for ch in _strip_marks(phrase):
        low = ch.lower()
        if ch.isspace():
            parts.append(r"\s+")
        elif low in _FOLD:
            variants = _FOLD[low] + _FOLD[low].upper()
            parts.append("[" + re.escape(variants) + "]")
        else:
            parts.append(re.escape(ch))
    return re.compile(r"(?<!\w)" + "".join(parts) + r"(?!\w)", re.IGNORECASE)


def apply_vocabulary(text, terms=(), corrections=()):
    """Corrections first, then the user's spelling of every listed term."""
    for heard, written in corrections:
        text = _loose_pattern(heard).sub(lambda _m, w=written: w, text)
    for term in sorted(terms, key=len, reverse=True):   # "Ana Maria" before "Ana"
        text = _loose_pattern(term).sub(lambda _m, w=term: w, text)
    return text


# ------------------------------------------------------------------- rules

# Hesitation sounds, never words. Romanian "ă"/"î" said long, English um/uh.
# The word after it is captured so a removed sentence-opening filler can hand
# its capital on: "Ăăă, mergem" becomes "Mergem".
_FILLER = re.compile(
    r"(?<!\w)(ă{2,}m*|â{2,}|î{2,}m*|ăm+|ââm+|e{3,}|m{3,}|hm+|um+|uh+|erm+|uhm+)(?!\w)"
    r"[ \t]*,?[ \t]*(\w?)",
    re.IGNORECASE)
# Words that are meant to be said twice.
_KEEP_DOUBLED = {"da", "nu", "ha", "hai", "very", "so", "no", "yes", "bye", "pa",
                 "that", "had", "is", "foarte", "mai", "tot", "așa", "încet", "really",
                 "repede", "bine", "gata", "hey", "now", "bla", "ok", "okay", "mda",
                 "chiar", "tare", "far", "more", "on", "and", "over", "again"}
# Same line only: a word ending one paragraph and opening the next is not a stutter.
_DOUBLED = re.compile(r"(?<!\w)(\w+)([ \t]+)\1(?!\w)", re.IGNORECASE)
_CEDILLA = str.maketrans({"ş": "ș", "ţ": "ț", "Ş": "Ș", "Ţ": "Ț"})


def _drop_filler(m):
    filler, following = m.group(1), m.group(2)
    if len(filler) > 1 and filler.isupper():
        return m.group(0)                 # UM, HM, ERM: an acronym, not a sound
    return following.upper() if filler[:1].isupper() else following


def rules_tidy(text):
    if not text:
        return text
    text = text.translate(_CEDILLA)
    text = _FILLER.sub(_drop_filler, text)

    def undouble(m):
        word = m.group(1)
        keep = (word.lower() in _KEEP_DOUBLED or len(word) < 2 or word.isdigit()
                or word[:1].isupper())    # Bora Bora, a name said twice on purpose
        return m.group(0) if keep else word
    text = _DOUBLED.sub(undouble, text)
    # Tidy what removal leaves: doubled spaces, a space before punctuation,
    # a sentence left opening with a comma.
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"[ \t]+([,.;:!?])", r"\1", text)
    text = re.sub(r"(^|[.!?][ \t]+),[ \t]*", r"\1", text)
    return text.strip()


def _ai_chosen(cfg, source):
    """Whether the settings ask for model clean-up of this source."""
    return (source in ("note", "file") and cfg["ai_notes"]) or \
           (source == "call" and cfg["ai_calls"])


def ai_applies(source):
    """Whether tidy_text would really run the model: chosen, and installed."""
    cfg = config()
    return bool(_ai_chosen(cfg, source) and _installed(cfg))


def tidy_text(text, source="file", use_ai=None, ai=None, progress=None):
    """Vocabulary, rules, then the model when it is on for this source.

    `source` is dictation, note, file or call. Returns `(text, steps)`, where
    steps names what changed it, for the transcript's provenance line.
    `progress` is called with the share the model has cleaned, 0 to 1.
    """
    if not (text or "").strip():
        return text, []
    cfg = config()
    terms, corrections = read_vocabulary()
    steps = []
    tidied = apply_vocabulary(text, terms, corrections)
    if tidied != text:
        steps.append("vocabulary")
    if cfg["rules"]:
        ruled = apply_vocabulary(rules_tidy(tidied), terms, corrections)
        if ruled != tidied:
            steps.append("tidied")
        tidied = ruled
    if use_ai is None:
        use_ai = _ai_chosen(cfg, source)
    if use_ai and source != "dictation":
        try:
            if ai is None and progress is not None:
                cleaned = ai_cleanup(tidied, terms, progress=progress)
            else:
                cleaned = (ai or ai_cleanup)(tidied, terms)
        except Exception:
            cleaned = None
        if cleaned and cleaned != tidied:
            # Vocabulary has the last word over the model's spelling.
            tidied = apply_vocabulary(cleaned, terms, corrections)
            steps.append("AI clean-up")
    return tidied, steps


# -------------------------------------------------------------- local model

def _llm_on_path():
    if LLM_SITE.is_dir() and str(LLM_SITE) not in sys.path:
        # Appended, so the app's own MLX and numpy are always the ones used.
        sys.path.append(str(LLM_SITE))


def _installed(cfg):
    """A model was installed and its packages are there; nothing is loaded."""
    return bool(cfg.get("model")) and (LLM_SITE / "mlx_lm").is_dir()


def ai_status():
    """What is installed, without loading anything."""
    cfg = config()
    packages = (LLM_SITE / "mlx_lm").is_dir()
    model = cfg.get("model")
    model_ready = False
    if model:
        try:
            from huggingface_hub import snapshot_download
            snapshot_download(model, local_files_only=True, allow_patterns=MODEL_FILES)
            model_ready = True
        except Exception:
            model_ready = False
    return {"packages": packages, "model": model, "ready": packages and model_ready}


def _pip():
    """pip from the app's Python, or from its bundled wheel when not installed."""
    # -I (isolated): `-m pip` would otherwise put the current directory first
    # on sys.path, so a pip.py lying there would run instead of pip.
    import importlib.util
    if importlib.util.find_spec("pip"):
        return [sys.executable, "-I", "-m", "pip"]
    import ensurepip
    bundled = Path(ensurepip.__file__).parent / "_bundled"
    wheels = sorted(bundled.glob("pip-*.whl"))
    if not wheels:
        raise RuntimeError("this Python has no pip to install the model's packages with")
    return [sys.executable, "-I", str(wheels[-1] / "pip")]


def _runtime_constraints():
    """Pin what the app already ships, so nothing is upgraded beside it."""
    from importlib import metadata
    pins = []
    for name in ("mlx", "mlx-metal", "numpy", "huggingface-hub", "safetensors",
                 "pyyaml", "packaging", "filelock", "tqdm", "requests", "regex"):
        try:
            pins.append(f"{name}=={metadata.version(name)}")
        except metadata.PackageNotFoundError:
            pass
    return pins


INSTALL_LOCK = "naming-install.lock"   # events.INSTALL_LOCK: held while llm-site is in use


def install(progress=lambda **_: None):
    """Install mlx-lm beside the app (not in its signed bundle) and a model.

    pip runs under the lock speaker naming holds while it uses llm-site, so
    packages are never upgraded under a running naming model."""
    import fcntl
    progress(stage="packages")
    LLM_SITE.mkdir(parents=True, exist_ok=True)
    constraints = SUPPORT / "llm-constraints.txt"
    constraints.write_text("\n".join(_runtime_constraints()) + "\n")
    command = _pip() + ["install", "--target", str(LLM_SITE), "--upgrade",
                        "--disable-pip-version-check", "--no-input",
                        "--constraint", str(constraints), MLX_LM_REQUIREMENT]
    with open(SUPPORT / INSTALL_LOCK, "a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError("the model's packages are being installed or used by speaker "
                               "naming; try again when that has finished")
        done = subprocess.run(command, capture_output=True, text=True, cwd=str(LLM_SITE))
    if done.returncode != 0:
        tail = (done.stderr or done.stdout).strip().splitlines()[-1:] or ["pip failed"]
        raise RuntimeError(f"the model's packages could not be installed: {tail[0]}")

    from huggingface_hub import snapshot_download
    last_error = None
    for repo in MODEL_CANDIDATES:
        progress(stage="model", model=repo)
        try:
            snapshot_download(repo, allow_patterns=MODEL_FILES)
        except Exception as error:          # moved, renamed or unreachable: next
            last_error = error
            continue
        cfg = config()
        cfg["model"] = repo
        save_config(cfg)
        progress(stage="done", model=repo)
        return repo
    raise RuntimeError(f"no clean-up model could be downloaded: {last_error}")


def remove():
    """Delete the packages and the downloaded model."""
    import shutil
    cfg = config()
    model = cfg.get("model")
    shutil.rmtree(LLM_SITE, ignore_errors=True)
    if model:
        try:
            from huggingface_hub import scan_cache_dir
            info = scan_cache_dir()
            hashes = [rev.commit_hash for repo in info.repos if repo.repo_id == model
                      for rev in repo.revisions]
            if hashes:
                info.delete_revisions(*hashes).execute()
        except Exception:
            pass
    cfg["model"] = None
    save_config(cfg)


_LOADED = {}


def _model():
    """Load once per process; a call cleaned turn by turn reuses it."""
    cfg = config()
    repo = cfg.get("model")
    if not repo:
        raise RuntimeError("the clean-up model is not installed")
    if repo not in _LOADED:
        _llm_on_path()
        from huggingface_hub import snapshot_download
        from mlx_lm import load
        local = snapshot_download(repo, local_files_only=True, allow_patterns=MODEL_FILES)
        _LOADED.clear()
        _LOADED[repo] = load(local)
    return _LOADED[repo]


# How much of one answer's time goes into reading the prompt, for progress only.
READING_SHARE = 0.4


def _generate(prompt, max_tokens, progress=None):
    """The model's answer to one prompt.

    `progress` is called from 0, once the model is loaded, to 1: first as the
    prompt is read, then by tokens written over `max_tokens`.
    """
    _llm_on_path()
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler
    model, tokenizer = _model()

    def tell(share):
        if progress is not None:
            with contextlib.suppress(Exception):
                progress(share)

    tell(0.0)
    messages = [{"role": "user", "content": prompt}]
    try:
        text = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                             tokenize=False, enable_thinking=False)
    except TypeError:
        text = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                             tokenize=False)
    # What mlx_lm's generate does itself: the same pieces, joined.
    pieces = []
    for written, response in enumerate(stream_generate(
            model, tokenizer, text, max_tokens=max_tokens, sampler=make_sampler(temp=0.0),
            prompt_progress_callback=lambda done, total: tell(
                READING_SHARE * done / max(total, 1))), start=1):
        pieces.append(response.text)
        tell(READING_SHARE + (1 - READING_SHARE) * min(1.0, written / max_tokens))
    tell(1.0)
    out = "".join(pieces)
    return re.sub(r"<think>.*?</think>", "", out, flags=re.DOTALL).strip()


CLEANUP_PROMPT = """You correct speech-to-text transcripts. Return ONLY the corrected text, nothing else.
Rules:
- Keep the speaker's language exactly. The text may mix Romanian and English. Never translate.
- Remove filler words (ăăă, îîî, ăm, um, uh, "like" used as a filler), stutters and false starts.
- Fix punctuation, capital letters and Romanian diacritics (ș ț ă â î, with comma below).
- Fix only obvious mis-recognitions. If unsure, keep the original words.
- Do not add, summarise, reorder, answer or explain anything.
{terms}
Transcript:
<<<
{text}
>>>"""

_COMMENTARY = re.compile(r"^(here|sure|certainly|iată|desigur|corrected|textul corectat)\b",
                         re.IGNORECASE)


def _numbers(text):
    return re.findall(r"\d+", text)


def acceptable(original, cleaned):
    """The model's output, held to the transcript it was given.

    Rejected when it is empty, much shorter or longer, rewords too much,
    changes any number, or opens with commentary. Clean-up removes fillers,
    so it may be somewhat shorter; it must not be a different text.
    """
    if not cleaned or not cleaned.strip():
        return False
    if _COMMENTARY.match(cleaned.strip()) and not _COMMENTARY.match(original.strip()):
        return False
    a, b = original.split(), cleaned.split()
    if not a:
        return False
    ratio = len(b) / len(a)
    if ratio < 0.6 or ratio > 1.15:
        return False
    similarity = difflib.SequenceMatcher(
        None, [w.lower().strip(".,;:!?\"'") for w in a],
        [w.lower().strip(".,;:!?\"'") for w in b]).ratio()
    if similarity < 0.7:
        return False
    return sorted(_numbers(original)) == sorted(_numbers(cleaned))


def _chunks(text, words=350):
    """Paragraph-aligned pieces of about `words` words each."""
    pieces, current, count = [], [], 0
    for paragraph in re.split(r"(\n\s*\n)", text):
        n = len(paragraph.split())
        if current and count + n > words:
            pieces.append("".join(current))
            current, count = [], 0
        current.append(paragraph)
        count += n
    if current:
        pieces.append("".join(current))
    return pieces


def ai_cleanup(text, terms=(), generate=None, progress=None):
    """Clean `text` with the local model, piece by piece; None if nothing passed.

    `progress` is called with the share of pieces done, 0 to 1."""
    generate = generate or _generate
    if len(text.split()) < 4:
        return None
    listed = ("- Spell these names and terms exactly as written: " + ", ".join(terms)) if terms else ""
    out, changed = [], False
    pieces = _chunks(text)
    for done, piece in enumerate(pieces):
        if progress is not None:
            with contextlib.suppress(Exception):
                progress(done / len(pieces))
        if not piece.strip():
            out.append(piece)
            continue
        prompt = CLEANUP_PROMPT.format(terms=listed, text=piece.strip())
        cleaned = generate(prompt, max_tokens=int(len(piece.split()) * 2.2) + 64)
        cleaned = cleaned.strip().strip("<>").strip()
        if acceptable(piece, cleaned):
            lead = piece[:len(piece) - len(piece.lstrip())]
            trail = piece[len(piece.rstrip()):]
            out.append(lead + cleaned + trail)
            changed = changed or cleaned != piece.strip()
        else:
            out.append(piece)
    return "".join(out) if changed else None


# --------------------------------------------------------------- summaries

SUMMARY_PROMPT = """Below is a transcript of a call between "Me" and "Other". Write notes about it in {language}.
Use exactly this format and these headings:
{h_summary}:
- three to six short points
{h_decisions}:
- each decision, or "- {none}"
{h_todos}:
- who does what, or "- {none}"
Use only what the transcript says. Never invent names, dates, numbers or tasks.
Transcript:
<<<
{text}
>>>"""

NOTES_PROMPT = """Below is part {part} of {parts} of a call transcript between "Me" and "Other".
In {language}, list briefly what was discussed, any decisions and any tasks with who does them.
Use only what the text says.
<<<
{text}
>>>"""

_HEADINGS = {
    "ro": ("Romanian", "Rezumat", "Decizii", "De făcut", "niciuna"),
    "en": ("English", "Summary", "Decisions", "To-dos", "none"),
}


# The share of a summary's progress kept for loading the model, before its
# first answer starts; a few seconds of the minute a long call takes.
LOADING_SHARE = 0.05


def summarize_call(transcript, language=None, generate=None, chunk_words=3500,
                   progress=None):
    """Summary, Decisions and To-dos for one call transcript, or None.

    A long call is summarised in parts first, then the parts together, so a
    two-hour call fits the model and none of it is dropped. `progress` is
    called with the share done, 0 to 1, and a message naming the part; each
    part and the final writing count the same.
    """
    if len(transcript.split()) < 30:
        return None
    name, h_summary, h_decisions, h_todos, none = _HEADINGS.get(
        (language or "en")[:2], _HEADINGS["en"])
    pieces = _chunks(transcript, words=chunk_words)
    answers = len(pieces) + 1 if len(pieces) > 1 else 1
    answered = 0

    def ask(prompt, max_tokens, message):
        """One answer, reported as its place among all the answers."""
        nonlocal answered

        def report(share):
            if progress is not None:
                with contextlib.suppress(Exception):
                    progress(share, message)

        def tell(share):
            report(LOADING_SHARE + (1 - LOADING_SHARE) * (answered + share) / answers)

        # The first answer loads the model before it reports anything.
        if answered:
            tell(0.0)
        else:
            report(0.0)
        # A `generate` given by the caller takes a prompt and max_tokens only.
        told = {"progress": tell} if progress is not None and generate is None else {}
        text = (generate or _generate)(prompt, max_tokens=max_tokens, **told)
        tell(1.0)
        answered += 1
        return text

    if len(pieces) > 1:
        notes = []
        for index, piece in enumerate(pieces, start=1):
            notes.append(ask(NOTES_PROMPT.format(part=index, parts=len(pieces),
                                                 language=name, text=piece.strip()),
                             400, f"Writing the summary (part {index} of {len(pieces)})"))
        source = "\n\n".join(notes)
    else:
        source = transcript
    summary = ask(SUMMARY_PROMPT.format(language=name, h_summary=h_summary,
                                        h_decisions=h_decisions, h_todos=h_todos,
                                        none=none, text=source.strip()),
                  700, "Writing the summary").strip()
    if h_summary.lower() not in summary.lower():
        return None
    return summary[summary.lower().index(h_summary.lower()):].strip()


def summaries_ready():
    cfg = config()
    return cfg["summaries"] and _installed(cfg)


# --------------------------------------------------------------------- CLI

def command(args):
    """`wa_voice.py tidy ...`: status, settings, vocabulary, install, text."""
    action = args.action or "status"
    if action == "status":
        cfg = config()
        status = ai_status()
        print(json.dumps({**cfg, **status, "vocabulary": str(VOCABULARY),
                          "terms": len(read_vocabulary()[0]),
                          "corrections": len(read_vocabulary()[1])}))
    elif action == "set":
        cfg = config()
        if args.key not in ("rules", "ai_notes", "ai_calls", "summaries"):
            sys.exit(f"unknown setting: {args.key}")
        cfg[args.key] = args.state == "on"
        save_config(cfg)
        print(json.dumps(cfg))
    elif action == "vocabulary":
        print(ensure_vocabulary_file())
    elif action == "install":
        def report(**fields):
            print(json.dumps(fields), flush=True)
        try:
            install(report)
        except Exception as error:
            report(error=str(error))
            print(error, file=sys.stderr)
            sys.exit(1)
    elif action == "remove":
        remove()
        print(json.dumps({"removed": True}))
    elif action == "text":
        text = sys.stdin.read()
        tidied, _ = tidy_text(text.rstrip("\n"), source=args.source)
        sys.stdout.write(tidied)
