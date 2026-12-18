"""Speaker names for an event transcript, taken from its agenda and proven.

Diarisation gives voices labels ("Speaker 3"); the agenda gives the people. A
language model reads both and proposes which person each label is, with
quotes from the transcript as evidence. Nothing it says is taken on trust:

- a name must be one of the agenda's names (ignoring case and diacritics);
- every evidence quote must occur in the transcript near the time it gives;
- a quote counts only where it can name that speaker: a self-introduction in
  the speaker's own turn, or the name said by someone else just before the
  turn (a hand-off: the last name said before it starts) or just after it
  (thanks: the first name said after it ends);
- a label with no valid evidence keeps its "Speaker N";
- one name never goes to two labels over the same stretch of time, nor two
  names to one label.

Two people who shared a microphone position (successive moderators, say) can
share one label; the model may then name the label per time range.

Engines:
    off     no naming; the labels stay.
    local   Gemma 4 26B-A4B through mlx-lm, in llm-site beside the app.
            Nothing leaves the Mac.
    cloud   Claude through the official `anthropic` SDK with the user's own
            key from the login keychain. This sends the transcript text and
            the agenda to Anthropic, so it runs only when the user chose it;
            nothing ever falls back to it.

Both engines get the same prompt and the same validation. The programme
(programme.py) is worked out first: the agenda's running order, who
moderates which panel, the moderators' introductions and the order in which
panellists then speak. Its draft goes to the model with the agenda and a
condensed list of every turn (start, voice, length, first and last words);
the model confirms, corrects or adds. Its answer and the draft are validated
together, and what two or more hand-offs, thanks or self-introductions agree
on is proposed as well.

Evidence comes in two kinds: words (a quote found near its time that names
the speaker) and the programme (the voice speaks where the agenda places the
person, and the introduction or running order puts that voice there). Names
the words prove are kept to the stretch of the recording around the
evidence, since a microphone can pass to someone else.

An agenda person is recognised by name, or by an organisation word that only
that person has on the agenda, said as the speaker's own ("we at Contoso",
"I work at Contoso"; never "we thank Contoso"). A name mentioned in passing
("as Dan said"), or of someone absent or replaced, is never evidence.
"""

import difflib
import gc
import json
import os
import re
import subprocess
import sys
import threading
import unicodedata
from pathlib import Path

import tidy

SUPPORT = tidy.SUPPORT
LLM_SITE_NAME = "llm-site"

LOCAL_REPO = "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit"
LMSTUDIO_ROOT = Path.home() / ".lmstudio"
LMSTUDIO_COPY = (LMSTUDIO_ROOT / "models" / "lmstudio-community"
                 / "gemma-4-26B-A4B-it-QAT-MLX-4bit")
LOCAL_DOWNLOAD_GB = 15.64           # the repository's files, measured 2026-10-21
LOCAL_MIN_MEMORY_GB = 32            # measured peak 20.7 GB for a 3.5h event
LOCAL_BUDGET_TOKENS = 48000         # a 3.5h event is about 38k with timestamps
LOCAL_MAX_OUTPUT = 6144
NAMING_MARKER = ".speeguru-naming.json"     # in llm-site: a pip run started, or succeeded

CLOUD_MODEL = "claude-opus-5-5"
CLOUD_BASE_URL = "https://api.anthropic.com"
CLOUD_BUDGET_TOKENS = 300000
CLOUD_MAX_OUTPUT = 16000
CLOUD_FALLBACK_BETA = "server-side-fallback-2026-07-01"
ANTHROPIC_SITE = SUPPORT / "anthropic-site"
ANTHROPIC_MARKER = ".speeguru-installed.json"
# The SDK and everything it pulls in, at exact versions. Those the app ships
# are as distribution/requirements-runtime.lock records them (anyio, h11,
# idna, typing-extensions; certifi, httpcore and httpx for older SDKs); the
# rest are the set pip resolved for anthropic 1.17.0 on 2026-10-21 (its
# Requires-Dist: httpx2 and httpcore2, not httpx; no distro). The running
# app's own versions take precedence when present (its packages come first on
# sys.path), so these only fill the gaps.
ANTHROPIC_REQUIREMENT = "anthropic==1.17.0"
ANTHROPIC_PINS = {"annotated-types": "0.8.0", "anyio": "4.15.1", "certifi": "2026.7.22",
                  "docstring-parser": "0.18.0", "h11": "0.16.0", "httpcore": "1.0.9",
                  "httpcore2": "2.16.0", "httpx": "0.28.1", "httpx2": "2.16.0", "idna": "3.19",
                  "jiter": "0.17.0", "opentelemetry-api": "1.45.1", "pydantic": "2.14.1",
                  "pydantic-core": "2.50.1", "sniffio": "1.3.1", "truststore": "0.10.5",
                  "typing-extensions": "4.16.0", "typing-inspection": "0.4.4"}
ANTHROPIC_DEPENDENCIES = tuple(ANTHROPIC_PINS)
KEY_ACCOUNT = "anthropic"

ENGINES = ("off", "local", "cloud")

LINE_SECONDS = 10.0        # a transcript line the model can cite by its time
TIME_TOLERANCE = 5.0       # seconds a cited time may be off
QUOTE_RATIO = 0.85         # fuzzy match of a quote against the transcript
NAME_RATIO = 0.8           # a surname heard by ASR against the agenda's spelling
FUZZY_MIN = 6              # names shorter than this must be heard exactly
MIN_TURN_SECONDS = 5.0     # a hand-off or thanks only names a turn at least this long
SESSION_GAP = 900.0        # a voice silent this long may be someone else afterwards
ADJACENT_SECONDS = 120.0   # how far before or after a turn a hand-off may be
SEARCH_SECONDS = 90.0      # how far from the cited time a quote is looked for


class NamingError(RuntimeError):
    """Naming could not run; the transcript keeps its Speaker N labels."""


class NamingFatal(NamingError):
    """A failure that would repeat for every label (bad key, no network)."""


# ------------------------------------------------------------------ text

def fold(text):
    """Lower case, no diacritics, punctuation as spaces: for comparison only."""
    text = re.sub(r"(?<=\w)['’`](?=\w)", "", str(text or ""))     # O'Neill as oneill
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower().replace("ß", "ss").replace("ı", "i")
    return re.sub(r"\s+", " ", re.sub(r"[^\w]+", " ", text)).strip()


def fold_tokens(text):
    return fold(text).split()


def hms(seconds):
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def parse_time(value):
    """Seconds from "hh:mm:ss", "mm:ss", "[hh:mm:ss]" or a number; None if not."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if value >= 0 else None
    text = str(value).strip().strip("[]").strip()
    if re.fullmatch(r"\d+(\.\d+)?", text):
        return float(text)
    match = re.fullmatch(r"(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?:[.,](\d+))?", text)
    if not match:
        return None
    h, m, s, frac = match.groups()
    seconds = int(h or 0) * 3600 + int(m) * 60 + int(s)
    return seconds + (float("0." + frac) if frac else 0.0)


def _similar(a, b):
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


# ---------------------------------------------------------------- agenda

HONORIFICS = {
    "amb", "ambassador", "ambasador", "ambasadorul", "ambasadoarea", "dr", "prof",
    "conf", "lect", "ing", "av", "he", "h", "e", "mr", "mrs", "ms", "miss", "sir",
    "dame", "gen", "col", "lt", "maj", "adm", "sen", "rep", "hon", "rev", "dl",
    "dna", "dra", "domnul", "doamna", "excelenta", "sa", "es", "phd", "mba",
}
# Capitalised words that start many agenda lines but are not people.
NOT_NAMES = {
    "the", "and", "of", "for", "in", "on", "at", "with", "by", "to", "from",
    "panel", "panelists", "panelist", "speaker", "speakers", "moderator",
    "moderated", "moderation", "keynote", "opening", "closing", "remarks",
    "welcome", "break", "coffee", "lunch", "session", "agenda", "program",
    "programme", "day", "introduction", "conclusions", "q", "a", "networking",
    "university", "universitatea", "universitatii", "academy", "academia",
    "institute", "institutul", "ministry", "ministerul", "minister", "ministrul",
    "secretary", "secretar", "state", "stat", "deputy", "assistant", "director",
    "directorul", "president", "presedinte", "presedintele", "chairman", "ceo",
    "cto", "cfo", "founder", "partner", "head", "chief", "officer", "manager",
    "general", "national", "nationala", "nationale", "european", "europene",
    "europeana", "uniunii", "union", "uniunea", "romania", "romaniei", "romanian",
    "romana", "romano", "americana", "american", "america", "united", "states",
    "nato", "eu", "digital", "strategy", "strategic", "security", "securitate",
    "tech", "technology", "tehnologie", "conference",
    "summit", "forum", "dialog", "dialogue", "bucharest", "bucuresti", "invitatul",
    "invitat", "special", "fost", "former", "office", "department", "agency",
    "agentia", "directoratul", "council", "consiliul", "senate", "senatul",
    "parliament", "parlamentul", "embassy", "ambasada", "bank", "banca", "group",
    "fund", "foundation", "fundatia", "association", "asociatia", "alianta",
    "alliance", "committee", "comisia", "comitetul", "center", "centre", "centrul",
    "cyber", "cybersecurity", "data", "ai", "artificial", "intelligence", "pe",
    "la", "si", "de", "din", "cu", "un", "o", "este", "iar", "pentru", "intr",
    "despre", "dar", "lumea", "lume", "programul", "invitatii", "partener",
    "parteneri", "partenerii", "labs", "lab", "inc", "ltd", "llc",
    "srl", "corp", "corporation", "company", "compania", "holding", "capital",
    "ventures", "media", "news", "tv", "radio", "press", "report", "studio",
}
_NAME_WORD = re.compile(
    r"^(?:[^\W\d_][^\W\d_'’-]*(?:[-'’][^\W\d_]+)*|[^\W\d_]\.)$")


def _is_name_word(token):
    return bool(_NAME_WORD.match(token)) and token[:1].isupper() and not (
        len(token) > 1 and token.isupper() and not token.endswith("."))


def _core(tokens):
    """Folded name tokens without honorifics or single-letter initials."""
    return [t for t in tokens if t not in HONORIFICS and len(t) > 1]


def parse_agenda(text):
    """People named in an agenda, in order: `[{"name", "key", "line"}]`.

    A name is two to five capitalised words, optionally with an initial
    ("Ion M. Popa") or after an honorific ("Amb.", "Dr."), that are not
    common agenda words. `key` is the folded name without honorifics or
    initials, for matching; `name` is written as the agenda writes it.
    """
    people, seen = [], set()
    segments = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        # Names never run across punctuation, a dash between spaces or a time.
        for part in re.split(r"[,;:()\[\]{}|/\u2013\u2014\"“”„«»&+]|\s-\s|\s\d", line):
            segments.append((part, line))
    for segment, line in segments:
        words = segment.split()
        i = 0
        while i < len(words):
            run, j = [], i
            while j < len(words):
                raw = words[j]
                initial = bool(re.fullmatch(r"[^\W\d_]\.", raw))
                word = raw if initial else raw.rstrip(".!?")
                tokens = fold_tokens(word)
                if not tokens or not _is_name_word(word):
                    break
                if any(t in NOT_NAMES and t not in HONORIFICS for t in tokens):
                    break
                run.append(word)
                j += 1
            core = _core(fold_tokens(" ".join(run)))
            if 2 <= len(core) <= 5:
                shown = [w for w in run if fold(w) not in HONORIFICS]
                while shown and shown[0].endswith(".") and len(fold(shown[0])) <= 1:
                    shown.pop(0)
                key = " ".join(core)
                if key not in seen:
                    seen.add(key)
                    people.append({"name": " ".join(shown), "key": key, "line": line})
            i = max(j, i + 1)
    _organisations(people)
    return people


def _organisations(people):
    """Give each person the organisation words written after their name.

    Only capitalised words that are not names, honorifics or common agenda
    words count, and only words no other person on the agenda has: "Contoso"
    identifies the one person from Contoso, but not when two people are.
    """
    for k, person in enumerate(people):
        line = person["line"]
        at = line.find(person["name"])
        words = set()
        if at >= 0:
            end = len(line)
            for other in people[k + 1:]:
                if other["line"] == line:
                    found = line.find(other["name"], at + len(person["name"]))
                    if found >= 0:
                        end = min(end, found)
            context = line[at + len(person["name"]):end]
            for word in re.findall(r"[^\W\d_][^\W_]*", context):
                folded = fold(word)
                if (len(folded) >= 3 and word[:1].isupper() and folded not in NOT_NAMES
                        and folded not in HONORIFICS):
                    words.add(folded)
        person["org"] = words
    names = {t for person in people for t in person["key"].split()}
    owned = [set(person["org"]) for person in people]
    for k, person in enumerate(people):
        shared = set().union(*(o for j, o in enumerate(owned) if j != k))
        person["org"] = sorted(owned[k] - shared - names)


def agenda_name(name, people, agenda_text=""):
    """The agenda's spelling of `name`, or None when the agenda lacks it.

    Matches a parsed person exactly, or one with at most one more name word
    ("Ion Popa" for "Ion Mihai Popa"), or, for a name the parser missed, the
    same capitalised words in order in the agenda text, where honorifics and
    initials between them are allowed.
    """
    wanted = _core(fold_tokens(name))
    if len(wanted) < 2:
        return None
    key = " ".join(wanted)
    for person in people:
        if person["key"] == key:
            return person["name"]
    for person in people:
        tokens = person["key"].split()
        if len(tokens) <= len(wanted) + 1 and all(t in tokens for t in wanted):
            return person["name"]
    originals = re.findall(r"[^\W_]+(?:[-'’][^\W_]+)*\.?", agenda_text or "")
    stream = [(k, token) for k, word in enumerate(originals) for token in fold_tokens(word)]
    for begin in range(len(stream)):
        matched, k = [], begin
        while k < len(stream) and len(matched) < len(wanted):
            word_index, token = stream[k]
            if token == wanted[len(matched)]:
                matched.append(word_index)
            elif matched and (token in HONORIFICS or len(token) <= 1):
                pass
            else:
                break
            k += 1
        if len(matched) == len(wanted) and all(
                originals[m][:1].isupper() and not any(t in NOT_NAMES for t in fold_tokens(originals[m]))
                for m in matched):
            words = originals[matched[0]:matched[-1] + 1]
            return " ".join(w.rstrip(".") if len(w.rstrip(".")) > 1 else w for w in words)
    return None


# ------------------------------------------------------------ transcript

def respeller(people):
    """A function writing a misheard agenda surname as the agenda writes it.

    Only words of six letters or more that are close to an agenda surname
    (as `_heard_as` judges it) and not already equal to it are rewritten, so
    ordinary words are left alone ("Stefanesku" becomes "Ștefănescu"). A
    first name is never rewritten: "Daniel" is not "Daniela".
    """
    spelled = {}
    for person in people:
        core = person["key"].split()
        given = _given_positions(core)
        surnames = {t for k, t in enumerate(core) if k not in given}
        for word in re.findall(r"[^\W\d_][^\W\d_'’]*", person["name"]):
            token = fold(word)
            if token in surnames and len(token) >= FUZZY_MIN and " " not in token:
                spelled[token] = word

    def fix(text):
        match = re.match(r"^(\W*)([^\W\d_][^\W\d_'’]*)(\W*)$", text)
        if not match or not spelled:
            return text
        lead, word, trail = match.groups()
        token = fold(word)
        if len(token) < FUZZY_MIN or token in spelled:
            return text
        found = [written for want, written in spelled.items() if _heard_as(token, want)]
        if len(set(found)) == 1:          # close to two surnames: leave it as heard
            return lead + found[0] + trail
        return text
    return fix


class Transcript:
    """Turns, words with times, and the timestamped lines the model reads.

    `turns` are dicts with label, start, end, text and optionally words
    (dicts with start, end, text: Parakeet subword tokens, each carrying its
    own leading space, or whole words). Without words, times inside a turn
    are spread evenly over its words.
    """

    def __init__(self, turns, people=None):
        """With `people`, names the recogniser misheard are written as the
        agenda writes them in the words the model reads and validation checks.

        A turn marked `unsure` (speech diarisation could not attribute: a
        voice with too little speech folded into the nearest one) is kept in
        the transcript but never takes a name."""
        self.turns = []
        for index, turn in enumerate(sorted(turns, key=lambda t: float(t["start"]))):
            self.turns.append({"index": index, "label": str(turn["label"]),
                               "start": float(turn["start"]), "end": float(turn["end"]),
                               "text": str(turn.get("text") or "").strip(),
                               "unsure": bool(turn.get("unsure"))})
        self.words = []          # (start, end, text, turn index)
        for turn, source in zip(self.turns, sorted(turns, key=lambda t: float(t["start"]))):
            self.words.extend(self._turn_words(turn, source.get("words")))
        self.respelled = set()   # word indices whose name was only heard approximately
        if people:
            fix = respeller(people)
            fixed = []
            for wi, (s_, e_, text, ti) in enumerate(self.words):
                new = fix(text)
                if new != text:
                    self.respelled.add(wi)
                fixed.append((s_, e_, new, ti))
            self.words = fixed
        self.tokens = []         # (folded token, word index)
        for wi, (_, _, text, _) in enumerate(self.words):
            for token in fold_tokens(text):
                self.tokens.append((token, wi))
        self.lines = self._lines()

    @staticmethod
    def _turn_words(turn, words):
        out = []
        if words:
            for w in words:
                text = str(w.get("text") or "")
                if not text.strip():
                    continue
                if out and not text[:1].isspace() and out[-1][3] == turn["index"]:
                    s, _, t, ti = out[-1]
                    out[-1] = (s, float(w["end"]), t + text, ti)
                else:
                    out.append((float(w["start"]), float(w["end"]), text.strip(),
                                turn["index"]))
            return [(s, e, t.strip(), ti) for s, e, t, ti in out]
        parts = turn["text"].split()
        if not parts:
            return out
        span = max(turn["end"] - turn["start"], 0.0)
        step = span / len(parts)
        for k, part in enumerate(parts):
            out.append((turn["start"] + k * step, turn["start"] + (k + 1) * step,
                        part, turn["index"]))
        return out

    def _lines(self):
        lines, current = [], None
        for wi, (start, end, text, ti) in enumerate(self.words):
            if current is not None and current["turn"] == ti:
                length = start - current["start"]
                ends_sentence = self.words[wi - 1][2].rstrip()[-1:] in ".?!"
                if (length >= LINE_SECONDS and ends_sentence) or length >= LINE_SECONDS * 1.6:
                    lines.append(current)
                    current = None
            elif current is not None:
                lines.append(current)
                current = None
            if current is None:
                current = {"turn": ti, "start": start, "end": end, "first": wi, "last": wi}
            current["end"] = end
            current["last"] = wi
        if current is not None:
            lines.append(current)
        for line in lines:
            line["label"] = self.turns[line["turn"]]["label"]
            line["text"] = " ".join(self.words[k][2] for k in range(line["first"], line["last"] + 1))
        return lines

    def labels(self):
        """Labels in order of first appearance."""
        return list(dict.fromkeys(t["label"] for t in self.turns))

    def speech_seconds(self, turn_indices):
        wanted = set(turn_indices)
        return sum(max(0.0, e - s) for s, e, _, ti in self.words if ti in wanted)

    def turn_words(self):
        """`{turn index: (first word index, last word index)}`."""
        if not hasattr(self, "_bounds"):
            bounds = {}
            for wi, (_, _, _, ti) in enumerate(self.words):
                lo, hi = bounds.get(ti, (wi, wi))
                bounds[ti] = (min(lo, wi), max(hi, wi))
            self._bounds = bounds
        return self._bounds

    def line_at(self, word_index):
        for line in self.lines:
            if line["first"] <= word_index <= line["last"]:
                return line
        return None

    def find_quote(self, quote, near):
        """`(word_start, word_end, ratio)` of the best match of `quote` near `near` s."""
        wanted = fold_tokens(quote)[:40]
        if len(wanted) < 2:
            return None
        lo, hi = near - SEARCH_SECONDS, near + SEARCH_SECONDS + LINE_SECONDS
        positions = [k for k, (_, wi) in enumerate(self.tokens)
                     if lo <= self.words[wi][0] <= hi]
        best = None
        n = len(wanted)
        for k in positions:
            for size in (n, n - 1, n + 1):
                if size < 2 or k + size > len(self.tokens):
                    continue
                candidate = [t for t, _ in self.tokens[k:k + size]]
                ratio = _similar(wanted, candidate)
                if best is None or ratio > best[2]:
                    best = (self.tokens[k][1], self.tokens[k + size - 1][1], ratio)
        return best


# ------------------------------------------------------------- excerpts

# Said right before one's own name, folded: "my name is", "my name's", "I am",
# "I'm", "numele meu (este)", "mă numesc", "eu sunt". A bare "sunt" is not one:
# it also means "they are".
SELF_CUES = [("my", "name", "is"), ("my", "names"), ("i", "am"), ("im",), ("i", "m"),
             ("numele", "meu", "este"), ("numele", "meu", "e"), ("numele", "meu"),
             ("ma", "numesc"), ("eu", "sunt")]
# Titles that may stand between the cue and the name ("I am Dr. Ana Popa").
SELF_TITLES = {"professor", "profesor", "profesorul", "profesoara", "doctor", "doctorul",
               "doctora", "ambassador", "ambasador", "ambasadorul", "ambasadoarea",
               "general", "generalul", "senator", "senatorul", "reverend"}
_POSSESSIVE = re.compile(r"['’]s\W*$", re.IGNORECASE)


def _has_phrase(tokens, phrases):
    joined = " " + " ".join(tokens) + " "
    return any(" " + phrase + " " in joined for phrase in phrases)


def _gendered(a, b):
    """True for two forms of one name that are different people: they differ
    only in final vowels, one of them a feminine "a" or "e" (Daniel and
    Daniela, Alexandru and Alexandra, Andrei and Andreea; not Cătălin heard
    as "Catalini"), one adds a feminine ending (Ștefan and Ștefania), or the
    same letters end differently (Cristian and Cristina)."""
    if a == b or not a or not b:
        return False
    stem_a, stem_b = a.rstrip("aeiouy") or a, b.rstrip("aeiouy") or b
    if stem_a == stem_b:
        return a[-1] in "ae" or b[-1] in "ae"
    short, long_ = sorted((stem_a, stem_b), key=len)
    if long_.startswith(short) and long_[len(short):] in ("i", "e", "ic", "el", "ael"):
        return True
    return len(a) == len(b) >= 4 and a[:-3] == b[:-3] and sorted(a) == sorted(b) \
        and (a[-1] in "aeiouy" or b[-1] in "aeiouy")


# Endings of a surname written first ("Ionescu Cristian"): the last word may
# then be the first name.
SURNAME_ENDINGS = ("escu", "eanu", "anu", "oiu", "aru", "ache", "ovici", "evici", "ici",
                   "ski", "sky", "enko", "ova", "ov")


def _given_positions(name_tokens):
    """Which of a person's name words may be a first name, matched only
    exactly, whatever the order on the agenda: the first word, as agendas
    usually write names; or, when the first word looks like a surname
    ("Ionescu Cristian"), every word after it."""
    if len(name_tokens) >= 2 and name_tokens[0].endswith(SURNAME_ENDINGS):
        return set(range(1, len(name_tokens)))
    return {0}


def _heard_as(token, want):
    """True when `token` may be the recogniser's spelling of the name word
    `want`: close in letters, six letters or more, and not its other gender."""
    if token == want:
        return True
    if len(want) < FUZZY_MIN or len(token) < 3 or abs(len(token) - len(want)) > 3:
        return False
    if _gendered(token, want):
        return False
    matcher = difflib.SequenceMatcher(None, want, token, autojunk=False)
    return (matcher.real_quick_ratio() >= NAME_RATIO and matcher.quick_ratio() >= NAME_RATIO
            and matcher.ratio() >= NAME_RATIO)


def _mention_kind(tokens, name_tokens):
    """"exact" when a token is one of the name's words, "fuzzy" when it is
    only close to one of its surnames, else None.

    `name_tokens` are a person's core name words in the agenda's order; a
    word that may be the first name (`_given_positions`: the first, or the
    last after a surname written first) is matched only exactly: "Daniel"
    never passes for "Daniela", nor "Cristina" for the Cristian of "Ionescu
    Cristian". Short words only exactly: "panel" is not "Pavel". Surnames
    may be misspelt by the recogniser ("Stefanesku").
    """
    fuzzy = False
    given = _given_positions(name_tokens)
    for position, want in enumerate(name_tokens):
        if len(want) < 3:
            continue
        for token in tokens:
            if token == want:
                return "exact"
            if position not in given and _heard_as(token, want):
                fuzzy = True
    return "fuzzy" if fuzzy else None


def _mentions(tokens, name_tokens):
    return _mention_kind(tokens, name_tokens) is not None


def _self_named(transcript, word_index, ident):
    """True when this word, one of `ident`'s name words, is said as a
    self-introduction: a cue ("my name is", "I am", "eu sunt", "mă numesc")
    immediately before the name, with at most two titles between them, in
    the same turn ("I am Dr. Ana Popa"; not "I am glad Ana is here")."""
    start, _, text, ti = transcript.words[word_index]
    if _POSSESSIVE.search(text) or not _mentions(fold_tokens(text), ident["core"]):
        return False                      # "I am Popa's colleague" is someone else
    before, k = [], word_index - 1
    while k >= 0 and transcript.words[k][3] == ti and len(before) < 12:
        before = fold_tokens(transcript.words[k][2]) + before
        k -= 1
    n = len(before)
    while n and _mentions([before[n - 1]], ident["core"]):
        n -= 1                            # the first name before the surname
    titles = 0
    while n and titles < 2 and (before[n - 1] in HONORIFICS or before[n - 1] in SELF_TITLES):
        n -= 1
        titles += 1
    head = tuple(before[:n])
    return any(len(head) >= len(cue) and head[-len(cue):] == cue for cue in SELF_CUES)


# --------------------------------------------------------------- prompt

SCHEMA = {
    "type": "object",
    "properties": {
        "speakers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "name": {"type": "string"},
                    "start": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "end": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "evidence": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"time": {"type": "string"},
                                           "quote": {"type": "string"}},
                            "required": ["time", "quote"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["label", "name", "start", "end", "evidence"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["speakers"],
    "additionalProperties": False,
}


LABEL_OWN = 15.0           # seconds of a turn's start where a self-introduction is looked for

def _snippet(transcript, word_index, before=8, after=8):
    ti = transcript.words[word_index][3]
    lo, hi = transcript.turn_words()[ti]
    first, last = max(lo, word_index - before), min(hi, word_index + after)
    return transcript.words[first][0], " ".join(transcript.words[k][2] for k in range(first, last + 1))


def label_candidates(transcript, label, ids):
    """Names the transcript itself offers for a label, by the validation's rules.

    For each of the label's turns: the name said last before it starts (a
    hand-off; not when it is thanked, since "Thank you, Dan" thanks the one
    who spoke before, nor when someone off the agenda is named after it) and
    the name said first after it ends (thanks), each within ADJACENT_SECONDS
    and never a mention in passing, plus a self-introduction in its first
    seconds. Each comes with an exact quote and its time, and `fuzzy` when
    the name was only heard approximately.
    """
    bounds = transcript.turn_words()
    turns = transcript.turns
    found = []
    for turn in turns:
        if turn["label"] != label or turn.get("unsure") or turn["index"] not in bounds:
            continue
        lo, hi = bounds[turn["index"]]
        # A hand-off or thanks needs a turn of some length; a self-introduction
        # is the speaker's own words, as check_evidence treats it.
        for direction in (("before", "after")
                          if turn["end"] - turn["start"] >= MIN_TURN_SECONDS else ()):
            indices = (range(lo - 1, -1, -1) if direction == "before"
                       else range(hi + 1, len(transcript.words)))
            for wi in indices:
                at = transcript.words[wi][0]
                if transcript.words[wi][3] == turn["index"] or \
                        (direction == "before" and turn["start"] - at > ADJACENT_SECONDS) or \
                        (direction == "after" and at - turn["end"] > ADJACENT_SECONDS):
                    break
                if turns[transcript.words[wi][3]]["label"] == label:
                    break                        # the label's own words: no other speaker between
                people_here = _people_at(transcript, wi, ids)
                if people_here and not _passing(transcript, wi):
                    if direction == "after" and not _thanked(transcript, wi):
                        break                    # a hand-off to the next speaker, not thanks
                    if direction == "before" and (_thanked(transcript, wi) or
                                                  _unknown_name_between(transcript, wi, lo, ids)):
                        break                    # thanks to the one before, or a hand-off to someone else
                    if not _beside(transcript, wi, turn["index"]):
                        break                    # a third voice spoke between
                    # A shared name names nobody; another voice's own name is
                    # its self-introduction, not a hand-off.
                    named = {k for k in _named_at(transcript, wi, ids)
                             if direction == "after" or not _self_named(transcript, wi, ids[k])}
                    time_, quote = _snippet(transcript, wi)
                    for k in sorted(named):
                        found.append({"name": ids[k]["name"], "time": time_, "quote": quote,
                                      "at": transcript.words[wi][0],
                                      "kind": "hand-off just before" if direction == "before"
                                      else "thanks just after",
                                      "by": turns[transcript.words[wi][3]]["label"],
                                      "fuzzy": not _exact_at(transcript, wi, ids[k])})
                    break
        for wi in range(lo, min(hi + 1, lo + 60)):
            if transcript.words[wi][0] - turn["start"] > LABEL_OWN:
                break
            people_here = _named_at(transcript, wi, ids)
            if people_here and not _passing(transcript, wi) and not _thanked(transcript, wi):
                chosen = {k for k in people_here if _self_named(transcript, wi, ids[k])
                          or _org_named(transcript, wi, ids[k])}
                if chosen:
                    time_, quote = _snippet(transcript, wi)
                    for k in sorted(chosen):
                        found.append({"name": ids[k]["name"], "time": time_, "quote": quote,
                                      "at": transcript.words[wi][0],
                                      "kind": "self-introduction", "by": label,
                                      "fuzzy": not _exact_at(transcript, wi, ids[k])})
                    break
    return found


GLOBAL_PROMPT = """You are naming the voices in a diarised recording of an event: a conference, a panel or a livestream. It may mix English and Romanian, and the speech recogniser misspells many names.

Each label, such as "Speaker 3", is one voice found by clustering. Say which person from the AGENDA each label is, over which stretch of time.

The PROGRAMME below is the agenda's running order as found in the recording, and the DRAFT is what follows from it: each moderator introduces a panel and the panellists then speak in the order introduced. Check the draft against the TURNS. Keep what fits, correct what does not, and add what the turns prove.

How people are named at events:
- A hand-off names the NEXT speaker: if the voice before Speaker 3 says "over to you, Dan" or asks Dan a question, Speaker 3 is Dan.
- Thanks name the PREVIOUS speaker: "thank you, Dan" right after Speaker 3 means Speaker 3 is Dan. A bare name after a turn ("Dan, your view?") hands over to the next voice.
- A self-introduction ("my name is ...", "I am ...", "sunt ...", "we at <organisation> ...") names the voice saying it.
- A name mentioned in passing ("as Dan said earlier", "as Dan mentioned") is not evidence.
- One voice can be two people who used the same microphone in different segments, for example successive moderators: give one entry per person with "start" and "end" (hh:mm:ss). Otherwise "start" and "end" are null.
- One person is never two voices at the same time.

Use only names from the AGENDA, spelt as the agenda spells them. For each entry give one to three evidence quotes copied word for word from TURNS (5 to 25 words) with the timestamp printed just before them. Leave out any voice you cannot support: a missing name is better than a wrong one.

Answer with JSON only:
{{"speakers": [{{"label": "Speaker 1", "name": "...", "start": null, "end": null, "evidence": [{{"time": "00:12:34", "quote": "..."}}]}}]}}

AGENDA:
<<<
{agenda}
>>>

PROGRAMME AS FOUND IN THE RECORDING:
{programme}

DRAFT:
{draft}

VOICES (speech time, first and last time heard):
{voices}

TURNS (every turn of {min_turn:.0f} seconds or more: when it starts, the voice, its length, its first and last words):
<<<
{turns}
>>>

JSON only."""

TURN_LIST_MIN = 5.0        # seconds; shorter turns are left out of the turn list
# (edge words per turn, shortest turn listed), from the fullest pack to the
# smallest excerpt pack. A prompt over the engine's budget is never sent.
PROMPT_PACKS = ((30, TURN_LIST_MIN), (20, TURN_LIST_MIN), (12, TURN_LIST_MIN),
                (6, TURN_LIST_MIN), (6, 15.0), (3, 30.0))


def voice_summary(transcript):
    rows = []
    for label in transcript.labels():
        turns = [t for t in transcript.turns if t["label"] == label]
        seconds = transcript.speech_seconds(t["index"] for t in turns)
        rows.append(f"{label}: {seconds / 60:.1f} min, {hms(turns[0]['start'])} "
                    f"to {hms(turns[-1]['end'])}")
    return "\n".join(rows)


def turn_list(transcript, edge_words, shortest=TURN_LIST_MIN):
    """Every turn of `shortest` seconds or more as one line: start, voice,
    length, first and last `edge_words` words, each part with its own time."""
    bounds = transcript.turn_words()
    rows = []
    for turn in transcript.turns:
        if turn["end"] - turn["start"] < shortest or turn["index"] not in bounds:
            continue
        lo, hi = bounds[turn["index"]]
        words = transcript.words[lo:hi + 1]
        head = " ".join(w[2] for w in words[:edge_words])
        line = (f"[{hms(turn['start'])}] {turn['label']} ({turn['end'] - turn['start']:.0f} s): {head}")
        if len(words) > 2 * edge_words:
            tail = words[-edge_words:]
            line += f" ... [{hms(tail[0][0])}] " + " ".join(w[2] for w in tail)
        elif len(words) > edge_words:
            line += " " + " ".join(w[2] for w in words[edge_words:])
        rows.append(line)
    return "\n".join(rows)


def build_global_prompt(agenda, transcript, structure, budget=None, count=None):
    """The one naming prompt, with as many words per turn as the budget allows.

    Falls back pack by pack (fewer words per turn, then only longer turns);
    None when even the smallest excerpt pack is over the budget, so that an
    over-long prompt is never sent (a local model would truncate it silently).
    """
    for edge, shortest in PROMPT_PACKS:
        prompt = GLOBAL_PROMPT.format(
            agenda=(agenda or "").strip(),
            programme=structure.render() if structure else "(not worked out)",
            draft=structure.render_draft() if structure else "(none)",
            voices=voice_summary(transcript),
            min_turn=shortest, turns=turn_list(transcript, edge, shortest))
        if budget is None or count is None or count(prompt) <= budget:
            return prompt
    return None


# -------------------------------------------------------------- answers

_THOUGHT = re.compile(r"<\|channel\>.*?<channel\|>", re.DOTALL)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_thinking(text):
    """Remove Gemma 4's thought channel (and <think> blocks) from model output."""
    text = _THOUGHT.sub("", text or "")
    text = _THINK.sub("", text)
    if "<|channel>" in text:          # a thought block cut off by the token limit
        text = text.split("<|channel>", 1)[0]
    return text.replace("<channel|>", "").strip()


def parse_answer(text):
    """The model's JSON answer as a list of entries; NamingError if there is none.

    A local model sometimes closes the list too early and writes the rest of
    its entries as loose objects after it. Every speaker object in the answer
    is collected, so that slip does not discard the rest.
    """
    text = strip_thinking(text)
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.MULTILINE)
    decoder = json.JSONDecoder()
    found, position, decoded, last_error, listed = [], 0, False, None, False
    while True:
        starts = [i for i in (text.find("{", position), text.find("[", position)) if i >= 0]
        if not starts:
            break
        start = min(starts)
        try:
            value, end = decoder.raw_decode(text, start)
        except ValueError as error:
            last_error = error
            position = start + 1
            continue
        decoded = True
        if isinstance(value, dict) and isinstance(value.get("speakers"), list):
            found.extend(value["speakers"])
            listed = True
        elif isinstance(value, dict) and "label" in value:
            found.append(value)
        elif isinstance(value, list):
            found.extend(v for v in value if isinstance(v, dict) and "label" in v)
        position = end
    if not found and listed:
        return []                         # the model named nobody: an answer, not a failure
    if not found:
        if not decoded and last_error is not None:
            raise NamingError(f"the model's answer is not valid JSON: {last_error}")
        if not decoded:
            raise NamingError("the model gave no JSON answer")
        raise NamingError("the model's answer has no list of speakers")
    entries = []
    for item in found:
        if not isinstance(item, dict):
            continue
        evidence = item.get("evidence") if isinstance(item.get("evidence"), list) else []
        entries.append({
            "label": str(item.get("label") or "").strip(),
            "name": str(item.get("name") or "").strip(),
            "start": item.get("start"), "end": item.get("end"),
            "evidence": [e for e in evidence if isinstance(e, dict)],
        })
    return entries


# ----------------------------------------------------------- validation

def _normal_label(label, labels):
    text = str(label or "").strip()
    if text in labels:
        return text
    match = re.fullmatch(r"(?i)(?:speaker|vorbitor)\s*#?\s*(\d+)", text) or \
        re.fullmatch(r"(\d+)", text)
    if match:
        candidate = f"Speaker {int(match.group(1))}"
        if candidate in labels:
            return candidate
    return None


# A name near these words is a reference back, or someone absent or replaced
# ("instead of Dan", "Dan could not join us", "în locul lui Dan"): never evidence.
# Folded, so the forms without diacritics are the same ("în loc de", "in loc de").
# ABSENT and ABSENT_PHRASES are the second kind: someone not there in person.
ABSENT = {"instead", "replacing", "replaces", "replaced", "absent", "couldnt", "unable",
          "cant", "cannot", "ill", "sick", "unavailable", "substitute", "substituting",
          "inlocuieste", "inlocuiește", "lipseste", "lipsește", "bolnav", "bolnava",
          "indisponibil", "indisponibila", "absenta"}
PASSING = {"mentioned", "said", "noted", "pointed", "referred", "earlier", "according",
           "spus", "mentionat", "mentiona", "spunea", "amintit", "pomenit", "zis",
           "zicea"} | ABSENT
ABSENT_PHRASES = ["in place of", "could not", "in locul", "nu a putut", "in loc de",
                  "standing in for", "in her place", "in his place", "instead of",
                  "nu poate", "nu va putea", "nu au putut"]
PASSING_PHRASES = ABSENT_PHRASES
# Only right before the name do these mean "on behalf of" ("din partea lui
# Dan"): "Dan, din partea Ministerului" introduces Dan himself.
ON_BEHALF = ["on behalf of", "din partea", "in numele"]
ON_BEHALF_LINKS = {"lui", "ei", "doamnei", "domnului", "colegei", "colegului", "my", "our"}
# Said right before an organisation to make it one's own: "I work at",
# "I'm from", "I represent", "we at", "lucrez la", "sunt de la", "reprezint",
# and "I am (the) ..." for a role written as the organisation ("I am the
# rector"). Folded.
ORG_CUES = [("i", "work", "at"), ("i", "work", "for"), ("i", "work", "with"),
            ("im", "from"), ("i", "m", "from"), ("i", "am", "from"), ("i", "come", "from"),
            ("i", "represent"), ("we", "represent"), ("we", "at"), ("i", "am"), ("im",),
            ("i", "m"), ("lucrez", "la"), ("lucrez", "pentru"), ("lucram", "la"),
            ("sunt", "de", "la"), ("vin", "de", "la"), ("reprezint",), ("reprezentam",),
            ("noi", "cei", "de", "la")]
ARTICLES = {"the", "a", "an"}


def identities(people, name=None):
    """`(ids, me)`: each agenda person's name and organisation words, and the
    index of `name` among them (added when the agenda parser missed it)."""
    ids = [{"name": p["name"], "core": p["key"].split(), "org": list(p.get("org") or [])}
           for p in people]
    me = None
    if name is not None:
        core = _core(fold_tokens(name))
        for k, ident in enumerate(ids):
            if ident["core"] == core:
                me = k
        if me is None:
            ids.append({"name": name, "core": core, "org": []})
            me = len(ids) - 1
    return ids, me


def _says(tokens, ident):
    return _mentions(tokens, ident["core"]) or any(t in ident["org"] for t in tokens)


def _people_at(transcript, word_index, ids):
    """Indices of the people whose name or organisation is said in this word."""
    tokens = fold_tokens(transcript.words[word_index][2])
    return {k for k, ident in enumerate(ids) if _says(tokens, ident)}


def _whole_name_at(transcript, word_index, ident):
    """True when this word is part of `ident`'s whole name as heard: within
    the same name (`_name_span`), as many words as the name has, each one of
    its words, in either order ("Maria Popescu", "Popescu Maria")."""
    core = ident["core"]
    given = _given_positions(core)
    lo, hi = _name_span(transcript, word_index)
    heard = [(k, token) for k in range(lo, hi + 1)
             for token in _core(fold_tokens(transcript.words[k][2]))]
    size = len(core)
    for begin in range(len(heard) - size + 1):
        window = heard[begin:begin + size]
        if word_index in [k for k, _ in window] and all(
                any(token == want or (p not in given and _heard_as(token, want))
                    for _, token in window) for p, want in enumerate(core)):
            return True
    return False


def _named_at(transcript, word_index, ids):
    """The people this word proves: those of `_people_at`, but a word two or
    more of them share ("Popescu" for Andrei and Maria Popescu, "Andrei" for
    Andrei Popescu and Andrei Ionescu) names only the one whose whole name is
    heard there, and else nobody."""
    people = _people_at(transcript, word_index, ids)
    if len(people) < 2:
        return people
    whole = {k for k in people if _whole_name_at(transcript, word_index, ids[k])}
    return whole if len(whole) == 1 else set()


def _beside(transcript, word_index, turn_index):
    """True when this word is another voice's than turn `turn_index`'s, and
    no third voice speaks MIN_TURN_SECONDS or more between them: a hand-off
    or thanks comes from the voice next to the turn."""
    turns = transcript.turns
    source = turns[transcript.words[word_index][3]]
    label = turns[turn_index]["label"]
    if source["label"] == label:
        return False
    lo, hi = sorted((source["index"], turn_index))
    return not any(turns[i]["label"] not in (label, source["label"])
                   and turns[i]["end"] - turns[i]["start"] >= MIN_TURN_SECONDS
                   for i in range(lo + 1, hi))


def _name_word_at(transcript, k):
    """True for a capitalised name-like word, an initial or an honorific."""
    word = transcript.words[k][2].strip(".,;:!?\"'“”„«»()[]")
    folded = fold(word)
    return bool(word) and (_is_name_word(word) or folded in HONORIFICS)


def _name_span(transcript, word_index):
    """`(first, last)` word indices of the whole name holding this word: the
    capitalised words around it in the same turn and sentence, at most four
    each way ("Ana Popa" for its "Ana")."""
    words = transcript.words
    ti = words[word_index][3]
    lo = hi = word_index
    while lo > 0 and word_index - lo < 4 and words[lo - 1][3] == ti \
            and words[lo - 1][2].rstrip()[-1:] not in ".,;:!?" and _name_word_at(transcript, lo - 1):
        lo -= 1
    while hi + 1 < len(words) and hi - word_index < 4 and words[hi + 1][3] == ti \
            and words[hi][2].rstrip()[-1:] not in ".,;:!?" and _name_word_at(transcript, hi + 1):
        hi += 1
    return lo, hi


def _passing(transcript, word_index):
    """True when the name in this word is a reference back ("as Dan said"),
    or someone absent, replaced or spoken for ("on behalf of Dan").

    The words around the whole name count, not only those around one of its
    words: in "Ana Popa unfortunately could not join us" the "Ana" is as
    absent as the "Popa"."""
    words = transcript.words
    ti = words[word_index][3]
    lo, hi = _name_span(transcript, word_index)
    tokens = []
    for k in range(max(0, lo - 4), min(len(words), hi + 4)):
        if words[k][3] == ti:
            tokens += fold_tokens(words[k][2])
    if any(t in PASSING for t in tokens) or _has_phrase(tokens, PASSING_PHRASES):
        return True
    return _on_behalf(transcript, word_index)


def _absent(transcript, word_index):
    """True when the name in this word is someone absent, replaced or spoken
    for ("Dan could not join us", "who replaces Dan", "on behalf of Dan"),
    not a reference back ("as Dan said"): `_passing` without the references back."""
    words = transcript.words
    ti = words[word_index][3]
    lo, hi = _name_span(transcript, word_index)
    tokens = []
    for k in range(max(0, lo - 4), min(len(words), hi + 4)):
        if words[k][3] == ti:
            tokens += fold_tokens(words[k][2])
    if any(t in ABSENT for t in tokens) or _has_phrase(tokens, ABSENT_PHRASES):
        return True
    return _on_behalf(transcript, word_index)


def _on_behalf(transcript, word_index):
    """True when "on behalf of" (ON_BEHALF) comes right before the whole name."""
    words = transcript.words
    ti = words[word_index][3]
    lo, _ = _name_span(transcript, word_index)
    before = []
    for k in range(max(0, lo - 5), lo):
        if words[k][3] == ti:
            before += fold_tokens(words[k][2])
    while before and before[-1] in ON_BEHALF_LINKS | HONORIFICS:
        before.pop()
    return any(tuple(before[-len(p.split()):]) == tuple(p.split()) for p in ON_BEHALF)


def _exact_at(transcript, word_index, ident):
    """True when this word names `ident` as heard, not approximately: one of
    their name words exactly (not respelled). An organisation only they have
    is approximate, as anyone from it may say it ("I'm from Contoso" from the
    audience), so it needs a second, separate moment."""
    tokens = fold_tokens(transcript.words[word_index][2])
    return word_index not in transcript.respelled and \
        _mention_kind(tokens, ident["core"]) == "exact"


def _org_named(transcript, word_index, ident):
    """True when this word is an organisation only `ident` has, said as the
    speaker's own: right after a cue (ORG_CUES; an article and the
    organisation's other words may stand between), in the same sentence, and
    never thanked ("We thank Exemplu Bank for hosting" is not Exemplu's
    speaker introducing themselves)."""
    words = transcript.words
    tokens = fold_tokens(words[word_index][2])
    if not any(t in ident["org"] for t in tokens) or _thanked(transcript, word_index):
        return False
    ti = words[word_index][3]
    before, k = [], word_index - 1
    while k >= 0 and words[k][3] == ti and len(before) < 8:
        if words[k][2].rstrip()[-1:] in ".?!":
            break                         # the sentence before
        before = fold_tokens(words[k][2]) + before
        k -= 1
    n = len(before)
    while n and before[n - 1] in ident["org"]:
        n -= 1
    if n and before[n - 1] in ARTICLES:
        n -= 1
    head = tuple(before[:n])
    return any(len(head) >= len(cue) and head[-len(cue):] == cue for cue in ORG_CUES)


def _unknown_name_between(transcript, after, before, ids):
    """True when, between word `after` (an agenda name) and word `before`,
    the same voice says a name that is not on the agenda: two capitalised
    name-like words in a row, none an agenda word ("Ana Popa is ill today,
    so Mihai Ionescu will speak"). The hand-off is then to that person."""
    import programme
    known = {t for ident in ids for t in ident["core"]} | \
        {t for ident in ids for t in ident["org"]}
    words = transcript.words
    _, end = _name_span(transcript, after)
    ti = words[after][3]
    run = 0
    for k in range(end + 1, before):
        if words[k][3] != ti:
            return False
        word = words[k][2].strip(".,;:!?\"'“”„«»()[]")
        folded = fold(word)
        name_like = (bool(word) and " " not in folded and len(folded) > 1
                     and _is_name_word(word) and folded not in NOT_NAMES
                     and folded not in HONORIFICS and folded not in known
                     and folded not in programme.STARTERS)
        run = run + 1 if name_like else 0
        if run >= 2:
            return True
        if words[k][2].rstrip()[-1:] in ".,;:!?":
            run = 0
    return False


THANKS = {"thank", "thanks", "multumesc", "multumim", "multumiri", "merci", "bravo"}


def _nearest_person(transcript, indices, ids):
    """`(people, word)` at the first word in `indices` that names anyone, not
    in passing: the people it proves (`_named_at`), none for a shared name."""
    for wi in indices:
        if _people_at(transcript, wi, ids) and not _passing(transcript, wi):
            return _named_at(transcript, wi, ids), wi
    return set(), None


def _thanked(transcript, word_index):
    """True when a thanks word comes just before this name in the same sentence.

    "Thank you, Dan" thanks Dan; "Thank you. Dan, your view?" thanks the
    previous speaker and then hands over to Dan.
    """
    ti = transcript.words[word_index][3]
    for k in range(word_index - 1, max(-1, word_index - 5), -1):
        if transcript.words[k][3] != ti:
            break
        text = transcript.words[k][2]
        if text.rstrip()[-1:] in ".?!":
            break
        if any(t in THANKS for t in fold_tokens(text)):
            return True
    return False


def check_evidence(transcript, item, label_turns, name, people=()):
    """A verified `{"time", "quote"}` for one evidence item, or a reason string.

    In the speaker's own turn a quote must be a self-introduction. Before one
    of the speaker's turns it must hold the name said last before that turn
    starts (a hand-off names the next speaker); after a turn, the name said
    first after it ends (thanks name the one who just spoke).
    """
    stated = parse_time(item.get("time"))
    quote = str(item.get("quote") or "").strip()
    if stated is None:
        return "evidence time is not a time"
    if len(fold_tokens(quote)) < 2:
        return "evidence quote is too short to check"
    found = transcript.find_quote(quote, stated)
    if not found or found[2] < QUOTE_RATIO:
        return "evidence quote is not in the transcript near that time"
    first, last, _ = found
    at = transcript.words[first][0]
    line = transcript.line_at(first)
    if not (abs(stated - at) <= TIME_TOLERANCE
            or (line and abs(stated - line["start"]) <= TIME_TOLERANCE)):
        return "evidence quote is at a different time"
    ids, me = identities(people, name)
    mine = [wi for wi in range(first, last + 1) if me in _named_at(transcript, wi, ids)]
    if not mine:
        if any(me in _people_at(transcript, wi, ids) for wi in range(first, last + 1)):
            return "evidence quote says a name others on the agenda share, not the whole name"
        return "evidence quote does not say the name"
    # Heard exactly (not respelled, not only close to a surname), or by the
    # organisation only this person has.
    exact = any(_exact_at(transcript, wi, ids[me]) for wi in mine)
    turn_index = transcript.words[first][3]
    if turn_index in label_turns:
        turn = transcript.turns[turn_index]
        early = [wi for wi in mine if transcript.words[wi][0] - turn["start"] <= LABEL_OWN]
        if not early:
            return ("a self-introduction must come in the first "
                    f"{LABEL_OWN:.0f} seconds of the speaker's own turn")
        by_name = any(_self_named(transcript, wi, ids[me]) for wi in early)
        by_org = any(_org_named(transcript, wi, ids[me]) for wi in early)
        if not (by_name or by_org):
            return "a quote in the speaker's own turn must be a self-introduction"
    else:
        if all(_passing(transcript, wi) for wi in mine):
            return "a name mentioned in passing is not evidence"
        if transcript.turns[turn_index]["label"] == transcript.turns[min(label_turns)]["label"]:
            return "a hand-off or thanks must be another voice's words"
        bounds = transcript.turn_words()
        near, wrong = False, False
        for ti in sorted(label_turns):
            turn = transcript.turns[ti]
            if turn["end"] - turn["start"] < MIN_TURN_SECONDS:
                continue                  # a one-second blip is not who was introduced
            lo, hi = bounds[ti]
            if 0 <= turn["start"] - at <= ADJACENT_SECONDS and first < lo:
                nearest, wi = _nearest_person(transcript, range(lo - 1, first - 1, -1), ids)
                if wi is not None and (_thanked(transcript, wi)
                                       or _unknown_name_between(transcript, wi, lo, ids)):
                    nearest = set()       # thanks to the one before, or a hand-off to someone else
                elif wi is not None and (not _beside(transcript, wi, ti)
                                         or _self_named(transcript, wi, ids[me])):
                    nearest = set()       # a third voice between, or another voice's own name
            elif 0 <= at - turn["end"] <= ADJACENT_SECONDS and last > hi:
                nearest, wi = _nearest_person(transcript, range(hi + 1, last + 1), ids)
                if wi is not None and (not _thanked(transcript, wi)
                                       or not _beside(transcript, wi, ti)):
                    nearest = set()       # a bare name hands over to the next; a third voice between
            else:
                continue
            if me in nearest:
                near = True
                break
            wrong = True
        if not near:
            return ("evidence quote names someone else next to this speaker's turn"
                    if wrong else "evidence quote is not next to this speaker's turns")
    end = transcript.words[last][1]
    return {"time": round(at, 2), "end": round(end, 2), "fuzzy": not exact,
            "quote": " ".join(transcript.words[k][2] for k in range(first, last + 1))}


def _independent(evidence):
    """True when two evidence items are separate moments, not one quote twice."""
    times = sorted(e["time"] for e in evidence)
    return any(b - a >= MIN_TURN_SECONDS for a, b in zip(times, times[1:]))


def _sessions_with(transcript, turn_indices, evidence):
    """The turns in those of the voice's sessions that hold or border evidence."""
    ordered = sorted(turn_indices, key=lambda i: transcript.turns[i]["start"])
    sessions, current = [], []
    for i in ordered:
        if current and transcript.turns[i]["start"] - transcript.turns[current[-1]]["end"] >= SESSION_GAP:
            sessions.append(current)
            current = []
        current.append(i)
    if current:
        sessions.append(current)
    kept = set()
    for session in sessions:
        lo = transcript.turns[session[0]]["start"] - ADJACENT_SECONDS
        hi = transcript.turns[session[-1]]["end"] + ADJACENT_SECONDS
        if any(lo <= e["time"] <= hi for e in evidence):
            kept.update(session)
    return kept or set(turn_indices)


def validate(entries, transcript, people, agenda_text, structure=None):
    """Accepted assignments and rejections, each with its reason.

    An accepted assignment is `{"label", "name", "turns", "evidence"}`; the
    turns are indices into `transcript.turns`.
    """
    labels = set(transcript.labels())
    candidates, rejected = [], []

    def reject(entry, reason):
        rejected.append({"label": entry.get("label"), "name": entry.get("name"),
                         "reason": reason})

    for entry in entries:
        if fold(entry["name"]) in ("", "none", "null", "unknown", "n a", "na"):
            continue                      # the model left this label unnamed
        label = _normal_label(entry["label"], labels)
        if not label:
            reject(entry, "no such speaker label")
            continue
        name = agenda_name(entry["name"], people, agenda_text)
        if not name:
            reject(entry, "name is not in the agenda")
            continue
        start, end = parse_time(entry.get("start")), parse_time(entry.get("end"))
        if (entry.get("start") not in (None, "") and start is None) or \
                (entry.get("end") not in (None, "") and end is None):
            reject(entry, "time range is not a time")
            continue
        if start is not None and end is not None and end < start:
            start, end = end, start
        candidates.append({"label": label, "name": name, "entry": entry,
                           "range": (start, end), "ranged": start is not None or end is not None,
                           "exact": entry.get("source") == "programme"})

    # Turns per candidate: ranged entries take the turns whose middle falls in
    # their range; an unranged entry takes the label's remaining turns.
    for c in candidates:
        if c["ranged"]:
            # The programme's ranges partition a voice's time exactly; a
            # model's may be a few seconds off.
            tolerance = 0.0 if c["exact"] else TIME_TOLERANCE
            lo = (c["range"][0] if c["range"][0] is not None else 0.0) - tolerance
            hi = (c["range"][1] if c["range"][1] is not None else float("inf")) + tolerance
            c["turns"] = {t["index"] for t in transcript.turns if t["label"] == c["label"]
                          and not t["unsure"] and lo <= (t["start"] + t["end"]) / 2 <= hi}

    def check(c):
        """The candidate with its evidence checked, or None (rejected)."""
        if not c["turns"]:
            reject(c["entry"], "no turns of this label in that time range")
            return None
        evidence, reasons = [], []
        for item in c["entry"]["evidence"][:5]:
            checked = check_evidence(transcript, item, c["turns"], c["name"], people)
            (evidence if isinstance(checked, dict) else reasons).append(checked)
        if evidence and all(e.get("fuzzy") for e in evidence) and not _independent(evidence):
            # A name heard only approximately ("Stefanesku") needs a second,
            # separate piece of evidence.
            evidence = []
            reasons.insert(0, "a name heard only approximately needs two separate "
                              "pieces of evidence")
        if not evidence and structure is not None:
            # The second kind of evidence: the programme, worked out from the
            # agenda's running order and the moderators' introductions.
            backing = structure.supports(c["label"], c["name"], c["turns"])
            if backing:
                evidence = [{"time": e["time"], "quote": e["quote"], "end": e["time"],
                             "kind": backing["kind"]} for e in backing["evidence"]] or \
                    [{"time": transcript.turns[min(c["turns"])]["start"], "quote": "",
                      "end": transcript.turns[min(c["turns"])]["start"], "kind": backing["kind"]}]
        if not evidence:
            reject(c["entry"], "no valid evidence" + (f": {reasons[0]}" if reasons else ""))
            return None
        turns = c["turns"]
        if not c["exact"] and not any(e.get("kind") for e in evidence):
            # Words name a voice where they are said: keep the name to the
            # voice's sessions (runs without a long silence) holding evidence.
            turns = _sessions_with(transcript, turns, evidence)
        return {"label": c["label"], "name": c["name"], "turns": turns, "evidence": evidence}

    # Ranged entries first: an unranged entry takes the turns outside the
    # ranges of the accepted ones. A ranged entry rejected for its evidence
    # holds no turns, so it never takes them from a name the words or the
    # programme prove.
    verified, held = [], {}
    for c in candidates:
        if c["ranged"]:
            v = check(c)
            if v:
                verified.append(v)
                held.setdefault(c["label"], set()).update(c["turns"])
    for c in candidates:
        if not c["ranged"]:
            c["turns"] = {t["index"] for t in transcript.turns
                          if t["label"] == c["label"] and not t["unsure"]
                          and t["index"] not in held.get(c["label"], set())}
            if not c["turns"] and any(v["label"] == c["label"] and v["name"] == c["name"]
                                      for v in verified):
                continue                  # the same name already holds all the voice's turns
            v = check(c)
            if v:
                verified.append(v)

    # The same name for the same label twice: one assignment.
    merged = {}
    for v in verified:
        key = (v["label"], v["name"])
        if key in merged:
            merged[key]["turns"] |= v["turns"]
            merged[key]["evidence"] += [e for e in v["evidence"]
                                        if e not in merged[key]["evidence"]]
        else:
            merged[key] = v
    verified = list(merged.values())

    def span(v):
        times = [(transcript.turns[i]["start"], transcript.turns[i]["end"]) for i in v["turns"]]
        return min(s for s, _ in times), max(e for _, e in times)

    def conflict(a, b):
        if a["label"] == b["label"]:
            return bool(a["turns"] & b["turns"])
        if fold(a["name"]) == fold(b["name"]):
            (s1, e1), (s2, e2) = span(a), span(b)
            return s1 < e2 and s2 < e1
        return False

    losers = set()
    for i, a in enumerate(verified):
        for j in range(i + 1, len(verified)):
            b = verified[j]
            if not conflict(a, b):
                continue
            if len(a["evidence"]) > len(b["evidence"]):
                losers.add(j)
            elif len(b["evidence"]) > len(a["evidence"]):
                losers.add(i)
            else:
                losers.update((i, j))
    accepted = []
    for k, v in enumerate(verified):
        if k in losers:
            reason = ("the same name was given to another label at the same time"
                      if any(fold(v["name"]) == fold(o["name"]) and o is not v
                             for o in verified) else
                      "another name was given to this label at the same time")
            rejected.append({"label": v["label"], "name": v["name"], "reason": reason})
        else:
            accepted.append(v)
    return accepted, rejected


def speakers(transcript, accepted):
    """The result's speaker list: one entry per label and name, in speaking order."""
    owner = {}
    for a in accepted:
        for ti in a["turns"]:
            if not transcript.turns[ti]["unsure"]:
                owner[ti] = a
    entries = []
    for label in transcript.labels():
        groups = {}
        for turn in transcript.turns:
            if turn["label"] != label:
                continue
            a = owner.get(turn["index"])
            groups.setdefault(id(a) if a else None, (a, []))[1].append(turn["index"])
        for a, turn_list in groups.values():
            entries.append({
                "label": label,
                "name": a["name"] if a else None,
                "seconds": round(transcript.speech_seconds(turn_list), 1),
                "evidence": [{"time": e["time"], "quote": e["quote"]} for e in a["evidence"]]
                if a else [],
                "turns": turn_list,
            })
    return entries


# --------------------------------------------------------------- engines

def _physical_memory_gb():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    except (ValueError, OSError, AttributeError):
        return None


def _available_memory_gb():
    """Memory macOS can hand to a new model now, as vm_stat reports it: free
    and speculative pages, purgeable ones, and the larger of the inactive
    pages (compressible or droppable) and the file-backed ones (cached
    files, dropped on demand, active or not). The two overlap, so only the
    larger counts. None when it cannot be read."""
    try:
        done = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True,
                              timeout=10, cwd="/")
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    text = done.stdout or ""
    size = re.search(r"page size of (\d+) bytes", text)

    def pages(key):
        match = re.search(r"^" + re.escape(key) + r":\s+(\d+)", text, re.MULTILINE)
        return int(match.group(1)) if match else None

    counts = {key: pages(key) for key in ("Pages free", "Pages speculative", "Pages purgeable",
                                          "Pages inactive", "File-backed pages")}
    if not size or all(v is None for v in counts.values()):
        return None
    total = sum(counts[k] or 0 for k in ("Pages free", "Pages speculative", "Pages purgeable")) \
        + max(counts["Pages inactive"] or 0, counts["File-backed pages"] or 0)
    found = total * int(size.group(1)) / 2 ** 30
    physical = _physical_memory_gb()
    return min(found, physical) if physical else found


# ------------------------------------------------------------ install markers

def _dist_key(name):
    """A distribution's name as pip compares it: "mlx-lm" and "mlx_lm" are one."""
    return re.sub(r"[-_.]+", "-", str(name)).lower()


def _dist_versions(site):
    """`{distribution: version}` from the dist-info folders in a pip --target site."""
    out = {}
    try:
        entries = list(Path(site).iterdir())
    except OSError:
        return out
    for entry in entries:
        name = entry.name
        if name.endswith(".dist-info") and "-" in name:
            dist, version = name[:-len(".dist-info")].split("-", 1)
            out[_dist_key(dist)] = version
    return out


def _app_version(name):
    """The version of a distribution the running app has, or None."""
    from importlib import metadata
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _needs_met(lines, site_versions):
    """True when each Requires-Dist line that applies here is installed, in
    the site or in the app, at a version it allows. Extras are skipped."""
    try:
        from packaging.requirements import InvalidRequirement, Requirement
    except ImportError:
        Requirement = None
    for line in lines:
        if Requirement is not None:
            try:
                need = Requirement(line)
            except InvalidRequirement:
                return False
            if need.marker is not None and not need.marker.evaluate({"extra": ""}):
                continue
            name, specifier = need.name, need.specifier
        else:                             # no packaging: presence only
            if "extra" in line.partition(";")[2]:
                continue
            name, specifier = re.match(r"\s*([A-Za-z0-9._-]+)", line).group(1), None
        version = site_versions.get(_dist_key(name)) or _app_version(name)
        if version is None:
            return False
        if specifier is not None and not specifier.contains(version, prereleases=True):
            return False
    return True


def _requirement_met(site, requirement, module):
    """True when `requirement` ("name==version") is installed in `site`:
    the package is there to import (a regular package, not an empty folder),
    pip recorded that exact version, and every package it needs is present,
    in the site or in the app, at a version it allows. Nothing is imported."""
    name, _, version = requirement.partition("==")
    if not (Path(site) / module / "__init__.py").is_file():
        return False
    installed = _dist_versions(site)
    if installed.get(_dist_key(name)) != version:
        return False
    folder = next((entry for entry in Path(site).iterdir()
                   if entry.name.endswith(".dist-info")
                   and _dist_key(entry.name[:-len(".dist-info")].split("-", 1)[0]) == _dist_key(name)),
                  None)
    try:
        metadata = (folder / "METADATA").read_text(encoding="utf-8", errors="replace")
    except (OSError, TypeError):
        return False
    lines = [line.split(":", 1)[1].strip() for line in metadata.splitlines()
             if line.startswith("Requires-Dist:")]
    return _needs_met(lines, installed)


def _clear_marker(site, marker):
    try:
        (Path(site) / marker).unlink()
    except OSError:
        pass


def _write_marker(site, marker, requirement):
    """Record a successful pip run: the requirement and every package version."""
    data = {"requirement": requirement, "packages": _dist_versions(site)}
    (Path(site) / marker).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def _marker_ok(site, marker, requirement, module):
    """True when a successful install of `requirement` was recorded in `site`
    and every package it recorded is still there at that version."""
    try:
        data = json.loads((Path(site) / marker).read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict) or data.get("requirement") != requirement:
        return False
    if not (Path(site) / module).is_dir():
        return False
    installed = _dist_versions(site)
    recorded = data.get("packages") or {}
    return isinstance(recorded, dict) and all(installed.get(name) == version
                                              for name, version in recorded.items())


def _complete_model(folder):
    """True when `folder` holds a whole MLX model: config and every shard."""
    folder = Path(folder)
    if not (folder / "config.json").is_file():
        return False
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        try:
            shards = set(json.loads(index.read_text()).get("weight_map", {}).values())
        except (OSError, ValueError):
            return False
        return bool(shards) and all((folder / s).is_file() and (folder / s).stat().st_size > 0
                                    for s in shards)
    return any(folder.glob("*.safetensors"))


def _hub_snapshot():
    try:
        from huggingface_hub import snapshot_download
        path = snapshot_download(LOCAL_REPO, local_files_only=True,
                                 allow_patterns=tidy.MODEL_FILES)
    except Exception:
        return None
    return Path(path) if _complete_model(path) else None


def available_model():
    """A naming model already on disk: LM Studio's copy first, then the Hub cache."""
    if _complete_model(LMSTUDIO_COPY):
        return LMSTUDIO_COPY
    return _hub_snapshot()


def local_model_path(referenced=None):
    """The model `naming install` recorded, when it is still complete; else None."""
    if referenced and _complete_model(referenced):
        return Path(referenced)
    return None


def _inside(path, folder):
    try:
        Path(path).resolve().relative_to(Path(folder).resolve())
        return True
    except (ValueError, OSError):
        return False


def _linked_from(root, folder):
    """True when a symlink anywhere under `root` points into `folder` (or at a
    folder holding it): deleting `folder` would then reach into `root`."""
    if not Path(root).is_dir():
        return False
    for current, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            entry = Path(current) / name
            if not entry.is_symlink():
                continue
            if _inside(entry, folder) or _inside(folder, entry):
                return True
    return False


def _folder_gb(folder):
    total = 0
    if not Path(folder).is_dir():
        return 0.0
    for path in Path(folder).rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size      # follows Hub cache symlinks
        except OSError:
            pass
    return total / 1e9


def local_packages_ready():
    """True when llm-site holds mlx-lm at the required version, importable,
    with everything it needs; a folder alone is not an install.

    llm-site is shared with the clean-up model, whose own install upgrades
    packages there, and installs made before the marker existed have none:
    so the requirement being met is what counts, not the versions recorded.
    Only a pip run `naming install` started and never finished (the marker
    still says "installing") is refused."""
    try:
        data = json.loads((tidy.LLM_SITE / NAMING_MARKER).read_text())
    except (OSError, ValueError):
        data = None
    if isinstance(data, dict) and data.get("installing"):
        return False
    try:
        return _requirement_met(tidy.LLM_SITE, tidy.MLX_LM_REQUIREMENT, "mlx_lm")
    except OSError:
        return False


def local_status(referenced=None):
    """`{"installed", "model", "path", "size_gb"}` for `naming status`.

    Installed means `naming install` recorded a model that is still whole and
    the packages are present; `path` is then that model. Otherwise `path` is
    LM Studio's copy when there is one (the one install would reuse), else
    None, and `size_gb` is the download install would make.
    """
    path = local_model_path(referenced)
    installed = bool(path) and local_packages_ready()
    if not path and _complete_model(LMSTUDIO_COPY):
        path = LMSTUDIO_COPY
    return {"installed": installed, "model": LOCAL_REPO if path else None,
            "path": str(path) if path else None,
            "size_gb": round(_folder_gb(path), 2) if path else LOCAL_DOWNLOAD_GB}


def _lexically_inside(path, folder):
    """`path` under `folder` as written, symlinks not followed."""
    try:
        Path(os.path.abspath(path)).relative_to(os.path.abspath(folder))
        return True
    except ValueError:
        return False


def downloaded_by_install(referenced, flag):
    """Whether SpeeGuru's own install downloaded the Hugging Face copy.

    `flag` is what the install recorded (True or False). Installs made before
    that was recorded have none (None): their model counts as downloaded when
    it lies in the Hugging Face cache folder SpeeGuru downloads to, and not
    inside ~/.lmstudio nor in a folder a link there points to."""
    if flag is not None:
        return flag is True
    if not referenced:
        return False
    folder = _hub_repo_folder()
    if not (_lexically_inside(referenced, folder) or _inside(referenced, folder)):
        return False
    root = LMSTUDIO_ROOT
    return not (_lexically_inside(referenced, root) or _inside(referenced, root)
                or _inside(folder, root) or _linked_from(root, folder))


def remove_local(referenced=None, downloaded=False):
    """Delete the naming model SpeeGuru downloaded; never LM Studio's copy.

    Only the Hugging Face cache folder of LOCAL_REPO is deleted, and only
    when `downloaded` says SpeeGuru's own install downloaded it (a copy the
    user fetched with other tools is kept). Nothing inside ~/.lmstudio, and
    nothing a symlink there points to, is ever deleted. A recorded LM Studio
    model is merely forgotten by the caller. The packages in llm-site stay:
    the clean-up model uses them too. Returns `{"removed": bool,
    "freed_gb": float}`; raises NamingError on failure.
    """
    import shutil
    folder = _hub_repo_folder()
    root = LMSTUDIO_ROOT
    recorded_in_lmstudio = bool(referenced) and (_lexically_inside(referenced, root)
                                                 or _inside(referenced, root))
    if _inside(folder, root) or _lexically_inside(folder, root) \
            or (recorded_in_lmstudio and _inside(referenced, folder)) \
            or _linked_from(root, folder):
        raise NamingError("refusing to delete a folder inside LM Studio")
    if not downloaded or not folder.exists():
        return {"removed": False, "freed_gb": 0.0}
    freed = _folder_gb(folder / "blobs") if (folder / "blobs").is_dir() else _folder_gb(folder)
    try:
        shutil.rmtree(folder)
    except OSError as error:
        raise NamingError(f"the naming model could not be deleted: {error.strerror or error}")
    return {"removed": True, "freed_gb": round(freed, 2)}


def _hub_repo_folder():
    try:
        from huggingface_hub import constants
        hub = Path(constants.HF_HUB_CACHE)
    except Exception:
        hub = Path.home() / ".cache" / "huggingface" / "hub"
    return hub / ("models--" + LOCAL_REPO.replace("/", "--"))


def install_local(progress=lambda **_: None, downloader=None, pip_runner=None, outcome=None):
    """mlx-lm in llm-site and the Gemma model; LM Studio's copy is reused.

    `progress(stage=, fraction=, message=)` reports what is happening.
    Returns the model folder. `outcome`, a dict when given, gets
    `{"downloaded": True}` only when this call downloaded the model itself,
    so that `naming remove` deletes nothing it did not download.
    """
    if outcome is not None:
        outcome["downloaded"] = False
    memory = _physical_memory_gb()
    if memory is not None and memory < LOCAL_MIN_MEMORY_GB:
        raise NamingError(f"local speaker naming needs a Mac with at least "
                          f"{LOCAL_MIN_MEMORY_GB} GB of memory; this one has {memory:.0f} GB")
    progress(stage="install", fraction=0.0, message="model packages")
    if not local_packages_ready():
        tidy.LLM_SITE.mkdir(parents=True, exist_ok=True)
        # Until pip has finished, the site counts as not installed, even
        # where an earlier install had left mlx-lm in it.
        (tidy.LLM_SITE / NAMING_MARKER).write_text(json.dumps({"installing": True}) + "\n")
        constraints = SUPPORT / "llm-constraints.txt"
        constraints.write_text("\n".join(tidy._runtime_constraints()) + "\n")
        command = tidy._pip() + ["install", "--target", str(tidy.LLM_SITE), "--upgrade",
                                 "--disable-pip-version-check", "--no-input",
                                 "--only-binary=:all:",
                                 "--constraint", str(constraints), tidy.MLX_LM_REQUIREMENT]
        done = (pip_runner or (lambda c: subprocess.run(c, capture_output=True, text=True,
                                                         cwd=str(tidy.LLM_SITE))))(command)
        if done.returncode != 0 or not (tidy.LLM_SITE / "mlx_lm").is_dir():
            tail = (done.stderr or done.stdout or "pip failed").strip().splitlines()[-1:]
            raise NamingError(f"the model's packages could not be installed: "
                              f"{tail[0] if tail else 'pip failed'}")
        _write_marker(tidy.LLM_SITE, NAMING_MARKER, tidy.MLX_LM_REQUIREMENT)
    progress(stage="install", fraction=0.05, message="model packages ready")
    path = available_model()
    if path:
        progress(stage="install", fraction=1.0, message=f"using {path}")
        return path

    def fetch():
        from huggingface_hub import snapshot_download
        return snapshot_download(LOCAL_REPO, allow_patterns=tidy.MODEL_FILES)

    result, failure = [], []

    def run():
        try:
            result.append((downloader or fetch)())
        except Exception as error:
            failure.append(error)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    folder = _hub_repo_folder()
    while worker.is_alive():
        worker.join(timeout=1.0)
        got = _folder_gb(folder / "blobs") if (folder / "blobs").is_dir() else 0.0
        progress(stage="install", fraction=round(0.05 + 0.95 * min(1.0, got / LOCAL_DOWNLOAD_GB), 4),
                 message=f"{got:.1f} of {LOCAL_DOWNLOAD_GB:.1f} GB")
    if failure:
        raise NamingError(f"the naming model could not be downloaded: {failure[0]}")
    path = _hub_snapshot() or (Path(result[0]) if result and _complete_model(result[0]) else None)
    if not path:
        raise NamingError("the naming model download is incomplete")
    if outcome is not None:
        outcome["downloaded"] = True
    progress(stage="install", fraction=1.0, message=f"downloaded {path}")
    return path


def release_mlx_memory():
    gc.collect()
    try:
        import mlx.core as mx
        clear = getattr(mx, "clear_cache", None) or getattr(getattr(mx, "metal", None),
                                                            "clear_cache", None)
        if clear:
            clear()
    except Exception:
        pass


class LocalEngine:
    """Gemma 4 26B-A4B through mlx-lm. Loaded for one event, then unloaded."""

    name = "local"
    model_id = LOCAL_REPO
    budget = LOCAL_BUDGET_TOKENS

    def __init__(self, path=None):
        self.path = path
        self.model = self.tokenizer = None

    def check(self):
        if not local_packages_ready():
            raise NamingError("local speaker naming is not installed: run "
                              "`naming install`, or choose another engine")
        self.path = local_model_path(self.path)
        if not self.path:
            raise NamingError("the local naming model is not downloaded: run "
                              "`naming install`, or choose another engine")
        memory = _physical_memory_gb()
        if memory is not None and memory < LOCAL_MIN_MEMORY_GB:
            raise NamingError(f"local speaker naming needs at least "
                              f"{LOCAL_MIN_MEMORY_GB} GB of memory")

    def open(self, progress):
        self.check()
        # Checked here, after recognition has returned its memory, not when
        # the event starts: what matters is what is free when the model loads.
        # Only the weights are asked for: macOS compresses and pages out other
        # apps to make room, which free and reclaimable pages do not show. With
        # the weights plus a margin, a 32 GB Mac that names this way was refused.
        need = _folder_gb(self.path) or LOCAL_DOWNLOAD_GB
        available = _available_memory_gb()
        if available is not None and available < need:
            raise NamingError(f"not enough free memory to load the naming model: "
                              f"{available:.1f} GB free or reclaimable found, about "
                              f"{need:.1f} GB needed; quit other apps and try again, "
                              f"or choose another engine")
        tidy._llm_on_path()
        from mlx_lm import load
        progress(0.02, "loading the naming model")
        self.model, self.tokenizer = load(str(self.path))

    def prepare(self, progress):
        """The checks and the tokenizer only, so that the prompt is measured
        against the budget before the model's weights are loaded."""
        self.check()
        tidy._llm_on_path()
        try:
            from mlx_lm.utils import load_tokenizer
        except ImportError:
            return                        # counted by estimate until the model loads
        progress(0.01, "reading the naming model's tokenizer")
        self.tokenizer = load_tokenizer(str(self.path))

    def count(self, text):
        if self.tokenizer is None:
            # As for the cloud: 2.5 characters a token keeps the estimate on
            # the safe side.
            return int(len(text) / 2.5) + 1
        return len(self.tokenizer.encode(text))

    def _template(self, prompt):
        messages = [{"role": "user", "content": prompt}]
        try:
            return self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False)

    def generate(self, prompt, progress):
        tidy._llm_on_path()
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler
        text = self._template(prompt)
        pieces = []

        def prefill(done, total):
            progress(0.05 + 0.7 * done / max(total, 1), "reading the transcript")

        for k, response in enumerate(stream_generate(
                self.model, self.tokenizer, text, max_tokens=LOCAL_MAX_OUTPUT,
                sampler=make_sampler(temp=0.0), prompt_progress_callback=prefill)):
            pieces.append(response.text)
            if k % 32 == 0:
                progress(0.75 + 0.2 * min(1.0, k / 1500), "writing the answer")
        return strip_thinking("".join(pieces))

    def close(self):
        self.model = self.tokenizer = None
        release_mlx_memory()


def get_key():
    import cloud_stt
    return cloud_stt.get_key(KEY_ACCOUNT)


def anthropic_pins():
    """Exact `name==version` constraints for the SDK's dependencies: the
    running app's own version of each where it has one, else the version
    the repository's runtime lock records."""
    from importlib import metadata
    pins = []
    for name in ANTHROPIC_DEPENDENCIES:
        try:
            pins.append(f"{name}=={metadata.version(name)}")
        except metadata.PackageNotFoundError:
            if name in ANTHROPIC_PINS:
                pins.append(f"{name}=={ANTHROPIC_PINS[name]}")
    return pins


def anthropic_ready():
    """True when a successful SDK install was recorded and is still intact."""
    return _marker_ok(ANTHROPIC_SITE, ANTHROPIC_MARKER, ANTHROPIC_REQUIREMENT, "anthropic")


def install_sdk(pip_runner=None):
    """The `anthropic` SDK into anthropic-site beside the app.

    Wheels only (`--only-binary=:all:`: nothing is built or run from a source
    package), dependencies pinned exactly, and a marker written only after
    pip succeeded."""
    ANTHROPIC_SITE.mkdir(parents=True, exist_ok=True)
    _clear_marker(ANTHROPIC_SITE, ANTHROPIC_MARKER)
    constraints = SUPPORT / "anthropic-constraints.txt"
    constraints.write_text("\n".join(anthropic_pins()) + "\n")
    command = tidy._pip() + ["install", "--target", str(ANTHROPIC_SITE), "--upgrade",
                             "--disable-pip-version-check", "--no-input",
                             "--only-binary=:all:",
                             "--constraint", str(constraints), ANTHROPIC_REQUIREMENT]
    done = (pip_runner or (lambda c: subprocess.run(c, capture_output=True, text=True,
                                                     cwd=str(ANTHROPIC_SITE))))(command)
    if done.returncode != 0 or not (ANTHROPIC_SITE / "anthropic").is_dir():
        tail = (done.stderr or done.stdout or "pip failed").strip().splitlines()[-1:]
        raise NamingError(f"the Anthropic SDK could not be installed: "
                          f"{tail[0] if tail else 'pip failed'}")
    _write_marker(ANTHROPIC_SITE, ANTHROPIC_MARKER, ANTHROPIC_REQUIREMENT)


def import_sdk(installer=None):
    """Import `anthropic`, installing it beside the app first if needed.

    The copy beside the app counts only when its install was recorded as
    successful, so a broken or half-finished install is redone (or fails)
    here, before any transcription starts."""
    try:
        import anthropic
        return anthropic
    except ImportError:
        pass
    if not anthropic_ready():
        (installer or install_sdk)()
        if not anthropic_ready():
            raise NamingError("the Anthropic SDK install is incomplete: "
                              "choose another engine or try again")
    if str(ANTHROPIC_SITE) not in sys.path:
        sys.path.append(str(ANTHROPIC_SITE))     # the app's own packages win
    try:
        import anthropic
    except ImportError as error:
        raise NamingError(f"the Anthropic SDK cannot be loaded: {error}")
    return anthropic


class CloudEngine:
    """Claude with the user's own key. Sends the transcript text to Anthropic."""

    name = "cloud"
    model_id = CLOUD_MODEL
    budget = CLOUD_BUDGET_TOKENS

    def __init__(self, client=None, sdk=None, key=None):
        self.client, self.sdk, self.key = client, sdk, key
        self.served_by = None
        self.note = None

    def check(self):
        if self.client is None:
            self.key = self.key or get_key()
            if not self.key:
                raise NamingError("no Anthropic key is stored: add one with "
                                  "`naming key`, or choose another engine")
            self.sdk = self.sdk or import_sdk()

    def open(self, progress):
        self.check()
        if self.client is None:
            # An explicit base URL: ANTHROPIC_BASE_URL in the environment must
            # never send the key and the transcript anywhere else.
            self.client = self.sdk.Anthropic(api_key=self.key, base_url=CLOUD_BASE_URL,
                                             max_retries=3, timeout=900.0)
        progress(0.02, "connecting to Claude")

    def count(self, text):
        # Romanian and names cost more tokens per character than English;
        # 2.5 characters a token keeps the estimate on the safe side.
        return int(len(text) / 2.5) + 1

    def _request(self, prompt, fallbacks):
        options = dict(
            model=CLOUD_MODEL, max_tokens=CLOUD_MAX_OUTPUT,
            thinking={"type": "adaptive"},
            output_config={"effort": "high",
                           "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": prompt}])
        if fallbacks:
            options.update(betas=[CLOUD_FALLBACK_BETA], fallbacks="default")
        return self.client.beta.messages.stream(**options)

    def generate(self, prompt, progress):
        sdk = self.sdk
        progress(0.05, "sent to Claude")
        try:
            try:
                message = self._stream(prompt, progress, fallbacks=True)
            except sdk.BadRequestError as error:
                # An account or SDK that does not take server-side fallbacks:
                # ask again without them rather than fail the naming.
                if "fallback" not in str(error).lower():
                    raise
                self.note = "server-side fallbacks were not accepted"
                message = self._stream(prompt, progress, fallbacks=False)
        except sdk.AuthenticationError:
            raise NamingFatal("Anthropic rejected the stored key: replace it with `naming key`")
        except sdk.PermissionDeniedError:
            raise NamingFatal("this Anthropic key may not use Claude Opus 5.5")
        except sdk.RateLimitError:
            raise NamingFatal("Anthropic's rate limit was reached; try again in a minute")
        except sdk.BadRequestError as error:
            raise NamingError(f"Anthropic refused the request: {getattr(error, 'message', error)}")
        except sdk.APIStatusError as error:
            raise NamingFatal(f"Anthropic returned an error ({error.status_code}); try again later")
        except sdk.APIConnectionError:
            raise NamingFatal("Anthropic could not be reached; check the connection")
        self.served_by = getattr(message, "model", None) or CLOUD_MODEL
        if message.stop_reason == "refusal":
            details = getattr(message, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise NamingError("Claude declined to name the speakers"
                              + (f" ({category})" if category else ""))
        if message.stop_reason == "max_tokens":
            raise NamingError("Claude's answer was cut off before it finished")
        text = "".join(getattr(b, "text", "") for b in message.content
                       if getattr(b, "type", None) == "text")
        if not text.strip():
            raise NamingError("Claude gave no answer")
        return text

    def _stream(self, prompt, progress, fallbacks):
        written = 0
        with self._request(prompt, fallbacks) as stream:
            for event in stream:
                if getattr(event, "type", None) == "content_block_delta":
                    delta = getattr(event, "delta", None)
                    written += len(getattr(delta, "text", "") or "")
                    progress(0.1 + 0.85 * min(1.0, written / 6000), "Claude is answering")
            return stream.get_final_message()

    def close(self):
        self.client = None


def engine_for(name, model_path=None):
    if name == "local":
        return LocalEngine(model_path)
    if name == "cloud":
        return CloudEngine()
    return None


# ----------------------------------------------------------------- naming

def name_speakers(agenda, turns, engine, progress=lambda f, m="": None):
    """Name the labels in `turns` from `agenda` with `engine` (or None for off).

    Returns `{"engine", "model", "named", "unnamed", "speakers", "rejected",
    "excerpt", "error", "note"}`. A failure never raises: the speakers keep
    their labels and `error` says why.
    """
    transcript = Transcript(turns, parse_agenda(agenda) if (agenda or "").strip() else None)
    result = {"engine": engine.name if engine else "off",
              "model": None, "excerpt": False, "error": None, "note": None,
              "rejected": []}
    found = {"structure": None}

    def finish(accepted):
        result["speakers"] = speakers(transcript, accepted)
        result["named"] = sum(1 for s in result["speakers"] if s["name"])
        result["unnamed"] = sum(1 for s in result["speakers"] if not s["name"])
        if engine is not None and (agenda or "").strip() and not result["named"] \
                and not result["note"]:
            structure = found["structure"]
            result["note"] = ("No panel introduction found in this recording"
                              if structure is not None and structure.panels() and not structure.intros
                              else "Names could not be proven from the transcript")
        return result

    if engine is None:
        return finish([])
    if not (agenda or "").strip():
        result["note"] = "no agenda: speakers keep their labels"
        return finish([])
    people = parse_agenda(agenda)
    result["model"] = engine.model_id
    import programme
    structure, entries = None, []
    try:
        structure = programme.Structure(transcript, agenda)
        found["structure"] = structure
    except Exception as error:          # the programme is a help, never a failure
        result["note"] = f"the programme could not be worked out: {type(error).__name__}: {error}"
    try:
        raw = None
        try:
            # The prompt is measured first (a local engine reads only its
            # tokenizer for that); the model is loaded only for a prompt
            # that will be sent.
            prepare = getattr(engine, "prepare", None)
            if prepare is not None:
                prepare(progress)
            prompt = build_global_prompt(agenda, transcript, structure,
                                         engine.budget, engine.count)
            if prompt is None:
                result["note"] = ("the recording is too long for the naming model; names "
                                  "come from the programme and the transcript alone")
            else:
                engine.open(progress)
                result["excerpt"] = True
                raw = engine.generate(prompt, progress)
        finally:
            engine.close()
        if raw is not None:
            entries = parse_answer(raw)
    except NamingError as error:
        result["error"] = str(error)
    except Exception as error:          # never lose a finished transcript to naming
        result["error"] = f"speaker naming failed: {type(error).__name__}: {error}"
    if getattr(engine, "served_by", None):
        result["model"] = engine.served_by
    if getattr(engine, "note", None):
        result["note"] = engine.note
    # The programme's own draft is checked alongside the model's answer, so
    # what the structure proves is not lost when the model leaves it out.
    try:
        proposals = entries + (structure.entries() if structure else [])
        accepted, rejected = validate(proposals, transcript, people, agenda, structure)
    except Exception as error:          # never lose a finished transcript to naming
        result["error"] = f"speaker naming failed: {type(error).__name__}: {error}"
        return finish([])
    result["rejected"] = rejected
    progress(1.0, f"{len(accepted)} names proven")
    return finish(accepted)
