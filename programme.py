"""The event's programme, read from the agenda and found in the transcript.

What a person naming speakers by hand uses, besides who says whose name:

- the running order: segments (opening, keynote, panels) in sequence, each
  with its people, and who moderates which panel;
- the moderator's introduction at the start of a panel, naming the
  panellists, after which they speak in turn;
- the whole picture at once: a voice that is one person is not another;
- one microphone used by different people in different segments (successive
  moderators, say), named per segment.

This module turns that into a draft: for a voice and a segment, a person,
with the reason and the words that support it. A wrong name is worse than
none, so it assigns only what is unambiguous and has a textual cue in that
segment (the person named there, by name, organisation or title); anything
else stays unnamed. A panellist's place in the introduction is never enough
on its own, since panellists do not always answer in the order they were
introduced: the order counts only when the panellists' own turns (a
hand-off, thanks or self-introduction) confirm it at one place at least and
contradict it nowhere, every place has its voice, and nobody introduced is
said to be absent. A one-person item's voice must be named in its item with
nothing there against it, and a panel's moderator named at their own turn
or announced just before the panel: a substitute speaks in the same place
("Ana Popa is ill today, so ..."). A name heard only approximately counts
only from two separate moments. A name in the introduction that is not on
the agenda (a substitute) takes a place but no name, and a panellist the
introduction does not name clearly is placed only as the one left by a
confirmed order, never by guess. The naming model sees the draft and may
confirm or correct it, and naming.validate accepts a name only with textual
evidence or this structural support.

Nothing here is specific to one event. The time constants describe how
events run (an introduction takes minutes, not an hour; a break is minutes
of silence) and are not fitted to any recording.
"""

import re

import naming as N

INTRO_SECONDS = 300.0        # a panel introduction fits in five minutes of one voice
SUBSTANTIAL_TURN = 20.0      # a turn this long is someone speaking, not an interjection
FOLLOW_SECONDS = 900.0       # the first panellists speak within 15 minutes of their introduction
NEW_VOICE_SECONDS = 1800.0   # a voice is new when it has not spoken at length for 30 minutes
RUN_SILENCE = 120.0          # two minutes of silence ends a run of speech (a break)
CUE_MARGIN = 120.0           # a hand-off just before a segment still belongs to it
VOTE_SEPARATION = 60.0       # textual votes this close together are one moment
FULL_NAME_RATIO = 0.75       # letters of a whole name heard against the agenda's
SOUND_RATIO = 0.8            # consonant outline of a misheard name in an introduction
NAME_SLACK = 15.0            # an off-agenda name just after the last one introduced
# Capitalised words that start sentences in introductions and are not names.
STARTERS = {"our", "let", "today", "thank", "thanks", "now", "next", "then", "also",
            "but", "so", "we", "it", "this", "that", "these", "good", "hello", "ladies",
            "gentlemen", "dear", "as", "my", "his", "her", "their", "its", "there", "here",
            "what", "who", "how", "why", "when", "where", "well", "yes", "no", "okay", "ok",
            "please", "first", "second", "third", "last", "finally", "joining", "together",
            "bun", "buna", "va", "multumesc", "acum", "astazi", "azi", "dragi", "doamnelor",
            "domnilor", "alaturi", "noi", "el", "ea", "ei", "sa", "iata", "prin", "sunt",
            "mai", "apoi", "deci", "asadar", "domnule", "doamna", "stimati", "stimate"}
BULLETS = "-\u2022*\u00b7>\u2013\u2014"
_BULLET = re.compile(r"^\s*[" + re.escape(BULLETS) + r"]+\s*")
_TIME = re.compile(r"\b\d{1,2}[:.]\d{2}\b(?:\s*[-\u2013\u2014]\s*\d{1,2}[:.]\d{2}\b)?")
ROLE_WORDS = {"moderator", "moderatoare", "moderated", "moderation", "moderatorul",
              "moderatoarea", "panelist", "panelists", "panellist", "panellists",
              "speakers", "vorbitori", "invitati", "invitatii"}
# Titles written before a name, and how they are said.
SPOKEN_TITLES = {
    "amb": {"ambassador", "ambasador", "ambasadorul", "ambasadoarea", "ambasadorului"},
    "ambassador": {"ambassador", "ambasador", "ambasadorul", "ambasadoarea", "ambasadorului"},
    "prof": {"professor", "profesor", "profesorul", "profesoara", "profesorului"},
    "dr": {"doctor", "doctorul", "doctora"},
    "gen": {"general", "generalul"},
    "sen": {"senator", "senatorul"},
    "rev": {"reverend"},
}


# ------------------------------------------------------------------ agenda

def _is_moderator_line(text):
    return "moderat" in N.fold(text)


def parse_programme(text):
    """Segments in running order: `[{"title", "titled", "people": [...]}]`.

    People are `{"name", "key", "role", "line"}`. A line without a person
    starts a segment (its title). A line that begins with a time always
    starts a new item ("09:15 Ana Popa"), bulleted or not. Otherwise a person
    line that is indented or bulleted, or whose text before the name is only
    a role ("Moderator: ..."), belongs to the segment above; any other person
    line starts its own item ("Keynote: Ana Popa"). A line mentioning
    moderating makes the person after that word the moderator. A bare name
    with no title and no time is a list entry, not a running-order item.
    """
    segments, current = [], None
    for raw in (text or "").splitlines():
        if not raw.strip():
            continue
        bulleted = raw[:1] in " \t" or bool(_BULLET.match(raw))
        body = _BULLET.sub("", raw).strip()
        timed = bool(re.match(r"^\s*\d{1,2}[:.]\d{2}\b", body))
        people = N.parse_agenda(body)
        if not people:
            if not bulleted or timed:
                current = {"title": body, "people": [], "titled": True}
                segments.append(current)
            continue
        first = body.find(people[0]["name"])
        before = body[:first] if first > 0 else ""
        lead = N.fold_tokens(_TIME.sub(" ", before))
        role_only = all(w in ROLE_WORDS for w in lead)
        if current is None or timed or not (bulleted or role_only):
            title = before.strip(" :-,(")
            current = {"title": title or body, "people": [],
                       "titled": bool(N.fold_tokens(_TIME.sub(" ", title))) or timed}
            segments.append(current)
        folded = N.fold(body)
        moderator_at = folded.find("moderat") if _is_moderator_line(body) else -1
        positions = [folded.find(N.fold(p["name"])) for p in people]
        moderator = None
        if moderator_at >= 0:
            after = [k for k, pos in enumerate(positions) if pos > moderator_at]
            moderator = after[0] if after else len(people) - 1
        for k, person in enumerate(people):
            if any(p["key"] == person["key"] for p in current["people"]):
                continue
            current["people"].append({"name": person["name"], "key": person["key"],
                                      "role": "moderator" if k == moderator else "speaker",
                                      "line": body})
    return [s for s in segments if s["people"]]


# Consonants a recogniser confuses, written as one: voiced and voiceless pairs.
VOICING = str.maketrans("bdgvzcq", "ptkfskk")


def _outline(letters):
    """Consonants in order, doubled letters once, a voiced consonant as its
    voiceless pair ("Ban" as "Pan"): what survives mishearing."""
    out = []
    for ch in letters.translate(VOICING):
        if ch in "aeiouy" or (out and out[-1] == ch):
            continue
        out.append(ch)
    return "".join(out)


# -------------------------------------------------------------- transcript

class Structure:
    """The programme found in a transcript, and the draft it supports."""

    def __init__(self, transcript, agenda):
        self.t = transcript
        self.people = N.parse_agenda(agenda)
        self.ids, _ = N.identities(self.people)
        self.segments = parse_programme(agenda)
        self.key_index = {" ".join(ident["core"]): k for k, ident in enumerate(self.ids)}
        self.turns = transcript.turns
        self.agenda_words = set(N.fold_tokens(agenda))
        self.titles = self._titles()
        self.mentions = self._mentions()
        self.votes = self._votes()
        self.draft = []
        self.notes = []
        self.spans = {}
        self.intros = {}
        if self.segments and self.turns:
            self._analyse()

    def panels(self):
        """How many items of the running order are panels: titled (a heading
        or a time) with two or more speakers. A bare list of names is not a
        running order, so it holds no panel whose introduction could be missing."""
        return sum(1 for segment in self.segments if segment.get("titled")
                   and len(self._members(segment, "speaker")) >= 2)

    # --- who is named where

    def _titles(self):
        """Spoken forms of a title written before a person's name, when no one
        else on the agenda has that title ("Amb." said as "ambassador")."""
        found = {}
        for segment in self.segments:
            for p in segment["people"]:
                k = self._person_index(p)
                at = p["line"].find(p["name"])
                before = N.fold_tokens(p["line"][:at]) if at > 0 else []
                for token in before[-2:]:
                    if token in SPOKEN_TITLES and k is not None:
                        found.setdefault(token, set()).add(k)
        titles = {}
        for token, owners in found.items():
            if len(owners) == 1:
                titles.setdefault(next(iter(owners)), set()).update(SPOKEN_TITLES[token])
        return titles

    def _mentions(self):
        """`[(word index, {person indices})]`, not in passing, in time order.

        A person is recognised by a name word (naming._named_at: a word
        others on the agenda share only with the whole name), an
        organisation word only they have, a title only they have, or a whole
        name: two or three consecutive words whose letters together are close
        to the person's whole name and start with the same letter. Mentions
        heard only approximately (a misheard surname, an organisation, a
        whole name close in letters) are kept in `self.approximate` as
        (word index, person).
        """
        t = self.t
        whole = [(k, "".join(ident["core"])) for k, ident in enumerate(self.ids)
                 if len(ident["core"]) >= 2]
        found = {}
        self.approximate = set()
        for wi in range(len(t.words)):
            people = N._named_at(t, wi, self.ids)
            self.approximate |= {(wi, k) for k in people if not N._exact_at(t, wi, self.ids[k])}
            tokens = N.fold_tokens(t.words[wi][2])
            for k, spoken in self.titles.items():
                if any(token in spoken for token in tokens):
                    people = set(people) | {k}
                    self.approximate.discard((wi, k))
            if people:
                found.setdefault(wi, set()).update(people)
            ti = t.words[wi][3]
            for size in (2, 3):
                last = wi + size - 1
                if last >= len(t.words) or t.words[last][3] != ti:
                    break
                letters = "".join(N.fold(t.words[k][2]).replace(" ", "") for k in range(wi, last + 1))
                if len(letters) < 6:
                    continue
                heard = [N.fold(t.words[k][2]).replace(" ", "") for k in range(wi, last + 1)]
                for k, target in whole:
                    if letters[0] != target[0] or abs(len(letters) - len(target)) > 0.3 * len(target):
                        continue
                    if any(N._gendered(h, c) for h, c in zip(heard, self.ids[k]["core"])):
                        continue          # "Daniel Marin" is not "Daniela Marin", in any order
                    if N._similar(letters, target) >= FULL_NAME_RATIO:
                        if k not in found.get(wi, set()):
                            self.approximate.add((wi, k))
                        found.setdefault(wi, set()).add(k)
        return [(wi, people) for wi, people in sorted(found.items())
                if not N._passing(t, wi)]

    def _cued(self, person, lo, hi):
        """True when the person is named (not in passing) in their stretch, or
        just before it (a hand-off) or just after it (thanks). A name heard
        only approximately needs two separate mentions."""
        approximate = []
        for wi, people in self.mentions:
            if person in people and lo - CUE_MARGIN <= self.t.words[wi][0] <= hi + CUE_MARGIN:
                if (wi, person) not in self.approximate:
                    return True
                approximate.append({"time": self.t.words[wi][0]})
        return N._independent(approximate)

    def _votes(self):
        """Textual votes per label: hand-offs, thanks and self-introductions."""
        votes = {}
        for label in self.t.labels():
            for c in N.label_candidates(self.t, label, self.ids):
                k = next((i for i, ident in enumerate(self.ids) if ident["name"] == c["name"]), None)
                if k is not None:
                    votes.setdefault(label, {}).setdefault(k, []).append(c)
        return votes

    @staticmethod
    def _moments(found):
        """Votes counted once per moment: different voices, or a minute apart."""
        kept = []
        for c in sorted(found, key=lambda c: c["time"]):
            if any(k["by"] == c["by"] and abs(k["time"] - c["time"]) < VOTE_SEPARATION for k in kept):
                continue
            kept.append(c)
        return kept

    def textual(self, label, lo=None, hi=None):
        """The person two or more separate moments name for this voice, or None.

        With `lo` and `hi`, only votes from that stretch count: one voice can
        be two people at different times.
        """
        mine = {}
        for k, found in self.votes.get(label, {}).items():
            kept = self._moments([c for c in found
                                  if (lo is None or c["time"] >= lo - CUE_MARGIN)
                                  and (hi is None or c["time"] <= hi + CUE_MARGIN)])
            if kept and all(c.get("fuzzy") for c in kept) and not N._independent(kept):
                continue                 # heard only approximately, at one moment
            if kept:
                mine[k] = kept
        if not mine:
            return None
        ranked = sorted(mine.items(), key=lambda kv: -len(kv[1]))
        if len(ranked[0][1]) < 2:
            return None              # one hand-off can be misheard; two agree
        if len(ranked) > 1 and len(ranked[1][1]) >= len(ranked[0][1]):
            return None
        return ranked[0][0]

    # --- the analysis

    def _speech(self, label, lo=0.0, hi=float("inf")):
        return sum(max(0.0, e - s) for s, e, _, ti in self.t.words
                   if self.turns[ti]["label"] == label and lo <= s < hi)

    def _first_substantial(self, label, after=0.0, before=float("inf")):
        for turn in self.turns:
            if turn["label"] == label and after <= turn["start"] < before \
                    and turn["end"] - turn["start"] >= SUBSTANTIAL_TURN:
                return turn["start"]
        return None

    def _is_new(self, label, at):
        """No turn of this voice at length in the half hour before `at`."""
        return self._first_substantial(label, at - NEW_VOICE_SECONDS, at - 1.0) is None

    def _run_end(self, turn_index):
        """End of a voice's run of speech: its own turns, across short interjections."""
        label = self.turns[turn_index]["label"]
        k, end = turn_index, self.turns[turn_index]["end"]
        while k + 1 < len(self.turns):
            nxt = self.turns[k + 1]
            if nxt["start"] - self.turns[k]["end"] >= RUN_SILENCE:
                break
            if nxt["label"] == label:
                end = nxt["end"]
            elif nxt["end"] - nxt["start"] >= SUBSTANTIAL_TURN:
                break
            k += 1
        return end

    def _run_start(self, turn_index):
        """Start of the voice's run of speech that holds this turn."""
        label = self.turns[turn_index]["label"]
        first = turn_index
        while first > 0 and \
                self.turns[first]["start"] - self.turns[first - 1]["end"] < RUN_SILENCE and \
                (self.turns[first - 1]["label"] == label or
                 self.turns[first - 1]["end"] - self.turns[first - 1]["start"] < SUBSTANTIAL_TURN):
            first -= 1
        while self.turns[first]["label"] != label:
            first += 1
        return self.turns[first]["start"]

    def _new_voices(self, introducer, end):
        """Voices that start speaking at length within FOLLOW_SECONDS after
        `end` and had not done so in the half hour before."""
        count = 0
        for label in self.t.labels():
            if label != introducer and \
                    self._first_substantial(label, end - 1.0, end + FOLLOW_SECONDS) is not None \
                    and self._is_new(label, end):
                count += 1
        return count

    def _person_index(self, person):
        return self.key_index.get(person["key"])

    def _members(self, segment, role=None):
        out = []
        for p in segment["people"]:
            k = self._person_index(p)
            if k is not None and (role is None or (p["role"] == "moderator") == (role == "moderator")):
                out.append(k)
        return out

    def _intro(self, segment, after):
        """The introduction of a panel, starting after `after`, or None.

        A voice that, within five minutes and one run of its own speech,
        names at least two of the panel's members, hands over soon after the
        last of them, and is followed by at least as many new voices. Names
        it says later, while moderating, are hand-offs, not the introduction.
        A voice the words identify as someone other than the panel's
        moderator cannot be its introducer.
        """
        t = self.t
        members = set(self._members(segment, "speaker"))
        moderators = set(self._members(segment, "moderator"))
        if len(members) < 2:
            return None
        by_label = {}
        for wi, people in self.mentions:
            if t.words[wi][0] > after:
                by_label.setdefault(self.turns[t.words[wi][3]]["label"], []).append((wi, people))
        best = None
        for label, events in by_label.items():
            for a, (wi, _) in enumerate(events):
                start = t.words[wi][0]
                said = self.textual(label, start - NEW_VOICE_SECONDS, start + NEW_VOICE_SECONDS)
                if moderators and said is not None and said not in moderators:
                    continue
                run_end = self._run_end(t.words[wi][3])
                window = [(w, p) for w, p in events[a:] if t.words[w][0] - start <= INTRO_SECONDS
                          and t.words[w][0] <= run_end]
                named = set().union(*(p for _, p in window)) & members
                if len(named) < 2:
                    continue
                last_word = window[-1][0]
                if self._run_end(t.words[last_word][3]) - t.words[last_word][0] > INTRO_SECONDS:
                    continue
                end = self.turns[t.words[last_word][3]]["end"]
                fresh = self._new_voices(label, end)
                everyone = set().union(*(p for _, p in window))
                score = (min(len(named), fresh), len(named), len(everyone), -start)
                if score[0] >= 2 and (best is None or score > best[0]):
                    best = (score, label, window)
        if best is None:
            return None
        _, label, window = best
        order, seen = [], set()
        for w, people in window:
            for k in sorted(people):
                if k not in seen:
                    seen.add(k)
                    order.append((k, w))
        first_word, last_word = window[0][0], window[-1][0]
        return {"label": label, "order": order,
                "start": self._run_start(t.words[first_word][3]),
                "first_name": t.words[first_word][0],
                "last_name": t.words[last_word][0],
                "end": self._run_end(t.words[last_word][3])}

    def _sound_slots(self, missing, info):
        """Misheard names in the introduction that sound like a missing member.

        Returns `{person: word index}` for a missing panellist whose name's
        consonant outline matches two or three consecutive unrecognised words
        of the introducer, and only one such place. A name heard clearly is
        not misheard: words that name anyone, or that mention someone in
        passing ("who replaces Peter O'Neill today"), are never a place.
        """
        t = self.t
        lo, hi = info["start"], info["end"]
        known = {w for _, w in info["order"]}
        found = {}
        for person in missing:
            target = _outline("".join(self.ids[person]["core"]))
            if len(target) < 4:
                continue
            places = []
            for wi in range(len(t.words)):
                if not lo <= t.words[wi][0] <= hi or self.turns[t.words[wi][3]]["label"] != info["label"]:
                    continue
                if wi in known or N._passing(t, wi) or N._people_at(t, wi, self.ids):
                    continue
                for size in (2, 3):
                    last = wi + size - 1
                    if last >= len(t.words) or t.words[last][3] != t.words[wi][3]:
                        break
                    letters = "".join(N.fold(t.words[k][2]).replace(" ", "") for k in range(wi, last + 1))
                    heard = _outline(letters)
                    if heard[:1] == target[:1] and N._similar(heard, target) >= SOUND_RATIO:
                        places.append(wi)
                        break
            if len(places) == 1:
                found[person] = places[0]
        return found

    def _unknown_names(self, info, known, first=None):
        """Names the introducer says that are nowhere in the agenda (a
        substitute, a guest added late): the word index where each starts.

        Two or more capitalised words in a row, none of them a word of the
        agenda (a name, an organisation, a title), a common agenda word or a
        word that starts sentences, said in the listing: from NAME_SLACK
        before the first panellist named (`first`, in seconds; remarks
        before the listing name places, not guests) to NAME_SLACK after the
        last. Each takes a place in the introduction's order, so the
        panellists after it are not shifted onto the wrong voices. `known`
        are word indices already placed (misheard names).
        """
        t = self.t
        lo, hi = info["first_name"], info["last_name"] + NAME_SLACK
        if first is not None:
            lo = max(lo, first - NAME_SLACK)
        found, run = [], []

        def close():
            if len(run) >= 2 and not any(token in self.agenda_words
                                         for wi in run for token in N.fold_tokens(t.words[wi][2])):
                found.append(run[0])

        for wi, (start, _, text, ti) in enumerate(t.words):
            if start < lo:
                continue
            if start > hi:
                break
            if self.turns[ti]["label"] != info["label"]:
                close()                   # another voice between: not one name
                run = []
                continue
            word = text.strip(".,;:!?\"'“”„«»()[]")
            folded = N.fold(word)
            name_like = (wi not in known and len(folded) > 1 and " " not in folded
                         and N._is_name_word(word) and folded not in N.NOT_NAMES
                         and folded not in N.HONORIFICS and folded not in ROLE_WORDS
                         and folded not in STARTERS)
            if name_like:
                run.append(wi)
            else:
                close()
                run = []
            if name_like and text.rstrip()[-1:] in ".,;:!?":
                close()                   # punctuation ends a name
                run = []
        close()
        return found

    def _own_cue(self, label, person, first, listing=(1.0, 0.0), own_listing=False):
        """Evidence that the voice is `person` from its own turn, or None.

        A hand-off, thanks or self-introduction naming `person` around the
        voice's first substantial turn after the introduction, and naming
        nobody else there. Names inside the introduction's listing (from
        `listing[0]` to `listing[1]` seconds) are the listing, not a hand-off;
        with `own_listing`, a self-introduction there still counts (a
        moderator who says their own name while listing the panel). A name
        heard only approximately needs two separate moments.
        """
        turn = next((x for x in self.turns if x["label"] == label and x["start"] == first), None)
        if turn is None:
            return None
        lo, hi = first - N.ADJACENT_SECONDS, turn["end"] + N.ADJACENT_SECONDS
        return self._cue_between(label, person, lo, hi, listing, own_listing)

    def _cue_between(self, label, person, lo, hi, listing=(1.0, 0.0), own_listing=False):
        """The vote naming `person` for this voice between `lo` and `hi`
        seconds, when no vote there names anyone else; else None."""
        named, quotes = set(), []
        for k, found in self.votes.get(label, {}).items():
            for c in found:
                at = c.get("at", c["time"])
                if not lo <= at <= hi:
                    continue
                if listing[0] <= at <= listing[1] and not (
                        own_listing and c["kind"] == "self-introduction"):
                    continue
                named.add(k)
                if k == person:
                    quotes.append(c)
        if named != {person}:
            return None
        if all(c.get("fuzzy") for c in quotes) and not N._independent(quotes):
            return None                   # heard only approximately, at one moment
        first = min(quotes, key=lambda c: c["time"])
        return {"time": round(first["time"], 2), "quote": first["quote"]}

    def _analyse(self):
        t = self.t
        end_of_event = self.turns[-1]["end"]
        assigned = {}                     # (label, segment index) -> (person, kind, evidence)
        voice_of = {}                     # person -> label, as assigned so far

        def claim(label, index, person, kind, evidence):
            assigned[(label, index)] = (person, kind, evidence)
            voice_of.setdefault(person, label)

        # 1. Introductions, one per panel, in the agenda's order and later and
        #    later in the recording.
        intros, after = {}, -1.0
        for index, segment in enumerate(self.segments):
            if len(self._members(segment, "speaker")) < 2:
                continue
            info = self._intro(segment, after)
            if info is not None:
                intros[index] = info
                after = info["end"]
        anchors = sorted((info["start"], index) for index, info in intros.items())
        if [i for _, i in anchors] != sorted(intros):
            self.notes.append("the panels' introductions are not in the agenda's order")
            anchors, intros = [], {}
        self.intros = intros
        spans = {}
        for k, (start, index) in enumerate(anchors):
            spans[index] = [start, anchors[k + 1][0] if k + 1 < len(anchors) else end_of_event]

        # 2. Titled one-person items between panels, in running order: the
        #    voices that speak at length there for the first time, one each,
        #    and the person named in that stretch.
        boundaries = [0.0] + [start for start, _ in anchors] + [end_of_event]
        anchored = [index for _, index in anchors]
        groups, run = [], []
        for index in range(len(self.segments)):
            if index in anchored:
                groups.append(run)
                run = []
            else:
                run.append(index)
        groups.append(run)
        for g, run in enumerate(groups):
            singles = [i for i in run if len(self.segments[i]["people"]) == 1
                       and self.segments[i].get("titled")]
            if not singles or len(singles) != len(run):
                continue
            lo, hi = boundaries[g], boundaries[g + 1]
            firsts = sorted((self._first_substantial(label, lo, hi), label)
                            for label in t.labels()
                            if self._first_substantial(label, lo, hi) is not None
                            and self._first_substantial(label, 0.0, lo) is None)
            if len(firsts) != len(singles):
                self.notes.append(f"{len(singles)} one-person items but {len(firsts)} new voices "
                                  f"between {N.hms(lo)} and {N.hms(hi)}")
                continue
            for k, index in enumerate(singles):
                start, label = firsts[k]
                begin = lo if k == 0 else start
                stop = firsts[k + 1][0] if k + 1 < len(firsts) else hi
                spans[index] = [begin, stop]
                person = self._person_index(self.segments[index]["people"][0])
                if person is None:
                    continue
                if not self._cued(person, begin, stop):
                    self.notes.append(f"{self.ids[person]['name']}: not named in their item")
                    continue
                # Named there is not enough when the words say otherwise: "Ana
                # Popa is ill today, so Mihai Popescu will speak" names Ana in
                # her item. Named at the voice's own turn (a hand-off, thanks
                # or self-introduction) is the best evidence; named in the
                # item, with nothing there against it, is enough.
                cue = self._own_cue(label, person, start)
                kind = "running order, and named at their turn"
                if cue is None:
                    against = self._item_against(label, person, begin, stop, start)
                    if against:
                        self.notes.append(f"{self.ids[person]['name']}: named in their item, "
                                          f"but {against}")
                        continue
                    cue = self._mention_in(person, begin, stop)
                    kind = "running order, and named in their item"
                claim(label, index, person, kind, [self._quote_at_turn(label, start), cue])

        # 3. Panels: the introduction's order paired with the new voices, a
        #    voice named only when its own turn names that person as well.
        for index in anchored:
            info, segment = intros[index], self.segments[index]
            lo, hi = spans[index]
            members = self._members(segment, "speaker")
            moderators = self._members(segment, "moderator")
            slots = []
            for k, w in info["order"]:
                if k in moderators:
                    continue
                # A panellist; or someone from elsewhere in the programme whose
                # voice is known and does speak on this panel. Anyone else the
                # introducer names (a host thanked, a previous speaker) takes no slot.
                joins = (k in voice_of and voice_of[k] != info["label"] and
                         self._first_substantial(voice_of[k], info["end"] - 1.0, hi) is not None)
                if k in members or joins:
                    slots.append((k, w))
            missing = [m for m in members if m not in [k for k, _ in slots]]
            sounds = self._sound_slots(missing, info)
            for person, w in sounds.items():
                slots.append((person, w))
            known = {w for _, w in info["order"]} | {w + d for w in sounds.values() for d in range(3)}
            unknown = self._unknown_names(info, known,
                                          min([t.words[w][0] for _, w in slots], default=None))
            if unknown:
                self.notes.append(f"{segment['title']}: {len(unknown)} name(s) in the "
                                  f"introduction are not on the agenda")
            slots += [(None, w) for w in unknown]      # a place, but no name
            slots.sort(key=lambda item: t.words[item[1]][0])
            missing = [m for m in missing if m not in sounds]
            # The listing ends with the last name of a place's first mention:
            # a name said again after it ("let's start with Radu") is a
            # hand-off to the first voice, not the listing.
            listing = (info["first_name"], max(
                [t.words[min(w + 2, len(t.words) - 1) if k in sounds else N._name_span(t, w)[1]][0]
                 for k, w in slots] or [info["last_name"]]))
            speakers = sorted(
                (first, label) for label in t.labels() if label != info["label"]
                for first in [self._first_substantial(label, info["end"] - 1.0, hi)]
                if first is not None and (self._is_new(label, info["start"]) or
                                          any(voice_of.get(k) == label for k, _ in slots)))
            following = groups[anchored.index(index) + 1]
            if following:
                # Other items come before the next panel: the panel ends with
                # its panellists' last turn, so its names never cover a voice
                # there (the next speaker at the moderator's microphone).
                voices = {label for _, label in speakers[:len(slots)]}
                hi = max([turn["end"] for turn in self.turns if turn["label"] in voices
                          and lo <= turn["start"] < hi] + [info["end"]])
                spans[index][1] = hi
                for other in following:
                    if other in spans:
                        spans[other][0] = max(spans[other][0], hi)
            placed = self._verified_order(slots, missing, speakers, info, (lo, hi),
                                          voice_of, listing)
            if placed is None:
                self.notes.append(f"{segment['title']}: the introduction's order is not "
                                  f"confirmed by the panellists' own turns")
            else:
                where = {k: w for k, w in slots if k is not None}
                for person, (start, label), kind, cue in placed:
                    if person is None:
                        continue
                    if person in sounds:
                        kind = kind.replace("in this order", "in this order (name misheard)")
                    quote = (self._quote_at(where[person]) if person in where
                             else self._quote_at_turn(label, start))
                    claim(label, index, person, kind, [quote, cue])
            # The introducer is the moderator only if it moderates: it speaks
            # again between the panellists' turns. And only if words name
            # the moderator: its own (a self-introduction, or a hand-off or
            # thanks around its turns), or another voice announcing the
            # panel's moderator just before, by a name that is the
            # moderator's or sounds like it, in a panel whose order the
            # panellists' turns confirm. A substitute moderates in the same
            # place ("I'm Mihai Stan, replacing Elena Dobre").
            if len(moderators) == 1 and speakers:
                between = [turn for turn in self.turns if turn["label"] == info["label"]
                           and speakers[0][0] < turn["start"] < hi]
                cue = self._cue_between(info["label"], moderators[0],
                                        info["start"] - N.ADJACENT_SECONDS, hi,
                                        (info["first_name"], info["last_name"]), own_listing=True)
                kind = "introduces this panel, moderates it and is named at their turn"
                if cue is None and placed is not None and not self._moderator_against(
                        info, moderators[0], hi, [person for person, _, _, _ in placed]):
                    cue = self._announced(info, moderators[0])
                    kind = "introduces this panel, moderates it and is announced as its moderator"
                if between and cue is None:
                    self.notes.append(f"{self.ids[moderators[0]]['name']}: introduces and "
                                      f"moderates the panel, but is not named by their own turns")
                elif between:
                    claim(info["label"], index, moderators[0], kind,
                          [self._quote_at(info["order"][0][1]), cue])

        # 4. Elimination: one person and one voice left in a segment, and the
        #    person named in it.
        for index, segment in enumerate(self.segments):
            if index not in spans:
                continue
            lo, hi = spans[index]
            taken_people = {p for (label, i), (p, _, _) in assigned.items() if i == index}
            taken_labels = {label for (label, i) in assigned if i == index}
            left = [p for p in self._members(segment) if p not in taken_people]
            voices = [label for label in t.labels() if label not in taken_labels
                      and self._first_substantial(label, lo, hi) is not None
                      and self._speech(label, lo, hi) >= 3 * SUBSTANTIAL_TURN
                      and not any(l2 == label and i != index and self._overlaps(spans.get(i), lo, hi)
                                  for (l2, i) in assigned)]
            if len(left) == 1 and len(voices) == 1 and self._cued(left[0], lo, hi):
                first = self._first_substantial(voices[0], lo, hi)
                evidence = [self._quote_at_turn(voices[0], first)]
                # The one voice left may be a substitute: it must be named at
                # its own turn, not only in the segment or its introduction.
                info = intros.get(index)
                cue = self._own_cue(voices[0], left[0], first,
                                    (info["first_name"], info["last_name"]) if info else (1.0, 0.0))
                if cue is None:
                    continue
                evidence.append(cue)
                claim(voices[0], index, left[0], "the one person and voice left in this "
                      "segment, and named at their turn", evidence)

        # 5. What the words say overrules the structure: drop contradictions.
        for (label, index), (person, kind, evidence) in list(assigned.items()):
            lo, hi = spans.get(index, (None, None))
            said = self.textual(label, lo, hi)
            if said is not None and said != person:
                self.notes.append(f"dropped {label} as {self.ids[person]['name']} ({kind}): "
                                  f"the words name {self.ids[said]['name']}")
                del assigned[(label, index)]

        # 6. One person never holds two voices in the same segment.
        seen = {}
        for (label, index), (person, _, _) in assigned.items():
            seen.setdefault((person, index), []).append(label)
        for (person, index), labels in seen.items():
            if len(labels) > 1:
                for label in labels:
                    assigned.pop((label, index), None)

        self.spans = spans
        # A structural name holds for its segment only.
        for (label, index), (person, kind, evidence) in assigned.items():
            lo, hi = spans[index]
            self.draft.append({"label": label, "name": self.ids[person]["name"],
                               "segment": self.segments[index]["title"],
                               "start": lo, "end": hi, "kind": kind,
                               "evidence": [e for e in evidence if e]})

    @staticmethod
    def _overlaps(span, lo, hi):
        return bool(span) and span[0] < hi and lo < span[1]

    def _verified_order(self, slots, missing, speakers, info, span, voice_of, listing):
        """The introduction's order, checked against the panellists' own
        cues: `[(person, (first turn, label), kind, evidence)]`, or None.

        Panellists usually answer in the order they were introduced, but not
        always ("let's start with Radu"), so the order is taken only when the
        cues prove it: at least one voice is named as the person in its
        place at its own turns (a hand-off, thanks or self-introduction, not
        the listing itself) or is already known as them, and no voice is
        named as anyone else. A place is a recognised panellist (by name or
        by sound) or a name not on the agenda (None: it takes a voice but
        gives no name). Every place must be filled by a voice that speaks
        after the introduction. A panellist said to be absent or replaced
        voids the order. A panellist the introduction does not name clearly
        is placed only as the one left: one more voice than places answers,
        that voice answers more than once (a panellist, not a question from
        the floor), and exactly one place for them fits every voice's cues.
        Two or more such panellists: None.
        """
        lo, hi = span
        order = [k for k, _ in slots]
        if any(k is not None and self._absent_in(k, info["start"] - CUE_MARGIN, hi) for k in order):
            return None
        if len(speakers) < len(order):
            return None                   # someone introduced does not speak: do not guess
        hypotheses = [(order, None)]
        if missing and len(speakers) > len(order):
            left = [m for m in missing if not self._absent_in(m, info["start"] - CUE_MARGIN, hi)]
            if len(speakers) != len(order) + 1 or len(left) != 1:
                return None               # unrecognised panellists among more voices
            hypotheses = [(order[:p] + left + order[p:], p) for p in range(len(order) + 1)]
        cues = {label: self._voice_cues(label, lo, hi + CUE_MARGIN, listing) for _, label in speakers}
        fitting = []
        for hypothesis, inserted in hypotheses:
            pairs = list(zip(hypothesis, speakers))
            if any(any(k != person for k in cues[label]) or
                   (person is not None and voice_of.get(person, label) != label)
                   for person, (_, label) in pairs):
                continue                  # a voice named as someone else
            confirmed = [self._confirmation(cues[label], person, voice_of, label, start)
                         for person, (start, label) in pairs]
            fitting.append((pairs, inserted, confirmed))
        if len(fitting) != 1:
            return None
        pairs, inserted, confirmed = fitting[0]
        proof = next((c for c in confirmed if c), None)
        if proof is None:
            return None                   # nothing confirms the order
        if inserted is not None and self._answers(pairs[inserted][1][1], lo, hi) < 2:
            return None
        placed = []
        for i, (person, voice) in enumerate(pairs):
            if confirmed[i]:
                kind, evidence = "introduced in this order, and named at their turn", confirmed[i]
            elif i == inserted:
                kind, evidence = ("the one panellist left by the introduction's order, which "
                                  "other panellists' turns confirm"), proof
            else:
                kind, evidence = ("introduced in this order, which other panellists' turns "
                                  "confirm"), proof
            placed.append((person, voice, kind, evidence))
        return placed

    def _voice_cues(self, label, lo, hi, listing):
        """`{person: [votes]}` naming this voice between `lo` and `hi`
        seconds, the introduction's listing (`listing`) left out."""
        found = {}
        for k, votes in self.votes.get(label, {}).items():
            for c in votes:
                at = c.get("at", c["time"])
                if lo <= at <= hi and not listing[0] <= at <= listing[1]:
                    found.setdefault(k, []).append(c)
        return found

    def _confirmation(self, cues, person, voice_of, label, start):
        """Evidence that the voice is `person`: a vote naming them, exact or
        from two separate moments, or the voice already named as them."""
        quotes = cues.get(person) or []
        if quotes and (not all(c.get("fuzzy") for c in quotes) or N._independent(quotes)):
            first = min(quotes, key=lambda c: c["time"])
            return {"time": round(first["time"], 2), "quote": first["quote"]}
        if person is not None and voice_of.get(person) == label:
            return self._quote_at_turn(label, start)
        return None

    def _answers(self, label, lo, hi):
        """How many times the voice speaks at length in this stretch, each
        after another voice: how many questions it answers."""
        count, last = 0, None
        for turn in self.turns:
            if not lo <= turn["start"] < hi:
                continue
            if turn["label"] != label:
                if turn["end"] - turn["start"] >= N.MIN_TURN_SECONDS:
                    last = turn["label"]
            elif turn["end"] - turn["start"] >= SUBSTANTIAL_TURN and last != label:
                count += 1
                last = label
        return count

    def _absent_in(self, person, lo, hi):
        """True when the person is said to be absent, replaced or spoken for
        between `lo` and `hi` seconds ("Ana Popa could not join us")."""
        return any(lo <= self.t.words[wi][0] <= hi and person in N._people_at(self.t, wi, self.ids)
                   and N._absent(self.t, wi) for wi in range(len(self.t.words)))

    def _mention_in(self, person, lo, hi):
        """The first word naming the person (not in passing) in this stretch, as evidence."""
        for wi, people in self.mentions:
            if person in people and lo - CUE_MARGIN <= self.t.words[wi][0] <= hi + CUE_MARGIN:
                return self._quote_at(wi)
        return None

    def _item_against(self, label, person, lo, hi, first):
        """What says a one-person item's voice is not its person, or None:
        the person said to be absent or replaced, a hand-off or thanks for
        the voice naming someone else, or a name not on the agenda said after
        the person's, before the voice speaks ("Ana Popa sends her regards,
        so Mihai Popescu speaks now")."""
        if self._absent_in(person, lo - CUE_MARGIN, hi + CUE_MARGIN):
            return "said to be absent or replaced"
        if any(k != person and lo <= c.get("at", c["time"]) <= hi
               for k, votes in self.votes.get(label, {}).items() for c in votes):
            return "the voice is named as someone else"
        turn = next((x for x in self.turns if x["label"] == label and x["start"] == first), None)
        begins = self.t.turn_words().get(turn["index"], (None,))[0] if turn else None
        for wi, people in self.mentions:
            if person in people and lo - CUE_MARGIN <= self.t.words[wi][0] < first and \
                    begins is not None and N._unknown_name_between(self.t, wi, begins, self.ids):
                return "a name not on the agenda follows it"
        return None

    def _moderator_against(self, info, person, hi, panellists):
        """True when the words say the introducer is not the moderator: the
        moderator said to be absent or replaced, the introducer introducing
        itself as someone else (on the agenda or not), or a hand-off or
        thanks naming its voice as someone not on this panel's voices."""
        label = info["label"]
        if self._absent_in(person, info["start"] - CUE_MARGIN, hi):
            return True
        for k, votes in self.votes.get(label, {}).items():
            for c in votes:
                if k != person and info["start"] - N.ADJACENT_SECONDS <= c.get("at", c["time"]) <= hi \
                        and (c["kind"] == "self-introduction" or k not in panellists):
                    return True
        t = self.t
        for wi, (start, _, _, ti) in enumerate(t.words):
            if info["start"] <= start <= hi and self.turns[ti]["label"] == label:
                run = self._name_run(wi)
                if len(run) >= 2 and not any(N._named_at(t, k, self.ids) for k in run) \
                        and self._after_self_cue(wi):
                    return True           # "I'm Mihai Stan": not on the agenda
        return False

    def _after_self_cue(self, wi):
        """True when a self-introduction cue ("I am", "my name is") comes
        right before this word, in the same turn."""
        t = self.t
        before, k = [], wi - 1
        while k >= 0 and t.words[k][3] == t.words[wi][3] and len(before) < 4:
            before = N.fold_tokens(t.words[k][2]) + before
            k -= 1
        return any(len(before) >= len(cue) and tuple(before[-len(cue):]) == cue
                   for cue in N.SELF_CUES)

    def _name_word(self, wi):
        word = self.t.words[wi][2].strip(".,;:!?\"'“”„«»()[]")
        folded = N.fold(word)
        return (len(folded) > 1 and " " not in folded and N._is_name_word(word)
                and folded not in N.NOT_NAMES and folded not in N.HONORIFICS
                and folded not in ROLE_WORDS and folded not in STARTERS)

    def _name_run(self, wi):
        """The capitalised name-like words from `wi` on, in its turn and
        sentence: `[word index]`, empty when `wi` is not one."""
        t, run = self.t, []
        k = wi
        while k < len(t.words) and t.words[k][3] == t.words[wi][3] and self._name_word(k):
            run.append(k)
            if t.words[k][2].rstrip()[-1:] in ".,;:!?":
                break
            k += 1
        return run

    def _announced(self, info, person):
        """Another voice announcing the panel's moderator in the two minutes
        before the introduction ("Ana Popa will be our moderator"), as
        evidence, or None.

        The sentence must have a moderating word and name the moderator: by
        name, or by a name that sounds like theirs (its consonant outline
        close to the whole name's, as for a misheard name in an
        introduction). Any other name in it, on the agenda or not ("our
        moderator today is Mihai Stan"), and it is no announcement of them.
        A name is two or more capitalised words, or one after a title ("Mr. Popa").
        """
        t = self.t
        target = _outline("".join(self.ids[person]["core"]))
        found = None
        for wi, (start, _, text, ti) in enumerate(t.words):
            if not info["start"] - CUE_MARGIN <= start < info["start"]:
                continue
            if self.turns[ti]["label"] == info["label"] or "moderat" not in N.fold(text):
                continue
            first, last = wi, wi
            while first > 0 and t.words[first - 1][3] == ti and \
                    t.words[first - 1][2].rstrip()[-1:] not in ".?!":
                first -= 1
            while last + 1 < len(t.words) and t.words[last + 1][3] == ti and \
                    t.words[last][2].rstrip()[-1:] not in ".?!":
                last += 1
            k = first
            while k <= last:
                run = self._name_run(k)
                if not run:
                    k += 1
                    continue
                k = run[-1] + 1
                titled = run[0] > first and N.fold(t.words[run[0] - 1][2]) in N.HONORIFICS
                people = set().union(*(N._named_at(t, w, self.ids) for w in run))
                if people:
                    if people != {person}:
                        return None       # someone else on the agenda
                    found = found or run[0]
                    continue
                if len(run) < 2 and not titled:
                    continue              # one capitalised word: not a name
                heard = _outline("".join(N.fold(t.words[w][2]).replace(" ", "") for w in run))
                if heard[:1] != target[:1] or N._similar(heard, target) < SOUND_RATIO:
                    return None           # a name that is not theirs
                found = found or run[0]
        return self._quote_at(found) if found is not None else None

    def _quote_at(self, wi):
        if wi is None:
            return None
        time_, quote = N._snippet(self.t, wi)
        return {"time": round(time_, 2), "quote": quote}

    def _quote_at_turn(self, label, start):
        if start is None:
            return None
        for wi, (s, _, _, ti) in enumerate(self.t.words):
            if self.turns[ti]["label"] == label and s >= start - 0.01:
                return self._quote_at(wi)
        return None

    # --- for the validator

    def supports(self, label, name, turn_indices):
        """The draft entry backing `label` as `name` over all these turns, or None."""
        turn_indices = list(turn_indices)
        folded = N.fold(name)
        for entry in self.draft:
            if entry["label"] != label or N.fold(entry["name"]) != folded:
                continue
            inside = [ti for ti in turn_indices
                      if entry["start"] <= (self.turns[ti]["start"] + self.turns[ti]["end"]) / 2
                      <= entry["end"]]
            if turn_indices and len(inside) == len(turn_indices):
                return entry
        return None

    def entries(self):
        """The draft as naming answer entries, for validation with the model's.

        Also, for each voice, the person that two or more separate moments
        (hand-offs, thanks or self-introductions) agree on: proposed with
        those quotes, which the validator checks one by one.
        """
        out = []
        for label in self.t.labels():
            person = self.textual(label)
            if person is None:
                continue
            quotes = self._moments(self.votes[label][person])[:3]
            out.append({"label": label, "name": self.ids[person]["name"], "start": None, "end": None,
                        "evidence": [{"time": round(c["time"], 2), "quote": c["quote"]} for c in quotes],
                        "source": "words"})
        for e in self.draft:
            out.append({"label": e["label"], "name": e["name"], "start": e["start"],
                        "end": e["end"], "source": "programme",
                        "evidence": [{"time": x["time"], "quote": x["quote"]} for x in e["evidence"]]})
        return out

    def render_draft(self):
        rows = [f"- {e['label']} is {e['name']} in {e['segment']} "
                f"({N.hms(e['start'])} to {N.hms(e['end'])}): {e['kind']}"
                for e in sorted(self.draft, key=lambda e: e["start"])]
        return "\n".join(rows) or "(nothing could be worked out from the programme)"

    def render(self):
        """The programme as found, for the naming prompt."""
        rows = []
        for index, segment in enumerate(self.segments):
            span = self.spans.get(index)
            where = f" ({N.hms(span[0])} to {N.hms(span[1])})" if span else " (not found)"
            people = ", ".join(f"{p['name']}{' (moderator)' if p['role'] == 'moderator' else ''}"
                               for p in segment["people"])
            rows.append(f"{index + 1}. {segment['title']}{where}: {people}")
        return "\n".join(rows) or "(no programme found)"
