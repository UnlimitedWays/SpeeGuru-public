"""Who said what in a call: the voices of each track, and which one is you.

A call used to be labelled by track: the microphone was Me, the Mac's sound
was Other. A recording made in a room put everyone there under Me, and a
group call put every remote person under one Other. Here each track is split
into voices, a voice that sounds like the user is Me wherever it speaks, and
everyone else is Other, or Other 1, Other 2... by first appearance.

Splitting reuses the event diarisation unchanged: transcribe_local's chunker
and TitaNet embeddings, diarise_event's silence split, eigengap estimate and
mass and merge rules. Three things are added around it:

- Units. Parakeet gives each sentence its words, so a voice is assigned per
  word and a reply inside one sentence keeps its own speaker. Apple gives
  sentences only; each is then cut into pieces no longer than a chunk and
  labelled as a whole, by the voice holding most of it.
- Long tracks. TitaNet reads the track a block at a time (three hours of
  16 kHz audio is 0.7 GB as floats), and spectral clustering, which grows
  with the cube of the chunk count, sees at most MAX_CLUSTER_CHUNKS chunks
  spread evenly over the track; every chunk then goes to its nearest voice.
- One voice. diarise_event's estimate is never below two, so a lecture or a
  call where one person spoke came back as two voices. Its relative merge
  test is applied again to the clusters as finally assigned. For clusters a
  and b with centroids ca and cb (unit means of their members' embeddings),
  the members of a are on average ca.cb as similar to cb as to ca: the test
  is the cosine of the two centroids, the same seen from either side. Its
  docstring measured two turns of one person at a median 0.90 of their own
  cohesion (10th percentile 0.76) and two different people at a median 0.29
  (98th percentile 0.61), so MERGE_RATIO 0.75 joins about nine in ten
  same-person pairs and almost no different people. Halves of one voice that
  the forced split created merge, and the track is one voice. A fragment
  that still stands apart, under FRAGMENT_SHARE of the track's speech and
  at least FRAGMENT_MATCH to the track's main voice, is that voice too (see
  FRAGMENT_MATCH).

The same cosine decides whether a voice is the user's (PROFILE_MATCH), and
only microphone voices are compared: the user is never on the Mac's sound.

The voice profile is learned only from remote calls: two tracks, the Mac's
sound carrying real speech. A microphone-only recording may be a lecture,
and the lecturer must never become Me, so those, and
recordings whose Mac sound was silent, are never learned from. Inside a
qualifying call only microphone audio while the Mac's sound is quiet is used,
so far-side bleed through the speakers is not learned either. A profile needs
at least two calls whose candidates agree, and corrects itself when several
recent calls agree with each other and not with it. The profile holds
embeddings and call ids only, never words or names, and stays on this Mac
(PROFILE, mode 0600), locked while it is read and written.
"""

import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path

import numpy as np

import diarise_event as de
import transcribe_local as tl

PROFILE = Path.home() / "Library" / "Application Support" / "SpeeGuru" / "voice-profile.json"
RECORDINGS = Path.home() / "Documents" / "SpeeGuru Recordings"
SPLIT_NAME = ".speeguru-speakers.json"
SPLIT_VERSION = 1
PROFILE_VERSION = 1

BLOCK_SECONDS = 1200.0      # audio TitaNet reads at a time: 77 MB of 16 kHz floats
MAX_CLUSTER_CHUNKS = 3000   # about 3.7 hours of chunks; past that, an even sample
# A microphone voice is the user's when its centroid's cosine with the
# profile reaches this. With TitaNet, strangers score far below it, and the
# user's own voice stays above it even when noisy chunks dilute it.
PROFILE_MATCH = 0.60
# Calls that may overturn the profile must agree among themselves this
# closely: diarise_event's merge ratio, same person 10th percentile 0.76.
REFORM_AGREE = 0.75
REFORM_MIN_CALLS = 3        # recent calls that must agree to re-form the profile
RECENT_ENTRIES = 10         # learning events counted as recent
# A voice holding under FRAGMENT_SHARE of a track's speech joins the track's
# main voice when their centroids reach FRAGMENT_MATCH. A small cluster has
# few chunks, so its centroid is noisier and sits lower against its own
# speaker than the 0.76 10th percentile measured on whole turns, which is why
# consolidate's 0.75 leaves such fragments apart. Different people in one
# recording measure a median 0.29 and a 98th percentile of 0.61, so 0.60
# keeps a question from someone else apart in all but about one case in
# fifty, and only voices this small are ever considered.
FRAGMENT_SHARE = 0.10
FRAGMENT_MATCH = 0.60
# A microphone voice with at least this share of its speech inside the far
# side's speech is the far side heard through the speakers, not a person in
# the room.
GHOST_SHARE = 0.70
# Recognised far-side speech that makes a call remote enough to learn from:
# a minute of sentences. The transcriber rarely writes a minute of sentences
# for music or notification sounds.
MIN_SYSTEM_SPEECH = 60.0
# Without words (the bootstrap reads levels only), music and noise count as
# activity too, so twice that.
MIN_SYSTEM_ACTIVITY = 120.0
QUIET_MARGIN = 0.5          # seconds kept clear of far-side speech on each side
# The candidate must have half a minute of its own speech, beyond the 20 s
# diarise_event needs to call something a speaker, and hold most of the
# microphone's speech, so a person sitting beside the user is not learned.
MIN_CANDIDATE_SECONDS = 30.0
DOMINANT_SHARE = 0.6
MAX_PROFILE_CALLS = 20
BOOTSTRAP_CALLS = 6         # recordings whose audio one bootstrap reads
BOOTSTRAP_EXAMINE = 200     # manifests one bootstrap looks at
BOOTSTRAP_SCAN_SECONDS = 1800.0   # of each recording, for levels
BOOTSTRAP_SPEECH = 300.0    # of the user's candidate speech per recording
MAX_SCANNED = 1000
FRAME = 0.1                 # seconds per level frame
ACTIVE_DB = 15.0            # above a track's own floor is activity
ACTIVE_MIN_DB = -60.0       # and never below this, so dither is not speech
DIGITAL_SILENCE_DB = -119.0   # frame_levels gives -120 for nothing but zeros
LABEL_LIMIT = 60
SAMPLE_LIMIT = 120
NUMBERED_NOTE = ("Speakers are numbered: SpeeGuru learns your voice from calls that "
                 "record the Mac's sound, and then marks you as Me.")


class ModelMissing(Exception):
    """TitaNet is not on this Mac."""


def _unit(v):
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def _cos(a, b):
    if a is None or b is None:
        return -1.0
    return float(_unit(a) @ _unit(b))


# ------------------------------------------------------------------ the model

def locate_model(voice):
    """TitaNet where events.embedding_model finds it, or None.

    Found the same way as for events: bundled, beside the app, or the
    developer copy. Never downloaded here: a call is transcribed without
    asking, and fetching 100 MB is not something to do unasked. Without the
    model the call keeps its Me and Other by track.
    """
    import events

    def refuse(url, target, progress):
        raise ModelMissing()

    try:
        return Path(events.embedding_model(voice, fetch=refuse))
    except (ModelMissing, OSError):
        return None


def embed_audio(audio, sr, chunks, model):
    """TitaNet embeddings of chunks of audio in memory: (X, kept chunks)."""
    # embed_chunks reads the module global at call time, as the event pipeline
    # relies on; the protected file is not changed.
    tl.EMB_MODEL = Path(model)
    X, keep = tl.embed_chunks(audio, sr, chunks)
    return np.asarray(X, dtype=float), keep


def _counted(chunks, tell):
    """The same chunks, calling tell(number done) as each one is taken."""
    for done, chunk in enumerate(chunks):
        with contextlib.suppress(Exception):
            tell(done)
        yield chunk


def embed_file(wav, chunks, model, progress=None):
    """Embeddings of chunks of a 16 kHz mono file, one block in memory at a time.

    `progress` is called with the share of chunks embedded, 0 to 1. A block is
    20 minutes of audio, so it is counted chunk by chunk, as the embedder
    takes them, not block by block.
    """
    import soundfile as sf
    vectors, kept = [], []
    with sf.SoundFile(str(wav)) as audio:
        sr = audio.samplerate
        i = 0
        while i < len(chunks):
            begin = chunks[i]["start"]
            j = i + 1
            while j < len(chunks) and chunks[j]["end"] - begin <= BLOCK_SECONDS:
                j += 1
            block = chunks[i:j]
            first = int(begin * sr)
            last = int(math.ceil(max(c["end"] for c in block) * sr)) + 1
            audio.seek(min(first, audio.frames))
            data = audio.read(max(0, last - first), dtype="float32", always_2d=True)
            local = [{"start": c["start"] - first / sr, "end": c["end"] - first / sr}
                     for c in block]
            origin = {id(l): c for l, c in zip(local, block)}
            if len(data):
                taken = local if progress is None else _counted(
                    local, lambda done, first=i: progress((first + done) / len(chunks)))
                X, keep = embed_audio(data[:, 0], sr, taken, model)
                for vector, chunk in zip(X, keep):
                    vectors.append(vector)
                    kept.append(origin[id(chunk)])
            i = j
    return np.array(vectors, dtype=float), kept


@contextlib.contextmanager
def track_embedder(voice, path, model, progress=None):
    """embed(chunks) -> (X, kept) for one track, converted once to 16 kHz mono."""
    with tempfile.TemporaryDirectory(prefix="speeguru-voices-") as folder:
        wav = Path(folder) / "track.wav"
        voice.to_wav(Path(path), wav)
        yield lambda chunks: embed_file(wav, chunks, model, progress=progress)


# ------------------------------------------------------- splitting one track

def track_units(segments):
    """The pieces of one track that voices are assigned to, in time order.

    A segment's words when it has them; otherwise the sentence cut into
    pieces no longer than transcribe_local.CHUNK_MAX, so the chunker never
    sees one span longer than a chunk.
    """
    units = []
    for index, segment in enumerate(segments):
        words = segment.get("words") or []
        if words:
            for word in words:
                units.append({"start": word["start"], "end": word["end"],
                              "text": word["text"], "segment": index, "word": True})
            continue
        start, end = segment["start"], segment["end"]
        pieces = max(1, int(math.ceil((end - start) / tl.CHUNK_MAX)))
        step = (end - start) / pieces
        for p in range(pieces):
            units.append({"start": start + p * step, "end": start + (p + 1) * step,
                          "text": "", "segment": index, "word": False})
    units.sort(key=lambda u: (u["start"], u["end"]))
    return units


def first_appearance(labels):
    """Labels renumbered 0, 1, 2... in the order they first occur."""
    labels = np.asarray(labels, dtype=int)
    order = {c: i for i, c in enumerate(dict.fromkeys(labels.tolist()))}
    return np.array([order[c] for c in labels.tolist()], dtype=int)


def cluster_voices(X, durations):
    """Voice per chunk, numbered by first appearance; one voice gives all zeros.

    A track with less than twice diarise_event's MIN_SPEAKER_SECONDS of
    chunks cannot hold two speakers by its own rule, so it is one voice.
    """
    X = np.asarray(X, dtype=float)
    durations = np.asarray(durations, dtype=float)
    n = len(X)
    if n < 2 or float(durations.sum()) < 2 * de.MIN_SPEAKER_SECONDS:
        return np.zeros(n, dtype=int)
    if n > MAX_CLUSTER_CHUNKS:
        pick = np.unique(np.linspace(0, n - 1, MAX_CLUSTER_CHUNKS).round().astype(int))
        # Each sampled chunk stands for n / len(pick) real ones, so speech
        # masses, and the reach derived from them, stay in real seconds.
        sub, k = de.cluster(X[pick], durations=durations[pick] * (n / len(pick)))
        centres = np.array([_unit(X[pick[sub == c]].mean(0)) for c in range(k)])
        labels = np.argmax(X @ centres.T, axis=1)
    else:
        labels, _ = de.cluster(X, durations=durations)
    groups = [np.where(labels == c)[0] for c in np.unique(labels)]
    # The merge test once more, on the clusters as assigned: see the module
    # docstring. Raw embeddings stand in for the smoothed ones when a voice
    # with too little speech is folded into its nearest neighbour.
    groups = de.consolidate(X, X, groups, durations)
    groups = absorb_fragments(X, groups, durations)
    final = np.zeros(n, dtype=int)
    for j, group in enumerate(groups):
        final[np.asarray(group, dtype=int)] = j
    return first_appearance(final)


def absorb_fragments(X, groups, durations):
    """Fold small clusters that sound like the track's main voice into it.

    A cluster with under FRAGMENT_SHARE of the speech whose centroid is at
    least FRAGMENT_MATCH to the main voice's is a piece of that voice; see
    FRAGMENT_MATCH for why a different person stays apart.
    """
    groups = [np.asarray(g, dtype=int) for g in groups]
    total = float(np.sum(durations))
    while len(groups) > 1 and total > 0:
        masses = [float(np.sum(durations[g])) for g in groups]
        main = int(np.argmax(masses))
        centre = _unit(X[groups[main]].mean(0))
        best = None
        for j, g in enumerate(groups):
            if j == main or masses[j] >= FRAGMENT_SHARE * total:
                continue
            score = float(_unit(X[g].mean(0)) @ centre)
            if score >= FRAGMENT_MATCH and (best is None or score > best[0]):
                best = (score, j)
        if best is None:
            break
        j = best[1]
        groups[main] = np.concatenate([groups[main], groups[j]])
        groups.pop(j)
    return groups


def label_units(units, spans):
    """The voice of the chunk each unit falls in, or of the nearest chunk.

    transcribe_local.label_words does the same by scanning every chunk for
    every word, which is minutes on a multi-hour track; chunks are in time
    order and do not overlap, so a binary search finds the same chunk.
    """
    if not spans:
        return [0] * len(units)
    spans = sorted(spans)
    starts = np.array([s for s, _, _ in spans])
    ends = np.array([e for _, e, _ in spans])
    voices = [v for _, _, v in spans]
    labels = []
    for unit in units:
        mid = (unit["start"] + unit["end"]) / 2
        i = int(np.searchsorted(starts, mid, side="right")) - 1
        if i >= 0 and mid <= ends[i]:
            labels.append(voices[i])
            continue
        before = mid - ends[i] if i >= 0 else math.inf
        after = starts[i + 1] - mid if i + 1 < len(spans) else math.inf
        labels.append(voices[i] if before <= after else voices[i + 1])
    return labels


def split_units(units, embed):
    """Split one track: a voice per unit and per chunk, and each voice's centroid.

    Returns {"unit_labels", "chunks", "X", "chunk_labels", "centroids"}.
    Without a single embeddable chunk the track is one voice with no
    centroid, which no profile can match.
    """
    chunks = de.chunk_words(units, tl.chunk_words) if units else []
    X, keep = embed(chunks) if chunks else (np.zeros((0, 0)), [])
    X = np.asarray(X, dtype=float)
    if not len(keep):
        return {"unit_labels": [0] * len(units), "chunks": [], "X": X,
                "chunk_labels": np.zeros(0, dtype=int), "centroids": [None]}
    durations = np.array([c["end"] - c["start"] for c in keep])
    labels = cluster_voices(X, durations)
    # A sub-second flip inside one voice's run is the embedding wobbling.
    labels = first_appearance(tl.smooth_runs(labels, keep))
    spans = [(c["start"], c["end"], int(l)) for c, l in zip(keep, labels)]
    unit_labels = label_units(units, spans)
    if any(u["word"] for u in units):
        # Speaker changes move to the nearest real pause.
        unit_labels = [int(l) for l in tl.snap_boundaries(units, unit_labels)]
    k = int(labels.max()) + 1
    centroids = [_unit(X[labels == c].mean(0)) for c in range(k)]
    return {"unit_labels": unit_labels, "chunks": keep, "X": X,
            "chunk_labels": labels, "centroids": centroids}


# -------------------------------------------------------------- the profile

def call_id(folder):
    """A call's id in the profile: a hash of its folder's name, never a name."""
    return hashlib.sha256(Path(folder).name.encode("utf-8", "surrogateescape")).hexdigest()[:16]


def _empty_profile():
    return {"version": PROFILE_VERSION, "centroid": None, "calls": [],
            "candidates": [], "rejected": [], "scanned": [], "seq": 0}


def _valid_entry(entry):
    return (isinstance(entry, dict) and isinstance(entry.get("id"), str)
            and isinstance(entry.get("centroid"), list) and entry["centroid"]
            and all(isinstance(x, (int, float)) and math.isfinite(x) for x in entry["centroid"])
            and isinstance(entry.get("seconds"), (int, float)))


@contextlib.contextmanager
def profile_lock(path=None):
    """Hold the profile for one read, learn and write, so two transcriptions
    finishing together cannot overwrite each other's learning."""
    path = Path(path or PROFILE)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path.with_name(f".{path.name}.lock"),
                 os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def load_profile(path=None):
    """The voice profile, or an empty one when there is none or it is unreadable."""
    path = Path(path or PROFILE)
    try:
        if path.is_symlink():
            return _empty_profile()
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return _empty_profile()
    if not isinstance(data, dict) or data.get("version") != PROFILE_VERSION:
        return _empty_profile()
    profile = _empty_profile()
    for key in ("calls", "candidates", "rejected"):
        profile[key] = [e for e in data.get(key) or [] if _valid_entry(e)]
    profile["scanned"] = [s for s in data.get("scanned") or [] if isinstance(s, str)]
    seq = data.get("seq")
    profile["seq"] = seq if isinstance(seq, int) and seq >= 0 else 0
    if profile["calls"]:
        profile["centroid"] = _profile_centroid(profile["calls"])
    return profile


def save_profile(profile, path=None):
    """Write the profile readable by this user only, replaced in one step."""
    path = Path(path or PROFILE)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    stored = {"version": PROFILE_VERSION,
              "centroid": profile.get("centroid"),
              "calls": profile.get("calls") or [],
              "candidates": profile.get("candidates") or [],
              "rejected": profile.get("rejected") or [],
              "scanned": (profile.get("scanned") or [])[-MAX_SCANNED:],
              "seq": int(profile.get("seq") or 0)}
    fd, tmp = tempfile.mkstemp(prefix=".voice-profile-", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(stored, stream)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def profile_status(path=None):
    """What the app's menu shows: whether a voice is known, from how many calls."""
    with profile_lock(path):
        profile = load_profile(path)
    return {"known": profile["centroid"] is not None, "calls": len(profile["calls"])}


def reset_profile(path=None, root=None):
    """Forget the learned voice, keeping only which recordings were scanned.

    Every embedding, call, candidate and rejected call goes. The scanned ids
    stay, and every recording already in the folder joins them (those made
    after the profile formed were never scanned), so the bootstrap never
    reads a recording from before the reset: the voice is relearned only
    from calls transcribed afterwards, and cannot rebuild itself from the
    same old recordings that taught it before.
    """
    path = Path(path or PROFILE)
    root = Path(root or RECORDINGS)
    with profile_lock(path):
        scanned = load_profile(path)["scanned"]
        try:
            # Oldest first, so trimming to MAX_SCANNED keeps the newest.
            present = sorted(f.name for f in root.iterdir()
                             if f.is_dir() and not f.is_symlink())
        except OSError:
            present = []
        known = set(scanned)
        for name in present:
            cid = call_id(name)
            if cid not in known:
                known.add(cid)
                scanned.append(cid)
        if scanned:
            kept = _empty_profile()
            kept["scanned"] = scanned
            save_profile(kept, path)
        else:
            path.unlink(missing_ok=True)
    return {"reset": True}


def _profile_centroid(entries):
    """Each call counts once, however long it was: one long call cannot outweigh many."""
    return [round(float(x), 6)
            for x in _unit(np.mean([_unit(e["centroid"]) for e in entries], axis=0))]


def _entry(cid, centroid, seconds):
    return {"id": cid, "centroid": [round(float(x), 6) for x in _unit(centroid)],
            "seconds": round(float(seconds), 1)}


def matches_profile(centroid, profile):
    return (profile.get("centroid") is not None and centroid is not None
            and _cos(centroid, profile["centroid"]) >= PROFILE_MATCH)


def _maximal_groups(entries, threshold=None):
    """Every largest set of entries that all agree with each other (Bron-Kerbosch).

    Agreement is a cosine of at least `threshold` (PROFILE_MATCH when None).
    At most MAX_PROFILE_CALLS entries, so the search is small.
    """
    if not entries:
        return []
    threshold = PROFILE_MATCH if threshold is None else threshold
    C = np.array([_unit(e["centroid"]) for e in entries])
    agree = (C @ C.T) >= threshold
    groups = []

    def expand(chosen, open_, closed):
        if not open_ and not closed:
            groups.append(chosen)
            return
        for v in list(open_):
            expand(chosen + [v], [u for u in open_ if agree[v, u] and u != v],
                   [u for u in closed if agree[v, u] and u != v])
            open_.remove(v)
            closed.append(v)

    expand([], list(range(len(entries))), [])
    size = max((len(g) for g in groups), default=0)
    return [sorted(g) for g in groups if len(g) == size]


def _stamp(profile, entry):
    """The entry numbered in learning order, so recent calls can be told apart."""
    profile["seq"] = int(profile.get("seq") or 0) + 1
    return dict(entry, seq=profile["seq"])


def _recent(profile, entries):
    """Entries among the last RECENT_ENTRIES learned."""
    since = int(profile.get("seq") or 0) - RECENT_ENTRIES
    return [e for e in entries if int(e.get("seq") or 0) > since]


def form_profile(profile):
    """Turn the candidates into a profile once they clearly agree. True when formed.

    The largest group of calls whose candidates all agree is kept, so one odd
    call cannot poison it. It must have two calls or more and be the only
    group of its size: one call alone, however long, never forms a profile.
    """
    pool = profile.get("candidates") or []
    largest = _maximal_groups(pool)
    if not (largest and len(largest[0]) >= 2 and len(largest) == 1):
        return False
    group = [pool[i] for i in largest[0]]
    profile["calls"] = group
    profile["candidates"] = []
    profile["centroid"] = _profile_centroid(group)
    return True


def reform_profile(profile):
    """Replace a profile that recent calls keep contradicting. True when replaced.

    A profile learned from the wrong voice would otherwise reject the user
    for ever. When at least REFORM_MIN_CALLS recent rejected calls agree with
    each other (REFORM_AGREE), form the only largest such group, and
    outnumber the profile's own recent calls, they are the user and become
    the profile.
    """
    recent = _recent(profile, profile.get("rejected") or [])
    largest = _maximal_groups(recent, REFORM_AGREE)
    if not largest or len(largest) != 1 or len(largest[0]) < REFORM_MIN_CALLS:
        return False
    group = [recent[i] for i in largest[0]]
    if len(group) <= len(_recent(profile, profile.get("calls") or [])):
        return False
    ids = {e["id"] for e in group}
    profile["calls"] = group
    profile["rejected"] = [e for e in profile["rejected"] if e["id"] not in ids]
    profile["centroid"] = _profile_centroid(group)
    return True


def learn(profile, candidate):
    """Add one call's candidate: accepted, rejected, reformed, candidate or formed.

    With a profile, a candidate that disagrees with it is rejected and kept
    among the recent rejected calls, which may overturn the profile
    (reform_profile). Without one, candidates wait until form_profile finds
    agreement. The same call learned twice replaces its earlier entry.
    """
    cid = candidate["id"]
    for key in ("calls", "candidates", "rejected"):
        profile[key] = [e for e in profile.get(key) or [] if e["id"] != cid]
    profile["centroid"] = (_profile_centroid(profile["calls"])
                           if profile["calls"] else None)
    candidate = _stamp(profile, candidate)
    if profile["centroid"] is not None:
        if not matches_profile(candidate["centroid"], profile):
            profile["rejected"] = (profile["rejected"] + [candidate])[-MAX_PROFILE_CALLS:]
            return "reformed" if reform_profile(profile) else "rejected"
        profile["calls"] = (profile["calls"] + [candidate])[-MAX_PROFILE_CALLS:]
        profile["centroid"] = _profile_centroid(profile["calls"])
        return "accepted"
    profile["candidates"] = (profile["candidates"] + [candidate])[-MAX_PROFILE_CALLS:]
    return "formed" if form_profile(profile) else "candidate"


def qualifies(manifest):
    """True when a recording may teach the profile, by its manifest.

    A finished two-track call: never microphone-only (often a lecture), never
    one whose Mac sound is marked silent, never one with errors.
    """
    if not isinstance(manifest, dict) or manifest.get("schema") != "speeguru.call-recording/1":
        return False
    if manifest.get("mode") == "microphone":
        return False
    if manifest.get("complete") is not True or manifest.get("errors"):
        return False
    tracks = manifest.get("tracks")
    system = tracks.get("system") if isinstance(tracks, dict) else None
    if not isinstance(system, dict) or system.get("silent") is True:
        return False
    return True


def candidate_from(X, labels, durations, usable, cid):
    """The dominant voice among usable chunks as a profile entry, or None.

    It must have MIN_CANDIDATE_SECONDS and DOMINANT_SHARE of the usable speech.
    """
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels, dtype=int)
    durations = np.asarray(durations, dtype=float)
    usable = np.asarray(usable, dtype=bool)
    if not usable.any():
        return None
    total = float(durations[usable].sum())
    masses = {int(c): float(durations[usable & (labels == c)].sum())
              for c in np.unique(labels[usable])}
    best = max(masses, key=masses.get)
    seconds = masses[best]
    if seconds < MIN_CANDIDATE_SECONDS or seconds < DOMINANT_SHARE * total:
        return None
    members = usable & (labels == best)
    return _entry(cid, X[members].mean(0), seconds)


def _merged(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def clear_of(chunks, intervals, margin=QUIET_MARGIN):
    """For each chunk, True when it is at least `margin` from every interval."""
    merged = _merged((s - margin, e + margin) for s, e in intervals)
    if not merged:
        return np.ones(len(chunks), dtype=bool)
    starts = np.array([s for s, _ in merged])
    ends = np.array([e for _, e in merged])
    clear = []
    for chunk in chunks:
        i = int(np.searchsorted(starts, chunk["end"], side="left")) - 1
        clear.append(not (i >= 0 and ends[i] > chunk["start"]))
    return np.array(clear, dtype=bool)


# ---------------------------------------------------------------- bootstrap

def frame_levels(path, limit=BOOTSTRAP_SCAN_SECONDS, frame=FRAME):
    """Level of each frame in dBFS, channels mixed, over the first `limit` seconds."""
    import soundfile as sf
    levels = []
    with sf.SoundFile(str(path)) as audio:
        size = max(1, int(round(audio.samplerate * frame)))
        wanted = int(limit * audio.samplerate)
        read = 0
        for block in audio.blocks(blocksize=size * 100, dtype="float32", always_2d=True):
            block = block[:max(0, wanted - read)]
            read += len(block)
            mono = block.mean(axis=1)
            whole = len(mono) // size
            if whole:
                rms = np.sqrt(np.mean(mono[:whole * size].reshape(whole, size) ** 2, axis=1))
                levels.append(20 * np.log10(np.maximum(rms, 1e-6)))
            if read >= wanted:
                break
    return np.concatenate(levels) if levels else np.zeros(0)


def active_frames(levels, muted=False):
    """Frames ACTIVE_DB above the track's own floor (its 10th percentile).

    With `muted` the track can hold stretches the user muted, which are exact
    digital silence. They say nothing about the room, so the floor is taken
    from the rest: a long mute would put it at -120 dB, and the noise of a
    quiet room would then count as the user's voice.
    """
    levels = np.asarray(levels, dtype=float)
    heard = levels[levels > DIGITAL_SILENCE_DB] if muted else levels
    if not len(heard):
        return np.zeros(len(levels), dtype=bool)
    floor = float(np.percentile(heard, 10))
    return levels >= max(floor + ACTIVE_DB, ACTIVE_MIN_DB)


def quiet_speech_pieces(mic_levels, system_levels, frame=FRAME):
    """Spans of microphone activity while the Mac's sound is quiet, chunk-sized.

    Returns ([(start, end)], seconds of Mac-sound activity). The Mac's
    activity is widened by QUIET_MARGIN on each side, and each span is cut
    into pieces of transcribe_local's chunk sizes.
    """
    n = min(len(mic_levels), len(system_levels))
    system = active_frames(system_levels[:n])
    activity = float(system.sum()) * frame
    reach = int(round(QUIET_MARGIN / frame))
    near = np.convolve(system.astype(int), np.ones(2 * reach + 1, dtype=int), "same") > 0
    usable = active_frames(mic_levels[:n], muted=True) & ~near
    pieces = []
    i = 0
    while i < n:
        if not usable[i]:
            i += 1
            continue
        j = i
        while j < n and usable[j]:
            j += 1
        start, end = i * frame, j * frame
        while end - start >= tl.CHUNK_MIN:
            stop = min(end, start + tl.CHUNK_MAX)
            if stop - start >= tl.CHUNK_MIN:
                pieces.append((start, stop))
            start = stop
        i = j
    return pieces, activity


def spread(pieces, seconds=BOOTSTRAP_SPEECH):
    """At most `seconds` of pieces, taken evenly across the whole span."""
    total = sum(e - s for s, e in pieces)
    if total <= seconds:
        return list(pieces)
    keep = max(1, int(len(pieces) * seconds / total))
    picks = np.unique(np.linspace(0, len(pieces) - 1, keep).round().astype(int))
    return [pieces[i] for i in picks]


def read_pieces(path, pieces, rate=16000):
    """The pieces of a track as one 16 kHz mono buffer, and their chunks in it."""
    import soundfile as sf
    from scipy.signal import resample_poly
    parts, chunks, at = [], [], 0
    with sf.SoundFile(str(path)) as audio:
        sr = audio.samplerate
        g = math.gcd(rate, sr)
        for start, end in pieces:
            audio.seek(int(start * sr))
            data = audio.read(int((end - start) * sr), dtype="float32", always_2d=True).mean(axis=1)
            if sr != rate:
                data = resample_poly(data, rate // g, sr // g).astype(np.float32)
            if not len(data):
                continue
            parts.append(data)
            chunks.append({"start": at / rate, "end": (at + len(data)) / rate})
            at += len(data)
    return (np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)), chunks


def bootstrap_candidate(voice, folder, model):
    """The user's likely voice in one old recording, from levels alone, or None.

    No transcript is needed: microphone speech while the Mac's sound is quiet,
    from the first BOOTSTRAP_SCAN_SECONDS, at most BOOTSTRAP_SPEECH of it, and
    only when the Mac's sound was active for MIN_SYSTEM_ACTIVITY.
    """
    _, tracks, _ = voice.call_recording(folder)
    paths = dict(tracks)
    if "me" not in paths or "other" not in paths:
        return None
    pieces, activity = quiet_speech_pieces(frame_levels(paths["me"]),
                                           frame_levels(paths["other"]))
    if activity < MIN_SYSTEM_ACTIVITY:
        return None
    pieces = spread(pieces)
    if sum(e - s for s, e in pieces) < MIN_CANDIDATE_SECONDS:
        return None
    audio, chunks = read_pieces(paths["me"], pieces)
    X, keep = embed_audio(audio, 16000, chunks, model)
    if not len(keep):
        return None
    durations = np.array([c["end"] - c["start"] for c in keep])
    labels = cluster_voices(X, durations)
    return candidate_from(X, labels, durations, np.ones(len(keep), dtype=bool),
                          call_id(folder))


def bootstrap(voice, profile, model, exclude=None, root=None):
    """Look for the user's voice in recent remote calls when there is no profile.

    Bounded: at most BOOTSTRAP_CALLS recordings are read, newest first, and
    each recording is examined once; its id is remembered in the profile, so
    the next call carries on with older ones. Returns True when the profile
    changed and should be saved.
    """
    if profile.get("centroid") is not None:
        return False
    root = Path(root or RECORDINGS)
    if not root.is_dir():
        return False
    scanned = set(profile.get("scanned") or [])
    exclude = Path(exclude).resolve() if exclude else None
    folders = sorted((f for f in root.iterdir() if f.is_dir() and not f.is_symlink()),
                     key=lambda f: f.name, reverse=True)
    examined = read = 0
    changed = False
    for folder in folders:
        if read >= BOOTSTRAP_CALLS or examined >= BOOTSTRAP_EXAMINE:
            break
        cid = call_id(folder)
        if cid in scanned or (exclude is not None and folder.resolve() == exclude):
            continue
        try:
            manifest = voice._call_manifest(folder)
        except (OSError, ValueError, RuntimeError):
            continue          # still recording, or not a call: look again next time
        examined += 1
        scanned.add(cid)
        profile.setdefault("scanned", []).append(cid)
        changed = True
        if not qualifies(manifest):
            continue
        read += 1
        try:
            candidate = bootstrap_candidate(voice, folder, model)
        except Exception:
            candidate = None
        if candidate is not None:
            pool = [e for e in profile.get("candidates") or [] if e["id"] != cid]
            profile["candidates"] = (pool + [_stamp(profile, candidate)])[-MAX_PROFILE_CALLS:]
    if changed:
        form_profile(profile)
    return changed


# ------------------------------------------------------------------ a call

def clean_label(name):
    """A name as a transcript label: printable, one line, at most LABEL_LIMIT."""
    text = " ".join("".join(c for c in str(name or "") if c.isprintable()).split())
    return text[:LABEL_LIMIT].strip()


NAME_WORD = re.compile(r"[^\W\d_]+(?:['.][^\W\d_]+)*\.?|[^\W\d_]+(?:-[^\W\d_]+)+")


def _looks_like_name(part):
    """Letters only, one to three words: "Ana Maria", "O'Neill"; never "Q4 review"."""
    words = part.split()
    return 1 <= len(words) <= 3 and all(NAME_WORD.fullmatch(w) for w in words)


def call_names(name):
    """Names from a call named like "Robin & Alma" or "Robin, Alma & Dan", or [].

    Only " & " with a space on each side joins names, and commas separate
    them only then, so "Lecture 5 Q&A", "R&D sync" and "M&A call" name
    nobody. Every part must look like a name, or none is used.
    """
    if not isinstance(name, str) or " & " not in name:
        return []
    parts = [p for chunk in name.split(" & ") for p in chunk.split(", ")]
    names = [clean_label(p) for p in parts]
    if len(names) < 2 or not all(n and _looks_like_name(n) for n in names):
        return []
    return names


def resolve_labels(voices, manifest):
    """Each voice's label: its renamed name, else a name from the call's name, else its default.

    The first name of "Robin & Alma" is Me. The other voice takes the other
    name only when there is exactly one of each; otherwise the others keep
    Other N and are renamed by hand. Renames in the manifest's speaker_names
    always win.
    """
    labels = {v["id"]: v["default"] for v in voices}
    manifest = manifest if isinstance(manifest, dict) else {}
    names = call_names(manifest.get("name"))
    me = [v for v in voices if v.get("is_me")]
    if names and me:
        for v in me:
            labels[v["id"]] = names[0]
        others = [v for v in voices if not v.get("is_me")]
        if len(others) == 1 and len(names) == 2:
            labels[others[0]["id"]] = names[1]
    renamed = manifest.get("speaker_names")
    if isinstance(renamed, dict):
        for voice_id, name in renamed.items():
            name = clean_label(name)
            if voice_id in labels and name:
                labels[voice_id] = name
    return labels


def _inside_share(units, intervals):
    """Share of the units' speech whose middle lies inside the intervals."""
    merged = _merged(intervals)
    total = sum(u["end"] - u["start"] for u in units)
    if not merged or total <= 0:
        return 0.0
    starts = np.array([s for s, _ in merged])
    ends = np.array([e for _, e in merged])
    inside = 0.0
    for u in units:
        mid = (u["start"] + u["end"]) / 2
        i = int(np.searchsorted(starts, mid, side="right")) - 1
        if i >= 0 and mid <= ends[i]:
            inside += u["end"] - u["start"]
    return inside / total


def _call_voices(tracks, me_keys):
    """Clusters of both tracks as the call's voices, in order of first appearance.

    Every cluster recognised as the user is one voice, Me. A microphone
    cluster is the far side heard through the speakers, and joins that
    Mac-sound voice, when it is the same voice (diarise_event's merge test),
    or when at least GHOST_SHARE of its speech lies inside the far side's
    speech: then it joins the Mac-sound voice it sounds most like, instead of
    becoming another Other.
    """
    far = [(s["start"], s["end"]) for s in (tracks.get("other") or {}).get("segments") or []]
    clusters = []
    for role, t in tracks.items():
        for c, centroid in enumerate(t["centroids"]):
            idx = [i for i, l in enumerate(t["unit_labels"]) if l == c]
            if not idx:
                continue
            units = [t["units"][i] for i in idx]
            clusters.append({"key": (role, c), "role": role, "centroid": centroid,
                             "seconds": sum(u["end"] - u["start"] for u in units),
                             "first": min(u["start"] for u in units),
                             "ghost": role == "me" and _inside_share(units, far) >= GHOST_SHARE})
    voices = []
    me = [c for c in clusters if c["key"] in me_keys]
    if me:
        voices.append({"members": me, "is_me": True})
    rest = [c for c in clusters if c["key"] not in me_keys]
    remote = []
    for c in rest:
        if c["role"] == "other":
            remote.append({"members": [c], "is_me": False})
    for c in rest:
        if c["role"] != "me":
            continue
        best, score = None, de.MERGE_RATIO
        for v in remote:
            s = _cos(c["centroid"], v["members"][0]["centroid"])
            if s >= score:
                best, score = v, s
        if best is None and c["ghost"] and remote:
            best = max(remote, key=lambda v: _cos(c["centroid"], v["members"][0]["centroid"]))
        if best is not None:
            best["members"].append(c)
        else:
            voices.append({"members": [c], "is_me": False})
    voices += remote
    for v in voices:
        members = v["members"]
        v["seconds"] = sum(m["seconds"] for m in members)
        v["first"] = min(m["first"] for m in members)
        main = max(members, key=lambda m: m["seconds"])
        v["track"] = "mic" if main["role"] == "me" else "system"
        known = [m for m in members if m["centroid"] is not None]
        v["centroid"] = (_unit(sum(m["seconds"] * np.asarray(m["centroid"]) for m in known))
                         if known else None)
    voices.sort(key=lambda v: v["first"])
    return voices


def read_split(folder):
    """The split kept beside a call's tracks, or None."""
    path = Path(folder) / SPLIT_NAME
    try:
        if path.is_symlink():
            return None
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if (not isinstance(data, dict) or data.get("version") != SPLIT_VERSION
            or not isinstance(data.get("token"), str)
            or not isinstance(data.get("voices"), list)
            or not isinstance(data.get("turns"), list)):
        return None
    for v in data["voices"]:
        if not (isinstance(v, dict) and isinstance(v.get("id"), str)
                and isinstance(v.get("default"), str)):
            return None
    ids = {v["id"] for v in data["voices"]}
    for turn in data["turns"]:
        if not (isinstance(turn, dict) and turn.get("voice") in ids
                and isinstance(turn.get("start"), (int, float))):
            return None
    return data


def _assign_ids(voices, previous):
    """Ids v1, v2... by first appearance, keeping an earlier split's ids.

    A call transcribed again keeps each voice's id when the same voice (the
    merge test) was in the earlier split, so a name given to it still
    belongs to it.
    """
    old = [v for v in (previous or {}).get("voices") or []
           if isinstance(v.get("centroid"), list) and v["centroid"]]
    taken = {}
    pairs = sorted(((_cos(v["centroid"], o["centroid"]), i, o["id"])
                    for i, v in enumerate(voices) if v["centroid"] is not None
                    for o in old), reverse=True)
    used = set()
    for score, i, old_id in pairs:
        if score < de.MERGE_RATIO:
            break
        if i in taken or old_id in used:
            continue
        taken[i] = old_id
        used.add(old_id)
    numbers = [int(m.group(1)) for v in (previous or {}).get("voices") or []
               for m in [re.fullmatch(r"v(\d+)", str(v.get("id")))] if m]
    following = max(numbers, default=0) + 1
    for i, v in enumerate(voices):
        if i in taken:
            v["id"] = taken[i]
        else:
            v["id"] = f"v{following}"
            following += 1


def _defaults(voices, numbered):
    """Me; Other, or Other 1..N by first appearance; Speaker 1..N with no Me known."""
    others = sum(1 for v in voices if not v["is_me"])
    other = 0
    for n, v in enumerate(voices, 1):
        if v["is_me"]:
            v["default"] = "Me"
            continue
        other += 1
        if numbered:
            v["default"] = f"Speaker {n}"
        elif others == 1:
            v["default"] = "Other"
        else:
            v["default"] = f"Other {other}"


def _spans(tracks, voice_of, labels):
    """Each sentence as one span, or as several where the voice changes inside it."""
    spans = []
    for role, t in tracks.items():
        priority = 0 if role == "me" else 1
        by_segment = {}
        for unit, label in zip(t["units"], t["unit_labels"]):
            by_segment.setdefault(unit["segment"], []).append((unit, voice_of[(role, label)]))
        fallback = next(v for (r, _), v in voice_of.items() if r == role)
        for index, segment in enumerate(t["segments"]):
            members = by_segment.get(index) or []
            ids = [v for _, v in members]
            if not members or len(set(ids)) == 1 or not all(u["word"] for u, _ in members):
                if members and len(set(ids)) > 1:
                    # Apple's sentences have no words: the voice holding
                    # most of the sentence says all of it.
                    held = {}
                    for u, v in members:
                        held[v] = held.get(v, 0.0) + (u["end"] - u["start"])
                    chosen = max(held, key=held.get)
                else:
                    chosen = ids[0] if ids else fallback
                spans.append({"speaker": labels[chosen], "voice": chosen,
                              "start": segment["start"], "end": segment["end"],
                              "text": segment["text"], "priority": priority})
                continue
            run = None
            for unit, v in members:
                if run and run["voice"] == v:
                    run["words"].append(unit["text"])
                    run["end"] = max(run["end"], unit["end"])
                    continue
                if run:
                    spans.append(run)
                run = {"speaker": labels[v], "voice": v, "start": unit["start"],
                       "end": unit["end"], "words": [unit["text"]], "priority": priority}
            spans.append(run)
    for span in spans:
        if "words" in span:
            span["text"] = " ".join(span.pop("words")).strip()
    return [s for s in spans if s["text"]]


def split_call(voice, folder, paths, results, *, manifest, model=None,
               profile_path=None, root=None, progress=None):
    """Split a transcribed call into voices and label them. None keeps today's form.

    `paths` are the tracks as transcribed by role ("me" is the microphone,
    echo-cancelled when there was echo), `results` their timed transcripts.
    `progress` is called with the share of speech embedded across both tracks,
    0 to 1. Returns {"voices",
    "spans", "labels", "note"}, or None when TitaNet is missing or only one
    voice is heard in the whole recording. Learns from the call when it
    qualifies (see the module docstring).
    """
    model = model or locate_model(voice)
    if model is None:
        return None
    manifest = manifest if isinstance(manifest, dict) else {}
    heard = {}
    for role in ("me", "other"):
        if role not in paths:
            continue
        segments = voice.clean_segments((results.get(role) or {}).get("segments"))
        units = track_units(segments)
        if units:
            heard[role] = (segments, units, sum(u["end"] - u["start"] for u in units))
    speech = sum(seconds for _, _, seconds in heard.values())
    tracks = {}
    before = 0.0                             # seconds of speech already embedded
    for role, (segments, units, seconds) in heard.items():
        told = {}
        if progress is not None and speech > 0:
            told["progress"] = lambda share, before=before, seconds=seconds: progress(
                (before + share * seconds) / speech)
        with track_embedder(voice, paths[role], model, **told) as embed:
            found = split_units(units, embed)
        before += seconds
        if told:
            with contextlib.suppress(Exception):
                progress(before / speech)
        tracks[role] = dict(found, segments=segments, units=units)
    if not tracks:
        return None
    count = sum(len(set(t["unit_labels"])) for t in tracks.values())
    if count < 2:
        return None                          # one voice: today's form

    remote = manifest.get("mode") != "microphone" and "other" in tracks
    mic = tracks.get("me")
    dominant = None
    if mic:
        held = {}
        for unit, label in zip(mic["units"], mic["unit_labels"]):
            held[label] = held.get(label, 0.0) + (unit["end"] - unit["start"])
        dominant = ("me", max(held, key=held.get)) if held else None

    # One transcription at a time reads, learns and writes the profile.
    with profile_lock(profile_path):
        profile = load_profile(profile_path)
        changed = False
        if profile["centroid"] is None:
            try:
                changed = bootstrap(voice, profile, model, exclude=folder, root=root)
            except OSError:
                changed = False
        known = profile["centroid"] is not None
        me_keys = set()
        if known and mic:
            # Only microphone voices: the user is never on the Mac's sound,
            # where a voice like theirs is someone else.
            for c, centroid in enumerate(mic["centroids"]):
                if matches_profile(centroid, profile):
                    me_keys.add(("me", c))
        if remote and mic and qualifies(manifest):
            speech = sum(s["end"] - s["start"] for s in tracks["other"]["segments"])
            if speech >= MIN_SYSTEM_SPEECH and len(mic["chunks"]):
                usable = clear_of(mic["chunks"], [(s["start"], s["end"])
                                                  for s in tracks["other"]["segments"]])
                durations = np.array([c["end"] - c["start"] for c in mic["chunks"]])
                candidate = candidate_from(mic["X"], mic["chunk_labels"], durations,
                                           usable, call_id(folder))
                if candidate is not None:
                    learn(profile, candidate)
                    changed = True
        if changed:
            try:
                save_profile(profile, profile_path)
            except OSError:
                pass                          # learned next time instead

    if not me_keys and remote and dominant:
        # The Mac's owner speaks into its microphone on a remote call. Without
        # a profile, or when the profile misses (another microphone), the
        # voice holding most of the microphone is Me, as it always was.
        me_keys.add(dominant)
    voices = _call_voices(tracks, me_keys)
    if len(voices) < 2:
        return None
    previous = read_split(folder)
    if previous is None and isinstance(manifest.get("speaker_names"), dict):
        # Ids start afresh: names given to an earlier split's voices must
        # never attach to whoever now has the same id.
        manifest = clear_speaker_names(voice, folder, manifest)
    _assign_ids(voices, previous)
    numbered = not known and not remote
    _defaults(voices, numbered)
    labels = resolve_labels(voices, manifest)
    voice_of = {}
    for v in voices:
        for m in v["members"]:
            voice_of[m["key"]] = v["id"]
    spans = _spans(tracks, voice_of, labels)
    return {"voices": voices, "spans": spans, "labels": labels,
            "note": NUMBERED_NOTE if numbered else None}


def _sample(text):
    """The first sentence of a turn, at most SAMPLE_LIMIT characters."""
    text = " ".join((text or "").split())
    first = re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0]
    return first[:SAMPLE_LIMIT].rstrip()


def describe(split, turns):
    """The result's `speakers`: every voice with a turn, by first appearance."""
    voices = {v["id"]: v for v in split["voices"]}
    first = {}
    for turn in turns:
        if turn.get("voice") in voices:
            first.setdefault(turn["voice"], turn["text"])
    return [{"id": voice_id, "label": split["labels"][voice_id],
             "track": voices[voice_id]["track"],
             "seconds": round(float(voices[voice_id]["seconds"]), 1),
             "sample": _sample(text), "is_me": bool(voices[voice_id]["is_me"])}
            for voice_id, text in first.items()]


def _write_private(path, data):
    fd, tmp = tempfile.mkstemp(prefix=".speakers-", suffix=".json", dir=Path(path).parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(data, stream)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def save_split(folder, split, turns):
    """Keep the split beside the tracks; returns the token tying it to the transcript.

    Voice ids, each turn's voice and start, and each voice's centroid: no
    words and no names. Compaction leaves it in place (it removes only the
    echo-cancelled copy and the digest cache), and ids do not depend on the
    tracks' encoding, so it stays valid after the tracks become FLAC.
    """
    data = {"version": SPLIT_VERSION,
            "voices": [{"id": v["id"], "track": v["track"],
                        "seconds": round(float(v["seconds"]), 1),
                        "is_me": bool(v["is_me"]), "default": v["default"],
                        "centroid": ([round(float(x), 6) for x in v["centroid"]]
                                     if v["centroid"] is not None else None)}
                       for v in split["voices"]],
            "turns": [{"voice": t["voice"], "start": float(t["start"])}
                      for t in turns if t.get("voice")]}
    data["token"] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]
    _write_private(Path(folder) / SPLIT_NAME, data)
    return data["token"]


def remove_split(folder):
    """Drop a split that no longer describes the call's transcript."""
    path = Path(folder) / SPLIT_NAME
    if path.is_file() and not path.is_symlink():
        path.unlink()


# ---------------------------------------------------------------- renaming

def relabel(text, turns, old, new, stamp):
    """The transcript with each turn's label changed, matched turn by turn.

    Each turn's header line, "[04:05] Label" after a blank line, must be
    found in order; a transcript changed by hand is refused, not guessed at.
    `stamp` formats a start time as the transcript does (wa_voice.call_stamp).
    """
    lines = text.split("\n")
    at = 0
    for turn in turns:
        expected = f"[{stamp(turn['start'])}] {old[turn['voice']]}"
        found = None
        for j in range(at, len(lines)):
            if lines[j] == expected and (j == 0 or lines[j - 1] == ""):
                found = j
                break
        if found is None:
            raise RuntimeError("The saved transcript was changed after it was written, so "
                               "its speakers cannot be renamed. Transcribe the call again.")
        lines[found] = f"[{stamp(turn['start'])}] {new[turn['voice']]}"
        at = found + 1
    return "\n".join(lines)


def with_speaker_names(manifest, renames):
    """A copy of the manifest with renames applied; an empty name clears one."""
    manifest = dict(manifest)
    names = manifest.get("speaker_names")
    names = dict(names) if isinstance(names, dict) else {}
    for voice_id, name in renames.items():
        name = clean_label(name)
        if name:
            names[voice_id] = name
        else:
            names.pop(voice_id, None)
    if names:
        manifest["speaker_names"] = names
    else:
        manifest.pop("speaker_names", None)
    return manifest


def clear_speaker_names(voice, folder, manifest):
    """Drop every stored speaker name from the manifest; returns it without them.

    Written like write_speaker_names. Should writing fail, the names are
    still left out of this transcription's labels.
    """
    try:
        with open(Path(folder) / ".compact.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            fresh = voice._call_manifest(folder)
            fresh.pop("speaker_names", None)
            voice._write_call_manifest(folder, fresh)
            return fresh
    except (OSError, ValueError, RuntimeError):
        manifest = dict(manifest)
        manifest.pop("speaker_names", None)
        return manifest


def write_speaker_names(voice, folder, renames):
    """Store renames in the manifest under speaker_names.

    Under the folder's compaction lock, which the app's Rename also takes,
    re-reading the manifest first so nothing else in it is lost.
    """
    with open(Path(folder) / ".compact.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = with_speaker_names(voice._call_manifest(folder), renames)
        voice._write_call_manifest(folder, manifest)
        return manifest


def _rewrite(path, prefix, text):
    """Replace the transcript's words in place, keeping its header and summary."""
    path = Path(path)
    mode = path.stat().st_mode & 0o777
    fd, tmp = tempfile.mkstemp(prefix=".transcript-", suffix=".txt", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(prefix + text.rstrip() + "\n")
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


NOT_SPLIT = ("This call's saved transcript does not tell its speakers apart. "
             "Transcribe it again to split it by voice.")


GENERIC_LABEL = re.compile(r"(?:Other|Speaker) \d+")
EDITED = ("The saved transcript was changed after it was written, so its speakers "
          "cannot be renamed. Transcribe the call again.")


def relabel_summary(text, old, new):
    """Numbered labels renamed in a summary or header, as whole words only.

    Only "Other N" and "Speaker N" are replaced: "Me", a person's name and
    a plain "Other" are words a summary uses for other things too.
    """
    mapping = {old[i]: new[i] for i in old
               if i in new and old[i] != new[i] and GENERIC_LABEL.fullmatch(old[i])}
    if not text or not mapping:
        return text
    pattern = re.compile(r"(?<!\w)(" + "|".join(
        re.escape(k) for k in sorted(mapping, key=len, reverse=True)) + r")(?!\w)")
    return pattern.sub(lambda m: mapping[m.group(1)], text)


def call_speakers(voice, folder, renames=None, allow_incomplete=False):
    """The saved result of a split call, its labels brought up to date first.

    Labels are resolved again from the manifest as it is now: the call's name
    ("Robin & Alma") and its speaker_names, with `renames` (voice id to name,
    "" clears one) stored there first. When a label changed, the transcript
    file, the numbered labels in its summary and the saved result are
    rewritten; otherwise nothing is written. Nothing is transcribed again,
    and all of it happens under the lock a transcription of this call holds.
    """
    try:
        return _call_speakers(voice, folder, renames or {}, allow_incomplete)
    except (OSError, ValueError) as error:
        raise RuntimeError(f"The call's speakers could not be read or renamed: {error}") \
            from error


def _call_speakers(voice, folder, renames, allow_incomplete):
    folder, tracks, _ = voice.call_recording(folder, allow_incomplete)
    fingerprint = voice.call_fingerprint(tracks)
    history = Path(voice.history_config()["folder"])
    cache = history / ".speeguru-cache"
    if not cache.is_dir():
        raise RuntimeError(NOT_SPLIT)

    def run():
        saved = voice._read_saved_result(history, fingerprint)
        split = read_split(folder)
        if (saved is None or not saved.get("speakers") or split is None
                or saved.get("speaker_split") != split["token"] or not saved.get("saved")):
            raise RuntimeError(NOT_SPLIT)
        ids = {v["id"] for v in split["voices"]}
        unknown = sorted(set(renames) - ids)
        if unknown:
            raise RuntimeError(f"This call has no voice {', '.join(unknown)}; "
                               f"its voices are {', '.join(sorted(ids))}.")
        old = {s["id"]: s["label"] for s in saved["speakers"]}
        for v in split["voices"]:
            old.setdefault(v["id"], v["default"])
        shown = [s["id"] for s in saved["speakers"]]
        path = Path(saved["saved"])
        content = path.read_text()
        body = saved["text"].rstrip() + "\n"
        preview = with_speaker_names(voice._call_manifest(folder), renames)
        labels = resolve_labels(split["voices"], preview)
        if any(labels[i] != old[i] for i in shown):
            # Checked before the manifest changes, so a refusal changes nothing.
            relabel(saved["text"], split["turns"], old, labels, voice.call_stamp)
            if not content.endswith(body):
                raise RuntimeError(EDITED)
        if renames:
            labels = resolve_labels(split["voices"],
                                    write_speaker_names(voice, folder, renames))
        if not any(labels[i] != old[i] for i in shown):
            return saved
        text = relabel(saved["text"], split["turns"], old, labels, voice.call_stamp)
        _rewrite(path, relabel_summary(content[:-len(body)], old, labels), text)
        saved["text"] = text.rstrip("\n")
        if isinstance(saved.get("summary"), str):
            saved["summary"] = relabel_summary(saved["summary"], old, labels)
        for speaker in saved["speakers"]:
            speaker["label"] = labels.get(speaker["id"], speaker["label"])
        voice._write_saved_result(history, fingerprint, saved)
        return saved

    with (cache / f"{fingerprint}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return run()
