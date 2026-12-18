"""Diarisation for long, many-speaker recordings: panels, conferences, livestreams.

transcribe_local.py is tuned for two-person calls and is never edited. Two things
in it break on event audio, and this module works around both from outside:

1. Its chunker lets a chunk shorter than CHUNK_MIN absorb any pause, however
   long. Across a coffee break that produced a single 1372s "chunk" and TitaNet
   crashed on it (onnxruntime broadcast error). split_at_silences() cuts the word
   stream at long silences first and runs the unchanged chunker on each run.

2. Average-linkage clustering on room or PA audio peels off a handful of outlier
   chunks and leaves one cluster holding nearly everyone: on a 3.5h, 12-person
   livestream, k=2..5 gave one cluster with 9615s of 9630s. What separates them
   is the structure of an event: people speak in long turns. Each chunk's
   embedding is averaged with its neighbours, the speaker count is read off the
   eigengap of a pruned cosine affinity, spectral clustering finds the voices on
   the smoothed embeddings, and every raw chunk then goes to its nearest voice,
   so short interjections that smoothing would blur keep their own speaker.
   On that livestream the eigengap was unambiguous (eleven eigenvalues under
   0.025, the twelfth 0.18), and every turn of 15s or more matched the agenda.

Short recordings need three more rules, because "5% of all chunks" is about
100 links on a 3.5-hour event but 5 on a 10-minute clip. With five links
each chunk only reaches its own smoothing window, the graph becomes a chain
and spectral clustering cuts every speaker into time slices (16 to 20
"speakers" on a 10-minute clip where 3 people talk). So:

- Reach: every chunk keeps links to at least REACH_SECONDS of speech, so a
  voice is connected across its separate turns whatever the length of the
  recording.
- Mass: a cluster holding less than MIN_SPEAKER_SECONDS of speech is not a
  speaker of the event; its chunks go to the nearest remaining voice, which
  keeps the speaker count right. They are reported back (`dissolved`) so that
  naming never gives them that voice's name: nearest is not the same person.
- Merge: two clusters are one voice when each one's members are, on
  average, at least MERGE_RATIO as similar to the other centroid as to their
  own. The test is relative to each cluster's own cohesion, so it does not
  depend on how loud, noisy or compressed a recording is. Measured with
  TitaNet on 42 turns of one long recording, two turns of the same person
  reach a median 0.90 of their own cohesion (10th percentile 0.76), two
  different people a median 0.29 (98th percentile 0.61); 0.75 lies in the
  gap, every value from 0.70 to 0.80 gave the same counts there, and the
  synthetic tests cover 2 to 6 speakers with turn-to-turn voice drift.

A count given by the caller is used as it is: no dissolving or merging.

Limits: two people who used the same microphone position (successive
moderators, say) can share a cluster; name such a voice per programme segment
by hand. A single-speaker recording cannot be detected, the estimate is at
least 2.
"""

import numpy as np

GAP_HARD = 2.0      # seconds; a silence this long always ends a chunk
SMOOTH = 2          # neighbours each side averaged into a chunk's embedding
MAX_SPEAKERS = 20   # largest count the eigengap estimate will consider
REACH_SECONDS = 60.0        # speech each chunk's affinity links must cover
MIN_SPEAKER_SECONDS = 20.0  # less speech than this is not a speaker
MERGE_RATIO = 0.75          # cross similarity relative to own cohesion
TYPICAL_CHUNK = 4.5         # seconds, when chunk durations are not given


def split_at_silences(words, gap=GAP_HARD):
    """The word stream as runs that never span a silence longer than `gap`."""
    runs, cur = [], []
    for w in words:
        if cur and w["start"] - cur[-1]["end"] > gap:
            runs.append(cur)
            cur = []
        cur.append(w)
    if cur:
        runs.append(cur)
    return runs


def chunk_words(words, chunker):
    """Run the protected chunker on each silence-bounded run of words."""
    return [c for run in split_at_silences(words) for c in chunker(run)]


def _smoothed(X, w=SMOOTH):
    Y = np.array([X[max(0, i - w):i + w + 1].mean(0) for i in range(len(X))])
    return Y / np.linalg.norm(Y, axis=1, keepdims=True)


def _affinity(Y, reach=5):
    """Cosine affinity keeping each chunk's strongest links, symmetrised.

    At least 5% of all chunks and at least `reach` chunks per row.
    """
    A = np.clip(Y @ Y.T, 0, None)
    p = min(len(A), max(5, reach, int(0.05 * len(A))))
    pruned = np.zeros_like(A)
    rows = np.arange(len(A))[:, None]
    top = np.argsort(-A, axis=1)[:, :p]
    pruned[rows, top] = A[rows, top]
    return (pruned + pruned.T) / 2


def estimate_speakers(A, max_k=MAX_SPEAKERS):
    """Speaker count from the largest gap in the normalised Laplacian spectrum."""
    max_k = min(max_k, len(A) - 1)
    if max_k < 2:
        return 1
    d = A.sum(1)
    d[d == 0] = 1e-12
    L = np.eye(len(A)) - A / np.sqrt(np.outer(d, d))
    ev = np.sort(np.linalg.eigvalsh(L))[:max_k + 1]
    gaps = np.diff(ev)
    return int(np.argmax(gaps[1:max_k]) + 2)


def _unit(v):
    return v / np.linalg.norm(v)


def consolidate(X, Y, groups, durations, dissolved=None):
    """Dissolve clusters with too little speech, then merge clusters of one voice.

    `groups` are lists of chunk indices. Returns the remaining groups. The
    chunks of every dissolved cluster are added to `dissolved` (a list) when
    it is given.
    """
    groups = [np.asarray(g) for g in groups if len(g)]
    while len(groups) > 1:
        masses = [float(durations[g].sum()) for g in groups]
        small = int(np.argmin(masses))
        if masses[small] < MIN_SPEAKER_SECONDS:
            members = groups.pop(small)
            if dissolved is not None:
                dissolved.extend(int(i) for i in members)
            centres = np.array([_unit(Y[g].mean(0)) for g in groups])
            homes = np.argmax(Y[members] @ centres.T, axis=1)
            for i, home in zip(members, homes):
                groups[home] = np.append(groups[home], i)
            continue
        centres = np.array([_unit(X[g].mean(0)) for g in groups])
        own = [float(np.mean(X[g] @ centres[j])) for j, g in enumerate(groups)]
        best = None
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                ratio = min(float(np.mean(X[groups[a]] @ centres[b])) / own[a],
                            float(np.mean(X[groups[b]] @ centres[a])) / own[b])
                if ratio >= MERGE_RATIO and (best is None or ratio > best[0]):
                    best = (ratio, a, b)
        if best is None:
            break
        _, a, b = best
        groups[a] = np.concatenate([groups[a], groups[b]])
        groups.pop(b)
    return groups


def cluster(X, k=None, durations=None, dissolved=None):
    """Speaker label per chunk, numbered by first appearance; returns (labels, k).

    `k` None estimates the count. Embeddings must be L2-normalised, as
    transcribe_local.embed_chunks returns them. `durations` are the chunks'
    lengths in seconds; without them each counts as TYPICAL_CHUNK. When
    `dissolved` is a list, the indices of chunks whose own cluster had too
    little speech and was folded into the nearest voice are added to it,
    sorted: they count for that voice but must never take its name.
    """
    from sklearn.cluster import SpectralClustering

    X = np.asarray(X)
    if len(X) < 2:
        return np.zeros(len(X), dtype=int), len(X)
    durations = (np.full(len(X), TYPICAL_CHUNK) if durations is None
                 else np.asarray(durations, dtype=float))
    given = k is not None
    Y = _smoothed(X)
    # A given count keeps the original graph; the reach is for estimating.
    reach = 5 if given else int(np.ceil(REACH_SECONDS / max(float(np.mean(durations)), 0.5)))
    A = _affinity(Y, reach)
    if k is None:
        k = estimate_speakers(A)
    k = max(1, min(k, len(X)))
    if k == 1:
        return np.zeros(len(X), dtype=int), 1
    lab = SpectralClustering(n_clusters=k, affinity="precomputed",
                             random_state=0).fit_predict(A)
    groups = [np.where(lab == c)[0] for c in range(k)]
    if not given:
        folded = []
        groups = consolidate(X, Y, groups, durations, folded)
        if dissolved is not None:
            dissolved.extend(sorted(set(folded)))
    centroids = np.array([_unit(Y[g].mean(0)) for g in groups])
    raw = np.argmax(X @ centroids.T, axis=1)
    order = {c: i for i, c in enumerate(dict.fromkeys(raw.tolist()))}
    return np.array([order[c] for c in raw]), len(order)
