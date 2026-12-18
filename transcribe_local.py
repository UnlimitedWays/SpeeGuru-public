#!/usr/bin/env python
"""Fully local diarised transcription. Nothing leaves the machine.

ASR         : nvidia parakeet-tdt-0.6b-v3 via parakeet-mlx (Apple Silicon GPU)
Diarisation : NeMo TitaNet-Large speaker embeddings via sherpa-onnx (ONNX, no PyTorch),
              extracted over ASR-aligned speech chunks and clustered here.

Why not sherpa's built-in diarisation pipeline: on mic-only call recordings —
where the far speaker reaches the file only as laptop-speaker bleed — its
FastClustering collapses both voices into one cluster when asked for exactly two
speakers. Embedding the ASR's own speech chunks and clustering them directly
scored 97.7% against a hand-labelled reference on that material, versus 68%.

Usage:
    transcribe_local.py AUDIO [-o OUTDIR] [-n SPEAKERS] [--names "Alice,Bob"]
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

MODELS = Path.home() / ".local/share/local-stt/models"
EMB_MODEL = MODELS / "nemo_en_titanet_large.onnx"
ASR_REPO = "mlx-community/parakeet-tdt-0.6b-v3"

CHUNK_MIN = 1.2      # seconds; shorter chunks give unstable embeddings
CHUNK_MAX = 5.0
GAP_SPLIT = 0.6      # a pause this long is treated as a possible turn boundary


# ---------------------------------------------------------------- audio / asr

def to_wav(src: Path, dst: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(src),
         "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst)],
        check=True,
    )


def transcribe(wav: Path):
    from parakeet_mlx import from_pretrained

    model = from_pretrained(ASR_REPO)
    result = model.transcribe(str(wav), chunk_duration=300.0, overlap_duration=15.0)
    words = []
    for sentence in result.sentences:
        for tok in sentence.tokens:
            if tok.text.strip():
                words.append({"start": float(tok.start), "end": float(tok.end), "text": tok.text})
    return words, result.text


# ------------------------------------------------------------- diarisation

def chunk_words(words):
    """Group subword tokens into speech chunks long enough to embed reliably."""
    out, cur = [], None
    for w in words:
        if cur is None:
            cur = {"start": w["start"], "end": w["end"]}
        elif w["start"] - cur["end"] > GAP_SPLIT and cur["end"] - cur["start"] >= CHUNK_MIN:
            out.append(cur)
            cur = {"start": w["start"], "end": w["end"]}
            continue
        else:
            cur["end"] = w["end"]
        if cur["end"] - cur["start"] >= CHUNK_MAX:
            out.append(cur)
            cur = None
    if cur and cur["end"] - cur["start"] >= 0.25:
        out.append(cur)
    return out


def embed_chunks(audio, sr, chunks):
    import sherpa_onnx

    cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(EMB_MODEL))
    if not cfg.validate():
        raise RuntimeError(f"invalid embedding config for {EMB_MODEL}")
    ex = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)

    vecs, keep = [], []
    for c in chunks:
        seg = audio[int(c["start"] * sr):int(c["end"] * sr)]
        if len(seg) < int(0.25 * sr):
            continue
        s = ex.create_stream()
        s.accept_waveform(sample_rate=sr, waveform=seg)
        s.input_finished()
        if not ex.is_ready(s):
            continue
        v = np.asarray(ex.compute(s), dtype=np.float64)
        n = np.linalg.norm(v)
        if n > 0:
            vecs.append(v / n)
            keep.append(c)
    return np.array(vecs), keep


def agglomerative(X, k):
    """Average-linkage clustering on cosine distance down to k clusters."""
    n = len(X)
    if n <= k:
        return np.arange(n)
    D = 1.0 - X @ X.T
    np.fill_diagonal(D, np.inf)
    members = {i: [i] for i in range(n)}
    active = set(range(n))
    while len(active) > k:
        idx = sorted(active)
        sub = D[np.ix_(idx, idx)]
        a, b = np.unravel_index(np.argmin(sub), sub.shape)
        i, j = idx[a], idx[b]
        ni, nj = len(members[i]), len(members[j])
        for m in active:
            if m in (i, j):
                continue
            D[i, m] = D[m, i] = (D[i, m] * ni + D[j, m] * nj) / (ni + nj)
        members[i] += members[j]
        active.discard(j)
        D[j, :] = np.inf
        D[:, j] = np.inf
    lab = np.zeros(n, dtype=int)
    for c, root in enumerate(sorted(active)):
        for m in members[root]:
            lab[m] = c
    return lab


SMOOTH_MAX_SEC = 1.5


def smooth_runs(lab, chunks):
    """Drop isolated single-chunk flips surrounded by one speaker.

    Only brief ones: a real interjection like "what fee do you take?" runs
    several seconds and must survive, while a sub-second blip is almost always
    the embedding wobbling mid-turn.
    """
    lab = np.asarray(lab).copy()
    while True:
        runs = []
        for i, l in enumerate(lab):
            if runs and runs[-1][0] == l:
                runs[-1][2] = i
            else:
                runs.append([l, i, i])
        for k, (l, i0, i1) in enumerate(runs):
            if i1 > i0:
                continue
            if chunks[i1]["end"] - chunks[i0]["start"] > SMOOTH_MAX_SEC:
                continue
            prev = runs[k - 1][0] if k > 0 else None
            nxt = runs[k + 1][0] if k + 1 < len(runs) else None
            if prev is not None and prev == nxt:
                lab[i0:i1 + 1] = prev
                break
        else:
            return lab


def label_words(words, spans):
    """Give every word the speaker of the chunk it falls in (nearest if none)."""
    labels = []
    for w in words:
        mid = (w["start"] + w["end"]) / 2
        best, bestd = None, None
        for s, e, spk in spans:
            if s <= mid <= e:
                best = spk
                break
            d = s - mid if mid < s else mid - e
            if bestd is None or d < bestd:
                bestd, best = d, spk
        labels.append(best if best is not None else 0)
    return labels


SNAP_WINDOW = 1.5


def snap_boundaries(words, labels):
    """Move each speaker change to the nearest real pause.

    Chunk edges rarely coincide with turn changes, so without this a boundary
    lands mid-sentence ("how does it sound for | you?"). People swap turns
    across a silence, so the widest gap nearby is almost always the true seam.
    """
    labels = list(labels)
    changes = [i for i in range(1, len(labels)) if labels[i] != labels[i - 1]]
    for n, i in enumerate(changes):
        lo = changes[n - 1] + 1 if n > 0 else 1
        hi = changes[n + 1] - 1 if n + 1 < len(changes) else len(labels) - 1
        t = words[i]["start"]
        best_j, best_gap = i, words[i]["start"] - words[i - 1]["end"]
        for j in range(max(lo, 1), min(hi, len(labels) - 1) + 1):
            if abs(words[j]["start"] - t) > SNAP_WINDOW:
                continue
            gap = words[j]["start"] - words[j - 1]["end"]
            if gap > best_gap:
                best_j, best_gap = j, gap
        if best_j == i:
            continue
        if best_j < i:                       # boundary moves earlier
            for k in range(best_j, i):
                labels[k] = labels[i]
        else:                                # boundary moves later
            for k in range(i, best_j):
                labels[k] = labels[i - 1]

    # Parakeet emits punctuation as its own token; it belongs to the word it
    # follows, never to whoever speaks next.
    for i in range(1, len(labels)):
        if words[i]["text"].strip() and not any(c.isalnum() for c in words[i]["text"]):
            labels[i] = labels[i - 1]
    return labels


def group(words, labels):
    blocks = []
    for w, spk in zip(words, labels):
        if blocks and blocks[-1]["speaker"] == spk:
            blocks[-1]["end"] = w["end"]
            blocks[-1]["text"] += w["text"]
        else:
            blocks.append({"speaker": int(spk), "start": w["start"],
                           "end": w["end"], "text": w["text"]})
    for b in blocks:
        b["text"] = b["text"].strip()
    return [b for b in blocks if b["text"]]


# ------------------------------------------------------------------ output

def hms(t):
    h, rem = divmod(int(t), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def srt_ts(t):
    return f"{hms(t)},{int(round((t - int(t)) * 1000)):03d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", type=Path)
    ap.add_argument("-o", "--outdir", type=Path, default=Path.cwd())
    ap.add_argument("-n", "--speakers", type=int, default=2)
    ap.add_argument("--names", default="", help="comma-separated speaker names, in cluster order")
    ap.add_argument("--reuse-asr", type=Path, default=None,
                    help="reuse word timings from a previous run's .json (skips ASR)")
    args = ap.parse_args()

    src = args.audio.expanduser()
    if not src.exists():
        sys.exit(f"no such file: {src}")
    if not EMB_MODEL.exists():
        sys.exit(f"missing embedding model: {EMB_MODEL}")
    args.outdir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "audio.wav"
        to_wav(src, wav)
        audio, sr = sf.read(str(wav), dtype="float32")
        dur = len(audio) / sr
        print(f"audio      : {src.name}  ({hms(dur)})", flush=True)

        if args.reuse_asr:
            words = json.loads(args.reuse_asr.read_text())["words"]
            plain = " ".join(w["text"] for w in words).strip()
            print(f"asr        : reused {len(words)} tokens", flush=True)
        else:
            t = time.time()
            words, plain = transcribe(wav)
            el = time.time() - t
            print(f"asr        : {len(words)} tokens, {el:.0f}s ({dur / max(el, 1e-9):.1f}x realtime)",
                  flush=True)

        t = time.time()
        chunks = chunk_words(words)
        X, keep = embed_chunks(audio, sr, chunks)
        if len(X) < args.speakers:
            sys.exit("not enough speech to diarise")
        lab = smooth_runs(agglomerative(X, args.speakers), keep)
        el = time.time() - t
        print(f"diarisation: {len(keep)} chunks -> {len(set(lab))} speakers, {el:.0f}s "
              f"({dur / max(el, 1e-9):.0f}x realtime)", flush=True)

    spans = [(c["start"], c["end"], int(l)) for c, l in zip(keep, lab)]
    blocks = group(words, snap_boundaries(words, label_words(words, spans)))

    names = [n.strip() for n in args.names.split(",") if n.strip()]

    def who(i):
        return names[i] if i < len(names) else f"Speaker {i + 1}"

    talk = {}
    for b in blocks:
        talk[b["speaker"]] = talk.get(b["speaker"], 0.0) + (b["end"] - b["start"])
    print("speaking   : " + "  ".join(
        f"{who(k)} {v / 60:.1f}m ({v / dur * 100:.0f}%)"
        for k, v in sorted(talk.items(), key=lambda x: -x[1])), flush=True)

    stem = src.stem
    txt = args.outdir / f"{stem}.txt"
    with txt.open("w") as f:
        f.write(f"{src.name}\n")
        f.write(f"Duration {hms(dur)} | {len(talk)} speakers | fully local: "
                f"parakeet-tdt-0.6b-v3 + titanet-large\n")
        f.write("=" * 72 + "\n\n")
        for b in blocks:
            f.write(f"[{hms(b['start'])}] {who(b['speaker'])}: {b['text']}\n\n")

    srt = args.outdir / f"{stem}.srt"
    with srt.open("w") as f:
        for i, b in enumerate(blocks, 1):
            f.write(f"{i}\n{srt_ts(b['start'])} --> {srt_ts(b['end'])}\n"
                    f"{who(b['speaker'])}: {b['text']}\n\n")

    (args.outdir / f"{stem} (plain).txt").write_text(plain.strip() + "\n")

    (args.outdir / f"{stem}.json").write_text(json.dumps({
        "source": str(src),
        "duration_sec": dur,
        "asr_model": ASR_REPO,
        "embedding_model": EMB_MODEL.name,
        "speakers": {str(k): who(k) for k in sorted(talk)},
        "chunks": spans,
        "blocks": blocks,
        "words": words,
    }, indent=2))

    print(f"total      : {time.time() - t0:.0f}s")
    for p in (txt, srt, args.outdir / f"{stem} (plain).txt", args.outdir / f"{stem}.json"):
        print(f"wrote      : {p}")


if __name__ == "__main__":
    main()
