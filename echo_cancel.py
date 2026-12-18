"""Remove the far side of a call from the microphone track, using the system track.

On a call played through the Mac's speakers, the microphone hears the other
person too. ScreenCaptureKit hands over the raw input, without the echo
cancellation a call app gets from Apple's voice processing, so `mic.wav` holds
the far side a second time and a transcript of it gives their words to Me.

The recorder already has what an echo canceller needs most and usually has to
estimate: the exact signal that went to the speakers (`system.wav`), sampled on
the same clock as the microphone. So this runs offline, after the call, in two
stages per block:

1. A partitioned-block frequency-domain Kalman filter learns the path from
   speaker to microphone and subtracts the predicted echo. Its step size
   follows its own uncertainty against the near-end power, so it slows down on
   its own when both people talk at once instead of adapting to your voice.
   It never becomes fully certain of the path, so one that changes
   (headphones unplugged, laptop moved) is learned again. While nothing plays,
   nothing is learned or forgotten.
2. A residual-echo suppressor removes what a linear filter cannot model, mostly
   laptop-speaker distortion. Per frequency it measures, from the call itself,
   the smallest share of predicted echo that survives the first stage (the
   moments when only the far side is heard) and applies the Wiener gain for
   that much echo, so your voice passes and the leftover echo does not.

Both stages are warmed on the start of the call first, so its opening seconds
are cancelled as well as the rest.

Left and right are modelled as two references (their sum and difference), so
stereo playback reaching the microphone by two paths is still cancelled. Call
audio is mono, the difference is exactly zero, and it then costs nothing.

With headphones there is no acoustic path and nothing to remove. The canceller
would pass the microphone through unchanged, but only after minutes of work, so
`has_speaker_echo` first asks whether the far side is audible in the microphone
at all, and a call without echo is transcribed from `mic.wav` as recorded.

While the user has the microphone muted, its track is exact digital silence,
often for most of a call. There is then no echo to remove and nothing to
learn: those blocks stay silent, and what was known about the room is kept for
the moment the microphone is heard again.

`mic.wav` is never modified. When there is echo, the result is written beside it as
`mic-echo-cancelled.flac` (lossless, a fraction of the WAV size) and kept,
so a later transcription of the same call reuses it while both source tracks
are unchanged.
"""

import contextlib
import copy
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

# Bump when the output for the same input would change. The labelled-call
# transcript cache includes it, so an improved canceller is not hidden behind a
# transcript made with the previous one. Not bumped when digital silence in the
# microphone became a case of its own (December 2026, with the mute button):
# the output differs only next to exact zeros. Before the button those were a
# microphone that started late and the padding after a track's last sample, and
# a bump would have every call already transcribed be transcribed again for it.
VERSION = "kalman-pbfdkf-2"

OUTPUT_NAME = "mic-echo-cancelled.flac"
# Before December 2026 the copy was WAV and deleted after each transcription.
LEGACY_OUTPUT_NAME = "mic-echo-cancelled.wav"
SIDECAR_NAME = "mic-echo-cancelled.json"

BLOCK_SECONDS = 1024 / 48_000   # frame shift; the FFT is twice this
TAIL_SECONDS = 0.25             # room echo modelled after the direct path
PRE_DELAY_SECONDS = 0.02        # echo that the timestamps place slightly early
WARMUP_SECONDS = 60.0           # start of the call used to converge first
# The room can change during the warm-up (headphones on or off), so its state
# is kept every CHECKPOINT_SECONDS and the call starts from whichever cancels
# its first OPENING_SECONDS best, not simply from the state at the end.
CHECKPOINT_SECONDS = 5.0
OPENING_SECONDS = 3.0

# Kalman filter. FORGET lets the echo path drift (someone moves the laptop);
# NOISE_SMOOTHING averages the near-end power estimate that sets the step
# size. Without more, a call that starts on headphones becomes certain there
# is no echo and never learns the speakers. So the leftover's coherence with
# each stretch of speaker history is tracked over MISMATCH_SMOOTHING (about
# 1 s). A speaker path is broadband: echo the filter has not learned makes the
# frequencies that carry the speaker's energy coherent at once, while chance
# coherence in speech lights isolated ones. So only when frequencies holding
# more than MISMATCH_SPREAD of a stretch's speaker energy exceed
# MISMATCH_COHERENCE is echo taken to be unlearned. The room's reflections
# spread the rest of that error thinly over the later stretches, where it is
# too weak to pass the same test, so the uncertainty of the whole path is
# raised at those frequencies, to the size of the largest error seen. Otherwise nothing is added, so a settled filter, or one
# that has correctly found no echo, stays still.
FORGET = 0.9995
NOISE_SMOOTHING = 0.5
MISMATCH_SMOOTHING = 0.98
MISMATCH_COHERENCE = 0.2
MISMATCH_SPREAD = 0.25
INITIAL_UNCERTAINTY = 1.0
# Mean square per block below which the speakers count as silent (-90 dBFS).
SILENCE = 1e-9

# Residual suppressor. PSD_SMOOTHING (about 0.1 s) follows speech; the share
# of echo that survives is measured on RATIO_SMOOTHING averages, short enough
# (also about 0.1 s) to fit in the pauses between your phrases, and tracked
# as a minimum that may rise by RATIO_RISE (3 dB per 5 s) so a
# change of room is followed. Minima of noisy averages sit below their mean,
# which OVERSUBTRACT compensates. RATIO_MIN (-40 dB) keeps the minimum off
# zero: digital silence (the pre-delay, a muted microphone) would otherwise pin
# it there, and a minimum that rises by multiplication never leaves zero.
# Where no echo is predicted (headphones) the share is unmeasurable and held,
# and RATIO_MAX (+40 dB) bounds the rise, so hours of calls cannot overflow.
# GAIN_FLOOR is -40 dB: a speech model hears a
# quiet echo in a silent track as words, so leftovers must go below the noise.
PSD_SMOOTHING = 0.8
RATIO_SMOOTHING = 0.8
RATIO_RISE = 10 ** (0.3 / (5 / BLOCK_SECONDS))
OVERSUBTRACT = 2.0
RATIO_MIN = 1e-4
RATIO_MAX = 1e4
GAIN_FLOOR = 0.01

_TINY = 1e-20

# The echo check, on both tracks averaged down to CHECK_RATE. Each stretch of
# about 30 s in which the far side makes a sound is judged on its own, because
# a call can be on speakers for a few minutes in the middle and on headphones
# otherwise. Two measures, each over 300 to 3000 Hz:
# - the largest peak, of either sign, of the phase-weighted cross-correlation
#   over that correlation's own spread: one clear delay stands far above it;
# - the share of the far side's energy that is coherent in the microphone.
# Measured on 70 saved calls: without echo the peak is 7.4 at most and the
# coherent share 0.03 at most. Speakers peak at 20 to 24 with 0.53 to 0.62; a
# wired or digital leak at 12 to 27 with 0.19 to 0.97.
CHECK_RATE = 8000
CHECK_FRAME = 2048
CHECK_HOP = 1024
CHECK_BAND = slice(int(300 * CHECK_FRAME / CHECK_RATE),
                   int(3000 * CHECK_FRAME / CHECK_RATE))
CHECK_LIVE = 1e-4 * CHECK_FRAME   # band energy above which the far side makes a sound
CHECK_WINDOW = 230                # frames judged together: about 30 s of far-side sound
CHECK_LEAST = 40                  # fewer than this, about 5 s, cannot be judged
# With less far-side sound than that, a recording up to this long goes through
# the canceller, which takes it half a minute at most.
CHECK_SHORT_SECONDS = 600
CHECK_PEAK = 8.0
CHECK_COHERENT = 0.25


def _mic_mix(block):
    """All microphone channels as one, the downmix transcription always used."""
    return block.mean(axis=1, keepdims=True)


def _reference_mix(block):
    """Stereo as sum and difference: an exact change of basis, and on mono call
    audio the difference is exactly zero, so the second reference is skipped."""
    if block.shape[1] == 2:
        left, right = block[:, 0], block[:, 1]
        return np.stack([(left + right) / 2, (left - right) / 2], axis=1)
    return block


class EchoCanceller:
    """Stream blocks of `block` samples: mic (n,) and references (C, n).

    Output lags input by one block (the suppressor overlaps frames); `flush`
    returns the final block.
    """

    def __init__(self, sample_rate, references=1):
        n = max(64, int(round(BLOCK_SECONDS * sample_rate)))
        self.block = n
        self.parts = max(1, int(np.ceil((TAIL_SECONDS + PRE_DELAY_SECONDS)
                                        * sample_rate / n)))
        shape = (references, self.parts, n + 1)
        self.x_frame = np.zeros((references, 2 * n))
        self.X = np.zeros(shape, complex)
        self.H = np.zeros(shape, complex)
        self.P = np.full(shape, INITIAL_UNCERTAINTY)
        self.Sex = np.zeros(shape, complex)
        self.Sxx = np.zeros(shape)
        self.Mee = np.zeros(n + 1)
        self.noise = np.zeros(n + 1)
        # Blocks since each reference last carried sound; beyond the modelled
        # history its spectra are all zero and it is skipped.
        self.idle = np.full(references, self.parts + 2)
        self.recent = np.zeros(self.parts + 1)
        self.window = np.sqrt(np.hanning(2 * n + 1)[:2 * n])
        self.See = np.zeros(n + 1)
        self.Syy = np.zeros(n + 1)
        self.Lee = np.zeros(n + 1)
        self.Lyy = np.zeros(n + 1)
        self.ratio = np.ones(n + 1)
        self.gain = np.ones(n + 1)
        self.learning = True
        self.restart()

    def restart(self):
        """Forget the signal history, keep what was learned about the room."""
        n = self.block
        self.x_frame[:] = 0
        self.X[:] = 0
        self.idle[:] = self.parts + 2
        self.recent[:] = 0
        self.prev_e = np.zeros(n)
        self.prev_y = np.zeros(n)
        self.prev_muted = False
        self.pending = np.zeros(n)

    @property
    def playing(self):
        return self.recent.max() > SILENCE

    def _linear(self, x, d):
        n = self.block
        self.x_frame[:, :n] = self.x_frame[:, n:]
        self.x_frame[:, n:] = x
        power = np.mean(x ** 2, axis=1)
        self.idle = np.where(power > 0, 0, self.idle + 1)
        self.recent[1:] = self.recent[:-1]
        self.recent[0] = power.sum()
        live = np.flatnonzero(self.idle <= self.parts + 1)
        if live.size == 0:
            return d.copy(), np.zeros(n)
        for c in live:
            self.X[c, 1:] = self.X[c, :-1]
            self.X[c, 0] = np.fft.rfft(self.x_frame[c])
        if not d.any():
            # Muted: the microphone heard nothing, so there is no echo in it.
            # Subtracting the predicted one would write the far side into the
            # silence, and learning from it would unlearn the room. Only the
            # speaker history above moves on, so that the first block heard
            # again is cancelled with the sound that led up to it.
            return np.zeros(n), np.zeros(n)
        X, H, P = self.X[live], self.H[live], self.P[live]
        y = np.fft.irfft((H * X).sum(axis=(0, 1)))[n:]
        e = d - y
        if not self.playing or not self.learning:
            return e, y

        E = np.fft.rfft(np.concatenate([np.zeros(n), e]))
        power = np.abs(X) ** 2
        self.noise = (NOISE_SMOOTHING * self.noise
                      + (1 - NOISE_SMOOTHING) * np.abs(E) ** 2)
        correlation = np.conj(X) * E
        m = MISMATCH_SMOOTHING
        Sex = m * self.Sex[live] + (1 - m) * correlation
        Sxx = m * self.Sxx[live] + (1 - m) * power
        self.Sex[live], self.Sxx[live] = Sex, Sxx
        self.Mee = m * self.Mee + (1 - m) * np.abs(E) ** 2
        step = P / ((power * P).sum(axis=(0, 1)) + 2 * self.noise + _TINY)
        # Keep the update a linear (not circular) convolution: only the first
        # half of each partition's impulse response may change.
        taps = np.fft.irfft(step * correlation, axis=-1)
        taps[..., n:] = 0
        H = FORGET * (H + np.fft.rfft(taps, axis=-1))
        P = (FORGET ** 2 * (1 - 0.5 * step * power) * P
             + (1 - FORGET ** 2) * np.abs(H) ** 2)
        # Echo the filter has not learned: be no more certain than it is large.
        coherence = np.abs(Sex) ** 2 / (Sxx * self.Mee + _TINY)
        coherent = coherence > MISMATCH_COHERENCE
        broadband = ((coherent * Sxx).sum(axis=-1, keepdims=True)
                     > MISMATCH_SPREAD * Sxx.sum(axis=-1, keepdims=True))
        error = np.where(coherent & broadband,
                         np.abs(Sex) ** 2 / (Sxx + _TINY) ** 2, 0.0)
        unlearned = error.max(axis=1, keepdims=True)
        self.H[live], self.P[live] = H, np.maximum(P, unlearned)
        return e, y

    def _suppress(self, e, y, muted=False):
        """The finished block before this one; `muted` says this one is silence."""
        n = self.block
        E = np.fft.rfft(self.window * np.concatenate([self.prev_e, e]))
        Y = np.fft.rfft(self.window * np.concatenate([self.prev_y, y]))
        self.prev_e, self.prev_y = e, y
        was_muted, self.prev_muted = self.prev_muted, muted
        a, b = PSD_SMOOTHING, RATIO_SMOOTHING
        self.See = a * self.See + (1 - a) * np.abs(E) ** 2
        self.Syy = a * self.Syy + (1 - a) * np.abs(Y) ** 2
        if not (was_muted and muted):
            # A frame of nothing but muted blocks has no echo to measure. Were
            # these averages left to fade to zero, the first frame heard again
            # would be the whole average, and the chance minimum of one frame
            # would be taken for the share of echo that survives.
            self.Lee = b * self.Lee + (1 - b) * np.abs(E) ** 2
            self.Lyy = b * self.Lyy + (1 - b) * np.abs(Y) ** 2
        if self.playing and not (was_muted and muted):
            # Your voice only raises this share, so its minimum is the echo's.
            measured = self.Lyy > _TINY
            share = np.where(measured, self.Lee / np.where(measured, self.Lyy, 1.0),
                             self.ratio)
            rise = np.where(measured, self.ratio * RATIO_RISE, self.ratio)
            self.ratio = np.clip(np.minimum(share, rise), RATIO_MIN, RATIO_MAX)
        residual = OVERSUBTRACT * self.ratio * self.Syy
        gain = np.clip(1 - residual / (self.See + _TINY), GAIN_FLOOR, 1.0)
        # Fall fast onto echo, recover over a couple of blocks for speech.
        self.gain = np.minimum(gain, 0.5 * self.gain + 0.5 * gain)
        frame = self.window * np.fft.irfft(self.gain * E)
        out = self.pending + frame[:n]
        self.pending = frame[n:].copy()
        # The gains smear a frame over both its blocks, so the words next to a
        # muted block would ring into it. Muted is silent, exactly.
        return np.zeros(n) if was_muted else out

    def process(self, mic, references):
        e, y = self._linear(references, mic)
        return self._suppress(e, y, muted=not mic.any())

    def flush(self):
        return self._suppress(np.zeros(self.block), np.zeros(self.block))


def _echo_measures(cross, phase, far_power, mic_power, frames):
    """`(peak, share)`: the two measures described at CHECK_RATE."""
    spectrum = np.zeros(CHECK_FRAME // 2 + 1, complex)
    spectrum[CHECK_BAND] = phase
    correlation = np.fft.irfft(spectrum)
    # Either sign: a speaker or microphone may be wired the other way round.
    peak = np.abs(correlation).max() / (correlation.std() + 1e-12)
    # Coherence estimated from few frames is above zero by chance, by about
    # one over the independent ones; overlapping frames count for 0.6 each.
    coherence = np.clip(np.abs(cross) ** 2 / (far_power * mic_power + _TINY)
                        - 1 / (0.6 * frames), 0, None)
    share = (coherence * far_power).sum() / (far_power.sum() + _TINY)
    return float(peak), float(share)


def _window_has_echo(window, frames):
    """Whether a window's accumulated spectra show the far side in the mic, at
    either alignment."""
    far_power, *alignments = window
    for cross, phase, mic_power in alignments:
        peak, share = _echo_measures(cross, phase, far_power, mic_power.real, frames)
        if peak >= CHECK_PEAK or share >= CHECK_COHERENT:
            return True
    return False


def has_speaker_echo(mic_path, system_path, progress=None):
    """Whether the far side is audible in the microphone anywhere in the call.

    Decided from the audio, never from the output device, which can change
    during a call. Stops at the first window with echo: the canceller then
    runs for the whole call. Tracks of different length are compared where
    both exist. What cannot be judged is left to the canceller, so the answer
    is then True: sample rates that differ or do not divide down to
    CHECK_RATE, and a far side heard for under about 5 s, unless the recording
    is long. There it is a notification or two, not worth minutes of work.
    A muted microphone needs no care here: its zeros add nothing to the peak,
    which is judged over its own spread, so a call muted for 97% of its length
    is still told apart.
    `progress` is called with the share read so far, 0 to 1.
    """
    with sf.SoundFile(str(mic_path)) as mic, sf.SoundFile(str(system_path)) as system:
        rate = mic.samplerate
        if rate != system.samplerate or rate % CHECK_RATE:
            return True
        step = rate // CHECK_RATE
        size = rate * 30 // (step * CHECK_HOP) * (step * CHECK_HOP)
        shared = max(1, min(mic.frames, system.frames))

        def read(track):
            block = track.read(size, dtype="float32", always_2d=True).mean(axis=1)
            whole = len(block) // step * step
            return block[:whole].reshape(-1, step).mean(axis=1)

        taper = np.hanning(CHECK_FRAME)
        mic_tail = far_tail = np.zeros(0)
        window, frames = None, 0
        judged, judged_frames = None, 0
        while True:
            near, far = read(mic), read(system)
            both = min(len(near), len(far))
            if not both:
                break
            if progress is not None:
                with contextlib.suppress(Exception):
                    progress(min(1.0, mic.tell() / shared))
            near = np.concatenate([mic_tail, near[:both]])
            far = np.concatenate([far_tail, far[:both]])
            # Every far-side frame is compared with the microphone at the same
            # moment and one hop later. Two frames taken at the same moment
            # share less of an echo the later it comes, and by about 170 ms,
            # which a Bluetooth speaker can take, nearly nothing.
            count = (len(near) - CHECK_FRAME) // CHECK_HOP
            if count <= 0:
                mic_tail, far_tail = near, far
                continue
            index = np.arange(CHECK_FRAME)[None] + CHECK_HOP * np.arange(count + 1)[:, None]
            X = np.fft.rfft(far[index[:-1]] * taper)[:, CHECK_BAND]
            live = np.flatnonzero((np.abs(X) ** 2).sum(axis=1) > CHECK_LIVE)
            mic_tail, far_tail = near[count * CHECK_HOP:], far[count * CHECK_HOP:]
            if not len(live):
                continue
            X = X[live]
            part = [(np.abs(X) ** 2).sum(axis=0)]
            for later in (0, 1):
                M = np.fft.rfft(near[index[live + later]] * taper)[:, CHECK_BAND]
                cross = M * X.conj()
                part.append(np.stack([cross.sum(axis=0),
                                      (cross / (np.abs(cross) + 1e-12)).sum(axis=0),
                                      (np.abs(M) ** 2).sum(axis=0)]))
            window = part if window is None else [a + b for a, b in zip(window, part)]
            frames += len(live)
            if frames >= CHECK_WINDOW:
                if _window_has_echo(window, frames):
                    return True
                judged, judged_frames = window, frames
                window, frames = None, 0
        if not frames:
            return False
        if frames >= CHECK_LEAST:
            return _window_has_echo(window, frames)
        if judged is not None:
            # Too little left after the last whole window: judged with it.
            return _window_has_echo([a + b for a, b in zip(judged, window)],
                                    judged_frames + frames)
        return shared <= CHECK_SHORT_SECONDS * rate


def _blocks(path, block, total, mix, skip=0):
    """Yield exactly `total` (channels, block) float64 arrays, zero-padded."""
    with sf.SoundFile(str(path)) as f:
        channels = mix(np.zeros((1, f.channels))).shape[1]
        pending = np.zeros((skip, channels))
        remaining = total
        for chunk in f.blocks(blocksize=block * 64, dtype="float64", always_2d=True):
            pending = np.concatenate([pending, mix(chunk)])
            while len(pending) >= block and remaining:
                yield pending[:block].T
                pending = pending[block:]
                remaining -= 1
            if not remaining:
                return
        while remaining:
            head = pending[:block]
            pending = pending[block:]
            yield np.concatenate([head, np.zeros((block - len(head), channels))]).T
            remaining -= 1


def cancel_file(mic_path, reference_path, out_path, progress=None):
    """Write the echo-cancelled mic as mono 16-bit FLAC; return measured levels.

    Both tracks start at the same moment but need not end together: a call
    stopped while "Microphone only" was ticked has no far side after the tick.
    From there it is silence, and the microphone is kept to its end.

    `progress` is called with the share of blocks done, 0 to 1. The warm-up
    reads the start of the call once more, so its blocks count too.
    """
    mic_info = sf.info(str(mic_path))
    ref_info = sf.info(str(reference_path))
    if mic_info.samplerate != ref_info.samplerate:
        raise RuntimeError("the call tracks have different sample rates")
    rate = mic_info.samplerate
    references = _reference_mix(np.zeros((1, ref_info.channels))).shape[1]
    canceller = EchoCanceller(rate, references)
    n = canceller.block
    delay = int(round(PRE_DELAY_SECONDS * rate))
    # Delaying the mic by `delay` lets the causal filter reach echo that the
    # timestamps put a few milliseconds before its reference.
    total = int(np.ceil((mic_info.frames + delay) / n)) + 1

    def pairs(count):
        return zip(_blocks(mic_path, n, count, _mic_mix, skip=delay),
                   _blocks(reference_path, n, count, _reference_mix))

    warm = min(total, int(np.ceil(WARMUP_SECONDS * rate / n)))

    def tell(done):
        # About once per second of audio is often enough to be seen.
        if progress is not None and (done % 50 == 0 or done == warm + total):
            with contextlib.suppress(Exception):
                progress(done / (warm + total))

    canceller = _warmed(canceller, pairs, warm, rate, tell)

    mic_energy = out_energy = 0.0
    to_skip = delay + n            # the pre-delay plus the suppressor's lag
    written = 0
    with sf.SoundFile(str(out_path), "w", samplerate=rate, channels=1,
                      subtype="PCM_16", format="FLAC") as out:
        def emit(block):
            nonlocal to_skip, written, out_energy
            if to_skip:
                drop = min(to_skip, len(block))
                block, to_skip = block[drop:], to_skip - drop
            # The source is 16-bit, clipped at this same full scale.
            block = np.clip(block[:mic_info.frames - written], -1.0, 1.0)
            if len(block):
                out.write(block)
                out_energy += float(np.sum(block ** 2))
                written += len(block)

        for done, (mic, ref) in enumerate(pairs(total), start=warm + 1):
            mic_energy += float(np.sum(mic ** 2))
            emit(canceller.process(mic[0], ref))
            tell(done)
        emit(canceller.flush())
    if written != mic_info.frames:
        raise RuntimeError("echo cancellation wrote the wrong length")

    def level(energy):
        return float(round(10 * np.log10(energy / max(written, 1) + _TINY), 1))

    return {"version": VERSION, "frames": written, "sample_rate": rate,
            "mic_db": level(mic_energy), "output_db": level(out_energy)}


def _warmed(canceller, pairs, warm, rate, tell):
    """Converge on the call's first `warm` blocks; return the kept state that
    best cancels its opening, ready to process the call from its first block."""
    n = canceller.block
    every = max(1, int(round(CHECKPOINT_SECONDS * rate / n)))
    kept = []
    for index, (mic, ref) in enumerate(pairs(warm), start=1):
        canceller.process(mic[0], ref)
        if index % every == 0 or index == warm:
            kept.append(copy.deepcopy(canceller))
        tell(index)
    # "No speaker path" is a candidate too, so a call that opens on headphones
    # does not start from a path learned seconds later. It keeps what the
    # warm-up learned about levels and uncertainty; an untouched filter would
    # be so uncertain that it chased your voice while it had no echo to learn.
    silent = copy.deepcopy(canceller)
    silent.H[:] = 0
    silent.Sex[:] = 0
    kept.append(silent)
    opening = min(warm, int(np.ceil(OPENING_SECONDS * rate / n)))

    def leftover(state):
        trial = copy.deepcopy(state)
        trial.restart()
        trial.learning = False
        return sum(float(np.sum(trial._linear(ref, mic[0])[0] ** 2))
                   for mic, ref in pairs(opening))

    left = [leftover(state) for state in kept]
    if any(left):
        best = kept[left.index(min(left))]
    else:
        # The microphone was muted throughout the opening, so every state
        # cancels it perfectly and none has shown anything. Start from the one
        # that learned longest, not the first, which may have learned nothing.
        best = canceller
    best.restart()
    return best


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def kept_mic(folder, sources):
    """`(path, stats)` of the echo-cancelled mic already made for a call, or None.

    Reused only when the sidecar names this version and the exact bytes of
    both source tracks, whose SHA-256 are `sources`.
    """
    out = Path(folder) / OUTPUT_NAME
    sidecar = Path(folder) / SIDECAR_NAME
    try:
        if not out.is_symlink() and out.is_file() and not sidecar.is_symlink():
            known = json.loads(sidecar.read_text())
            if (known.get("version") == VERSION and known.get("sources") == sources
                    and known.get("output") == file_digest(out)):
                return out, known
    except (OSError, ValueError, AttributeError):
        pass
    return None


def cleaned_mic(folder, mic_path, system_path, sources=None, progress=None):
    """Return the echo-cancelled mic for one call, making it if needed.

    `sources` may carry the SHA-256 of both tracks when the caller has just
    computed them. A copy `kept_mic` does not accept is rebuilt. Written
    atomically, so an interrupted run never leaves a half file that looks
    finished. `progress` is cancel_file's.
    """
    folder = Path(folder)
    out = folder / OUTPUT_NAME
    sidecar = folder / SIDECAR_NAME
    sources = sources or {"mic": file_digest(mic_path),
                          "system": file_digest(system_path)}
    kept = kept_mic(folder, sources)
    if kept is not None:
        return kept

    fd, tmp = tempfile.mkstemp(prefix=".echo-", suffix=".flac", dir=folder)
    os.close(fd)
    try:
        stats = cancel_file(mic_path, system_path, tmp, progress=progress)
        stats["sources"] = sources
        stats["output"] = file_digest(tmp)
        os.replace(tmp, out)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    legacy = folder / LEGACY_OUTPUT_NAME
    if legacy.is_file() and not legacy.is_symlink():
        legacy.unlink()
    fd, tmp = tempfile.mkstemp(prefix=".echo-", suffix=".json", dir=folder)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(stats, f, indent=2)
        os.replace(tmp, sidecar)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return out, stats
