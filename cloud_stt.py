#!/usr/bin/env python
"""Cloud speech to text, bring your own key. Off until the user turns it on.

This exists for one reason: Romanian. No local engine does it well and that was
established exhaustively, not guessed at (Parakeet 12.44% WER, Whisper large-v3
13.0%, Apple has no Romanian model at all). Everything the local engines cover,
they keep, because the fastest and most private transcription is the one that
never leaves the Mac.

Nothing here runs unless asked. A language reaches a provider only when it is
listed in `languages` of the config below, or when a command names `--engine
cloud` outright. There is no implicit fallback from a local failure to the
network: a local engine that fails, fails.

Privacy is a contract, not a preference
---------------------------------------
Every provider claims to respect your data. What separates them is whether you
can do anything about it, so each one here carries a `Retention` record saying
what it does by default, what control exists, and whether that control is
something the account holder can actually exercise. Strict mode, the default,
refuses any provider whose control is nothing but a promise.

Three grades of control, best first:

    delete-api      the transcript and the uploaded audio are deleted after the
                    text is in hand, and the deletion is then re-checked. The
                    only grade where the client sees proof.
    request-flag    a documented per-request parameter suppresses retention. It
                    is sent on every request and never made optional, and a
                    provider that rejects it fails the request rather than
                    quietly running in the logged mode.
    account-toggle  a setting the account holder switches on once. Real, but
                    invisible from here, so it is asserted at setup and recorded.

`contract` and `none` are the fourth and fifth grades and neither passes strict
mode. They mean the words are in a policy document and nothing more.

The receipt
-----------
Every cloud call appends one line to `~/.local/state/speeguru/cloud-receipts.jsonl`
recording what was sent, what it cost, and which retention steps completed. It
never records a transcript, a filename, or a contact: this tool reads private
message audio, and a log of what was said would be a worse leak than the one it
is guarding against. The audio is identified by a truncated hash, so a receipt
can be matched to a file the user still holds and to nothing else.
"""

import hashlib
import json
import os
import re
import subprocess
import time
import wave
from dataclasses import dataclass, field, replace
from pathlib import Path

CONFIG = Path.home() / ".config" / "speeguru" / "cloud.json"
RECEIPTS = Path.home() / ".local" / "state" / "speeguru" / "cloud-receipts.jsonl"
KEYCHAIN_SERVICE = "speeguru-cloud"
HTTP_TIMEOUT = 300.0
POLL_TIMEOUT = 600.0

SECONDS_PER_HOUR = 3600.0


class CloudError(RuntimeError):
    """A cloud request could not be made, or could not be made privately."""


class NotConfigured(CloudError):
    """No key, or the route is switched off. Distinct so callers can say so."""


# --------------------------------------------------------------- the providers


@dataclass(frozen=True)
class Retention:
    """What a provider does with the audio, and what the account holder can do.

    `control` is the grade described in the module docstring. `enforceable` is
    the single question that matters when choosing: can the person holding the
    key make this true, today, without a sales call. ElevenLabs is the sharp
    case - its zero retention mode is real and covers speech to text, but it is
    sold to enterprise accounts, so for most people the honest answer is that
    the flag will be refused. It is still marked enforceable because refusal is
    itself enforcement: the request fails instead of running with logging on.
    """

    control: str
    stores_by_default: bool
    enforceable: bool
    verifiable: bool
    summary: str
    source: str


@dataclass(frozen=True)
class Provider:
    id: str
    label: str
    model: str
    usd_per_hour: float
    retention: Retention
    languages: frozenset | None      # None means "effectively everything"
    auto_detect: bool
    min_billed_seconds: float = 0.0
    key_hint: str = ""
    notes: str = ""
    romanian_wer: str = "not published"

    def supports(self, lang):
        if not lang:
            return self.auto_detect
        return self.languages is None or lang in self.languages

    def cost(self, seconds):
        billed = max(seconds, self.min_billed_seconds)
        return billed / SECONDS_PER_HOUR * self.usd_per_hour


# The 99-language providers. Listing every code would be a maintenance lie, and
# the routing question is only ever "can it take this one", so absence of a set
# means yes and the provider's own error is the authority if it cannot.
_WIDE = None

# Voxtral is the exception worth spelling out: thirteen languages, and Romanian
# is not among them. It is here for European data residency on the languages it
# does cover, not as a Romanian answer.
_VOXTRAL_LANGS = frozenset(
    "en zh hi es ar fr pt ru de ja ko it nl".split()
)

PROVIDERS = {
    "groq": Provider(
        id="groq",
        label="Groq (Whisper large-v3 turbo)",
        model="whisper-large-v3-turbo",
        usd_per_hour=0.04,
        min_billed_seconds=10.0,
        languages=_WIDE,
        auto_detect=True,
        key_hint="console.groq.com/keys",
        romanian_wer="~13% (Whisper large-v3 class, no better than local Parakeet)",
        notes="The cheapest by a wide margin and the only self-serve zero "
              "retention switch here. Whisper-class Romanian, so it does not "
              "solve the problem this route exists for.",
        retention=Retention(
            control="account-toggle",
            stores_by_default=False,
            enforceable=True,
            verifiable=False,
            summary="No inference data retained by default and no training on "
                    "inputs. Zero Data Retention is a self-serve toggle in "
                    "Console > Data Controls, set once by the account holder.",
            source="https://console.groq.com/docs/legal/data-controls",
        ),
    ),
    "elevenlabs": Provider(
        id="elevenlabs",
        label="ElevenLabs Scribe",
        model="scribe_v1",
        usd_per_hour=0.22,
        languages=_WIDE,
        auto_detect=True,
        key_hint="elevenlabs.io/app/settings/api-keys",
        romanian_wer="3.1% FLEURS / 5.5% Common Voice (vendor figure)",
        notes="The best published Romanian of the six, and the reason to pay "
              "anything at all. Zero Retention Mode covers /v1/speech-to-text "
              "but is sold to enterprise accounts, so on an ordinary key the "
              "request is refused rather than logged.",
        retention=Retention(
            control="request-flag",
            stores_by_default=True,
            enforceable=True,
            verifiable=False,
            summary="enable_logging=false puts the request in Zero Retention "
                    "Mode: audio input and text output are deleted as soon as "
                    "the request completes. Enterprise accounts only, so a "
                    "non-enterprise key gets an error, not silent logging.",
            source="https://elevenlabs.io/docs/eleven-api/resources/zero-retention-mode",
        ),
    ),
    "deepgram": Provider(
        id="deepgram",
        label="Deepgram Nova-3",
        model="nova-3",
        usd_per_hour=0.258,
        languages=_WIDE,
        auto_detect=True,
        key_hint="console.deepgram.com",
        romanian_wer="not published (Romanian added to Nova-3 in 2025)",
        notes="Listed rates opt into the Model Improvement Partnership "
              "Program, which persists audio for training. This client always "
              "sends mip_opt_out=true, so budget for the undiscounted rate.",
        retention=Retention(
            control="request-flag",
            stores_by_default=True,
            enforceable=True,
            verifiable=False,
            summary="mip_opt_out=true excludes the request from the Model "
                    "Improvement Partnership Program; opted-out data is kept "
                    "only for as long as the request takes to answer. Always "
                    "sent here, never made optional.",
            source="https://developers.deepgram.com/docs/the-deepgram-model-improvement-partnership-program",
        ),
    ),
    "assemblyai": Provider(
        id="assemblyai",
        label="AssemblyAI Universal",
        model="universal",
        usd_per_hour=0.15,
        languages=_WIDE,
        auto_detect=True,
        key_hint="assemblyai.com/app/account",
        romanian_wer="not published (Romanian among 99 supported)",
        notes="The only one of the six that lets a client prove deletion. "
              "Async transcripts are otherwise kept indefinitely, which is why "
              "the delete is mandatory here rather than a setting.",
        retention=Retention(
            control="delete-api",
            stores_by_default=True,
            enforceable=True,
            verifiable=True,
            summary="Async transcripts are stored until deleted. DELETE "
                    "/v2/transcript/{id} removes the transcript and the "
                    "uploaded audio together; this client deletes immediately "
                    "and then re-reads the id to confirm the text is gone.",
            source="https://www.assemblyai.com/docs/api-reference/transcripts/delete",
        ),
    ),
    "mistral": Provider(
        id="mistral",
        label="Mistral Voxtral mini",
        model="voxtral-mini-latest",
        usd_per_hour=0.18,
        languages=_VOXTRAL_LANGS,
        auto_detect=True,
        key_hint="console.mistral.ai/api-keys",
        romanian_wer="no Romanian support",
        notes="European processing, thirteen languages, no Romanian. Kept for "
              "the EU option on the languages it covers; strict mode blocks "
              "it because there is no retention control to exercise.",
        retention=Retention(
            control="contract",
            stores_by_default=True,
            enforceable=False,
            verifiable=False,
            summary="No per-request retention flag and no deletion endpoint "
                    "for transcriptions. Retention is whatever the terms say "
                    "on the day, which is not something a client can enforce.",
            source="https://mistral.ai/terms",
        ),
    ),
    "openai": Provider(
        id="openai",
        label="OpenAI gpt-4o-mini-transcribe",
        model="gpt-4o-mini-transcribe",
        usd_per_hour=0.18,
        languages=_WIDE,
        auto_detect=True,
        key_hint="platform.openai.com/api-keys",
        romanian_wer="not published",
        notes="Zero data retention exists but has to be granted per endpoint "
              "to an approved account. Without it, inputs sit for up to 30 "
              "days of abuse monitoring, which no request parameter changes.",
        retention=Retention(
            control="none",
            stores_by_default=True,
            enforceable=False,
            verifiable=False,
            summary="Inputs and outputs are retained up to 30 days for abuse "
                    "monitoring. Zero Data Retention removes that but is "
                    "granted on approval to business accounts, so an ordinary "
                    "key has no control to exercise.",
            source="https://developers.openai.com/api/docs/guides/your-data",
        ),
    ),
}

STRICT_CONTROLS = {"delete-api", "request-flag", "account-toggle"}


def strict_ok(provider):
    """Whether a provider's retention control is something the user can use."""
    return provider.retention.enforceable and provider.retention.control in STRICT_CONTROLS


def acknowledged(provider, cfg):
    """Whether an account-level control has been confirmed as switched on.

    Only `account-toggle` providers need this. Their control is real but lives
    in a dashboard, so nothing in an API response can confirm it. Asking once at
    setup and recording the answer is the difference between a claim the user
    made and one this code invented on their behalf.
    """
    if provider.retention.control != "account-toggle":
        return True
    return bool((cfg.get("acknowledged") or {}).get(provider.id))


# ------------------------------------------------------------------ the config


DEFAULT_CONFIG = {
    "enabled": False,
    "strict": True,
    "provider": None,
    "languages": [],
    "acknowledged": {},
}


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    try:
        cfg.update(json.loads(CONFIG.read_text()))
    except (OSError, ValueError):
        pass
    cfg["languages"] = sorted({l.lower() for l in cfg.get("languages") or []})
    return cfg


def save_config(cfg):
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    tmp = CONFIG.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    os.chmod(tmp, 0o600)
    tmp.replace(CONFIG)


def cloud_allowed_for(lang, cfg=None):
    """Whether this language may leave the Mac at all. Default: no language may.

    Deliberately not "is a key present". A key configured for Romanian must not
    start sending English the moment Apple's model is missing a locale.
    """
    cfg = cfg or load_config()
    return bool(cfg.get("enabled")) and (lang or "").lower() in set(cfg["languages"])


# ---------------------------------------------------------------- the keychain
#
# Keys live in the login keychain and nowhere else. A dotfile would be readable
# by everything the user runs, and an environment variable would be visible in
# the process list of an app that already handles private audio.


def _security(args, input_=None):
    return subprocess.run(["/usr/bin/security"] + args, capture_output=True,
                          text=True, input=input_)


def set_key(provider_id, key):
    """Store one key in the login keychain, and prove it went in.

    Written through `security -i` rather than `add-generic-password -w SECRET`,
    because an argument is visible to every other process on this Mac in `ps`.
    Passing `-w` with no value does not fall back to stdin: it asks the terminal,
    and when there is no terminal it stores an empty string and still exits 0.
    That is why the read-back below is not paranoia - it is the only thing that
    distinguishes a stored key from a silently empty one.
    """
    if provider_id not in PROVIDERS:
        raise CloudError(f"unknown provider '{provider_id}'")
    set_secret(provider_id, key)


def set_secret(account, key):
    """Store `key` under `account` in this service, by the same route as set_key.

    Also used for keys that are not transcription providers, such as the
    Anthropic key for speaker naming. The account is written into the
    `security -i` command line, so it must be a plain identifier.
    """
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,31}", account or ""):
        raise CloudError(f"invalid keychain account '{account}'")
    key = (key or "").strip()
    if not key:
        raise CloudError("refusing to store an empty key")
    if any(ch in key for ch in "\r\n"):
        raise CloudError("a key is a single line")

    quoted = key.replace("\\", "\\\\").replace('"', '\\"')
    command = (f'add-generic-password -a {account} -s {KEYCHAIN_SERVICE} '
               f'-U -w "{quoted}"\n')
    r = subprocess.run(["/usr/bin/security", "-i"], capture_output=True,
                       text=True, input=command)
    if r.returncode != 0:
        raise CloudError(f"keychain refused the key: {r.stderr.strip()}")
    if get_key(account) != key:
        raise CloudError(
            "the keychain accepted the key but did not store it. Check for a "
            "locked login keychain, then try again")


def get_key(provider_id):
    r = _security(["find-generic-password", "-a", provider_id,
                   "-s", KEYCHAIN_SERVICE, "-w"])
    return r.stdout.strip() if r.returncode == 0 else None


def forget_key(provider_id):
    r = _security(["delete-generic-password", "-a", provider_id,
                   "-s", KEYCHAIN_SERVICE])
    return r.returncode == 0


def configured_providers():
    return [p for p in PROVIDERS.values() if get_key(p.id)]


# ------------------------------------------------------------------- selection


def choose(lang, cfg=None, provider_id=None):
    """The provider that will handle this language, or a reason there is none.

    Preference beats price. Someone who configured ElevenLabs for Romanian did
    so because of the error rate, and silently saving four cents by routing to
    Whisper-class Romanian would be answering a question they did not ask. Price
    only decides among providers the user has already chosen to hold keys for.
    """
    cfg = cfg or load_config()
    wanted = provider_id or cfg.get("provider")

    if wanted:
        p = PROVIDERS.get(wanted)
        if p is None:
            raise CloudError(f"unknown provider '{wanted}'")
        if not get_key(p.id):
            raise NotConfigured(
                f"no API key stored for {p.label}; add one with "
                f"'wa-transcribe cloud key {p.id}'")
        if cfg.get("strict", True) and not strict_ok(p):
            raise CloudError(
                f"{p.label} has no retention control this key can exercise "
                f"({p.retention.control}); strict mode refuses it. Choose "
                f"another provider or turn strict off deliberately with "
                f"'wa-transcribe cloud strict off'")
        if cfg.get("strict", True) and not acknowledged(p, cfg):
            raise CloudError(
                f"{p.label} keeps its retention control in the dashboard, and "
                f"nobody has confirmed it is on. Switch Zero Data Retention on "
                f"in your account, then record it with "
                f"'wa-transcribe cloud confirm {p.id}'")
        if not p.supports(lang):
            raise CloudError(f"{p.label} does not support '{lang}'")
        return p

    usable = [p for p in configured_providers()
              if p.supports(lang)
              and (not cfg.get("strict", True)
                   or (strict_ok(p) and acknowledged(p, cfg)))]
    if not usable:
        raise NotConfigured(
            "no configured cloud provider can take this language; run "
            "'wa-transcribe cloud providers' to see the options")
    return min(usable, key=lambda p: p.usd_per_hour)


def audio_seconds(wav: Path):
    try:
        with wave.open(str(wav), "rb") as w:
            return w.getnframes() / float(w.getframerate() or 16000)
    except (OSError, wave.Error):
        return 0.0


# ------------------------------------------------------------------- transport


def _requests():
    try:
        import requests
    except ImportError as e:                                # pragma: no cover
        raise CloudError("the 'requests' package is missing from the venv") from e
    return requests


def _fail(provider, response):
    """Turn a provider error into one the user can act on.

    401 and 402 are the two that actually happen with a bring-your-own key and
    both have an obvious fix, so they are named rather than dumped as a status
    code with a wall of JSON after it.
    """
    body = (response.text or "").strip()[:400]
    if response.status_code == 401:
        raise CloudError(f"{provider.label} rejected the key (401). "
                         f"Replace it with 'wa-transcribe cloud key {provider.id}'")
    if response.status_code in (402, 429):
        raise CloudError(f"{provider.label} refused on quota or billing "
                         f"({response.status_code}): {body}")
    raise CloudError(f"{provider.label} returned {response.status_code}: {body}")


# -------------------------------------------------------------- the adapters
#
# One per provider, each returning (text, detected_language, retention_steps).
# `retention_steps` is what actually happened, not what the policy says: it goes
# on the receipt, so it has to be observed rather than assumed.


def _openai_shaped(provider, wav, lang, key, url, auth, extra_form=None,
                   verbose=False):
    """Groq, OpenAI and Mistral all speak OpenAI's transcription endpoint."""
    requests = _requests()
    form = {"model": provider.model}
    if lang:
        form["language"] = lang
    if verbose:
        form["response_format"] = "verbose_json"
    form.update(extra_form or {})
    with open(wav, "rb") as fh:
        r = requests.post(url, headers=auth,
                          files={"file": (wav.name, fh, "audio/wav")},
                          data=form, timeout=HTTP_TIMEOUT)
    if r.status_code != 200:
        _fail(provider, r)
    data = r.json()
    return (data.get("text") or "").strip(), data.get("language") or lang


def transcribe_groq(provider, wav, lang, key):
    text, detected = _openai_shaped(
        provider, wav, lang, key,
        "https://api.groq.com/openai/v1/audio/transcriptions",
        {"Authorization": f"Bearer {key}"}, verbose=True)
    # Nothing to delete and no flag to send: the control is the account-level
    # switch, which is why setup makes the user assert it.
    return text, detected, [{"step": "account-zdr", "state": "asserted-at-setup"}]


def transcribe_openai(provider, wav, lang, key):
    text, detected = _openai_shaped(
        provider, wav, lang, key,
        "https://api.openai.com/v1/audio/transcriptions",
        {"Authorization": f"Bearer {key}"})
    return text, detected, [{"step": "retention", "state": "none-available"}]


def transcribe_mistral(provider, wav, lang, key):
    text, detected = _openai_shaped(
        provider, wav, lang, key,
        "https://api.mistral.ai/v1/audio/transcriptions",
        {"Authorization": f"Bearer {key}"})
    return text, detected, [{"step": "retention", "state": "none-available"}]


def transcribe_elevenlabs(provider, wav, lang, key):
    """Scribe, in Zero Retention Mode or not at all.

    enable_logging=false is sent on every request and is never dropped on error.
    A non-enterprise key will be refused, and being refused is the correct
    outcome: the alternative is transcribing private audio into a retained log
    because a flag was quietly downgraded.
    """
    requests = _requests()
    form = {"model_id": provider.model}
    if lang:
        form["language_code"] = lang
    with open(wav, "rb") as fh:
        r = requests.post(
            "https://api.elevenlabs.io/v1/speech-to-text",
            headers={"xi-api-key": key},
            params={"enable_logging": "false"},
            files={"file": (wav.name, fh, "audio/wav")},
            data=form, timeout=HTTP_TIMEOUT)
    if r.status_code != 200:
        body = (r.text or "").lower()
        if "logging" in body or "zero retention" in body or "enterprise" in body:
            raise CloudError(
                "ElevenLabs refused zero retention mode on this key: it is an "
                "enterprise-only feature. Nothing was transcribed, because the "
                "alternative is sending private audio to a retained log. Use "
                "Groq or AssemblyAI, or ask ElevenLabs to enable ZRM.")
        _fail(provider, r)
    data = r.json()
    return ((data.get("text") or "").strip(),
            data.get("language_code") or lang,
            [{"step": "enable_logging=false", "state": "accepted"}])


def transcribe_deepgram(provider, wav, lang, key):
    """Nova-3, always opted out of the Model Improvement Partnership Program.

    mip_opt_out is not a setting. The listed price assumes the audio is kept for
    training, and this route carries voice notes other people sent, whose
    consent nobody has.
    """
    requests = _requests()
    params = {"model": provider.model, "smart_format": "true",
              "punctuate": "true", "mip_opt_out": "true"}
    if lang:
        params["language"] = lang
    else:
        params["detect_language"] = "true"
    r = requests.post("https://api.deepgram.com/v1/listen",
                      headers={"Authorization": f"Token {key}",
                               "Content-Type": "audio/wav"},
                      params=params, data=wav.read_bytes(), timeout=HTTP_TIMEOUT)
    if r.status_code != 200:
        _fail(provider, r)
    data = r.json()
    try:
        channel = data["results"]["channels"][0]
        text = (channel["alternatives"][0].get("transcript") or "").strip()
        detected = channel.get("detected_language") or lang
    except (KeyError, IndexError, TypeError) as e:
        raise CloudError(f"Deepgram returned an unexpected shape: {e}") from e
    return text, detected, [{"step": "mip_opt_out=true", "state": "sent"}]


def transcribe_assemblyai(provider, wav, lang, key):
    """Upload, transcribe, then delete both and check the deletion took.

    This is the only provider here where the client can see the outcome instead
    of trusting a policy, so the delete is unconditional and its result is
    recorded either way. A failed delete is reported to the caller: the text is
    still returned, because refusing to hand over a transcript the service
    already holds helps nobody, but the user is told it is still up there.
    """
    requests = _requests()
    auth = {"authorization": key}
    steps = []

    up = requests.post("https://api.assemblyai.com/v2/upload", headers=auth,
                       data=wav.read_bytes(), timeout=HTTP_TIMEOUT)
    if up.status_code != 200:
        _fail(provider, up)
    audio_url = up.json().get("upload_url")

    body = {"audio_url": audio_url, "speech_model": provider.model}
    if lang:
        body["language_code"] = lang
    else:
        body["language_detection"] = True
    job = requests.post("https://api.assemblyai.com/v2/transcript",
                        headers=auth, json=body, timeout=HTTP_TIMEOUT)
    if job.status_code not in (200, 201):
        _fail(provider, job)
    tid = job.json().get("id")

    text, detected, deadline = "", lang, time.time() + POLL_TIMEOUT
    try:
        while True:
            if time.time() > deadline:
                raise CloudError("AssemblyAI did not finish within 10 minutes")
            got = requests.get(f"https://api.assemblyai.com/v2/transcript/{tid}",
                               headers=auth, timeout=HTTP_TIMEOUT)
            if got.status_code != 200:
                _fail(provider, got)
            data = got.json()
            status = data.get("status")
            if status == "completed":
                text = (data.get("text") or "").strip()
                detected = data.get("language_code") or lang
                break
            if status == "error":
                raise CloudError(f"AssemblyAI failed: {data.get('error')}")
            time.sleep(2.0)
    finally:
        # Runs even when the poll raised: a job that errored still has the
        # uploaded audio sitting on their side.
        steps.append(_assemblyai_delete(requests, auth, tid))
    return text, detected, steps


def _assemblyai_delete(requests, auth, tid):
    url = f"https://api.assemblyai.com/v2/transcript/{tid}"
    try:
        d = requests.delete(url, headers=auth, timeout=60)
    except Exception as e:                                  # network, mid-delete
        return {"step": "delete", "state": "failed", "detail": str(e)[:120]}
    if d.status_code not in (200, 204, 404):
        return {"step": "delete", "state": "failed",
                "detail": f"status {d.status_code}"}
    # Deleting is a claim; reading it back is the proof. AssemblyAI keeps the id
    # for billing and blanks the content, so "gone" means the text field is
    # empty or the id no longer resolves, not that the row vanished.
    try:
        check = requests.get(url, headers=auth, timeout=60)
    except Exception as e:
        return {"step": "delete", "state": "unverified", "detail": str(e)[:120]}
    if check.status_code == 404:
        return {"step": "delete", "state": "verified", "detail": "404"}
    if check.status_code == 200 and not (check.json().get("text") or ""):
        return {"step": "delete", "state": "verified", "detail": "content cleared"}
    return {"step": "delete", "state": "unverified",
            "detail": f"status {check.status_code}"}


ADAPTERS = {
    "groq": transcribe_groq,
    "openai": transcribe_openai,
    "mistral": transcribe_mistral,
    "elevenlabs": transcribe_elevenlabs,
    "deepgram": transcribe_deepgram,
    "assemblyai": transcribe_assemblyai,
}


# ---------------------------------------------------------------- the receipt


def _audio_id(wav: Path):
    """A short hash of the audio, so a receipt names a file without naming it.

    The path would carry the contact - WhatsApp directories are named after the
    chat - and the transcript is off limits entirely. A hash the user can
    recompute from a file they still hold is the most that can safely be kept.
    """
    h = hashlib.sha256()
    with open(wav, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def write_receipt(entry):
    try:
        RECEIPTS.parent.mkdir(parents=True, exist_ok=True)
        with open(RECEIPTS, "a") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")
        os.chmod(RECEIPTS, 0o600)
    except OSError:
        pass                     # a receipt that cannot be written is not fatal


def read_receipts(limit=20):
    try:
        lines = RECEIPTS.read_text().splitlines()
    except OSError:
        return []
    out = []
    for line in lines[-limit:]:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


# ------------------------------------------------------------------- the call


def transcribe(wav: Path, lang=None, provider_id=None, cfg=None,
               require_opt_in=True):
    """Send one file to one provider and return the text and what it cost.

    `require_opt_in` is the safety catch and defaults to on: automatic routing
    must find the language listed in the config before anything is sent. An
    explicit `--engine cloud` on the command line is a human saying it now, so
    that path passes False.
    """
    wav = Path(wav)
    cfg = cfg or load_config()

    if require_opt_in and not cloud_allowed_for(lang, cfg):
        raise NotConfigured(
            f"'{lang or 'unknown'}' is not enabled for the cloud. Turn it on "
            f"with 'wa-transcribe cloud enable {lang or 'LANG'}' or force one "
            f"request with '--engine cloud'")

    provider = choose(lang, cfg=cfg, provider_id=provider_id)
    key = get_key(provider.id)
    if not key:
        raise NotConfigured(f"no API key stored for {provider.label}")

    seconds = audio_seconds(wav)
    started = time.time()
    text, detected, steps, failure = "", lang, [], None
    try:
        text, detected, steps = ADAPTERS[provider.id](provider, wav, lang, key)
    except Exception as e:
        # The receipt is written either way, and this is the case that most
        # needs one. A rejected key still means the whole multipart body went up
        # the wire before the server said no, so the audio left this Mac. A log
        # that only recorded successes would say it never happened.
        failure = str(e)[:200]
        raise
    finally:
        elapsed = time.time() - started
        entry = {
            "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "provider": provider.id,
            "model": provider.model,
            "language": detected or lang,
            "audio_seconds": round(seconds, 2),
            "billed_seconds": round(max(seconds, provider.min_billed_seconds), 2),
            "usd": round(provider.cost(seconds), 6) if failure is None else 0.0,
            "request_seconds": round(elapsed, 2),
            "retention_control": provider.retention.control,
            "retention_steps": steps,
            "audio_sha256_16": _audio_id(wav),
            "chars": len(text),
        }
        if failure is not None:
            entry["outcome"] = "failed"
            entry["error"] = failure
        write_receipt(entry)
    receipt = entry

    if not text:
        raise CloudError(f"{provider.label} returned an empty transcript")
    return {"text": text, "engine": f"cloud:{provider.id}",
            "language": detected or lang, "model": provider.model,
            "usd": receipt["usd"], "retention": steps}


# ------------------------------------------------------------------ the price


def monthly_estimate(hours, providers=None, minutes_per_clip=None):
    """What a month costs at a given number of hours, per provider.

    `minutes_per_clip` matters more than it looks. Dictation is hundreds of
    short takes, and a provider with a ten-second floor bills a four-second
    "yes, send it" as ten. Passing the average clip length turns the headline
    hourly rate into the bill that actually arrives.
    """
    out = []
    for p in (providers or PROVIDERS.values()):
        total = hours * SECONDS_PER_HOUR
        if minutes_per_clip and p.min_billed_seconds:
            clip = minutes_per_clip * 60.0
            clips = total / clip if clip else 0
            total = clips * max(clip, p.min_billed_seconds)
        out.append({
            "provider": p.id,
            "label": p.label,
            "usd_per_hour": p.usd_per_hour,
            "usd_per_month": round(total / SECONDS_PER_HOUR * p.usd_per_hour, 4),
            "strict_ok": strict_ok(p),
            "control": p.retention.control,
            "romanian": p.romanian_wer,
        })
    return sorted(out, key=lambda r: r["usd_per_month"])
