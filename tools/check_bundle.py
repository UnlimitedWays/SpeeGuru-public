#!/usr/bin/env python3
"""Reject incomplete app bundles before build.sh replaces the installed app."""
import argparse
import json
import os
from pathlib import Path
import plistlib
import subprocess


def check_bundle(bundle):
    resources = bundle / "Contents/Resources"
    backend = resources / "backend"
    with (bundle / "Contents/Info.plist").open("rb") as handle:
        info = plistlib.load(handle)
    bundled_python = resources / "python/bin/python3.12"
    if info.get("SpeeGuruBuildType") == "release" and not bundled_python.is_file():
        raise RuntimeError("release bundle is missing its Python runtime")
    python = bundled_python if bundled_python.is_file() else Path.home() / ".venvs/local-stt/bin/python"
    env = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONPATH"):
        env.pop(key, None)
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
               PATH=str(backend / "bin") + ":/usr/bin:/bin:/usr/sbin:/sbin",
               NUMBA_CACHE_DIR=str(Path.home() / "Library/Caches/SpeeGuru/numba"))
    result = subprocess.run([str(python), str(backend / "wa_voice.py"), "doctor", "--json"],
                            env=env, capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise RuntimeError("bundled installation check failed: " + result.stderr.strip())
    report = json.loads(result.stdout)
    failed = [row for row in report["checks"] if row["required"] and not row["ok"]]
    if not report["ok"] or failed:
        raise RuntimeError("incomplete app: " + "; ".join(row["id"] for row in failed))
    print(f"PASS: bundle health; {len(report['checks'])} checks; no model loaded")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    try:
        check_bundle(args.bundle.resolve())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"FAIL: {error}\n")
