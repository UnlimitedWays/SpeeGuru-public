#!/usr/bin/env python3
"""Print the code-signing identity SpeeGuru builds use: a SHA-1, or '-' for ad-hoc.

`SPEEGURU_SIGN_IDENTITY` overrides the choice ('-' forces ad-hoc). Otherwise
the local identity from tools/make_signing_identity.sh is used when this Mac
has it, because only a stable signature keeps macOS privacy grants across
rebuilds. Without it the build falls back to ad-hoc, as before.
"""
import os
import re
import subprocess

NAME = "SpeeGuru Local Signing"


def identity():
    chosen = os.environ.get("SPEEGURU_SIGN_IDENTITY")
    if chosen:
        return chosen
    listing = subprocess.run(["security", "find-identity", "-v", "-p", "codesigning"],
                             capture_output=True, text=True).stdout
    for line in listing.splitlines():
        match = re.match(r'\s*\d+\)\s+([0-9A-F]{40})\s+"(.+)"', line)
        if match and match.group(2) == NAME:
            return match.group(1)
    return "-"


def describe(bundle):
    """How a built bundle is signed, for the build log and release manifest."""
    details = subprocess.run(["codesign", "-dv", "--verbose=2", str(bundle)],
                             capture_output=True, text=True).stderr
    authority = re.search(r"^Authority=(.+)$", details, re.M)
    return f"self-signed: {authority.group(1)}" if authority else "ad-hoc"


if __name__ == "__main__":
    print(identity())
