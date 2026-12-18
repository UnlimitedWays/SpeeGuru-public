#!/usr/bin/env python3
"""Sign bundled native libraries inside-out and reject external native paths."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from signing_identity import identity  # noqa: E402

MAGIC = {b'\xcf\xfa\xed\xfe', b'\xce\xfa\xed\xfe', b'\xfe\xed\xfa\xcf',
         b'\xfe\xed\xfa\xce', b'\xca\xfe\xba\xbe', b'\xbe\xba\xfe\xca',
         b'\xca\xfe\xba\xbf', b'\xbf\xba\xfe\xca'}


def native_files(root):
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            if not path.resolve().is_relative_to(root.resolve()):
                raise RuntimeError(f'external symlink: {path}')
            continue
        if not path.is_file():
            continue
        with path.open('rb') as f:
            if f.read(4) in MAGIC:
                yield path


def check_links(path):
    output = subprocess.check_output(['otool', '-L', str(path)], text=True)
    for line in output.splitlines()[1:]:
        if '(compatibility version' not in line:
            continue
        dependency = line.strip().split(' (', 1)[0]
        if dependency.startswith('/') and not dependency.startswith(('/usr/lib/', '/System/Library/')):
            raise RuntimeError(f'nonportable native dependency: {path}: {dependency}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    args = parser.parse_args()
    root = args.bundle.resolve()
    if root.suffix != '.app' or not (root / 'Contents').is_dir():
        parser.error('expected an app bundle')
    # Console scripts contain installation-time absolute shebangs. The app uses
    # only the interpreter; no bundled tool relies on these unused launchers.
    bindir = root / 'Contents/Resources/python/bin'
    if bindir.exists():
        for path in bindir.iterdir():
            if path.name not in ('python', 'python3', 'python3.12'):
                if path.is_file() or path.is_symlink():
                    path.unlink()
    binaries = list(native_files(root))
    for path in binaries:
        # A dylib's install ID is not an external dependency. Relocate any
        # build-time absolute ID before validating the actual load commands.
        ids = [line.strip() for line in subprocess.check_output(['otool', '-D', str(path)], text=True).splitlines()
               if line.strip() and not line.rstrip().endswith(':')]
        if ids and ids[0].startswith('/'):
            subprocess.run(['install_name_tool', '-id', '@rpath/' + path.name, str(path)], check=True)
        check_links(path)
        subprocess.run(['codesign', '--force', '--sign', '-', str(path)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    # Nested code stays ad-hoc: without the hardened runtime nothing validates
    # its signer. The bundle itself carries the stable identity, because that
    # is the signature macOS privacy grants are recorded against.
    subprocess.run(['codesign', '--force', '--sign', identity(), '--identifier',
                    'local.speeguru.app', str(root)], check=True)
    subprocess.run(['codesign', '--verify', '--deep', '--strict', str(root)], check=True)
    print(f'PASS: signed {len(binaries)} native files; no external native dependencies or symlinks')


if __name__ == '__main__':
    main()
