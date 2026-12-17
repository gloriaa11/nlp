#!/usr/bin/env python3
"""Verify shipped files against SHA256SUMS using only the standard library."""
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    failures = []
    records = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in records:
        expected, name = line.split("  ", 1)
        path = ROOT / name
        if not path.is_file():
            failures.append(f"MISSING {name}")
            continue
        digest = hashlib.sha256()
        with path.open("rb") as source:
            prefix = source.read(128)
            if name.endswith(".safetensors") and prefix.startswith(b"version https://git-lfs.github.com/spec/v1"):
                failures.append(f"LFS POINTER {name}: run git lfs pull")
                continue
            digest.update(prefix)
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            failures.append(f"CHANGED {name}")
    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 1
    print(f"OK: {len(records)} shipped files match SHA256SUMS (including all packaged adapters).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
