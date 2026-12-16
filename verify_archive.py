#!/usr/bin/env python3
"""Verify the consolidated snapshot; no simulations are executed."""
from pathlib import Path
import hashlib
import sys

ROOT = Path(__file__).resolve().parent
manifest = ROOT / "SHA256_MANIFEST.txt"
failures = []
count = 0
for line in manifest.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    expected, relative = line.split("  ", 1)
    path = ROOT / relative
    if not path.is_file():
        failures.append(f"MISSING: {relative}")
        continue
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != expected:
        failures.append(f"HASH MISMATCH: {relative}")
    count += 1
if failures:
    print("\n".join(failures))
    sys.exit(1)
print(f"PASS: {count} manifest-listed files verified; no scientific experiment run.")
