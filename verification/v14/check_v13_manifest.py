"""Check the historical v1.3.0 manifest (SHA256_v13.txt, unchanged) against the v1.4.0 tree.

Root documents rewritten for v1.4.0 are checked against their archived v1.3.0 copies in verification/v13/;
files withheld from the public release are checked against verification/v14/WITHHELD_SHA256.txt.
"""
import hashlib, sys
from pathlib import Path
ARCHIVED = {"README.md": "verification/v13/README_v130.md", "CHANGELOG.md": "verification/v13/CHANGELOG_v130.md",
            "CITATION.cff": "verification/v13/CITATION_v130.cff",
            "verify_v13.sh": "verification/v13/verify_v13_v130.sh"}
withheld = {}
for line in Path("verification/v14/WITHHELD_SHA256.txt").read_text().splitlines():
    if line and not line.startswith("#"):
        h, rest = line.split("  ", 1)
        withheld[rest.split("  #", 1)[0]] = h
bad, n, skipped = [], 0, 0
for line in Path("SHA256_v13.txt").read_text().splitlines():
    h, name = line.split("  ", 1)
    name = name.lstrip("*")
    if name in withheld:
        if withheld[name] != h: bad.append(name + " (withheld hash differs)")
        skipped += 1; continue
    p = Path(ARCHIVED.get(name, name))
    if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != h: bad.append(name)
    n += 1
if bad:
    print("v1.3.0 manifest FAIL:", bad); sys.exit(1)
print(f"v1.3.0 manifest PASS: {n} files verified, {skipped} withheld files matched by hash")
