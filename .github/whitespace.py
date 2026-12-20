"""Reject new whitespace problems without modifying the working tree."""

import sys
from pathlib import Path

bad = []
for filename in sys.argv[1:]:
    data = Path(filename).read_bytes().replace(b"\r\n", b"\n")
    if data and (
        not data.endswith(b"\n")
        or data.endswith(b"\n\n")
        or any(line.endswith((b" ", b"\t")) for line in data.splitlines())
    ):
        bad.append(filename)
if bad:
    sys.exit("Check whitespace in " + ", ".join(bad))
