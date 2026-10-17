#!/usr/bin/env python3
"""Fail on the wording of an unfinished README (issue #174).

A validation README states no number that no report holds, and reads as the record of the present
state. A page that says a figure was "measured once" or that a "producer change" is "pending" has a
number without a producer: give the study a producer that writes it (and render it), or restate the
claim without the number and keep the figure in a dated History entry. This looks for exactly those
phrases, and for a page that narrates the session that wrote it.

    python3 validation/scripts/check_readme_markers.py [ROOT]
"""

import re
import sys
from pathlib import Path

PHRASES = re.compile(r"producer change pending|measured once|this session|previous session|last session", re.I)


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    found = []
    for path in sorted((root / "validation").rglob("*.md")):
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if PHRASES.search(line):
                found.append(f"{path.relative_to(root)}:{number}: {line.strip()[:120]}")
    if found:
        sys.exit("README wording of an unfinished page:\n  " + "\n  ".join(found))
    print("readme markers: no page says a figure was measured once, or a producer change is pending")


if __name__ == "__main__":
    main()
