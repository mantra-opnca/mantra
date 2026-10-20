#!/usr/bin/env python3
"""Hold the validation tree to the tier rule of `evidence_tier.py` (issue #273).

A study that runs in a smoke and a full tier must never let the smoke run, which `just validation`
makes on every commit, replace the full evidence. The rule that guarantees it is that smoke output
is always smoke-marked, so this check fails when

  * a JSON report under validation/ whose top-level `mode` or `tier` is `smoke` sits at a path with
    no `smoke` in its file name, or one that says `full` sits at a smoke-marked path;
  * a `README.md` carries the `evidence-tier: smoke` stamp, or a `README.smoke.md` the `full` one.

Either is what the tree looks like after a smoke run has written over a full study's files.
Reports that state no tier are not judged. Exit status is non-zero when anything is found.

    python3 validation/scripts/check_evidence_tiers.py [ROOT]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import MODES, STAMP_PATTERN  # noqa: E402

TIER_KEYS = ("mode", "tier")
NEEDLES = tuple(f'"{key}"'.encode() for key in TIER_KEYS)


def stated_tier(path):
    """The tier a JSON report declares at its top level, or None."""
    data = path.read_bytes()
    if not any(needle in data for needle in NEEDLES):
        return None
    try:
        document = json.loads(data)
    except ValueError:
        return None
    if not isinstance(document, dict):
        return None
    for key in TIER_KEYS:
        if document.get(key) in MODES:
            return document[key]
    return None


def is_smoke_marked(path):
    return "smoke" in path.name


def problems(root):
    validation = Path(root) / "validation"
    found = []
    for path in sorted(validation.rglob("*.json")):
        tier = stated_tier(path)
        if tier == "smoke" and not is_smoke_marked(path):
            found.append(f"{path.relative_to(root).as_posix()}: a smoke report at a path the full tier owns")
        elif tier == "full" and is_smoke_marked(path):
            found.append(f"{path.relative_to(root).as_posix()}: a full report at a smoke-marked path")
    for name, expected in (("README.md", "full"), ("README.smoke.md", "smoke")):
        for path in sorted(validation.rglob(name)):
            stamps = set(STAMP_PATTERN.findall(path.read_text()))
            if stamps - {expected}:
                found.append(
                    f"{path.relative_to(root).as_posix()}: stamped evidence-tier {sorted(stamps - {expected})[0]}, "
                    f"but this file belongs to the {expected} tier"
                )
            if name == "README.smoke.md" and not stamps:
                found.append(f"{path.relative_to(root).as_posix()}: a smoke README without its evidence-tier stamp")
    return found


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    found = problems(root)
    if found:
        print("evidence tiers: a smoke run has written over full-tier evidence, or the reverse (issue #273):")
        for line in found:
            print("  " + line)
        print("Rerun the tier that owns each file (or restore it from git); see validation/scripts/evidence_tier.py.")
        sys.exit(1)
    print("evidence tiers: every stated tier matches its path")


if __name__ == "__main__":
    main()
