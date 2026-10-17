#!/usr/bin/env python3
"""Every recipe is a study with a class, or says it is not one (issue #174). Run by `just check`.

`validation/on_demand.json` classes each on-demand recipe by what a rerun tells us and what it costs
(`core`, `default`, `record`, `heavy`; `run_on_demand.py --class`). A recipe added to the justfile without
an entry would be silently left out of every sweep, so this fails on a recipe with no entry, an entry for a
recipe that no longer exists, an unknown class, and a recipe that is both a study and not one.

    python3 validation/scripts/check_on_demand_classes.py [ROOT]
"""

import json
import subprocess
import sys
from pathlib import Path


def problems(recipes, manifest):
    names = {name for name in recipes if not name.startswith("_")}
    studies = set(manifest["recipes"])
    others = set(manifest["not_studies"])
    found = []
    for name in sorted(names - studies - others):
        found.append(f"recipe `{name}` has no class in validation/on_demand.json (add it, or list it under not_studies)")
    for name in sorted((studies | others) - names):
        found.append(f"validation/on_demand.json names `{name}`, which is not a recipe")
    for name in sorted(studies & others):
        found.append(f"`{name}` is both a study and not one")
    for name, entry in sorted(manifest["recipes"].items()):
        if entry["class"] not in manifest["classes"]:
            found.append(f"`{name}`: unknown class {entry['class']!r}")
    return found


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    dumped = json.loads(subprocess.run(["just", "--dump", "--dump-format", "json"], cwd=root, check=True, capture_output=True, text=True).stdout)
    manifest = json.loads((root / "validation/on_demand.json").read_text())
    found = problems(dumped["recipes"], manifest)
    if found:
        sys.exit("on-demand classes:\n  " + "\n  ".join(found))
    print(f"on-demand classes: {len(manifest['recipes'])} studies classed, {len(manifest['not_studies'])} recipes that are not studies")


if __name__ == "__main__":
    main()
