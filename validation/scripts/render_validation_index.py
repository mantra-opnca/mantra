#!/usr/bin/env python3
"""Render the layer index of `validation/README.md` from `validation/index.json` (issue #174).

`index.json` holds one entry per directory under `validation/`: what it validates, its tier
(`every commit`: `just validation` regenerates it; `on demand`: only its own recipes do; `tests`: its
evidence is cargo tests `just check` or `just check-heavy` runs; `fixed record`: its data cannot be
regenerated from this repository) and how it is run. This fails when a directory has no entry or an
entry no directory, when a tier is not one of those four, or when an entry names a `just` recipe the
justfile does not have; `--check` also fails when the README is not what the index renders to.
`just check` runs it with `--check`.

    python3 validation/scripts/render_validation_index.py [ROOT] [--check]
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

TIERS = ("every commit", "on demand", "tests", "fixed record")
RECIPE = re.compile(r"^([a-z0-9][a-z0-9-]*)(?:\s[^:]*)?:(?!=)", re.M)
NAMED = re.compile(r"`just ([a-z0-9][a-z0-9-]*)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    validation = root / "validation"
    entries = json.loads((validation / "index.json").read_text())
    recipes = set(RECIPE.findall((root / "justfile").read_text()))
    directories = {path.name for path in validation.iterdir() if path.is_dir() and path.name != "scripts"}
    problems = []
    named = [entry["dir"] for entry in entries]
    if named != sorted(named) or len(named) != len(set(named)):
        problems.append("index.json entries must be sorted by directory, each once")
    for missing in sorted(directories - set(named)):
        problems.append(f"validation/{missing}/ has no index entry")
    for stale in sorted(set(named) - directories):
        problems.append(f"index entry {stale!r} has no directory")
    for entry in entries:
        if entry["tier"] not in TIERS:
            problems.append(f"{entry['dir']}: tier {entry['tier']!r} is not one of {TIERS}")
        for field in ("evidence", "runs"):
            if "|" in entry[field]:
                problems.append(f"{entry['dir']}: `|` in {field} breaks the table")
            for recipe in NAMED.findall(entry[field]):
                if recipe not in recipes:
                    problems.append(f"{entry['dir']}: no `just {recipe}` recipe")
        if "NO RECIPE" in entry["runs"]:
            problems.append(f"{entry['dir']}: has no recipe")
    if problems:
        sys.exit("validation index:\n  " + "\n  ".join(problems))
    rows = []
    for entry in entries:
        link = f"[`{entry['dir']}/`]({entry['dir']}/)"
        if (validation / entry["dir"] / "README.md").exists():
            cell = link
        else:
            cell = f"`{entry['dir']}/`"
        rows.append([cell, entry["evidence"], entry["tier"], entry["runs"]])
    counts = {tier: sum(entry["tier"] == tier for entry in entries) for tier in TIERS}
    summary = ", ".join(f"{count} {tier}" for tier, count in counts.items())
    block = (
        f"{len(entries)} layers: {summary}. Rendered from [`index.json`](index.json) by "
        "`validation/scripts/render_validation_index.py`.\n\n"
        + table(["Layer", "Evidence", "Tier", "Run by"], ["---", "---", "---", "---"], rows)
    )
    render(validation / "README.md", {"index": block}, args.check,
           "python3 validation/scripts/render_validation_index.py")


if __name__ == "__main__":
    main()
