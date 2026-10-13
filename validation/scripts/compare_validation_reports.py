#!/usr/bin/env python3
"""Which regenerated validation reports changed in substance, against a git revision.

`just validation` rewrites a few hundred JSON reports, and most of the raw `git diff` is wall
times, hardware descriptions and timestamps. This compares each changed `validation/**/*.json`
with its version at a revision (default `HEAD`) after dropping those fields, and reports the
numeric leaves that moved by more than a relative tolerance and any non-numeric leaf that changed.

    python3 validation/scripts/compare_validation_reports.py . [--rev HEAD] [--rtol 1e-9]
        [--path validation/nested_random_effects] [--show 8]

Exit status is 0 either way: this is a reading aid for a human deciding what to commit, not a gate.
"""
import argparse
import json
import math
import re
import subprocess
from pathlib import Path

# Keys whose values are expected to differ between two runs on one machine.
NOISE = re.compile(
    r"(seconds|_ms$|_us$|_ns$|millis|elapsed|wall|duration|runtime|time_s$|timing|timestamp|"
    r"generated_at|date$|hostname|hardware|cpu|cores|threads_available|rustc|git_|commit|"
    r"speedup|throughput|per_second|evaluations_per|^head$|working_tree_dirty)",
    re.IGNORECASE,
)


def leaves(value, path=""):
    if isinstance(value, dict):
        for key, child in value.items():
            if NOISE.search(key):
                continue
            yield from leaves(child, f"{path}/{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from leaves(child, f"{path}[{index}]")
    else:
        yield path, value


def differs(old, new, rtol):
    numeric = (int, float)
    if isinstance(old, bool) or isinstance(new, bool):
        return old != new
    if isinstance(old, numeric) and isinstance(new, numeric):
        if math.isnan(old) and math.isnan(new):
            return False
        return abs(old - new) > rtol * max(abs(old), abs(new), 1e-300)
    return old != new


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--rev", default="HEAD")
    parser.add_argument("--rtol", type=float, default=1e-9)
    parser.add_argument("--path", default="validation")
    parser.add_argument("--show", type=int, default=6, help="leaves to print per file")
    args = parser.parse_args()
    root = Path(args.root).resolve()

    changed = subprocess.run(
        ["git", "diff", "--name-only", args.rev, "--", args.path],
        cwd=root, capture_output=True, text=True, check=True).stdout.split()
    reports = [name for name in changed if name.endswith(".json")]
    other = [name for name in changed if not name.endswith(".json")]

    substantive, noise_only, unreadable = [], [], []
    for name in reports:
        path = root / name
        old_text = subprocess.run(["git", "show", f"{args.rev}:{name}"], cwd=root,
                                  capture_output=True, text=True)
        if old_text.returncode or not path.exists():
            substantive.append((name, [("(file)", "added" if path.exists() else "removed", "")]))
            continue
        try:
            old, new = dict(leaves(json.loads(old_text.stdout))), dict(leaves(json.loads(path.read_text())))
        except json.JSONDecodeError:
            unreadable.append(name)
            continue
        moved = []
        for key in sorted(set(old) | set(new)):
            if key not in old or key not in new:
                moved.append((key, old.get(key, "(absent)"), new.get(key, "(absent)")))
            elif differs(old[key], new[key], args.rtol):
                moved.append((key, old[key], new[key]))
        (substantive if moved else noise_only).append((name, moved))

    print(f"{len(reports)} JSON reports differ from {args.rev} under {args.path}: "
          f"{len(substantive)} in substance, {len(noise_only)} in timing/hardware fields only"
          + (f", {len(unreadable)} unreadable" if unreadable else "")
          + (f"; {len(other)} non-JSON files also differ" if other else ""))
    for name, moved in substantive:
        print(f"\n{name}: {len(moved)} leaves")
        for key, old, new in moved[:args.show]:
            if isinstance(old, float) and isinstance(new, float) and old:
                print(f"  {key}: {old!r} -> {new!r}  ({(new - old) / abs(old):+.2e} rel)")
            else:
                print(f"  {key}: {old!r} -> {new!r}")
        if len(moved) > args.show:
            print(f"  ... {len(moved) - args.show} more")
    if noise_only:
        print("\nTiming/hardware only (safe to revert):")
        for name, _ in noise_only:
            print(f"  {name}")


if __name__ == "__main__":
    main()
