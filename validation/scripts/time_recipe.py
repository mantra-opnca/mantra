#!/usr/bin/env python3
"""Issue #174: time every line of a justfile recipe, one at a time, the way issues #201 and #224 did
by hand.

Reads the recipe from `just --dump --dump-format json`, runs each command line with the justfile's
shell from the repository root (with the justfile's exported variables), and writes
`target/recipe-timing/<recipe>.json` and a ranked table on stdout. Each line's output goes to
`target/recipe-timing/<recipe>.log`. A failing line stops the run unless `--keep-going`; `--from N`
resumes at line N (1-based, counting command lines only) and `--only REGEX` times the matching lines.

Studies are run as `run_validation.py` runs them: stamped with the tree the run started from, and,
once a line of this run has written the prologue's manifest, on its ready-built programs
(`release.py`). Without the second, every study line builds its own programs through cargo. A
manifest from an earlier run is not trusted; to resume on one, export `MANTRA_VALIDATION_PREBUILT`.

`--footprint` also records, for every line, the files under `validation/` and `fixtures/` it
created or rewrote (by modification time), in `target/recipe-timing/<recipe>.json`: what a parallel
runner needs to know to keep two lines that touch the same layer in order
(`validation/scripts/run_validation.py`).

Usage: time_recipe.py ROOT RECIPE [--from N] [--only REGEX] [--keep-going] [--top K] [--footprint]
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402
import release  # noqa: E402


def recipe_lines(dump, name):
    recipe = dump["recipes"].get(name)
    if recipe is None:
        sys.exit(f"no recipe `{name}`")
    if recipe["parameters"]:
        sys.exit(f"`{name}` takes parameters; time a recipe that does not")
    lines = []
    for fragments in recipe["body"]:
        if any(not isinstance(fragment, str) for fragment in fragments):
            sys.exit(f"`{name}` interpolates a value; not supported")
        text = "".join(fragments)
        stripped = text.strip()
        if not stripped or stripped.startswith("#"):
            continue
        lines.append(stripped.lstrip("@-"))
    return lines


def exported(dump):
    environment = {}
    for name, assignment in dump.get("assignments", {}).items():
        if assignment.get("export"):
            value = assignment["value"]
            if isinstance(value, str):
                environment[name] = value
    return environment


def use_prebuilt(root, environment, since_ns):
    """Name the prologue's manifest in `environment` once this run has written it."""
    if release.PREBUILT in environment:
        return
    manifest = Path(root) / release.MANIFEST
    try:
        written = manifest.stat().st_mtime_ns
    except OSError:
        return
    if written >= since_ns:
        environment[release.PREBUILT] = str(manifest)


WATCHED = ("validation", "fixtures")


def snapshot(root):
    """`{path: mtime_ns}` of every file under the watched directories."""
    found = {}
    for name in WATCHED:
        for directory, _, files in os.walk(root / name):
            for file in files:
                path = os.path.join(directory, file)
                try:
                    found[os.path.relpath(path, root)] = os.stat(path).st_mtime_ns
                except OSError:
                    pass
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("recipe")
    parser.add_argument("--from", dest="start", type=int, default=1)
    parser.add_argument("--only")
    parser.add_argument("--keep-going", action="store_true")
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--footprint", action="store_true")
    arguments = parser.parse_args()
    root = Path(arguments.root).resolve()
    dump = json.loads(
        subprocess.run(
            ["just", "--dump", "--dump-format", "json"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    # just runs recipes in `windows-shell` on Windows (issue #294).
    shell = (dump["settings"].get("windows_shell") if os.name == "nt" else None) or dump["settings"]["shell"]
    command = [shell["command"], *shell["arguments"]] if shell else ["sh", "-cu"]
    # Found on PATH, as just finds it: Windows' own search tries System32 first, where `bash` is WSL's.
    command[0] = shutil.which(command[0]) or command[0]
    environment = {**os.environ, **exported(dump)}
    # Issue #321: every study is stamped with the tree the run started from, asked of git once here.
    environment.setdefault(evidence_provenance.PIN_VARIABLE, evidence_provenance.pin(root))
    since = time.time_ns()
    lines = recipe_lines(dump, arguments.recipe)
    pattern = re.compile(arguments.only) if arguments.only else None
    out = root / "target" / "recipe-timing"
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / f"{arguments.recipe}.log"
    rows = []
    started = time.monotonic()
    with log_path.open("a", newline="\n") as log:
        for number, line in enumerate(lines, 1):
            if number < arguments.start or (pattern and not pattern.search(line)):
                continue
            log.write(f"\n### [{number}] {line}\n")
            log.flush()
            before = snapshot(root) if arguments.footprint else None
            begin = time.monotonic()
            status = subprocess.run([*command, line], cwd=root, env=environment, stdout=log, stderr=log).returncode
            seconds = time.monotonic() - begin
            use_prebuilt(root, environment, since)
            row = {"line": number, "command": line, "seconds": round(seconds, 3), "status": status}
            if before is not None:
                after = snapshot(root)
                row["writes"] = sorted(path for path, mtime in after.items() if before.get(path) != mtime)
            rows.append(row)
            print(f"[{number:3d}/{len(lines)}] {seconds:8.1f} s  exit {status}  {line[:100]}", flush=True)
            if status != 0 and not arguments.keep_going:
                print(f"stopped at line {number}; resume with --from {number}", file=sys.stderr)
                break
    total = time.monotonic() - started
    report = {"recipe": arguments.recipe, "total_seconds": round(total, 1), "lines": rows}
    (out / f"{arguments.recipe}.json").write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(f"\ntotal {total / 60:.1f} min over {len(rows)} lines; slowest:")
    for row in sorted(rows, key=lambda row: -row["seconds"])[: arguments.top]:
        print(f"  {row['seconds']:8.1f} s  [{row['line']}] {row['command'][:110]}")
    failed = [row for row in rows if row["status"] != 0]
    if failed:
        sys.exit(f"{len(failed)} line(s) failed: " + ", ".join(str(row["line"]) for row in failed))


if __name__ == "__main__":
    main()
