#!/usr/bin/env python3
"""Run every registered README renderer (issue #174): `validation/renderers.json`.

    render_all.py [ROOT] --check     fail when any page is not what its reports render to
    render_all.py [ROOT]             rewrite every page from its reports

A README's numbers are rendered from the committed reports by a script with a `--check`, so a page
cannot state what its report does not. This is the one place those scripts are listed:
`just check-renders` (part of `just check`) runs it with `--check`, `just validation` runs it in
write mode just before its gate, and after an on-demand study, `just render` brings its pages up
to date. A registry entry has `script` (under `validation/scripts/`, or a path under `validation/`),
`args` (e.g. `--mode full`), `write` (false for a script whose write mode runs a study: its own
recipe writes it, and only its check is run here) and `needs` (reports, relative to the root, that an
on-demand study writes: in write mode the renderer waits for its first run, and `--check` fails on a
missing one).

`--list-unregistered` names each `render_*.py` the registry misses, and `--check` fails on it too,
so a new renderer cannot go unrun. A check runs the scripts in parallel; writing runs them one at a
time, since several write the same page.
"""

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path

REGISTRY = "validation/renderers.json"
# Run by name, not by the pattern: not renderers of a README from reports.
NOT_RENDERERS = {"render_all.py"}


def unregistered(root, registry):
    named = {Path(entry["script"]).name for entry in registry}
    found = {path.name for path in (root / "validation" / "scripts").glob("render_*.py")}
    return sorted(found - named - NOT_RENDERERS)


def command(root, entry, check):
    script = entry["script"]
    path = root / "validation" / ("scripts" if "/" not in script else "") / script
    arguments = [sys.executable, str(path), str(root), *entry.get("args", [])]
    if check:
        arguments.append("--check")
    return arguments


def run(root, entry, check):
    environment = {
        **os.environ,
        "MPLBACKEND": "Agg",
        "MPLCONFIGDIR": os.environ.get("MPLCONFIGDIR", "/tmp/mantra-matplotlib"),
        "MATPLOTLIBRC": str(root / "validation" / "matplotlibrc"),
        "SOURCE_DATE_EPOCH": "0",
    }
    completed = subprocess.run(
        command(root, entry, check), cwd=root, env=environment, capture_output=True, text=True
    )
    return entry["script"], completed.returncode, (completed.stderr or completed.stdout).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--list-unregistered", action="store_true")
    arguments = parser.parse_args()
    root = Path(arguments.root).resolve()
    registry = json.loads((root / REGISTRY).read_text())
    missing = unregistered(root, registry)
    if arguments.list_unregistered:
        print("\n".join(missing))
        return
    if missing:
        sys.exit("renderers not in validation/renderers.json: " + ", ".join(missing))
    todo = [entry for entry in registry if arguments.check or entry.get("write", True)]
    if not arguments.check:
        waiting = [entry for entry in todo if not all((root / need).is_file() for need in entry.get("needs", []))]
        todo = [entry for entry in todo if entry not in waiting]
        for entry in waiting:
            print(f"render_all: {entry['script']} waits for its first run ({', '.join(entry['needs'])})")
    failures = []
    # A check only reads, so its renderers run side by side. Several renderers write one page (the
    # generic_ode_speed README has three), and two writing it at once read each other's half-written
    # page or lose a block, so writing runs one renderer at a time.
    workers = min(8, os.cpu_count() or 1) if arguments.check else 1
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for script, code, message in pool.map(lambda entry: run(root, entry, arguments.check), todo):
            if code != 0:
                failures.append(f"{script}: {message.splitlines()[-1] if message else 'failed'}")
    if failures:
        sys.exit("renderers failed:\n  " + "\n  ".join(failures))
    verb = "up to date" if arguments.check else "rendered"
    print(f"render_all: {len(todo)} renderers {verb}")


if __name__ == "__main__":
    main()
