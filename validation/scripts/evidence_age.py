#!/usr/bin/env python3
"""How old each on-demand report is, in commits to the source it was computed from (issue #279).

`just validation` reruns part of the evidence on every commit. The rest is on demand: a study is
run once, its report committed, and nothing reruns it when the code under it moves. This lists
those reports with the revision each was computed at and how many commits have touched
`crates/*/src` since, oldest first. It is a listing, not a gate: a report is not wrong for being
old, and a commit that touches the source need not move it.

The revision is the report's own stamp where it has one (`evidence_provenance.py`), an older
study's `commit` or `study_commit` field where it has that, and otherwise the last commit that
changed the file's content, found by following pure renames. That last one is an upper bound on
the revision: the study ran at or before it.

A report with no stamp of its own gets one from `run_on_demand.py`, which runs an on-demand recipe on
a clean tree and records the revision in `validation/provenance.json` (a sidecar: nothing edits the
report).

Which reports are on demand is not kept by hand. `just validation` calls `--begin-validation`
first and `--record-validation` last, and the second writes `validation/every_commit_reports.txt`:
every report file the recipe wrote. Anything else is on demand. That file changes only when the
recipe's output set does, so its diff shows a study entering or leaving the every-commit tier.
A golden file a test compares against is neither rerun nor on demand; it is listed as on demand.

Usage:
    evidence_age.py [ROOT] [--path PREFIX] [--min-commits N] [--by-layer] [--all]
    evidence_age.py ROOT --begin-validation
    evidence_age.py ROOT --record-validation
"""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

EVERY_COMMIT = "validation/every_commit_reports.txt"
# Revisions `run_on_demand.py` recorded for reports that carry no stamp of their own (issue #174).
SIDECAR = "validation/provenance.json"
BEGIN_MARKER = "target/validation-begin"
SOURCE = ":(glob)crates/*/src/**"
LEGACY_KEYS = ("head", "commit", "study_commit")
REVISION = re.compile(r"[0-9a-f]{7,40}")


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout


def is_report(path):
    """A JSON document under a layer of `validation/` that is not an input: a file directly under
    `validation/` (`index.json`) is a catalog, not a report."""
    parts = Path(path).parts
    return path.endswith((".json", ".jsonl")) and "fixtures" not in parts and len(parts) > 2


def report_files(root):
    listed = git(root, "ls-files", "-co", "--exclude-standard", "--", "validation").splitlines()
    return sorted(path for path in listed if is_report(path) and (root / path).is_file())


def begin_validation(root):
    marker = root / BEGIN_MARKER
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_bytes(str(time.time_ns()).encode())


def record_validation(root):
    marker = root / BEGIN_MARKER
    if not marker.exists():
        sys.exit(f"{BEGIN_MARKER} is missing: `--record-validation` closes a run that `--begin-validation` opened")
    begun = int(marker.read_text())
    written = [path for path in report_files(root) if (root / path).stat().st_mtime_ns >= begun]
    (root / EVERY_COMMIT).write_bytes("".join(f"{path}\n" for path in written).encode())
    print(f"evidence_age: `just validation` wrote {len(written)} report files; listed in {EVERY_COMMIT}")


def every_commit_reports(root):
    path = root / EVERY_COMMIT
    return set(path.read_text().split()) if path.exists() else None


def last_content_commits(root, wanted):
    """`{path: (commit, date)}`: the newest commit that changed each file's content.

    One pass over the history of `validation/`. A pure rename (`R100`) is not a change of content,
    so the search for that file continues under its old name.
    """
    log = git(root, "log", "--format=%x00%H %ad", "--date=short", "--name-status", "-M", "--", "validation")
    found, alias = {}, {path: path for path in wanted}
    for entry in log.split("\x00")[1:]:
        header, *changes = entry.strip().splitlines()
        commit, date = header.split()
        for change in changes:
            if not change.strip():
                continue
            status, *paths = change.split("\t")
            name = paths[-1]
            tracked = alias.get(name)
            if tracked is None or tracked in found:
                continue
            if status == "R100":
                alias[paths[0]] = tracked
            else:
                found[tracked] = (commit, date)
    return found


def legacy_revision(path):
    """An older study's own revision field, where the report has one."""
    raw = path.read_bytes()
    if not any(f'"{key}"'.encode() in raw for key in LEGACY_KEYS):
        return None
    try:
        report = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(report, dict):
        return None
    for key in LEGACY_KEYS:
        value = report.get(key)
        if isinstance(value, str) and REVISION.fullmatch(value):
            return value
    return None


class Revisions:
    """Resolves a revision once: its full name, its date, and the source commits since."""

    def __init__(self, root):
        self.root, self.cache = root, {}

    def lookup(self, revision):
        if revision not in self.cache:
            try:
                full, date = git(self.root, "show", "-s", "--format=%H %ad", "--date=short", f"{revision}^{{commit}}").split()
                since = int(git(self.root, "rev-list", "--count", f"{full}..HEAD", "--", SOURCE))
                self.cache[revision] = (full, date, since)
            except subprocess.CalledProcessError:
                self.cache[revision] = None
        return self.cache[revision]


def sidecar_revisions(root):
    """`{report path: revision}` that `run_on_demand.py` recorded."""
    path = root / SIDECAR
    if not path.exists():
        return {}
    return {name: entry["head"] for name, entry in json.loads(path.read_text()).get("reports", {}).items() if entry.get("head")}


def rows(root, prefix=None, include_every_commit=False):
    """One row per report: `(source commits since, layer, name, revision, how known, date, tier)`."""
    every_commit = every_commit_reports(root)
    files = [path for path in report_files(root) if prefix is None or path.startswith(prefix)]
    if not include_every_commit and every_commit is not None:
        files = [path for path in files if path not in every_commit]
    committed = last_content_commits(root, files)
    recorded = sidecar_revisions(root)
    revisions = Revisions(root)
    out = []
    for path in files:
        stamp = evidence_provenance.read_stamp(root / path)
        candidates = []
        if stamp:
            candidates.append((stamp[0], "stamped, uncommitted code" if stamp[1] else "stamped"))
        elif path in recorded:
            candidates.append((recorded[path], "recorded by run_on_demand.py"))
        else:
            legacy = legacy_revision(root / path)
            if legacy:
                candidates.append((legacy, "own revision field"))
        if path in committed:
            candidates.append((committed[path][0], "last commit to the file"))
        resolved = next(((revisions.lookup(revision), how) for revision, how in candidates if revisions.lookup(revision)), None)
        layer, _, name = path.removeprefix("validation/").partition("/")
        tier = "every commit" if every_commit is not None and path in every_commit else "on demand"
        if resolved is None:
            out.append((-1, layer, name, "", "not committed", "", tier))
            continue
        (full, date, since), how = resolved
        out.append((since, layer, name, full[:10], how, date, tier))
    return sorted(out, key=lambda row: (-row[0], row[1], row[2]))


def print_table(header, body):
    widths = [max(len(str(row[i])) for row in [header, *body]) for i in range(len(header))]
    for row in [header, *body]:
        print("  ".join(str(cell).ljust(width) for cell, width in zip(row, widths)).rstrip())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--begin-validation", action="store_true")
    parser.add_argument("--record-validation", action="store_true")
    parser.add_argument("--path", help="only reports under this path")
    parser.add_argument("--min-commits", type=int, default=0, help="only reports at least this many source commits old")
    parser.add_argument("--by-layer", action="store_true", help="one line per layer: its oldest report")
    parser.add_argument("--all", action="store_true", help="include the reports `just validation` rewrites")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if args.begin_validation:
        return begin_validation(root)
    if args.record_validation:
        return record_validation(root)

    if every_commit_reports(root) is None:
        print(f"{EVERY_COMMIT} is missing, so every report is listed; `just validation` writes it.\n")
    table = [row for row in rows(root, args.path, args.all) if row[0] >= args.min_commits or row[0] < 0]
    head = git(root, "rev-parse", "--short=10", "HEAD").strip()
    if args.by_layer:
        layers = {}
        for since, layer, name, revision, how, date, _ in table:
            entry = layers.setdefault(layer, [0, since, name, revision, date])
            entry[0] += 1
        body = [(oldest, layer, count, name, revision, date) for layer, (count, oldest, name, revision, date) in layers.items()]
        print_table(("source commits since", "layer", "reports", "oldest report", "revision", "date"), sorted(body, key=lambda row: (-row[0], row[1])))
    else:
        header = ("source commits since", "layer", "report", "revision", "known from", "date") + (("tier",) if args.all else ())
        print_table(header, [row if args.all else row[:6] for row in table])
    print(f"\n{len(table)} reports; source commits are those touching `crates/*/src` up to {head}.")


if __name__ == "__main__":
    main()
