#!/usr/bin/env python3
"""Run an on-demand recipe on a clean tree and record what it produced (issue #174).

An on-demand study is not rerun by `just validation`, so nothing notices when the code under it moves
(issue #279). This is how one is run so that its evidence can be trusted and dated:

    run_on_demand.py ROOT RECIPE [RECIPE ...]    run each in turn
    run_on_demand.py ROOT --stale N [--dry-run]  run the recipes whose reports are N or more source
                                                 commits old (needs validation/recipes.json)
    run_on_demand.py ROOT --list                 the recipes it knows and their reports

For each recipe it

1. refuses a tree with uncommitted changes to the code, fixtures, scripts or reports (a report must be
   computed by a revision someone can check out);
2. runs `just RECIPE` and the renderers, and stops on a failing recipe without recording it;
3. finds the reports the run wrote (by modification time) and records, in `validation/provenance.json`,
   the revision, the recipe and the seconds it took, for every report that has no `head` of its own;
4. records the recipe's reports in `validation/recipes.json`, so `--stale` can rerun a recipe when
   `evidence_age.py` shows a report behind.

Nothing here edits a report. The sidecar and the recipe map are committed with the reports. A recipe
that needs a tool this machine does not have (R, FeRx, PharmPy) fails by name, and the failure is
printed, never hidden: a study that cannot be rerun here is listed as blocked, not skipped.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_age  # noqa: E402
import evidence_provenance  # noqa: E402

PROVENANCE = "validation/provenance.json"
RECIPES = "validation/recipes.json"
WATCHED = ("validation", "fixtures")


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout


def dirty(root):
    """Uncommitted changes to what a result depends on (code, fixtures, scripts), not to reports."""
    paths = [*evidence_provenance.CODE_PATHS, *evidence_provenance.SCRIPT_PATHS]
    return git(root, "status", "--porcelain", "--", *paths).strip()


def snapshot(root):
    found = {}
    for name in WATCHED:
        for directory, _, files in os.walk(root / name):
            for file in files:
                path = os.path.join(directory, file)
                found[os.path.relpath(path, root)] = os.stat(path).st_mtime_ns
    return found


def load(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def own_stamp(path):
    return evidence_provenance.read_stamp(path) is not None or evidence_age.legacy_revision(path) is not None


def run_recipe(root, recipe, timeout):
    """The exit code of `just RECIPE`, or None when it ran past `timeout` seconds (its processes are killed)."""
    process = subprocess.Popen(["just", recipe], cwd=root, start_new_session=True)
    try:
        return process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        return None


def run(root, recipe, timeout=None):
    head = git(root, "rev-parse", "HEAD").strip()
    before = snapshot(root)
    started = time.monotonic()
    print(f"== just {recipe}", flush=True)
    code = run_recipe(root, recipe, timeout)
    if code != 0:
        return {"recipe": recipe, "ok": False, "exit": "timeout" if code is None else code}
    # A page that cannot be rendered yet (another recipe's report is not written, or a renderer's
    # assertion says the rerun contradicts the page) is reported at the end, not a reason to lose
    # this recipe's reports: they are already written, and `just check-renders` is the gate.
    rendered = subprocess.run([sys.executable, str(root / "validation/scripts/render_all.py"), str(root)], cwd=root).returncode == 0
    seconds = round(time.monotonic() - started, 1)
    after = snapshot(root)
    written = sorted(path for path, mtime in after.items() if before.get(path) != mtime and evidence_age.is_report(path))
    provenance = load(root / PROVENANCE, {"reports": {}})
    stamp = {
        "head": head,
        "recipe": recipe,
        "finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        # a recipe that rewrites fixtures leaves the code paths changed: no revision reproduces it
        "working_tree_dirty": bool(dirty(root)),
    }
    for path in written:
        if not own_stamp(root / path):
            provenance["reports"][path] = stamp
    (root / PROVENANCE).write_text(json.dumps(provenance, indent=1, sort_keys=True) + "\n")
    recipes = load(root / RECIPES, {"recipes": {}})
    recipes["recipes"][recipe] = {"reports": written, "seconds": seconds, "head": head}
    (root / RECIPES).write_text(json.dumps(recipes, indent=1, sort_keys=True) + "\n")
    return {"recipe": recipe, "ok": True, "reports": len(written), "seconds": seconds, "rendered": rendered}


def stale(root, threshold):
    """Recipes with a report at least `threshold` source commits behind."""
    mapping = load(root / RECIPES, {"recipes": {}})["recipes"]
    owner = {path: recipe for recipe, entry in mapping.items() for path in entry["reports"]}
    behind = {}
    for since, layer, name, *_ in evidence_age.rows(root):
        path = f"validation/{layer}/{name}"
        if since >= threshold and path in owner:
            behind[owner[path]] = max(behind.get(owner[path], 0), since)
    return behind


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root")
    parser.add_argument("recipes", nargs="*")
    parser.add_argument("--stale", type=int, metavar="N")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--keep-going", action="store_true", help="continue past a failing recipe")
    parser.add_argument("--timeout", type=int, metavar="SECONDS", help="kill a recipe that runs longer and count it failed")
    arguments = parser.parse_args()
    root = Path(arguments.root).resolve()
    if not arguments.list and not arguments.dry_run and (reason := dirty(root)):
        sys.exit(f"the tree has uncommitted changes to code, fixtures or scripts; commit them first:\n{reason}")
    if arguments.list:
        for recipe, entry in sorted(load(root / RECIPES, {"recipes": {}})["recipes"].items()):
            print(f"{recipe}: {len(entry['reports'])} reports, {entry['seconds']} s at {entry['head'][:10]}")
        return
    recipes = list(arguments.recipes)
    if arguments.stale is not None:
        behind = stale(root, arguments.stale)
        recipes += [recipe for recipe in sorted(behind, key=lambda r: -behind[r]) if recipe not in recipes]
        print("stale recipes:", ", ".join(f"{r} ({behind[r]})" for r in recipes) or "none")
    if arguments.dry_run or not recipes:
        return
    outcomes = []
    for recipe in recipes:
        outcome = run(root, recipe, arguments.timeout)
        outcomes.append(outcome)
        if not outcome["ok"] and not arguments.keep_going:
            break
    failed = [o for o in outcomes if not o["ok"]]
    unrendered = [o for o in outcomes if o["ok"] and not o["rendered"]]
    for outcome in outcomes:
        print(f"{'ok  ' if outcome['ok'] else 'FAIL'} {outcome['recipe']}" + (f" ({outcome['reports']} reports, {outcome['seconds']} s{'' if outcome['rendered'] else ', PAGES NOT RENDERED'})" if outcome["ok"] else f" (exit {outcome['exit']})"))
    if failed or unrendered:
        sys.exit(f"{len(failed)} recipe(s) failed, {len(unrendered)} left pages unrendered (run `just render` and read the renderer's message)")


if __name__ == "__main__":
    main()
