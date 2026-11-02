#!/usr/bin/env python3
"""Run an on-demand recipe on a clean tree and record what it produced (issue #174).

An on-demand study is not rerun by `just validation`, so nothing notices when the code under it moves
(issue #279). This is how one is run so that its evidence can be trusted and dated:

    run_on_demand.py ROOT RECIPE [RECIPE ...]    run each in turn
    run_on_demand.py ROOT --stale N [--dry-run]  run the recipes whose reports are N or more source
                                                 commits old (needs validation/recipes.json)
    run_on_demand.py ROOT --class core,default [--budget MIN] [--dry-run]
                                                 every recipe of those classes, the oldest first, up to a budget
    run_on_demand.py ROOT --list                 the recipes, their class, their reports and what they cost

A recipe has a class in `validation/on_demand.json` (what a rerun tells us, and what it costs):
`core` and `default` are the ones a sweep runs, `record` and `heavy` are named, never swept.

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

MANIFEST = "validation/on_demand.json"
PROVENANCE = "validation/provenance.json"
RECIPES = "validation/recipes.json"
WATCHED = ("validation", "fixtures")


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout


def dirty(root):
    """Uncommitted changes to what a result depends on (code, fixtures, scripts), not to reports."""
    paths = [*evidence_provenance.CODE_PATHS, *evidence_provenance.SCRIPT_PATHS]
    return git(root, "--no-optional-locks", "status", "--porcelain", "--", *paths).strip()


def snapshot(root):
    found = {}
    for name in WATCHED:
        for directory, _, files in os.walk(root / name):
            for file in files:
                path = os.path.join(directory, file)
                found[Path(os.path.relpath(path, root)).as_posix()] = os.stat(path).st_mtime_ns
    return found


def load(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def own_stamp(path):
    return evidence_provenance.read_stamp(path) is not None or evidence_age.legacy_revision(path) is not None


def run_recipe(root, recipe, timeout):
    """The exit code of `just RECIPE`, or None when it ran past `timeout` seconds (its processes are killed)."""
    if os.name == "nt":
        # Issue #294: no sessions or process groups to signal; taskkill ends the whole tree.
        process = subprocess.Popen(["just", recipe], cwd=root, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    else:
        process = subprocess.Popen(["just", recipe], cwd=root, start_new_session=True)
    try:
        return process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
        else:
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        return None


def run(root, recipe, timeout=None):
    head = git(root, "rev-parse", "HEAD").strip()
    before = snapshot(root)
    started = time.monotonic()
    print(f"== just {recipe}", flush=True)
    code = run_recipe(root, recipe, timeout)
    # A gate that fails by design, documented in the manifest, still wrote the evidence it judged.
    known = "known_gate_failure" in manifest(root)["recipes"].get(recipe, {})
    if code is None or (code != 0 and not known):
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
    (root / PROVENANCE).write_bytes((json.dumps(provenance, indent=1, sort_keys=True) + "\n").encode())
    recipes = load(root / RECIPES, {"recipes": {}})
    recipes["recipes"][recipe] = {"reports": written, "seconds": seconds, "head": head}
    (root / RECIPES).write_bytes((json.dumps(recipes, indent=1, sort_keys=True) + "\n").encode())
    return {"recipe": recipe, "ok": True, "reports": len(written), "seconds": seconds, "rendered": rendered,
            "documented_gate_failure": code != 0}


def manifest(root):
    return load(root / MANIFEST, {"classes": {}, "not_studies": [], "recipes": {}})


UNKNOWN_MINUTES = 5.0


def minutes(root, recipe):
    """What a recipe cost the last time it ran, or a stand-in when it never ran here."""
    entry = load(root / RECIPES, {"recipes": {}})["recipes"].get(recipe)
    return entry["seconds"] / 60 if entry else UNKNOWN_MINUTES


def of_classes(root, classes, budget=None):
    """The recipes of `classes` that take no arguments, never-run ones first and then the oldest run,
    kept to `budget` minutes in that order."""
    recorded = load(root / RECIPES, {"recipes": {}})["recipes"]
    chosen = [
        name for name, entry in manifest(root)["recipes"].items()
        if entry["class"] in classes and not entry.get("args")
    ]
    def when(name):
        """Never run first, then by the commit date the run was at."""
        if name not in recorded:
            return (0, 0, name)
        stamp = git(root, "show", "-s", "--format=%ct", recorded[name]["head"]).strip()
        return (1, int(stamp), name)

    chosen.sort(key=when)
    kept, total = [], 0.0
    for name in chosen:
        cost = minutes(root, name)
        if budget is not None and total + cost > budget:
            continue
        kept.append(name)
        total += cost
    return kept, total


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
    parser.add_argument("--class", dest="classes", metavar="LIST", help="comma-separated classes of validation/on_demand.json (core, default, record, heavy)")
    parser.add_argument("--budget", type=float, metavar="MINUTES", help="with --class: stop adding recipes past this many minutes (a recipe never run counts as %g)" % UNKNOWN_MINUTES)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--keep-going", action="store_true", help="continue past a failing recipe")
    parser.add_argument("--timeout", type=int, metavar="SECONDS", help="kill a recipe that runs longer and count it failed")
    arguments = parser.parse_args()
    root = Path(arguments.root).resolve()
    if not arguments.list and not arguments.dry_run and (reason := dirty(root)):
        sys.exit(f"the tree has uncommitted changes to code, fixtures or scripts; commit them first:\n{reason}")
    if arguments.list:
        recorded = load(root / RECIPES, {"recipes": {}})["recipes"]
        for recipe, entry in sorted(manifest(root)["recipes"].items()):
            ran = recorded.get(recipe)
            took = f"{len(ran['reports'])} reports, {ran['seconds'] / 60:.1f} min at {ran['head'][:10]}" if ran else "not run here"
            print(f"{recipe}: {entry['class']}{', takes arguments' if entry.get('args') else ''}; {took}")
        return
    recipes = list(arguments.recipes)
    classes = set(arguments.classes.split(",")) if arguments.classes else None
    if arguments.stale is not None:
        behind = stale(root, arguments.stale)
        wanted = classes or {"core", "default"}
        entries = manifest(root)["recipes"]
        picked = [r for r in sorted(behind, key=lambda r: -behind[r])
                  if entries.get(r, {}).get("class") in wanted and not entries.get(r, {}).get("args")]
        recipes += [recipe for recipe in picked if recipe not in recipes]
        print("stale recipes:", ", ".join(f"{r} ({behind[r]})" for r in picked) or "none")
    elif classes:
        chosen, total = of_classes(root, classes, arguments.budget)
        recipes += [recipe for recipe in chosen if recipe not in recipes]
        print(f"{len(chosen)} recipes of class {','.join(sorted(classes))}, about {total:.0f} min:", ", ".join(chosen) or "none")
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
        print(f"{'ok  ' if outcome['ok'] else 'FAIL'} {outcome['recipe']}" + (f" ({outcome['reports']} reports, {outcome['seconds']} s{'' if outcome['rendered'] else ', PAGES NOT RENDERED'}{', its documented gate fails' if outcome['documented_gate_failure'] else ''})" if outcome["ok"] else f" (exit {outcome['exit']})"))
    if failed or unrendered:
        sys.exit(f"{len(failed)} recipe(s) failed, {len(unrendered)} left pages unrendered (run `just render` and read the renderer's message)")


if __name__ == "__main__":
    main()
