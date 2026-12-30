#!/usr/bin/env python3
"""Render the implicit solvers' cost (issue #476, slice 3) into `validation/ode_solver_cost/README.md`
from the report `implicit_solver_cost.py` wrote; a smoke report goes to `README.smoke.md`. Every arm is
read against the default's: its time, and whether it found the same objective.

    uv run python3 validation/scripts/render_implicit_solver_cost.py --mode smoke|full [ROOT] [--check]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_tier  # noqa: E402
from readme_blocks import table  # noqa: E402

LAYER, STEM = "validation/ode_solver_cost", "implicit_solver_cost"
TITLE, RECIPE = "The implicit side of an ODE fit (issue #476)", "implicit-solver-cost"
STIFF_ARMS = ("today", "rodas4_jet")
AGREEMENT = 1e-6


def median(values):
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def judged(arms, name):
    """The arm's cost against the first one's, and whether it found the same objective."""
    first = next(iter(arms.values()))
    arm = arms[name]
    if "failure" in arm:
        return "", arm["failure"].replace("|", "/")
    seconds = f"{median(arm['seconds']):.2f}"
    if arm is first or "failure" in first:
        return seconds, ""
    ratio = median(arm["seconds"]) / median(first["seconds"])
    off = abs(arm["objective"] - first["objective"])
    same = off <= AGREEMENT * max(1.0, abs(first["objective"]))
    return seconds, f"{ratio:.2f}x" + ("" if same else f", objective {arm['objective'] - first['objective']:+.1e}")


def described(run):
    return f"`{(run.get('head') or 'unknown')[:8]}`, {run['total_seconds'] / 60:.0f} minutes"


def blocks(report):
    rows = []
    for r in report["stiff"]:
        cells = [f"`{r['case']}`", f"`{r['optimizer']}`"]
        for name in STIFF_ARMS:
            seconds, note = judged(r["arms"], name)
            ending = r["arms"][name]
            cells += [seconds, "" if "failure" in ending else
                      f"{ending['iterations']}{'' if ending['converged'] else ' (not converged)'}"]
        rows.append([*cells, judged(r["arms"], "rodas4_jet")[1] or judged(r["arms"], "today")[1]])
    first = table(["model", "optimizer", "today, s", "iterations", "`rodas4_jet`, s", "iterations",
                   "`rodas4_jet` against today"], ["---"] * 2 + ["---:"] * 4 + ["---"], rows)
    rows = []
    for r in report["networks"]:
        if "failure" in r:
            rows.append([r["case"], "", "", "import", "", r["failure"].replace("|", "/")])
            continue
        for name in r["arms"]:
            seconds, note = judged(r["arms"], name)
            rows.append([r["case"], str(r["states"]), str(r["estimated"]), name, seconds, note])
    second = table(["problem", "states", "estimated", "arm", "seconds", "against dense, forward"],
                   ["---", "---:", "---:", "---", "---:", "---"], rows)
    where = f"Run at {described(report)}."
    if "networks_run" in report:
        where += f" The networks were run again at {described(report['networks_run'])}."
    return {"implicit-provenance": where, "implicit-stiff": first, "implicit-networks": second}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    parser.add_argument("--check", action="store_true", help="fail when the page is out of date, writing nothing")
    args = parser.parse_args()
    layer = Path(args.root) / LAYER
    report = json.loads(evidence_tier.report_path(layer / "reports", STEM, args.mode).read_text())
    if args.check:
        evidence_tier.check_readme_blocks(layer, args.mode, blocks(report), TITLE, RECIPE,
                                          f"render_implicit_solver_cost.py --mode {args.mode}")
    else:
        evidence_tier.splice_readme_blocks(layer, args.mode, blocks(report), TITLE, RECIPE)


if __name__ == "__main__":
    main()
