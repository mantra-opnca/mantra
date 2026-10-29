#!/usr/bin/env python3
"""Render `validation/occasion_metric_density/README.md` from its report (issue #185).

Fails unless the report is stamped at a clean tree, covers exactly the preregistered fixtures and
densities, and its decision is the preregistered rule's (`occasion_metric_density.decide`, applied
again here). `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_occasion_metric_density.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from occasion_metric_density import decide  # noqa: E402
from readme_blocks import render, table  # noqa: E402


def fail(message):
    raise SystemExit(f"render_occasion_metric_density: {message}")


def num(value, digits=4):
    return "—" if value is None else f"{value:.{digits}g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "occasion_metric_density"
    prereg = json.loads((layer / "preregistration.json").read_text())
    report = json.loads((layer / "reports" / "occasion_metric_density.json").read_text())
    if report.get("working_tree_dirty") is not False or not report.get("head"):
        fail("the report is not stamped at a clean tree")
    ids = [f["id"] for f in prereg["fixtures"]]
    if list(report["fixtures"]) != ids:
        fail(f"the report's fixtures {list(report['fixtures'])} are not the preregistered {ids}")
    for fixture, runs in report["fixtures"].items():
        if sorted(runs) != sorted(prereg["densities"]):
            fail(f"{fixture} ran {sorted(runs)}, not {prereg['densities']}")
    gates = decide(prereg, report["fixtures"])
    if gates != report["gates"]:
        fail(f"the report's gates are not the rule's: report {report['gates']['decision']}, rule {gates['decision']}")

    rows = []
    for fixture, runs in report["fixtures"].items():
        for density in prereg["densities"]:
            r = runs[density]
            counters = r.get("counters") or {}
            rows.append([
                f"`{fixture}`", density,
                "failed" if "failed" in r else ("yes" if r["converged"] else "**no**"),
                str(r["iterations"]) if r["iterations"] is not None else "—",
                num(r["objective"], 10),
                num(r.get("final_gradient_norm"), 3),
                str(counters.get("objective_evaluations", "—")),
                str(counters.get("inner_newton_iterations", "—")),
                f"{r['wall_seconds']:.1f}",
            ])
    runs_table = table(
        ["fixture", "metric", "converged", "iterations", "objective", "final gradient norm",
         "objective evaluations", "inner Newton iterations", "wall (s)"],
        ["---", "---", "---", "---:", "---:", "---:", "---:", "---:", "---:"], rows)
    rule = prereg["rule"]
    wall = gates["benefit"]["wall_seconds_where_both_converge"]
    gate_rows = [
        [f"1. objectives agree within {rule['objective_tolerance']:g}", "pass" if gates["agree"]["pass"] else "**fail**",
         "; ".join(f"`{r['fixture']}` {r['difference']:+.2e}" for r in gates["agree"]["rows"]) or "—"],
        [f"2. dense iterations at most {rule['iteration_ratio_limit']:g}x", "pass" if gates["iterations"]["pass"] else "**fail**",
         "; ".join(f"`{r['fixture']}` {r['ratio']:.2f}" for r in gates["iterations"]["rows"]) or "—"],
        ["3. dense converges wherever block-diagonal does", "pass" if gates["no_loss"]["pass"] else "**fail**",
         ", ".join(f"`{f}`" for f in gates["no_loss"]["lost"]) or "no fixture lost"],
        ["4. less wall time, or SHASH converges only under dense", "pass" if gates["benefit"]["pass"] else "**fail**",
         f"wall {wall['dense']:.1f} s dense vs {wall['block-diagonal']:.1f} s block-diagonal where both converge; "
         f"SHASH {'gained' if gates['benefit']['shash_gained'] else 'not gained'}"],
    ]
    gate_table = table(["condition", "outcome", "rows"], ["---", "---", "---"], gate_rows)
    outcome = (f"**Decision: `{gates['decision']}`** is the default occasion metric under the preregistered rule "
               f"({len(gates['both_converged'])} of {len(ids)} fixtures converged under both).")
    stamp = f"Computed at `{report['head'][:10]}` (clean tree), {report['threads']} threads, one fit at a time."
    render(layer / "README.md", {"stamp": stamp, "outcome": outcome, "gates": gate_table, "runs": runs_table},
           args.check, "python3 validation/scripts/render_occasion_metric_density.py")


if __name__ == "__main__":
    main()
