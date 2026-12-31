#!/usr/bin/env python3
"""Render `validation/structured_optimizers/README.md` from its report (issue #314).

The report is the on-demand study `cargo run --release -p mantra-fit --example
structured_optimizers_study` writes: every optimizer that fits a marginal objective (the population
searches polished), on each structure's acceptance cohort, against `rtr`'s fit of the same cohort.
Fails unless the report is stamped at a clean tree, every pair the catalog lists ran, every other pair
was refused by name, and no optimizer reported convergence outside the declared objective agreement of
`rtr` (issue #494), the joint step's own stationary point apart. `--check` writes nothing
and fails when the page is out of date.

    python3 validation/scripts/render_structured_optimizers.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

# How far above rtr's optimum the joint step's own stationary point may lie, in nats: the bound of
# `crates/mantra-fit/tests/structured_optimizers.rs`.
JOINT = "joint-simultaneous"
JOINT_GAP = 5e-3
STRUCTURES = ["occasion", "group", "group_occasion", "group_chain"]


def fail(message):
    raise SystemExit(f"render_structured_optimizers: {message}")


def take_refusals(report):
    """The optimizers the catalog does not list for a structure, taken out of the report's rows: each
    must have refused it by name. Returns `{optimizer: [structures]}`."""
    refused = {}
    for case in report["cases"]:
        kept = []
        for row in case["rows"]:
            if row["optimizer"] == "rtr" or row["listed"]:
                kept.append(row)
                continue
            if not (row.get("error") or "").startswith("unsupported feature: "):
                fail(f"{case['structure']} {row['optimizer']}: the catalog does not list the pair, and it "
                     f"was not refused by name: {row.get('error')}")
            refused.setdefault(row["optimizer"], []).append(case["structure"])
        case["rows"] = kept
    return refused


def refusals(refused):
    """The sentence that names them, for the outcome block."""
    if not refused:
        return ""
    named = "; ".join(f"`{optimizer}` on " + ", ".join(f"`{s}`" for s in structures)
                      for optimizer, structures in refused.items())
    return f" Not listed in the catalog, refused by name and not counted: {named}."


def reaches(row, report):
    """Whether a row reached rtr's optimum by the study's rule."""
    return (
        row.get("error") is None
        and row["converged"]
        and abs(row["objective_gap"]) <= report["objective_agreement"]
    )


def ends_at_its_own_point(row, report):
    """Whether the joint step converged at its own stationary point, near rtr's optimum."""
    return (row["optimizer"] == JOINT and row.get("error") is None and row["converged"]
            and -report["objective_agreement"] <= row["objective_gap"] <= JOINT_GAP)


def verify(report):
    if report.get("working_tree_dirty") is not False or not report.get("head"):
        fail("the report is not stamped at a clean tree")
    if [case["structure"] for case in report["cases"]] != STRUCTURES:
        fail(f"the report's structures are not {STRUCTURES}")
    for case in report["cases"]:
        for row in case["rows"]:
            if row["optimizer"] == "rtr":
                if not row["converged"]:
                    fail(f"{case['structure']}: rtr did not converge")
                continue
            if row.get("error") is not None:
                fail(f"{case['structure']} {row['optimizer']}: did not run: {row.get('error')}")
            if row["converged"] and not reaches(row, report) and not ends_at_its_own_point(row, report):
                fail(f"{case['structure']} {row['optimizer']}: reports convergence "
                     f"{row['objective_gap']:+.2e} nats from rtr's optimum")


def mark(value):
    return "yes" if value else "**no**"


def runs_table(report):
    rows = []
    for case in report["cases"]:
        for row in case["rows"]:
            rows.append([
                f"`{case['structure']}`",
                f"`{row['optimizer']}`",
                mark(row["converged"]),
                f"{row['objective_gap']:+.2e}",
                f"{row['largest_chart_difference']:.2e}",
                str(row["iterations"]),
                f"{row['final_gradient_norm']:.2e}",
                f"{row['wall_seconds']:.2f}",
            ])
    return table(
        ["structure", "optimizer", "converged", "objective − rtr", "largest chart difference",
         "iterations", "final gradient norm", "wall (s)"],
        ["---", "---", "---", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )


def catalog_table(report):
    optimizers = []
    for case in report["cases"]:
        for row in case["rows"]:
            if row["optimizer"] != "rtr" and row["optimizer"] not in optimizers:
                optimizers.append(row["optimizer"])
    rows = []
    for optimizer in optimizers:
        cells = [f"`{optimizer}`"]
        for case in report["cases"]:
            row = next(r for r in case["rows"] if r["optimizer"] == optimizer)
            cells.append("reaches it" if reaches(row, report)
                         else "its own point" if ends_at_its_own_point(row, report) else "stops short")
        rows.append(cells)
    return table(["optimizer", *[f"`{s}`" for s in STRUCTURES]], ["---"] * (1 + len(STRUCTURES)), rows)


def collapses(report):
    """What each fit said of a variance its line search carried to zero."""
    found = []
    for case in report["cases"]:
        for row in case["rows"]:
            lines = row.get("collapsed_variances", [])
            if lines:
                raised = sum(line.startswith("collapsed_variance_reopened") for line in lines)
                found.append(f"`{row['optimizer']}` on `{case['structure']}` went on from a raised "
                             f"variance {raised} time{'s' if raised != 1 else ''} and "
                             f"{'converged at' if reaches(row, report) else 'stopped short of'} rtr's "
                             f"optimum ({row['objective_gap']:+.1e} nats)")
    return found


def figure(report, path):
    import matplotlib.pyplot as plt
    import numpy as np
    import dashboard_style as style

    style.use()
    optimizers = [row["optimizer"] for row in report["cases"][0]["rows"] if row["optimizer"] != "rtr"]
    x = np.arange(len(optimizers))
    width = 0.2
    floor = 1e-14
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(figsize=(10.0, 4.4))
    for k, case in enumerate(report["cases"]):
        by_name = {row["optimizer"]: row for row in case["rows"]}
        for i, optimizer in enumerate(optimizers):
            row = by_name[optimizer]
            value = abs(row["objective_gap"])
            ax.bar(x[i] + (k - 1.5) * width, max(value, floor), width, color=style.SERIES[k],
                   hatch=None if reaches(row, report) or ends_at_its_own_point(row, report) else "///", edgecolor=style.BG_CARD, linewidth=0.6)
    ax.axhline(report["objective_agreement"], color=style.TEXT_MUTED, linestyle="--", linewidth=0.8)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(optimizers, fontsize=8)
    ax.set_ylabel("|objective − rtr's| (nats)")
    handles = [Patch(facecolor=style.SERIES[k], label=case["structure"]) for k, case in enumerate(report["cases"])]
    handles.append(Patch(facecolor=style.BG_CARD, edgecolor=style.TEXT_MUTED, hatch="///", label="stopped short"))
    ax.legend(handles=handles, frameon=False, fontsize=8, ncol=5, loc="upper center",
              bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "structured_optimizers"
    report = json.loads((layer / "reports" / "structured_optimizers.json").read_text())
    refused = take_refusals(report)
    verify(report)
    reached = sum(1 for case in report["cases"] for row in case["rows"]
                  if row["optimizer"] != "rtr" and reaches(row, report))
    total = sum(1 for case in report["cases"] for row in case["rows"] if row["optimizer"] != "rtr")
    stamp = (f"Computed at `{report['head'][:10]}` (clean tree), {report['threads']} threads, a budget of "
             f"{report['max_iterations']} iterations, objective agreement {report['objective_agreement']:g} nats.")
    own = [row for case in report["cases"] for row in case["rows"]
           if not reaches(row, report) and ends_at_its_own_point(row, report)]
    joint = (f"{len(own)} more, all `{JOINT}`, converge at that method's own stationary point, at most "
             f"{max(row['objective_gap'] for row in own):.1e} nats above; " if own else "")
    outcome = (f"**{reached} of {total}** optimizer-structure pairs reach `rtr`'s optimum; {joint}the other "
               f"{total - reached - len(own)} stop short of it and none of them reports convergence.{refusals(refused)}")
    collapse = collapses(report)
    collapse_text = ("; ".join(collapse) + ".") if collapse else \
        "No line search stopped at a variance the objective wanted raised."
    if not args.check:
        (layer / "assets").mkdir(exist_ok=True)
        figure(report, layer / "assets" / "structured-optimizers.svg")
    render(layer / "README.md", {
        "stamp": stamp,
        "outcome": outcome,
        "catalog": catalog_table(report),
        "collapse": collapse_text,
        "runs": runs_table(report),
    }, args.check, "python3 validation/scripts/render_structured_optimizers.py")


if __name__ == "__main__":
    main()
