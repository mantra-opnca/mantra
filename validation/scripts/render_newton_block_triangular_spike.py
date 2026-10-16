#!/usr/bin/env python3
"""Render the shipped-state snapshot table and the shipped Phase 1+2 paragraph into
`validation/newton_block_triangular_spike/README.md` from
`reports/newton_block_triangular_spike.json` (issue #174). `--check` writes nothing and fails when
the page is out of date.

    python3 validation/scripts/render_newton_block_triangular_spike.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

FIXTURES = ["linear_twin", "mm_stiff", "wide_carrier", "mammillary_carrier"]
ORDERS = ["second_order", "higher_order"]


def compartments(run):
    return run["fixture_description"].split(" ", 1)[0].rstrip(",")


def sci(value):
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def steps_iters(run):
    if not run["ok"]:
        return "failed"
    telemetry = run["telemetry"]
    return f"{telemetry['steps']}/{telemetry['newton_iterations']}"


def snapshot_block(runs):
    by_key = {(r["fixture"], r["order"], r["method"]): r for r in runs}
    rows = []
    for fixture in FIXTURES:
        for order in ORDERS:
            bdf = by_key[(fixture, order, "bdf")]
            esdirk = by_key[(fixture, order, "esdirk34")]
            diff = esdirk["prediction_max_abs_diff_vs_bdf_second_order"]
            rows.append(
                [
                    f"{fixture} ({compartments(bdf)})",
                    order,
                    steps_iters(bdf),
                    steps_iters(esdirk),
                    "n/a" if diff is None else sci(diff),
                ]
            )
    diffs = [r["prediction_max_abs_diff_vs_bdf_second_order"] for r in runs]
    diffs = [d for d in diffs if d is not None]
    return (
        table(
            ["fixture", "order", "bdf steps/iters", "esdirk34 steps/iters", "esdirk34 pred diff vs bdf"],
            ["---", "---", "---", "---", "---:"],
            rows,
        )
        + "\n\n"
        + f"Every run's largest prediction difference from `bdf`'s own second-order prediction at the "
        f"same fixture lies between {sci(min(diffs))} and {sci(max(diffs))} (`bdf` higher-order "
        f"included; `prediction_max_abs_diff_vs_bdf_second_order`)."
    )


def shipped_block(runs):
    by_key = {(r["fixture"], r["order"], r["method"]): r for r in runs}
    parts = []
    for method in ["bdf", "esdirk34"]:
        run = by_key[("mammillary_carrier", "second_order", method)]
        parts.append(
            f"`{method}` {run['wall_time_ms_median']:.2f}ms and "
            f"{run['telemetry']['newton_iterations']} Newton iterations"
        )
    return (
        "`mammillary_carrier` at second order: "
        + "; ".join(parts)
        + " (median wall time; the snapshot below has every fixture)."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "newton_block_triangular_spike"
    report = json.loads((layer / "reports" / "newton_block_triangular_spike.json").read_text())
    runs = report["runs"]
    render(
        layer / "README.md",
        {"snapshot": snapshot_block(runs), "phase2-shipped": shipped_block(runs)},
        args.check,
        "python3 validation/scripts/render_newton_block_triangular_spike.py",
    )


if __name__ == "__main__":
    main()
