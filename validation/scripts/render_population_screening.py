#!/usr/bin/env python3
"""Render the population screening campaign's tables (issue #50) into its README.

Full tier: the generated blocks of the hand-written `validation/population_screening/README.md`.
Smoke tier: `README.smoke.md`, the same blocks under the smoke notice. `--check` writes nothing
and fails when the page differs from what the report renders.

    python3 validation/scripts/render_population_screening.py [ROOT] --mode smoke|full [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import add_mode_argument, check_readme_blocks, report_path, splice_readme_blocks  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

TITLE = "Population screening campaign (issue #50)"
FULL_RECIPE = "population-screening-full"
POLICY_LABELS = {
    "population_screening_policy/1": "geometric v1",
    "population_screening_policy/2": "geometric v2 (main)",
    "objective_only/1": "objective only",
    "condition_eigenvalue_only/1": "rank only",
}


def policies(study):
    """The policies the report ran, in the protocol's order, with their labels."""
    return {name: POLICY_LABELS.get(name, name) for name in study["protocol"]["policies"]}


def pct(rate):
    return f"{100 * rate['rate']:.0f}% ({rate['count']}/{rate['denominator']}, ±{100 * rate['half_width']:.0f})"


def number(value, digits=3):
    if value is None:
        return "—"
    return f"{value:.{digits}g}"


def info(cell):
    return f"{cell['information']['subjects']} x {cell['information']['samples']}"


def rates_block(study):
    rows = []
    for scenario in study["scenarios"]:
        for cell in scenario["cells"]:
            for policy, label in policies(study).items():
                p = cell["policies"][policy]
                rows.append([
                    scenario["id"], info(cell), label,
                    pct(p["preferred"]), pct(p["plausible_alternatives"]), pct(p["geometrically_indeterminate"]),
                    pct(p["recovery"]), pct(p["false_certainty"]),
                    number(p.get("mean_leader_margin")), number(p.get("mean_leader_separation")),
                ])
    return table(
        ["Scenario", "Subjects x samples", "Policy", "Preferred", "Plausible alternatives", "Indeterminate",
         "Recovery", "False certainty", "Mean leader margin", "Mean leader separation"],
        ["---", "---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )


def counts_block(study):
    rows = []
    for scenario in study["scenarios"]:
        for cell in scenario["cells"]:
            counts = cell["counts"]
            failures = ", ".join(f"{k} {v}" for k, v in cell["failures_by_class"].items()) or "—"
            rows.append([
                scenario["id"], info(cell),
                str(counts["planned"]), str(counts["generated"]), str(counts["evaluable"]), str(counts["failed"]),
                pct(cell["truth_fitted"]), pct(cell["truth_converged"]), pct(cell["truth_uncertainty_qualified"]),
                number(cell["mean_stability_transitions"], 2), failures,
            ])
    return table(
        ["Scenario", "Subjects x samples", "Planned", "Generated", "Evaluable", "Failed", "Truth fitted",
         "Truth converged", "Truth uncertainty qualified", "Mean arms moving", "Failures by class"],
        ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---"],
        rows,
    )


def truth_gates_block(study):
    rows = []
    for scenario in study["scenarios"]:
        for cell in scenario["cells"]:
            failed = ", ".join(f"{k} {v}" for k, v in cell["truth_failed_gate_counts"].items()) or "—"
            metrics = ", ".join(f"{k} {v}" for k, v in cell["truth_metric_outcomes"].items()) or "—"
            rows.append([
                scenario["id"], info(cell), pct(cell["truth_passes_all_gates"]), pct(cell["truth_locally_identified"]),
                pct(cell["truth_uncertainty_qualified"]), failed, metrics,
            ])
    return table(
        ["Scenario", "Subjects x samples", "Truth passes every gate", "Truth locally identified",
         "Truth uncertainty qualified", "Gates the truth failed (replicates)", "Truth metric outcomes"],
        ["---", "---", "---:", "---:", "---:", "---", "---"],
        rows,
    )


def recovery_block(study):
    rows = []
    for scenario in study["scenarios"]:
        for cell in scenario["cells"]:
            for name in ("cl", "v"):
                r = cell[name]
                rows.append([
                    scenario["id"], info(cell), name.upper(), number(r["truth"]), str(r["estimates"]),
                    number(r.get("bias")), number(r.get("rmse")), number(r.get("empirical_sd")),
                    number(r.get("mean_reported_sd")), pct(r["coverage_95"]),
                ])
    return table(
        ["Scenario", "Subjects x samples", "Parameter", "Truth", "Estimates", "Bias", "RMSE", "Empirical SD",
         "Mean reported SD", "95% coverage"],
        ["---", "---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )


def held_out_block(study):
    rows = []
    for scenario in study["scenarios"]:
        for cell in scenario["cells"]:
            rows.append([
                scenario["id"], info(cell),
                number(cell.get("mean_held_out_truth"), 5), number(cell.get("mean_held_out_leader"), 5),
            ])
    return table(
        ["Scenario", "Subjects x samples", "Truth candidate, mean held-out objective",
         "Leader, mean held-out objective"],
        ["---", "---", "---:", "---:"],
        rows,
    )


def limits_block(study):
    if not study.get("limits_apply"):
        return ("The smoke tier runs two replicates per cell: its rates have no operating-characteristic "
                "meaning and are not held to the preregistered limits (`PROTOCOL.md`).")
    rows = []
    for limit in study["limits"]:
        rows.append([
            limit["scenario"], POLICY_LABELS.get(limit["policy"], limit["policy"]), limit["limit"].replace("_", " "),
            number(limit["threshold"]), number(limit["value"]), number(limit["half_width"], 2),
            "met" if limit["met"] else "**not met**",
        ])
    verdict = ("every preregistered limit is met" if study["all_limits_met"]
               else "at least one preregistered limit is not met: the negative result stays checked in")
    return f"Full tier: {verdict}.\n\n" + table(
        ["Scenario", "Policy", "Limit", "Threshold", "Value", "Half-width", "Outcome"],
        ["---", "---", "---", "---:", "---:", "---:", "---"],
        rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "population_screening"
    study = json.loads(report_path(layer / "reports", "study", args.mode).read_text())
    blocks = {
        "rates": rates_block(study),
        "limits": limits_block(study),
        "counts": counts_block(study),
        "truth_gates": truth_gates_block(study),
        "recovery": recovery_block(study),
        "held_out": held_out_block(study),
    }
    if args.check:
        check_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE, "render_population_screening.py")
        return
    path = splice_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
