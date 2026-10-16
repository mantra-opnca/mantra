#!/usr/bin/env python3
"""Render the IFT predictor-corrector's Monte Carlo sweep into
`validation/ift_predictor_spike/README.md` from
`validation/calibration_ladder/reports/eta_predictor_sweep_summary_smoke.json`, the summary
`summarize_eta_predictor_sweep.py` writes of the three `--eta-predictor` calibration-ladder runs
(issue #174). `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_ift_predictor_spike.py [ROOT] [--check]
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

POLICIES = ["Off", "AcceptedStep", "AcceptedStepAndLineSearch"]
PREDICTORS = POLICIES[1:]
# The fields the two predictor modes are compared on (wall time is measured, so it differs).
PATH_FIELDS = [
    "n_replicates",
    "n_converged",
    "mean_objective_converged",
    "mean_eta_iterations",
    "total_bdf_steps",
    "predictor_seed_attempts",
    "predictor_seed_fallback_rate",
]


def tier_label(name, first):
    number, _, rest = name.partition("_")
    number = number.removeprefix("tier")
    return f"{number} (`{rest}`)" if first else number


def reduction(before, after):
    return 100.0 * (before - after) / before


def same(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def modes_agree(policies):
    a, b = (policies[p] for p in PREDICTORS)
    return all(same(a[field], b[field]) for field in PATH_FIELDS)


def fallback(value):
    return "—" if math.isnan(value) else f"{value:.3f}"


def row(label, policy_name, entry, wall):
    return [
        label,
        policy_name,
        str(entry["n_replicates"]),
        str(entry["n_converged"]),
        f"{entry['mean_objective_converged']:.3f}",
        f"{entry['mean_eta_iterations']:.3f}",
        f"{entry['total_bdf_steps']:,}",
        fallback(entry["predictor_seed_fallback_rate"]),
        wall,
    ]


def sweep_table(tiers):
    rows = []
    for name, policies in tiers.items():
        off = policies["Off"]
        rows.append(row(tier_label(name, True), "`Off`", off, f"{off['mean_wall_ms']:,.1f}"))
        label = tier_label(name, False)
        if modes_agree(policies):
            walls = " / ".join(f"{policies[p]['mean_wall_ms']:,.1f}" for p in PREDICTORS)
            rows.append(row(label, "`AcceptedStep` / `AcceptedStepAndLineSearch`", policies["AcceptedStep"], walls))
        else:
            for p in PREDICTORS:
                rows.append(row(label, f"`{p}`", policies[p], f"{policies[p]['mean_wall_ms']:,.1f}"))
    return table(
        ["Tier", "policy", "n", "converged", "mean objective", "mean eta it.", "total BDF steps", "fallback rate", "mean wall (ms)"],
        ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )


def percent_range(values):
    low, high = min(values), max(values)
    return f"{low:.1f}%" if f"{low:.1f}" == f"{high:.1f}" else f"{low:.1f}-{high:.1f}%"


def findings(tiers):
    eta, bdf, wall, objective_gap = [], [], [], 0.0
    increases = []
    for name, policies in tiers.items():
        off = policies["Off"]
        for p in PREDICTORS:
            entry = policies[p]
            eta.append(reduction(off["mean_eta_iterations"], entry["mean_eta_iterations"]))
            if off["total_bdf_steps"] > 0:
                bdf.append(reduction(off["total_bdf_steps"], entry["total_bdf_steps"]))
            objective_gap = max(objective_gap, abs(entry["mean_objective_converged"] - off["mean_objective_converged"]))
        if off["total_bdf_steps"] > 0:
            cuts = ", ".join(f"{reduction(off['mean_wall_ms'], policies[p]['mean_wall_ms']):.1f}%" for p in PREDICTORS)
            wall.append(f"Tier {tier_label(name, False)}: {cuts}")
        for p in PREDICTORS:
            if policies[p]["mean_eta_iterations"] > off["mean_eta_iterations"]:
                increases.append(f"Tier {tier_label(name, False)} `{p}`")
    agree = all(modes_agree(p) for p in tiers.values())
    unconverged = sum(e["n_replicates"] - e["n_converged"] for p in tiers.values() for e in p.values())
    lines = [
        (
            f"- Mean conditional-mode iterations fall by {percent_range(eta)} in every tier and predictor mode."
            if not increases
            else f"- Mean conditional-mode iterations rise in {', '.join(increases)}; the change elsewhere ranges over {percent_range(eta)}."
        ),
        f"- Total BDF steps, on the tiers that use any, fall by {percent_range(bdf)}.",
        f"- Mean wall time on the BDF-bound tiers falls by (`AcceptedStep`, `AcceptedStepAndLineSearch`) {'; '.join(wall)}.",
        f"- Replicates left unconverged, all tiers and policies: {unconverged}.",
        f"- Largest difference in the converged replicates' mean objective between `Off` and a predictor mode: {objective_gap:.1e}.",
        "- `AcceptedStep` and `AcceptedStepAndLineSearch` "
        + ("agree on every field but wall time in every tier." if agree else "**differ** in at least one tier on a field other than wall time."),
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root) / "validation"
    summary = json.loads((root / "calibration_ladder" / "reports" / "eta_predictor_sweep_summary_smoke.json").read_text())
    tiers = summary["tiers"]
    render(
        root / "ift_predictor_spike" / "README.md",
        {"sweep": sweep_table(tiers), "sweep-findings": findings(tiers)},
        args.check,
        "python3 validation/scripts/render_ift_predictor_spike.py",
    )


if __name__ == "__main__":
    main()
