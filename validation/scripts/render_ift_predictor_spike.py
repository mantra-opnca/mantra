#!/usr/bin/env python3
"""Render the IFT predictor-corrector's Monte Carlo sweep into
`validation/ift_predictor_spike/README.md` from
`validation/calibration_ladder/reports/eta_predictor_sweep_summary_smoke.json`, the summary
`summarize_eta_predictor_sweep.py` writes of the three `--eta-predictor` calibration-ladder runs, and
the single-replicate `NaturalGradient` cost comparison into the same page from
`reports/eta_predictor_spike.json` (`just ift-predictor-spike`) (issue #174). `--check` writes nothing and fails when the page is out of date.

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


SINGLE_BUDGETS = (30, 250)
# The objective is printed to four decimals; agreement "to the printed precision" is half a unit there.
PRINTED_PRECISION = 5e-5
SINGLE_PATH_FIELDS = [
    "objective",
    "converged",
    "outer_iterations",
    "mean_conditional_mode_iterations",
    "total_bdf_steps",
    "predictor_seed_used",
]


def single_rows(report):
    rows = report["rows"]
    failed = [r for r in rows if r.get("error")]
    if failed:
        raise SystemExit(f"eta_predictor_spike report: a fit failed ({failed[0]['error']})")
    by_budget = {}
    for r in rows:
        by_budget.setdefault(r["max_iterations"], {})[r["eta_predictor"]] = r
    if sorted(by_budget) != list(SINGLE_BUDGETS) or any(sorted(v) != sorted(POLICIES) for v in by_budget.values()):
        raise SystemExit("eta_predictor_spike report: expected budgets 30 and 250, each under the three policies")
    return by_budget


def single_table(report):
    by_budget = single_rows(report)
    rows = []
    for budget in SINGLE_BUDGETS:
        for policy in POLICIES:
            r = by_budget[budget][policy]
            rows.append([
                str(budget),
                f"`{policy}`",
                f"{r['objective']:.4f}",
                "yes" if r["converged"] else "no",
                str(r["outer_iterations"]),
                f"{r['mean_conditional_mode_iterations']:.2f}",
                f"{r['total_bdf_steps']:,}",
                f"{r['predictor_seed_used']:,}",
                f"{r['wall_seconds'] * 1000:,.0f}",
            ])
    return table(
        ["max iterations", "eta_predictor", "objective", "converged", "outer it.", "mean eta it.",
         "BDF steps", "predictor seeds used", "wall (ms)"],
        ["---:", "---", "---:", "---", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )


def change(before, after, noun):
    """`"cut X by about 20%"` or `"raised X by about 8%"`, from the sign of the change."""
    percent = 100.0 * (after - before) / before
    verb = "cut" if percent < 0 else "raised"
    return f"{verb} {noun} by about {abs(percent):.0f}%"


def change_range(key, by_policy, noun):
    off = by_policy["Off"]
    first, second = (change(off[key], by_policy[p][key], noun) for p in PREDICTORS)
    if first == second:
        return first
    return f"{first} (`AcceptedStep`) and {second.split(' ', 1)[1]} (`AcceptedStepAndLineSearch`)"


def objective_agrees(by_policy):
    off = by_policy["Off"]["objective"]
    return all(abs(by_policy[p]["objective"] - off) < PRINTED_PRECISION for p in PREDICTORS)


def convergence_phrase(by_policy):
    converged = [p for p in POLICIES if by_policy[p]["converged"]]
    return "no fit converged" if not converged else "fits that converged: " + ", ".join(f"`{p}`" for p in converged)


def single_30(report):
    by_policy = single_rows(report)[30]
    if not objective_agrees(by_policy):
        raise SystemExit("eta_predictor_spike report: the policies' objectives differ at 30 iterations")
    a, b = (by_policy[p] for p in PREDICTORS)
    same_path = all(a[f] == b[f] for f in SINGLE_PATH_FIELDS)
    return (
        "- At a 30-iteration budget (the regime #117/#118 measured in) the predictor "
        + change_range("mean_conditional_mode_iterations", by_policy, "mean conditional-mode iterations")
        + ", "
        + change_range("total_bdf_steps", by_policy, "BDF steps")
        + " and "
        + change_range("wall_seconds", by_policy, "wall time")
        + ", with the same objective to the printed precision under all three policies and "
        + convergence_phrase(by_policy)
        + ". "
        + ("`AcceptedStep` and `AcceptedStepAndLineSearch` were indistinguishable." if same_path
           else "`AcceptedStep` and `AcceptedStepAndLineSearch` differed in at least one reported field.")
    )


def single_250(report):
    by_policy = single_rows(report)[250]
    if not objective_agrees(by_policy):
        raise SystemExit("eta_predictor_spike report: the policies' objectives differ at 250 iterations")
    off = by_policy["Off"]
    if not all(by_policy[p]["total_bdf_steps"] > off["total_bdf_steps"] for p in PREDICTORS):
        raise SystemExit(
            "eta_predictor_spike report: BDF steps no longer rise at 250 iterations; the page's reading must be revisited"
        )
    return (
        "- At the 250-iteration budget (`calibration_ladder.rs`'s real study budget, within which "
        f"`NaturalGradient` {'does not converge' if not off['converged'] else 'converges'} on Tier 6, issue #133) "
        "the picture reversed: the predictor "
        + change_range("mean_conditional_mode_iterations", by_policy, "mean eta iterations")
        + ", while it "
        + change_range("total_bdf_steps", by_policy, "total BDF steps")
        + " and "
        + change_range("wall_seconds", by_policy, "wall time")
        + ". The objective still agreed across the three policies to the printed precision."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root) / "validation"
    summary = json.loads((root / "calibration_ladder" / "reports" / "eta_predictor_sweep_summary_smoke.json").read_text())
    tiers = summary["tiers"]
    single = json.loads((root / "ift_predictor_spike" / "reports" / "eta_predictor_spike.json").read_text())
    render(
        root / "ift_predictor_spike" / "README.md",
        {
            "sweep": sweep_table(tiers),
            "sweep-findings": findings(tiers),
            "single-table": single_table(single),
            "single-30": single_30(single),
            "single-250": single_250(single),
        },
        args.check,
        "python3 validation/scripts/render_ift_predictor_spike.py",
    )


if __name__ == "__main__":
    main()
