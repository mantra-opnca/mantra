#!/usr/bin/env python3
"""Render `validation/iterative_two_stage/README.md`'s tables from its report (issue #307), and fail
when a bound the page states no longer holds. `--check` writes nothing and fails when the page is
out of date.

    python3 validation/scripts/render_iterative_two_stage.py [ROOT] [--check]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

SEQUENCE_BOUND = 1e-8
SCORE_BOUND = 1e-4


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "iterative_two_stage"
    report = json.loads((layer / "reports" / "evidence.json").read_text())
    oracle_rows = []
    for case in report["oracles"]:
        worst = max(s["largest_relative_difference"] for s in case["sequence"])
        fixed = case["fixed_point"]
        if worst > SEQUENCE_BOUND or fixed["largest_scaled_marginal_score"] > SCORE_BOUND:
            raise SystemExit(f"{case['case']}: the oracle bound no longer holds")
        oracle_rows.append([
            f"`{case['case']}`", case["reference"], str(len(case["sequence"])), f"{worst:.1e}",
            f"`{fixed['stop']}` after {fixed['iterations']}",
            ", ".join(f"`{c}`" for c in fixed["regressed_coefficients"]) or "-",
            f"{fixed['largest_scaled_marginal_score']:.1e}",
            f"{abs(fixed['laplace_objective'] - fixed['exact_negative_log_likelihood']):.1e}",
        ])
    oracles = table(
        ["case", "reference", "iterates compared", "largest relative difference",
         "fixed point", "regressed coefficients", "largest marginal score (scaled)",
         "Laplace minus exact (nats)"],
        ["---", "---", "---:", "---:", "---", "---", "---:", "---:"], oracle_rows)
    handover_rows = []
    for case in report["handover"]:
        its = case["iterative_two_stage"]
        seeded, cold, direct = case["laplace_from_seed"], case["laplace_cold_after_stage"], case["direct_laplace"]
        handover_rows.append([
            case["case"], f"`{its['stop']}` after {its['iterations']}",
            f"{its['final_laplace_objective'] - seeded['objective']:.3f}",
            f"{seeded['iterations']} ({seeded['objective_evaluations']})",
            f"{cold['iterations']} ({cold['objective_evaluations']})",
            f"{direct['iterations']} ({direct['objective_evaluations']})",
            f"{abs(seeded['objective'] - direct['objective']):.1e}",
        ])
    handover = table(
        ["fixture and start", "stage stop", "stage end above the Laplace fit (nats)",
         "Laplace from the seed: iterations (evaluations)", "Laplace after the stage, seed discarded",
         "direct Laplace", "seeded minus direct objective (nats)"],
        ["---", "---", "---:", "---:", "---:", "---:", "---:"], handover_rows)
    render(layer / "README.md", {"oracles": oracles, "handover": handover}, args.check,
           "python3 validation/scripts/render_iterative_two_stage.py")


if __name__ == "__main__":
    main()
