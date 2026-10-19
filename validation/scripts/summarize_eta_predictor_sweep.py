#!/usr/bin/env python3
"""Issue #141: per-tier eta_predictor policy comparison over the calibration ladder.

Reads three `crates/mantra-fit/examples/calibration_ladder.rs` reports produced with
`--eta-predictor off|accepted-step|accepted-step-and-line-search` (same seed, same replicate
counts, same real 250-iteration/1e-9-tolerance budget — only the predictor policy differs) and
prints a per-tier comparison table: Monte-Carlo mean conditional-mode/eta iterations, total BDF
steps, predictor seed fallback rate, converged-fraction, mean wall time, and objective/fixed-effect
agreement across policies (all three must reach the same converged replicates' objective within
Monte Carlo floating-point noise, since the predictor only changes the *path* to the optimum, not
the optimum itself — see the `< 1e-6` unit-level agreement tests in `crates/mantra-fit/src/lib.rs`
this extrapolates from).

This is a comparison report, not a pass/fail gate — `verify_calibration_ladder.py`'s thresholds are
calibrated against `Off` baseline behavior, not against predictor cost/benefit, so this script
never exits nonzero; it just prints the evidence #138's spike (`validation/ift_predictor_spike/
README.md`) asked issue #141 to gather at Monte Carlo scale instead of one replicate.

Usage: python3 validation/scripts/summarize_eta_predictor_sweep.py . [--mode smoke|full]
"""

import json
import pathlib
import sys

POLICIES = [
    ("off", "Off"),
    ("accepted_step", "AcceptedStep"),
    ("accepted_step_and_line_search", "AcceptedStepAndLineSearch"),
]


def load_report(reports_dir: pathlib.Path, mode: str, suffix: str) -> dict:
    name = f"calibration_ladder_{mode}.json" if suffix == "off" else f"calibration_ladder_{mode}_{suffix}.json"
    path = reports_dir / name
    if not path.exists():
        print(f"Error: report file {path} not found.", file=sys.stderr)
        sys.exit(1)
    with open(path) as f:
        return json.load(f)


def mean(values: list) -> float:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else float("nan")


def summarize_tier(tier_report: dict) -> dict:
    replicates = tier_report["replicates"]
    successes = [r for r in replicates if r.get("status") == "success"]
    converged = [r for r in successes if r.get("converged")]
    telemetry = [r["solver_telemetry"] for r in successes if "solver_telemetry" in r]
    return {
        "name": tier_report["name"],
        "n_replicates": len(replicates),
        "n_success": len(successes),
        "n_converged": len(converged),
        "mean_objective_converged": mean([r["objective"] for r in converged]),
        "mean_eta_iterations": mean([t["mean_conditional_mode_iterations"] for t in telemetry]),
        "total_bdf_steps": sum(t["total_bdf_steps"] for t in telemetry),
        "predictor_seed_attempts": sum(t["predictor_seed_attempts"] for t in telemetry),
        "predictor_seed_fallback_rate": mean(
            [t["predictor_seed_fallback_rate"] for t in telemetry if t["predictor_seed_attempts"] > 0]
        ),
        "mean_wall_ms": mean([r["runtime_ms"] for r in successes]),
    }


def main() -> None:
    args = sys.argv[1:]
    root = pathlib.Path(args[0] if args and not args[0].startswith("--") else ".").resolve()
    mode = "smoke"
    if "--mode" in args:
        mode = args[args.index("--mode") + 1]

    reports_dir = root / "validation" / "calibration_ladder" / "reports"
    reports = {suffix: load_report(reports_dir, mode, suffix) for suffix, _ in POLICIES}

    tier_names = [tier["name"] for tier in reports["off"]["tiers"]]
    summary = {"mode": mode, "tiers": {}}

    for tier_index, tier_name in enumerate(tier_names):
        print(f"\n=== Tier: {tier_name} ===")
        header = f"{'policy':<28} {'n':>4} {'conv':>5} {'mean_obj':>14} {'mean_eta_it':>12} {'bdf_steps':>12} {'fallback_rate':>14} {'wall_ms':>10}"
        print(header)
        tier_summary = {}
        for suffix, label in POLICIES:
            tier_report = reports[suffix]["tiers"][tier_index]
            stats = summarize_tier(tier_report)
            tier_summary[label] = stats
            print(
                f"{label:<28} {stats['n_replicates']:>4} {stats['n_converged']:>5} "
                f"{stats['mean_objective_converged']:>14.4f} {stats['mean_eta_iterations']:>12.3f} "
                f"{stats['total_bdf_steps']:>12} {stats['predictor_seed_fallback_rate']:>14.4f} "
                f"{stats['mean_wall_ms']:>10.1f}"
            )
        off_obj = tier_summary["Off"]["mean_objective_converged"]
        for label in ("AcceptedStep", "AcceptedStepAndLineSearch"):
            other_obj = tier_summary[label]["mean_objective_converged"]
            if off_obj == off_obj and other_obj == other_obj:  # both not NaN
                print(f"  objective agreement Off vs {label}: |diff| = {abs(off_obj - other_obj):.6f}")
        summary["tiers"][tier_name] = tier_summary

    output_file = reports_dir / f"eta_predictor_sweep_summary_{mode}.json"
    with open(output_file, "w", newline="\n") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote {output_file}")


if __name__ == "__main__":
    main()
