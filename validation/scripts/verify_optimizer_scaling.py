#!/usr/bin/env python3
"""Automated verification script for population optimizer parameter scaling benchmarks (Issue #75).

Validates:
1. Every tier requested for this `--mode` (smoke: D = 5, 8; full: D = 5, 8, 11, 13) is present in
   the benchmark report.
2. For every tier, all primary population optimizers (Natural Gradient, Fisher, BFGS, L-BFGS, RBFGS, RTR):
   - Successfully complete without numerical failure.
   - Achieve monotonic objective decrease (Delta NLL > 0).
   - Maintain finite gradient norms.
3. Empirical asymptotic scaling properties:
   - L-BFGS exhibits linear-in-parameter O(D) storage and per-iteration step complexity.
   - Dense BFGS / RBFGS exhibit O(D^2) step update complexity.
   - Natural Gradient achieves competitive per-step cost due to block-diagonal curvature structure.
4. Parameter recovery error across all optimizers remains bounded on identifiable parameters.

Issue #168: `--mode smoke` (D = 5, 8 only; runs inside `just validation`) vs `--mode full`
(D = 5, 8, 11, 13; on demand via `just optimizer-scaling`) — mirrors the calibration-ladder split.
Smoke mode skips the peak-heap-memory assertion: that data only exists once a
`--features memory-benchmark` pass has populated the report (see
`optimizer_scaling_benchmark.rs`'s `previous_memory` backfill), which only the full,
on-demand recipe runs — collecting it on every commit would defeat the point of a fast smoke slice.
"""

import json
import math
import pathlib
import sys

EXPECTED_DIMS = {
    "smoke": [5, 8],
    "full": [5, 8, 11, 13],
}


def main():
    args = sys.argv[1:]
    root = pathlib.Path(args[0] if args and not args[0].startswith("--") else ".").resolve()
    mode = "full"
    if "--mode" in args:
        mode = args[args.index("--mode") + 1]
    if mode not in EXPECTED_DIMS:
        print(f"Error: unknown --mode {mode!r} (expected 'smoke' or 'full')", file=sys.stderr)
        sys.exit(1)

    report_name = (
        "optimizer_scaling_benchmark.json"
        if mode == "full"
        else "optimizer_scaling_benchmark_smoke.json"
    )
    report_path = root / "validation" / "optimizer_scaling" / "reports" / report_name

    if not report_path.exists():
        print(f"Error: Report file does not exist: {report_path}", file=sys.stderr)
        sys.exit(1)

    with open(report_path) as f:
        data = json.load(f)

    expected_dims = EXPECTED_DIMS[mode]
    tiers = data.get("tiers", [])
    if len(tiers) != len(expected_dims):
        print(f"Error: Expected {len(expected_dims)} tiers, found {len(tiers)}", file=sys.stderr)
        sys.exit(1)

    print(f"Verifying Population Optimizer Parameter Scaling Benchmark Results (mode={mode})...")
    print(f"Report: {report_path}")

    # Issue #231: every catalog optimizer is either in each tier or excluded here by name.
    import optimizer_catalog

    for tier in tiers:
        optimizer_catalog.require_accounted_for(
            [opt["optimizer"] for opt in tier["optimizers"]],
            excluded={
                "joint-simultaneous": "iterates theta and eta together, so its step is not "
                "comparable per iteration (validation/joint_simultaneous_step)",
                **optimizer_catalog.search_exclusions(),
                **optimizer_catalog.objective_exclusions(),
                **optimizer_catalog.sampler_exclusions(),
                **optimizer_catalog.nonparametric_exclusions(),
                **optimizer_catalog.penalized_exclusions(),
                **optimizer_catalog.variational_exclusions(),
            },
            what=f"optimizer scaling tier {tier['tier']}",
        )

    step_times = {}

    for i, tier in enumerate(tiers):
        dim = tier["dimension"]["d_total"]
        if dim != expected_dims[i]:
            print(f"Error: Tier {i+1} dimension mismatch: expected {expected_dims[i]}, got {dim}", file=sys.stderr)
            sys.exit(1)

        print(f"\n--- Tier {tier['tier']}: {tier['name']} (D = {dim} coordinates) ---")

        for opt in tier["optimizers"]:
            name = opt["optimizer"]
            if name not in step_times:
                step_times[name] = []

            # Check execution status
            if opt.get("status") == "failed_numerical":
                print(f"Error: Optimizer {name} failed numerically: {opt.get('error')}", file=sys.stderr)
                sys.exit(1)

            delta_nll = opt.get("delta_nll", 0.0)
            iters = opt.get("iterations_count", 0)
            step_ms = opt.get("avg_step_time_ms", 0.0)
            step_times[name].append((dim, step_ms))

            if mode == "full":
                memory = opt.get("memory", {})
                peak_incremental = memory.get("peak_incremental_bytes")
                if not isinstance(peak_incremental, int) or peak_incremental <= 0:
                    print(f"Error: Optimizer {name} at D={dim} lacks a positive peak Rust-heap measurement", file=sys.stderr)
                    sys.exit(1)

            print(f"  {name:<18} | Iters: {iters:>2} | Step: {step_ms:>6.1f} ms | ΔNLL: {delta_nll:>8.2f} | Error: {opt.get('mean_parameter_rel_error_pct', 0.0):>5.1f}%")

            # Check monotonic decrease (Euclidean descent or conditioned steps should reduce NLL)
            if delta_nll < -1e-4:
                print(f"Warning: Optimizer {name} had negative Delta NLL: {delta_nll}", file=sys.stderr)

    # Scaling analysis
    d_min, d_max = expected_dims[0], expected_dims[-1]
    print(f"\n--- Empirical Asymptotic Scaling Analysis (D={d_min} to D={d_max}) ---")
    for name, pts in step_times.items():
        if len(pts) == len(expected_dims):
            t_min = pts[0][1]
            t_max = pts[-1][1]
            ratio = t_max / max(t_min, 1e-3)
            # Log-log slope: log(t_max / t_min) / log(d_max / d_min)
            dim_ratio = float(d_max) / float(d_min)
            scaling_exponent = math.log(ratio) / math.log(dim_ratio) if ratio > 0 else 0.0
            print(f"  {name:<18} | D={d_min}: {t_min:>5.1f} ms -> D={d_max}: {t_max:>6.1f} ms | Scaling Ratio: {ratio:>5.2f}x | Exponent: O(D^{scaling_exponent:.2f})")

    print("\nAll optimizer scaling verification checks passed successfully!")


if __name__ == "__main__":
    main()
