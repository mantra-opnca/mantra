#!/usr/bin/env python3
"""Independent verification for issue #128 round 2's batched-direction (k > 1) benchmark.

Reads the report `directional_sensitivity_batched_k_benchmark.rs` writes and checks the actual
claim round 2's punch list item asks for: does one augmented k-direction solve beat k separate k=1
solves, and does that advantage grow (not shrink) with k? A least-squares linear fit over the
swept `k` values, in the spirit of `verify_parallel_scaling.py`'s `fit_amdahl` -- here `wall_time(k)
~= a + b*k` for both series -- is the check that would fail if batching secretly re-solved the ODE
k times internally instead of once (that implementation would still produce correct numbers, but
batched wall time would track k-separate-solves' time almost exactly instead of growing far more
slowly with k).

This is a decision-gate check for a research spike, not a scientific-invariant regression gate.

Writes
`validation/directional_sensitivity_spike/reports/directional_sensitivity_batched_k_benchmark_verification_summary.json`
unconditionally and exits nonzero on any failing check.
"""

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
REPORT_PATH = (
    ROOT
    / "validation"
    / "directional_sensitivity_spike"
    / "reports"
    / "directional_sensitivity_batched_k_benchmark.json"
)
SUMMARY_PATH = (
    ROOT
    / "validation"
    / "directional_sensitivity_spike"
    / "reports"
    / "directional_sensitivity_batched_k_benchmark_verification_summary.json"
)

# Batched must beat k-separate-solves by the time k reaches this repo's own measured range (2+);
# k=1 is a degenerate point where both series run the identical code path, so it is excluded from
# this check and only sanity-checked for rough parity instead.
SPEEDUP_FLOOR_FOR_K_AT_LEAST_TWO = 1.3
K1_PARITY_TOLERANCE = 0.5


def fit_linear(xs, ys):
    """Least-squares slope/intercept for wall_time(k) ~= a + b*k."""
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den = sum((x - mean_x) ** 2 for x in xs)
    b = num / den if den else 0.0
    a = mean_y - b * mean_x
    return a, b


def main() -> int:
    if not REPORT_PATH.exists():
        print(f"missing report: {REPORT_PATH}", file=sys.stderr)
        return 1
    report = json.loads(REPORT_PATH.read_text())
    points = sorted(report["points"], key=lambda p: p["k"])

    checks = []

    checks.append(
        {
            "name": "batched-k sweep measured at least four points",
            "passed": len(points) >= 4,
        }
    )

    k1 = next((p for p in points if p["k"] == 1), None)
    k1_parity = None
    if k1 is not None:
        k1_parity = abs(k1["batched_wall_time_us"] - k1["k_separate_solves_wall_time_us"]) / max(
            k1["k_separate_solves_wall_time_us"], 1.0
        )
    checks.append(
        {
            "name": f"k=1 batched and k-separate-solves wall time agree within {K1_PARITY_TOLERANCE:.0%} (same code path)",
            "passed": k1_parity is not None and k1_parity < K1_PARITY_TOLERANCE,
            "k1_relative_difference": k1_parity,
        }
    )

    speedup_failures = [
        f"k={p['k']}: speedup {p['speedup']:.3f}"
        for p in points
        if p["k"] >= 2 and p["speedup"] < SPEEDUP_FLOOR_FOR_K_AT_LEAST_TWO
    ]
    checks.append(
        {
            "name": f"batched beats k-separate-solves by at least {SPEEDUP_FLOOR_FOR_K_AT_LEAST_TWO}x for every swept k >= 2",
            "passed": len(speedup_failures) == 0,
            "failures": speedup_failures,
        }
    )

    speedups = [p["speedup"] for p in points if p["k"] >= 2]
    speedup_grows = all(b >= a - 1e-6 for a, b in zip(speedups, speedups[1:]))
    checks.append(
        {
            "name": "speedup is non-decreasing as k grows (batching's advantage widens, not narrows)",
            "passed": speedup_grows,
            "speedups_by_k": speedups,
        }
    )

    ks = [p["k"] for p in points]
    batched_times = [p["batched_wall_time_us"] for p in points]
    separate_times = [p["k_separate_solves_wall_time_us"] for p in points]
    _, b_batched = fit_linear(ks, batched_times)
    _, b_separate = fit_linear(ks, separate_times)
    checks.append(
        {
            "name": "batched wall time grows with k far more slowly than k-separate-solves (linear-fit slope comparison)",
            "passed": b_batched < b_separate,
            "batched_slope_us_per_k": b_batched,
            "k_separate_solves_slope_us_per_k": b_separate,
        }
    )

    all_passed = all(c["passed"] for c in checks)
    summary = {
        "schema_version": "mantra.validation.directional-sensitivity-batched-k-verification/v1alpha1",
        "all_passed": all_passed,
        "checks": checks,
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {SUMMARY_PATH}")

    for check in checks:
        status = "PASS" if check["passed"] else "FAIL"
        print(f"[{status}] {check['name']}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
