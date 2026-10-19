#!/usr/bin/env python3
"""Independent verification for issue #128 round 1's directional-sensitivity benchmark.

Reads the report `crates/mantra-fit/examples/directional_sensitivity_benchmark.rs` writes and
checks the "key result" issue #128's own "Benchmark design" section asks for: does a single-
direction (k=1) directional JVP actually beat the existing dense sensitivity path's wall time at
each fixture's own joint dimension, and does its telemetry-reported augmented state width shrink
the way the architecture predicts (n_states * 2 instead of n_states * (1 + dimension))?

This is a decision-gate check for a research spike, not a scientific-invariant regression gate --
see the module doc in the benchmark harness and `validation/directional_sensitivity_spike/README.md`
for what round 1 does and does not cover (no independent state/parameter-count sweep yet).

Writes
`validation/directional_sensitivity_spike/reports/directional_sensitivity_benchmark_verification_summary.json`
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
    / "directional_sensitivity_benchmark.json"
)
SUMMARY_PATH = (
    ROOT
    / "validation"
    / "directional_sensitivity_spike"
    / "reports"
    / "directional_sensitivity_benchmark_verification_summary.json"
)

# The question issue #128 asks is whether one direction is cheaper than the full dense sensitivity
# matrix at each fixture's own joint dimension, so the ceiling is 1: a ratio at or above it means
# the directional path costs as much as the dense one. Round 1 measured 0.08-0.15 (a 7-13x win);
# at issue #174 the same benchmark gave 0.4-0.9 (the generic_ode speed work of issues #253 and #254
# on the dense path is the likely cause; not measured separately). The report holds the ratios and
# the README renders them: this check says only whether the directional path still wins.
WALL_TIME_RATIO_CEILING = 1.0


def main() -> int:
    if not REPORT_PATH.exists():
        print(f"missing report: {REPORT_PATH}", file=sys.stderr)
        return 1
    report = json.loads(REPORT_PATH.read_text())
    results = report["results"]

    checks = []

    checks.append(
        {
            "name": "benchmark measured at least one fixture",
            "passed": len(results) > 0,
        }
    )

    ratio_failures = []
    for result in results:
        ratio = result["wall_time_ratio"]
        if ratio >= WALL_TIME_RATIO_CEILING:
            ratio_failures.append(f"{result['fixture']}: ratio {ratio:.3f}")
    checks.append(
        {
            "name": "directional (k=1) wall time is below the dense path's at every fixture",
            "passed": len(ratio_failures) == 0,
            "failures": ratio_failures,
        }
    )

    width_failures = []
    for result in results:
        n_states = result["n_states"]
        dense_width = result["dense"]["mean_augmented_state_width"]
        directional_width = result["directional_k1"]["mean_augmented_state_width"]
        expected_dense_width = n_states * (1 + result["dimension"])
        expected_directional_width = n_states * (1 + 1)
        if dense_width != expected_dense_width:
            width_failures.append(
                f"{result['fixture']}: dense augmented width {dense_width} != expected {expected_dense_width}"
            )
        if directional_width != expected_directional_width:
            width_failures.append(
                f"{result['fixture']}: directional augmented width {directional_width} != expected {expected_directional_width}"
            )
    checks.append(
        {
            "name": "augmented state width matches the architecture's prediction (dense: n*(1+dimension), directional k=1: n*2)",
            "passed": len(width_failures) == 0,
            "failures": width_failures,
        }
    )

    all_passed = all(c["passed"] for c in checks)
    summary = {
        "schema_version": "mantra.validation.directional-sensitivity-benchmark-verification/v1alpha1",
        "all_passed": all_passed,
        "checks": checks,
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_bytes((json.dumps(summary, indent=2) + "\n").encode())
    print(f"wrote {SUMMARY_PATH}")

    for check in checks:
        status = "PASS" if check["passed"] else "FAIL"
        print(f"[{status}] {check['name']}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
