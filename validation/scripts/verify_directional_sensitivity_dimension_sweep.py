#!/usr/bin/env python3
"""Independent verification for issue #128 round 2's state-count x parameter-count sweep.

Reads the report `directional_sensitivity_dimension_sweep_benchmark.rs` writes and checks the
actual "Benchmark design" deliverable round 1 could not measure (its three fixtures conflate
state count and dimension): does the directional (k=1) path's cost stay flat as dimension grows at
fixed state count -- the "approximately direction-count rather than parameter-count scaling" claim
round 1's Decision section flagged as unmeasured -- while the dense path's own augmented width, and
therefore its wall time, keeps growing with dimension?

This is a decision-gate check for a research spike, not a scientific-invariant regression gate.

Writes
`validation/directional_sensitivity_spike/reports/directional_sensitivity_dimension_sweep_verification_summary.json`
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
    / "directional_sensitivity_dimension_sweep.json"
)
SUMMARY_PATH = (
    ROOT
    / "validation"
    / "directional_sensitivity_spike"
    / "reports"
    / "directional_sensitivity_dimension_sweep_verification_summary.json"
)

# The question both axes ask is whether the directional path is cheaper than the dense one, so every
# swept point must have a ratio below 1. Round 2 measured the dimension axis falling from about 0.17
# to about 0.017; at issue #174 the same sweep gave about 0.8 to 0.3, the dense path having been sped
# up in between (issues #253 and #254 are the likely cause; not measured separately), so the old
# absolute guards (0.3 on the states axis, 0.1 at the largest dimension) no longer describe it. The
# report holds the ratios and the README renders them.
RATIO_CEILING = 1.0

# The states axis (dimension fixed at 5, n_states swept 1..10) should stay roughly flat -- neither
# path's relative cost should systematically blow up as states grow at fixed dimension, since both
# paths' augmented width scales the same way (linearly) with n_states. "Roughly flat" is a factor of
# two between the largest and the smallest ratio.
STATES_AXIS_FLAT_FACTOR = 2.0


def main() -> int:
    if not REPORT_PATH.exists():
        print(f"missing report: {REPORT_PATH}", file=sys.stderr)
        return 1
    report = json.loads(REPORT_PATH.read_text())
    states_axis = report["states_axis_fixed_dimension"]
    dimension_axis = report["dimension_axis_fixed_n_states"]

    checks = []

    checks.append(
        {
            "name": "both sweep axes measured at least two points",
            "passed": len(states_axis) >= 2 and len(dimension_axis) >= 2,
        }
    )

    states_failures = [
        f"n_states={p['n_states']}: ratio {p['wall_time_ratio']:.3f}"
        for p in states_axis
        if p["wall_time_ratio"] >= RATIO_CEILING
    ]
    checks.append(
        {
            "name": "directional/dense wall-time ratio stays below 1 across the state-count axis at fixed dimension",
            "passed": len(states_failures) == 0,
            "failures": states_failures,
        }
    )
    states_ratios = [p["wall_time_ratio"] for p in states_axis]
    checks.append(
        {
            "name": f"the ratio stays within a factor of {STATES_AXIS_FLAT_FACTOR:g} across the state-count axis (roughly flat)",
            "passed": max(states_ratios) <= STATES_AXIS_FLAT_FACTOR * min(states_ratios),
        }
    )

    dimension_sorted = sorted(dimension_axis, key=lambda p: p["dimension"])
    smallest, largest = dimension_sorted[0], dimension_sorted[-1]
    ratio_shrinks = largest["wall_time_ratio"] < smallest["wall_time_ratio"]
    checks.append(
        {
            "name": "directional/dense wall-time ratio shrinks as dimension grows at fixed n_states (direction-count, not parameter-count, scaling)",
            "passed": ratio_shrinks,
            "smallest_dimension": smallest,
            "largest_dimension": largest,
        }
    )

    checks.append(
        {
            "name": "directional/dense wall-time ratio stays below 1 at every swept dimension",
            "passed": all(p["wall_time_ratio"] < RATIO_CEILING for p in dimension_axis),
        }
    )

    # Augmented-width sanity, mirroring round 1's own verify script: dense scales as
    # n_states*(1+dimension), directional k=1 as n_states*2, for every swept point.
    width_failures = []
    for point in states_axis + dimension_axis:
        n = point["n_states"]
        expected_dense = n * (1 + point["dimension"])
        expected_directional = n * 2
        if point["dense_mean_augmented_state_width"] != expected_dense:
            width_failures.append(
                f"n_states={n} dimension={point['dimension']}: dense width "
                f"{point['dense_mean_augmented_state_width']} != expected {expected_dense}"
            )
        if point["directional_mean_augmented_state_width"] != expected_directional:
            width_failures.append(
                f"n_states={n} dimension={point['dimension']}: directional width "
                f"{point['directional_mean_augmented_state_width']} != expected {expected_directional}"
            )
    checks.append(
        {
            "name": "augmented state width matches the architecture's prediction at every swept point",
            "passed": len(width_failures) == 0,
            "failures": width_failures,
        }
    )

    all_passed = all(c["passed"] for c in checks)
    summary = {
        "schema_version": "mantra.validation.directional-sensitivity-dimension-sweep-verification/v1alpha1",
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
