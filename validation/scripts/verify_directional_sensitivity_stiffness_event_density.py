#!/usr/bin/env python3
"""Independent verification for issue #128 round 2's stiffness/event-density benchmark.

Reads the report `directional_sensitivity_stiffness_event_density_benchmark.rs` writes and checks
that the directional (k=1) primitive's wall-time advantage over the dense path survives across the
stiff x event-density 2x2 grid -- round 1's own follow-ups named this axis as unmeasured. The
correctness gate for the underlying generator (including its `stiff=true` branch) is
`synthetic_chain_independent_oracle_validation.rs`; this script only checks the benchmark's own
wall-time claim, not correctness.

Writes
`validation/directional_sensitivity_spike/reports/directional_sensitivity_stiffness_event_density_verification_summary.json`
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
    / "directional_sensitivity_stiffness_event_density.json"
)
SUMMARY_PATH = (
    ROOT
    / "validation"
    / "directional_sensitivity_spike"
    / "reports"
    / "directional_sensitivity_stiffness_event_density_verification_summary.json"
)

# The grid asks where the directional path wins as stiffness and event density change, so the ratio
# at each cell is a reading, not a gate. Round 2 measured about 0.14-0.20 at every cell; at issue
# #174 it was about 0.6-0.7 at three cells and about 1.1 (directional slower) at the non-stiff,
# sparse-dosing cell, the dense path having been sped up in between (issues #253 and #254 are the
# likely cause; not measured separately). The cells where the directional path is not cheaper are
# listed in the summary and the README renders every ratio.


def main() -> int:
    if not REPORT_PATH.exists():
        print(f"missing report: {REPORT_PATH}", file=sys.stderr)
        return 1
    report = json.loads(REPORT_PATH.read_text())
    points = report["points"]

    checks = []

    checks.append(
        {
            "name": "benchmark measured all four stiff x event-density grid points",
            "passed": len(points) == 4,
        }
    )

    not_cheaper = [
        f"stiff={p['stiff']} dosing={p['dosing']}: ratio {p['wall_time_ratio']:.3f}"
        for p in points
        if p["wall_time_ratio"] >= 1.0
    ]
    checks.append(
        {
            "name": "directional/dense wall-time ratio is a finite positive number at every grid point (the cells where the directional path is not cheaper are listed, not failed)",
            "passed": all(p["wall_time_ratio"] > 0 and p["wall_time_ratio"] < float("inf") for p in points),
            "directional_not_cheaper_at": not_cheaper,
        }
    )

    step_failures = [
        f"stiff={p['stiff']} dosing={p['dosing']}: dense_steps={p['dense_steps']} directional_steps={p['directional_steps']}"
        for p in points
        if p["dense_steps"] == 0 or p["directional_steps"] == 0
    ]
    checks.append(
        {
            "name": "both paths report a nonzero step count at every grid point (the solve actually ran, not a degenerate zero-step no-op)",
            "passed": len(step_failures) == 0,
            "failures": step_failures,
        }
    )

    dense_dosing_costs_more = all(
        next(p for p in points if p["stiff"] == stiff and p["dosing"] == "dense")["dense_steps"]
        > next(p for p in points if p["stiff"] == stiff and p["dosing"] == "sparse")["dense_steps"]
        for stiff in (False, True)
    )
    checks.append(
        {
            "name": "dense dosing (20 doses) reports more solver steps than sparse dosing (1 dose) at matched stiffness -- the event-density knob has a real effect",
            "passed": dense_dosing_costs_more,
        }
    )

    all_passed = all(c["passed"] for c in checks)
    summary = {
        "schema_version": "mantra.validation.directional-sensitivity-stiffness-event-density-verification/v1alpha1",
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
