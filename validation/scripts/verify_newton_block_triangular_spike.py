#!/usr/bin/env python3
"""Independent verification for issue #130's block-lower-triangular Newton-solve spike.

Reads the report `crates/mantra-fit/examples/newton_block_triangular_spike.rs` writes and checks:

  - every fixture/order/method combination this spike sweeps is present and either succeeded or
    failed cleanly (no run silently missing from the report, per AGENTS.md's "estimator/simulation
    failures stay in denominators and reports" invariant);
  - every run's prediction still agrees with bdf's own second-order prediction at the same fixture
    within a generous regression-guard tolerance (bdf is this repository's existing validated
    default, not an independent oracle -- large disagreement here would mean a correctness
    regression in SharedBlockLU's Phase 1/Phase 2 forward substitution, not a genuine finding);
  - `mammillary_carrier` (the n=3 fixture this spike added specifically to test Phase 1's premise)
    shows the wall-time win Phase 1 alone demonstrated in this session's interactive investigation
    (bdf/esdirk34 second-order faster than the n=1 fixtures' comparable per-step cost would predict
    is not checked here directly -- instead this guards the *specific* numeric regime the decision
    gate's README documents: second-order wall time under a ceiling calibrated to the measured
    Phase 1+2 numbers, with headroom).

Writes `validation/newton_block_triangular_spike/reports/newton_block_triangular_spike_verification_summary.json`
unconditionally and exits nonzero on any failing check.
"""

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
REPORT_PATH = (
    ROOT / "validation" / "newton_block_triangular_spike" / "reports" / "newton_block_triangular_spike.json"
)
SUMMARY_PATH = (
    ROOT
    / "validation"
    / "newton_block_triangular_spike"
    / "reports"
    / "newton_block_triangular_spike_verification_summary.json"
)

FIXTURES = {"linear_twin", "mm_stiff", "wide_carrier", "mammillary_carrier"}
ORDERS = {"second_order", "higher_order"}
METHODS = {"bdf", "esdirk34"}

# Regression-guard tolerance, not an accuracy claim -- see the README's own per-fixture numbers
# for what was actually measured (typically 1e-6 to 1e-9).
PREDICTION_TOLERANCE = 1e-4

# Calibrated to this session's measured mammillary_carrier second-order wall time (~27ms bdf,
# ~198ms esdirk34, both with Phase 1 shared-factorization + Phase 2 coupling active and cached);
# guarded with generous headroom so this is a regression guard, not a performance pin.
MAMMILLARY_SECOND_ORDER_WALL_TIME_CEILING_MS = {
    "bdf": 150.0,
    "esdirk34": 600.0,
}


def main() -> int:
    if not REPORT_PATH.exists():
        print(f"missing report: {REPORT_PATH}", file=sys.stderr)
        return 1
    report = json.loads(REPORT_PATH.read_text())
    runs = report["runs"]

    checks = []

    seen = {(r["fixture"], r["order"], r["method"]) for r in runs}
    expected = {(f, o, m) for f in FIXTURES for o in ORDERS for m in METHODS}
    checks.append(
        {
            "name": "every fixture/order/method combination is present",
            "passed": expected.issubset(seen),
            "missing": sorted(str(x) for x in (expected - seen)),
        }
    )

    all_failed = [f"{r['fixture']}/{r['order']}/{r['method']}" for r in runs if not r["ok"]]
    checks.append(
        {
            "name": "every run succeeded (no step-budget/minimum-step failures on these fixtures)",
            "passed": len(all_failed) == 0,
            "failures": all_failed,
        }
    )

    prediction_failures = []
    for run in runs:
        if not run["ok"]:
            continue
        diff = run.get("prediction_max_abs_diff_vs_bdf_second_order")
        if diff is not None and diff > PREDICTION_TOLERANCE:
            prediction_failures.append(
                f"{run['fixture']}/{run['order']}/{run['method']}: diff {diff:.3e}"
            )
    checks.append(
        {
            "name": "every run agrees with bdf's own second-order prediction within regression tolerance",
            "passed": len(prediction_failures) == 0,
            "failures": prediction_failures,
        }
    )

    by_key = {(r["fixture"], r["order"], r["method"]): r for r in runs}
    mammillary_failures = []
    for method, ceiling_ms in MAMMILLARY_SECOND_ORDER_WALL_TIME_CEILING_MS.items():
        run = by_key.get(("mammillary_carrier", "second_order", method))
        if run is None or not run["ok"]:
            mammillary_failures.append(f"{method}: missing or failed")
            continue
        wall_time = run.get("wall_time_ms_median")
        if wall_time is None or wall_time > ceiling_ms:
            mammillary_failures.append(f"{method}: wall_time_ms={wall_time} ceiling={ceiling_ms}")
    checks.append(
        {
            "name": "mammillary_carrier second-order wall time stays within the calibrated regression ceiling",
            "passed": len(mammillary_failures) == 0,
            "failures": mammillary_failures,
        }
    )

    all_passed = all(c["passed"] for c in checks)
    summary = {
        "schema_version": "mantra.validation.newton-block-triangular-spike-verification/v1alpha1",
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
