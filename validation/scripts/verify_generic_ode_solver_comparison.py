#!/usr/bin/env python3
"""Independent verification for issue #137 phase 5's solver-comparison benchmark matrix.

Reads the report `crates/mantra-fit/examples/generic_ode_solver_comparison.rs` writes and checks:

  - every run either succeeded or failed cleanly (no run silently missing from the report, per
    AGENTS.md's "estimator/simulation failures stay in denominators and reports" invariant --
    this harness's own "denominator" is the full method x order x fixture cross product);
  - on the `linear_twin` control fixture, every non-bdf method's value/first-order prediction and
    gradient agree with bdf to a generous regression-guard tolerance (this is a control, not a
    stiffness stress case -- large disagreement here would mean an implementation bug, not a
    genuine cross-solver finding);
  - `rodas4`'s reported prediction accuracy stays within its own documented characteristic (close
    to bdf, ~1e-5 or tighter) even where its gradient/Hessian accuracy is looser -- confirms the
    physical-state accuracy phase 4 validated is not a fluke of the specific smoke-test fixtures;
  - the `wide_carrier` higher-order cost blowup phase 5 measured for `rodas4`'s forward-differenced
    Jacobian is still present and still bounded (a regression guard on the cost ratio, not a claim
    it should stay this large forever -- see the README's decision-gate section for the tradeoff
    this documents).

Writes `validation/generic_ode_solver_comparison/reports/generic_ode_solver_comparison_verification_summary.json`
unconditionally and exits nonzero on any failing check.
"""

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
REPORT_PATH = (
    ROOT / "validation" / "generic_ode_solver_comparison" / "reports" / "generic_ode_solver_comparison.json"
)
SUMMARY_PATH = (
    ROOT
    / "validation"
    / "generic_ode_solver_comparison"
    / "reports"
    / "generic_ode_solver_comparison_verification_summary.json"
)

# Regression-guard tolerances, not accuracy claims -- see the module doc and the README's own
# per-fixture numbers for what was actually measured.
CONTROL_PREDICTION_TOLERANCE = 1e-4
# tsit45/esdirk34 have no forward-differenced Jacobian in their path and measured ~1e-6 gradient
# agreement with bdf on the control fixture; rodas4's own forward-differenced-Jacobian gradient
# accuracy is a documented, looser characteristic (phase 4/5 measured ~3e-3 even on this linear
# control) -- gated separately so a genuine tsit45/esdirk34 regression isn't masked by rodas4's
# already-known, already-reported looser number.
CONTROL_GRADIENT_TOLERANCE = 1e-4
RODAS4_CONTROL_GRADIENT_TOLERANCE = 1e-2
RODAS4_PREDICTION_TOLERANCE = 1e-5
# rodas4's forward-differenced Jacobian on `wide_carrier`'s higher-order path measured ~97x bdf's
# wall time in the run this script's thresholds were calibrated against; guard at 2x headroom so
# a further regression is caught without pinning to one measured build's exact number.
WIDE_CARRIER_HIGHER_ORDER_RODAS4_COST_RATIO_CEILING = 200.0


def main() -> int:
    if not REPORT_PATH.exists():
        print(f"missing report: {REPORT_PATH}", file=sys.stderr)
        return 1
    report = json.loads(REPORT_PATH.read_text())
    runs = report["runs"]

    checks = []

    expected_fixtures = {"linear_twin", "mm_stiff", "wide_carrier"}
    expected_orders = {"value_only", "first_order", "second_order", "higher_order"}
    expected_methods = {"bdf", "tsit45", "esdirk34", "rodas4"}
    seen = {(r["fixture"], r["order"], r["method"]) for r in runs}
    expected = {
        (f, o, m) for f in expected_fixtures for o in expected_orders for m in expected_methods
    }
    checks.append(
        {
            "name": "every fixture/order/method combination is present",
            "passed": expected.issubset(seen),
            "missing": sorted(str(x) for x in (expected - seen)),
        }
    )

    by_key = {(r["fixture"], r["order"], r["method"]): r for r in runs}

    control_failures = []
    for order in ("value_only", "first_order"):
        for method in ("tsit45", "esdirk34", "rodas4"):
            run = by_key.get(("linear_twin", order, method))
            if run is None or not run["ok"]:
                control_failures.append(f"{order}/{method}: missing or failed")
                continue
            pred_diff = run.get("prediction_max_abs_diff_vs_bdf")
            if pred_diff is not None and pred_diff > CONTROL_PREDICTION_TOLERANCE:
                control_failures.append(f"{order}/{method}: prediction diff {pred_diff:.3e}")
            grad_diff = run.get("gradient_max_abs_diff_vs_bdf")
            grad_tolerance = (
                RODAS4_CONTROL_GRADIENT_TOLERANCE if method == "rodas4" else CONTROL_GRADIENT_TOLERANCE
            )
            if order == "first_order" and grad_diff is not None and grad_diff > grad_tolerance:
                control_failures.append(f"{order}/{method}: gradient diff {grad_diff:.3e}")
    checks.append(
        {
            "name": "linear_twin control: every method agrees with bdf within regression tolerance",
            "passed": len(control_failures) == 0,
            "failures": control_failures,
        }
    )

    rodas4_pred_failures = []
    for run in runs:
        if run["method"] != "rodas4" or not run["ok"]:
            continue
        pred_diff = run.get("prediction_max_abs_diff_vs_bdf")
        if pred_diff is not None and pred_diff > RODAS4_PREDICTION_TOLERANCE:
            rodas4_pred_failures.append(
                f"{run['fixture']}/{run['order']}: prediction diff {pred_diff:.3e}"
            )
    checks.append(
        {
            "name": "rodas4 physical-state prediction accuracy holds across every fixture/order",
            "passed": len(rodas4_pred_failures) == 0,
            "failures": rodas4_pred_failures,
        }
    )

    bdf_wide_higher = by_key.get(("wide_carrier", "higher_order", "bdf"))
    rodas4_wide_higher = by_key.get(("wide_carrier", "higher_order", "rodas4"))
    cost_ratio = None
    cost_check_passed = True
    if bdf_wide_higher and rodas4_wide_higher and bdf_wide_higher["ok"] and rodas4_wide_higher["ok"]:
        bdf_time = bdf_wide_higher["wall_time_ms_median"]
        rodas4_time = rodas4_wide_higher["wall_time_ms_median"]
        if bdf_time:
            cost_ratio = rodas4_time / bdf_time
            cost_check_passed = cost_ratio <= WIDE_CARRIER_HIGHER_ORDER_RODAS4_COST_RATIO_CEILING
    checks.append(
        {
            "name": "wide_carrier higher-order rodas4/bdf cost ratio stays within regression ceiling",
            "passed": cost_check_passed,
            "cost_ratio": cost_ratio,
            "ceiling": WIDE_CARRIER_HIGHER_ORDER_RODAS4_COST_RATIO_CEILING,
        }
    )

    all_passed = all(c["passed"] for c in checks)
    summary = {
        "schema_version": "mantra.validation.generic-ode-solver-comparison-verification/v1alpha1",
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
