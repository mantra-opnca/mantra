#!/usr/bin/env python3
"""Independent verification for issue #145 phase 1's jet-valued-Rodas4 benchmark matrix.

Reads the report `crates/mantra-fit/examples/rodas4_jet_comparison.rs` writes and checks:

  - every run either succeeded or failed cleanly (no run silently missing from the report, per
    AGENTS.md's "estimator/simulation failures stay in denominators and reports" invariant --
    this harness's own "denominator" is the full method x order x fixture cross product);
  - on the `linear_twin` control fixture, `rodas4_jet` and `rodas4` agree with `bdf`'s prediction
    to a generous regression-guard tolerance (a control fixture, not a stiffness stress case --
    large disagreement here would mean an implementation bug, not a genuine finding);
  - `rodas4_jet`'s gradient accuracy stays within its own documented (much tighter than
    `rodas4`'s forward-differenced-Jacobian) characteristic across every fixture/order it ran --
    confirms the exact-jet-Jacobian accuracy phase 1 measured is not a fluke of one fixture;
  - the `wide_carrier` higher-order cost ratio: `rodas4_jet` stays within a regression ceiling of
    `bdf` (never catastrophic like the existing `rodas4`'s ~97x/#137 finding) *and* is measurably
    faster than `rodas4` at the same fixture/order (a regression guard that the jet-valued win
    this phase measured has not silently regressed away).

Writes
`validation/rodas4_jet_comparison/reports/rodas4_jet_comparison_verification_summary.json`
unconditionally and exits nonzero on any failing check.
"""

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
REPORT_PATH = ROOT / "validation" / "rodas4_jet_comparison" / "reports" / "rodas4_jet_comparison.json"
SUMMARY_PATH = (
    ROOT
    / "validation"
    / "rodas4_jet_comparison"
    / "reports"
    / "rodas4_jet_comparison_verification_summary.json"
)

# Regression-guard tolerances, not accuracy claims -- see the module doc and the README's own
# per-fixture numbers for what was actually measured.
CONTROL_PREDICTION_TOLERANCE = 1e-4
# rodas4_jet's exact jet-valued Jacobian measured ~1e-6-1e-5 gradient agreement with bdf across
# every fixture this phase swept (vs rodas4's own documented, much looser ~3e-3 characteristic
# from its forward-differenced block-diagonal-approximate Jacobian) -- gated separately so a
# genuine rodas4_jet accuracy regression isn't masked by rodas4's already-known looser number.
RODAS4_JET_GRADIENT_TOLERANCE = 1e-3
RODAS4_JET_PREDICTION_TOLERANCE = 1e-5
# rodas4_jet on wide_carrier/higher_order measured ~2.8x bdf's wall time in the run this script's
# ceiling was calibrated against (vs rodas4's own ~91x in the same run) -- guard with headroom so
# a further regression is caught without pinning to one measured build's exact number.
WIDE_CARRIER_HIGHER_ORDER_RODAS4_JET_COST_RATIO_CEILING = 15.0
# rodas4_jet measured ~32x faster than rodas4 on wide_carrier/higher_order in the calibrating
# run -- guard that the jet-valued win stays real (at least a 2x speedup), not that it stays 32x.
WIDE_CARRIER_HIGHER_ORDER_JET_SPEEDUP_FLOOR = 2.0


def main() -> int:
    if not REPORT_PATH.exists():
        print(f"missing report: {REPORT_PATH}", file=sys.stderr)
        return 1
    report = json.loads(REPORT_PATH.read_text())
    runs = report["runs"]

    checks = []

    expected_fixtures = {
        "linear_twin",
        "mm_stiff",
        "wide_carrier",
        "wide_carrier_15",
        "dense_observations",
        "infusion_boundary",
        "stiff_linear",
    }
    expected_orders = {"second_order", "higher_order"}
    expected_methods = {"bdf", "rodas4", "rodas4_jet"}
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
    for order in expected_orders:
        for method in ("rodas4", "rodas4_jet"):
            run = by_key.get(("linear_twin", order, method))
            if run is None or not run["ok"]:
                control_failures.append(f"{order}/{method}: missing or failed")
                continue
            pred_diff = run.get("prediction_max_abs_diff_vs_bdf")
            if pred_diff is not None and pred_diff > CONTROL_PREDICTION_TOLERANCE:
                control_failures.append(f"{order}/{method}: prediction diff {pred_diff:.3e}")
    checks.append(
        {
            "name": "linear_twin control: rodas4 and rodas4_jet agree with bdf within regression tolerance",
            "passed": len(control_failures) == 0,
            "failures": control_failures,
        }
    )

    jet_accuracy_failures = []
    for run in runs:
        if run["method"] != "rodas4_jet" or not run["ok"]:
            continue
        pred_diff = run.get("prediction_max_abs_diff_vs_bdf")
        if pred_diff is not None and pred_diff > RODAS4_JET_PREDICTION_TOLERANCE:
            jet_accuracy_failures.append(
                f"{run['fixture']}/{run['order']}: prediction diff {pred_diff:.3e}"
            )
        grad_diff = run.get("gradient_max_abs_diff_vs_bdf")
        if grad_diff is not None and grad_diff > RODAS4_JET_GRADIENT_TOLERANCE:
            jet_accuracy_failures.append(
                f"{run['fixture']}/{run['order']}: gradient diff {grad_diff:.3e}"
            )
    checks.append(
        {
            "name": "rodas4_jet prediction/gradient accuracy holds across every fixture/order",
            "passed": len(jet_accuracy_failures) == 0,
            "failures": jet_accuracy_failures,
        }
    )

    bdf_wide_higher = by_key.get(("wide_carrier", "higher_order", "bdf"))
    rodas4_wide_higher = by_key.get(("wide_carrier", "higher_order", "rodas4"))
    jet_wide_higher = by_key.get(("wide_carrier", "higher_order", "rodas4_jet"))
    cost_ratio_vs_bdf = None
    speedup_vs_rodas4 = None
    cost_check_passed = True
    if bdf_wide_higher and jet_wide_higher and bdf_wide_higher["ok"] and jet_wide_higher["ok"]:
        bdf_time = bdf_wide_higher["wall_time_ms_median"]
        jet_time = jet_wide_higher["wall_time_ms_median"]
        if bdf_time and jet_time:
            cost_ratio_vs_bdf = jet_time / bdf_time
            cost_check_passed = (
                cost_ratio_vs_bdf <= WIDE_CARRIER_HIGHER_ORDER_RODAS4_JET_COST_RATIO_CEILING
            )
        if rodas4_wide_higher and rodas4_wide_higher["ok"]:
            rodas4_time = rodas4_wide_higher["wall_time_ms_median"]
            if rodas4_time and jet_time:
                speedup_vs_rodas4 = rodas4_time / jet_time
                cost_check_passed = cost_check_passed and (
                    speedup_vs_rodas4 >= WIDE_CARRIER_HIGHER_ORDER_JET_SPEEDUP_FLOOR
                )
    else:
        cost_check_passed = False
    checks.append(
        {
            "name": "wide_carrier higher-order rodas4_jet stays cheap vs bdf and faster than rodas4",
            "passed": cost_check_passed,
            "cost_ratio_vs_bdf": cost_ratio_vs_bdf,
            "cost_ratio_ceiling": WIDE_CARRIER_HIGHER_ORDER_RODAS4_JET_COST_RATIO_CEILING,
            "speedup_vs_rodas4": speedup_vs_rodas4,
            "speedup_floor": WIDE_CARRIER_HIGHER_ORDER_JET_SPEEDUP_FLOOR,
        }
    )

    all_passed = all(c["passed"] for c in checks)
    summary = {
        "schema_version": "mantra.validation.rodas4-jet-comparison-verification/v1alpha1",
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
