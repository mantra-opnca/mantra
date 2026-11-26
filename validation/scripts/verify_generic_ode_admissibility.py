#!/usr/bin/env python3
"""Asserts what validation/generic_ode_admissibility/README.md states beyond its tables (issue #14).

The tables are rendered from the report by `render_generic_ode_admissibility.py`; this script holds
the prose to the same report (and, for finding 3, to the run kept as `_f9665452`), so a rerun that
changed a stated fact fails here rather than leaving the page describing an older run.

Usage: verify_generic_ode_admissibility.py [ROOT]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generic_ode_admissibility as study  # noqa: E402
import render_generic_ode_admissibility as render  # noqa: E402

LAYER = Path("validation/generic_ode_admissibility")
REPORT = LAYER / "reports" / "generic_ode_admissibility.json"
BEFORE_STARTING_STEP = LAYER / "reports" / "generic_ode_admissibility_f9665452.json"
CONSERVATIVE = ("mpe", "mprk22", "mpdec3", "mpdec4")
ORDER_REDUCED = ("linear2", "power_gamma_1", "tmdd_kon_0.03", "tmdd_kon_1")


def check(condition, message):
    if not condition:
        raise SystemExit(f"verify_generic_ode_admissibility: {message}")


def rows(report, **where):
    return [r for r in report["solve"] if "harness_failure" not in r
            and all(r.get(k) == v for k, v in where.items())]


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    report = json.loads((root / REPORT).read_text())
    readme = (root / LAYER / "README.md").read_text()
    scale = render.scale_of(report)

    # Provenance: computed at a revision, from a clean tree.
    check(report.get("head") and report.get("working_tree_dirty") is False, "report not stamped clean")
    # The only requests lost are rodas4's higher-order TMDD solves (the issue #137 cost).
    lost = [r for r in report["solve"] if "harness_failure" in r]
    check(all(r["fixture"].startswith("tmdd") and r["method"] == "rodas4" for r in lost), f"unexpected harness failures {lost}")
    have = {(r["fixture"], r["order"]) for r in rows(report, method="rodas4", variant="base")}
    check(all((r["fixture"], "higher_order") not in have for r in lost), "a timed-out request has results")

    # Oracle and twins.
    check(all(c["max_error_over_scale"] < 1e-9 for c in report["oracle_self_checks"]), "oracle self-check")
    check(all(t["max_relative_difference"] < 1e-12 and t["max_lifted_pair_difference"] == 0.0
              for t in report["twin_checks"]), "a twin disagrees with its model")

    # The gate, recomputed, and the sentence stating it.
    gate = study.gate(report["solve"], report["objective"], report["cost"])
    check(gate == report["gate"], "the stored gate is not the gate the rows give")
    check(gate["tripped"] == {"a": False, "b": True, "c": False}, f"gate outcome {gate['tripped']}")
    check("**Gate outcome: tripped on (b), not on (a) or (c).**" in readme, "README's gate sentence")
    # (a): no run below -10 atol at rtol <= 1e-6 in this run; in the run kept as `_f9665452`, two
    # `bdf` value-only runs by its letter only, never materially below zero.
    check(not gate["a_negative_amounts"], "(a) tripped")
    before = json.loads((root / BEFORE_STARTING_STEP).read_text())
    then = before["gate"]["a_negative_amounts"]
    before_scale = render.scale_of(before)
    check(len(then) == 2 and all(c["method"] == "bdf" and c["order"] == "value_only"
                                 and c["min_amount"] / before_scale[c["fixture"]] > -1e-8 for c in then),
          "(a) in the run kept as _f9665452")
    tight = [r for r in report["solve"] if "harness_failure" not in r and r["rtol"] <= 1e-6 and r.get("min_amount") is not None]
    check(min(r["min_amount"] / scale[r["fixture"]] for r in tight) > -1e-8, "an amount below 1e-8 of scale at rtol <= 1e-6")
    # (b): a tenth of bdf's attempts in power_gamma_1's tail at rtol 1e-4; tsit45 fails that tail
    # at every tolerance; every hill subject fails under tsit45 at 1e-4; power's from +4 SD.
    bdf_tail = rows(report, fixture="power_gamma_1", variant="tail", method="bdf", order="value_only", rtol=1e-4)
    check(bdf_tail and bdf_tail[0]["domain_share"] >= 0.09 and bdf_tail[0]["ok"], "bdf's share in the power tail")
    tsit = rows(report, fixture="power_gamma_1", variant="tail", method="tsit45")
    check(tsit and all(not r["ok"] and r["error"].get("ode_failure") == "non_finite_state" for r in tsit), "tsit45 on the power tail")
    hill = [r for r in report["objective"] if r.get("fixture") == "hill_h_1_5" and r.get("method") == "tsit45" and r.get("rtol") == 1e-4]
    check(hill and all(r["failed_subjects"] == 12 and r["domain_errors_at_negative"] > 0 for r in hill), "hill population under tsit45")
    power = [r for r in report["objective"] if r.get("fixture") == "power_gamma_1" and r.get("method") == "tsit45"
             and r.get("failed_subjects")]
    check(power and all(r["eta_start"] == [4.0 * study.OMEGA_SD] and r["failed_subjects"] == 12 for r in power), "power population under tsit45")
    # (c): nothing loose was good and cheap.
    check(not gate["c_loose_tolerance_refused"], "(c)")

    # Silent errors: none from a Rosenbrock stepper now; finding 3 in the earlier run.
    silent = [r for r in report["solve"] if "harness_failure" not in r and r["ok"] and (r.get("prediction_error") or 0) > 1.0]
    check(silent and all(r["method"] in ("auto", "tsit45") and r["rtol"] == 1e-4 for r in silent), f"silent errors {silent}")
    one_step = [r for r in before["solve"] if "harness_failure" not in r and r["fixture"] == "mm_vmax_over_km_1000"
                and r["method"] in ("rodas4", "rodas4_jet") and r["rtol"] == 1e-4 and r["variant"] == "base" and r["ok"]]
    check(one_step and all(r["accepted_steps"] == 1 and r["prediction_error"] > 1e5 and r["min_amount"] < -40.0
                           for r in one_step), "finding 3 in the run before the starting step")

    # Boundary: in the earlier run every production stepper refused both infusions; since `pow`
    # takes a zero base (cd727180) and `rodas4` takes a refused augmented-Jacobian column from inside
    # the domain (issue #359) none refuses, and the one failure is `tsit45`'s trial below zero on
    # `hill_h_1_5` at rtol 1e-4. `rodas4` at second order completes at every tolerance with its
    # refused evaluations all at the boundary, within 1% of `rodas4_jet` in as many accepted steps;
    # every other completed run meets at most 4. Every prototype completed.
    for fixture in ("hill_h_1_5", "power_gamma_1"):
        earlier = [r for r in before["solve"] if "harness_failure" not in r and r["fixture"] == fixture
                   and r["variant"] == "infusion"]
        # (`power_gamma_1` was added after that run.)
        check((earlier or fixture == "power_gamma_1")
              and all(not r["ok"] and r["boundary_domain_errors"] > 0 for r in earlier),
              f"{fixture} infusion refusals in the run kept as _f9665452")
        production = rows(report, fixture=fixture, variant="infusion")
        failed = [r for r in production if not r["ok"]]
        expected = 1 if fixture == "hill_h_1_5" else 0
        check(len(failed) == expected and all(r["method"] == "tsit45" and r["rtol"] == 1e-4
                                              and r["boundary_domain_errors"] == 0
                                              and r["domain_errors_at_negative"] > 0 for r in failed),
              f"{fixture} infusion: the failures")
        second = [r for r in production if r["method"] == "rodas4" and r["order"] == "second_order"]
        check(len(second) == 3 and all(r["ok"] and r["boundary_domain_errors"] > 0
                                       and r["domain_errors_at_negative"] == 0 for r in second),
              f"{fixture} infusion: rodas4 at second order (issue #359)")
        for r in second:
            jet = rows(report, fixture=fixture, variant="infusion", method="rodas4_jet", order="second_order", rtol=r["rtol"])
            check(jet and jet[0]["accepted_steps"] == r["accepted_steps"]
                  and abs(r["prediction_error"] / jet[0]["prediction_error"] - 1.0) < 0.01,
                  f"{fixture} infusion: rodas4 against rodas4_jet at rtol {r['rtol']}")
        check(all(r["boundary_domain_errors"] <= 4 for r in production if r["ok"] and r not in second),
              f"{fixture} infusion: completed runs")
        for variant in ("infusion", "tail"):
            protos = [r for r in report["prototype"] if r["fixture"] == fixture and r["variant"] == variant]
            check(protos and all(r["ok"] for r in protos), f"{fixture} {variant} prototypes")
    check("It now takes such a column from just inside the domain" in readme
          and "issue #359, the sixth defect below" in readme, "README's boundary paragraph names issue #359")

    # Prototypes: positive at every stage; conservative schemes keep their invariants to rounding.
    for r in report["prototype"]:
        check(min(v for v in r["min_any_stage"] if v is not None) >= 0.0, f"a negative stage {r['fixture']} {r['scheme']}")
    for r in report["prototype"]:
        if r.get("ok") and r["scheme"] in CONSERVATIVE:
            if r.get("invariant_residual") is not None and not r["fixture"].startswith("tmdd") and r["variant"] != "order_positive_start":
                check(r["invariant_residual"] < 1e-10, f"invariant {r['fixture']} {r['scheme']}")
            if r.get("lifted_invariant_residual") is not None and r["variant"] != "order_positive_start":
                check(r["lifted_invariant_residual"] < 1e-10, f"lifted invariant {r['fixture']} {r['scheme']}")

    # Orders: MPRK22 second order where asymptotic; MPDeC reduced from an empty start, restored filled.
    declared, filled = render.observed_orders(report), render.observed_orders(report, "order_positive_start")
    for fixture in ("linear2", "mm_vmax_over_km_1", "mm_vmax_over_km_10", "mm_vmax_over_km_100", "hill_h_1_5",
                    "power_gamma_1", "tmdd_kon_0.03", "tmdd_kon_1", "tmdd_kon_10"):
        check(1.9 <= declared[(fixture, "mprk22")][0] <= 2.1, f"mprk22 order on {fixture}")
    for fixture in ORDER_REDUCED + ("mm_vmax_over_km_1",):
        for scheme, nominal in (("mpdec3", 3), ("mpdec4", 4)):
            if fixture == "mm_vmax_over_km_1" and scheme == "mpdec3":
                continue
            check(declared[(fixture, scheme)][0] < nominal - 0.5, f"{scheme} not reduced on {fixture}")
            check(abs(filled[(fixture, scheme)][0] - nominal) <= 0.15, f"{scheme} not restored on {fixture}")

    # Cost at matched accuracy (the rendered `cost_range` sentence): from about 1x to a few hundred
    # times, cheaper only at 1e-3 on the linear fixtures (timing noise decides `linear2`'s, near 1x)
    # and on power.
    ratios = {}
    for fixture in render.fixtures_of(report):
        for target in render.ERROR_TARGETS:
            (p_ms, _), (q_ms, _) = render.frontier(report, fixture, target)
            ratios[(fixture, target)] = q_ms / p_ms
    cheaper = {k for k, v in ratios.items() if v < 1.0}
    check(cheaper <= {("linear2", 1e-3), ("linear2_stiff", 1e-3), ("power_gamma_1", 1e-3), ("power_gamma_1", 1e-5)},
          f"cheaper {cheaper}")
    rest = [v for k, v in ratios.items() if k not in cheaper]
    check(1.0 <= min(rest) < 1.5 and 100 < max(rest) < 250, f"the cost range {min(rest)} to {max(rest)}")

    print("verify_generic_ode_admissibility: every stated fact holds")


if __name__ == "__main__":
    main()
