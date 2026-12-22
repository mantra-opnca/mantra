#!/usr/bin/env python3
"""Assert, from the reports of issue #22's four spikes, every number and claim that
`validation/differential_classes/README.md` states in its prose (`just differential-classes-spike`).
The tables on that page are rendered from the same reports by
`render_differential_classes.py`; this script checks the sentences around them. It fails with
every claim that no longer holds.

    python3 validation/scripts/verify_differential_classes.py [ROOT]
"""

import argparse
import json
import math
from pathlib import Path

LAYER = Path("validation/differential_classes")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    args = parser.parse_args()
    reports = Path(args.root) / LAYER / "reports"
    dae = json.loads((reports / "dae.json").read_text())
    sbml = json.loads((reports / "dae_sbml_algebraic.json").read_text())
    pde = json.loads((reports / "pde.json").read_text())
    dde = json.loads((reports / "dde.json").read_text())
    sde = json.loads((reports / "sde.json").read_text())

    failures = []

    def claim(text, holds):
        if not holds:
            failures.append(text)

    suite = json.loads((Path(args.root) / "validation/sbml_exchange/reports/test_suite.json").read_text())
    check_dae(dae, sbml, suite, claim)
    check_pde(pde, claim)
    check_dde(dde, claim)
    check_sde(sde, claim)

    if failures:
        raise SystemExit("validation/differential_classes/README.md states claims that do not hold:\n  " + "\n  ".join(failures))
    print("differential classes: every stated claim holds against the reports")


# --- DAE ---------------------------------------------------------------------------------------


def runs(dae, **match):
    return [r for r in dae["runs"] if all(r.get(k) == v for k, v in match.items())]


def one(dae, **match):
    found = runs(dae, **match)
    if len(found) != 1:
        raise SystemExit(f"dae.json: expected one run for {match}, found {len(found)}")
    return found[0]


def check_dae(dae, sbml, suite, claim):
    a, b = "a_nested_elimination", "b_mass_matrix"
    claim("the DAE spike holds 396 runs", len(dae["runs"]) == 396)

    a_bdf = runs(dae, route=a, method="bdf")
    failed = [r for r in a_bdf if r["outcome"] != "solved"]
    claim("route (a) BDF solved 56 of 60 runs", len(a_bdf) == 60 and len(failed) == 4)
    block_diagonal_robertson = lambda r: r["problem"] == "robertson" and r["order"] == 2 and r.get("newton_matrix") == "block_diagonal"
    claim(
        "every route (a) and route (b) BDF failure on Robertson is a second-order run with the block-diagonal Newton matrix",
        all(block_diagonal_robertson(r) for r in runs(dae, problem="robertson", method="bdf") if r["outcome"] != "solved")
        and all(block_diagonal_robertson(r) for r in failed),
    )
    claim(
        "the coupled (central-difference) Newton matrix solved Robertson at every tolerance under both routes",
        all(r["outcome"] == "solved" for r in runs(dae, problem="robertson", method="bdf", order=2, newton_matrix="central_difference")),
    )
    claim(
        "route (a) ESDIRK34 never solved Robertson; tsit45 never solved it either",
        all(r["outcome"] != "solved" for r in runs(dae, problem="robertson", route=a, method="esdirk34"))
        and all(r["outcome"] != "solved" for r in runs(dae, problem="robertson", route=a, method="tsit45")),
    )
    claim(
        "route (a) under tsit45 solved every linear and TMDD run",
        all(r["outcome"] == "solved" for p in ("linear", "tmdd_quasi_equilibrium") for r in runs(dae, problem=p, route=a, method="tsit45")),
    )
    tsit_b = runs(dae, route=b, method="tsit45")
    claim(
        "route (b) under tsit45 is refused at setup with 'Mass matrix not supported' on every run",
        tsit_b and all(r["outcome"] != "solved" and "Mass matrix not supported" in (r.get("failure") or "") for r in tsit_b),
    )
    inconsistent_tmdd = runs(dae, problem="tmdd_quasi_equilibrium", route=b, start="inconsistent_guess")
    claim(
        "TMDD under route (b) from the guess C = 0 fails consistent initialization at tight tolerances",
        any("Initial condition solver did not converge" in (r.get("failure") or "") for r in inconsistent_tmdd if r["rtol"] <= 1e-8),
    )

    resolution = {p["name"]: p["reference"] for p in dae["problems"] if "reference" in p}
    for problem, floor in (("robertson", 1.4e-6), ("tmdd_quasi_equilibrium", 2.7e-6)):
        hessian = resolution[problem]["hessian_resolution"]
        claim(f"the {problem} reference Hessian resolution rounds to {floor:g}", abs(hessian - floor) <= 0.05 * floor)
        o2 = runs(dae, problem=problem, method="bdf", order=2, rtol=1e-8, newton_matrix="central_difference")
        claim(f"the {problem} Hessian errors at rtol 1e-8 lie below the reference resolution", o2 and all(r["hessian_error"] < hessian for r in o2 if r["outcome"] == "solved"))
    for route in (a, b):
        extra = {"start": "consistent"} if route == b else {}
        errors = [one(dae, problem="linear", route=route, method="bdf", order=2, rtol=rtol, newton_matrix="central_difference", **extra)["hessian_error"] for rtol in (1e-4, 1e-6, 1e-8, 1e-10)]
        claim(f"the linear Hessian error under route ({route[0]}) falls with the tolerance", all(x > y for x, y in zip(errors, errors[1:])))

    for problem in ("robertson", "tmdd_quasi_equilibrium"):
        floor = resolution[problem]["gradient_resolution"]
        tight = [
            one(dae, problem=problem, route=a, method="bdf", order=1, rtol=1e-10, sensitivity_error_control="included"),
            one(dae, problem=problem, route=b, method="bdf", order=1, rtol=1e-10, sensitivity_error_control="included", start="consistent"),
        ]
        claim(f"at rtol 1e-10 the {problem} gradient errors reach the reference resolution", all(r["gradient_error"] <= 1.5 * floor for r in tight))
    for problem in ("linear", "tmdd_quasi_equilibrium"):
        included = one(dae, problem=problem, route=a, method="bdf", order=1, rtol=1e-10, sensitivity_error_control="included")
        excluded = one(dae, problem=problem, route=a, method="bdf", order=1, rtol=1e-10, sensitivity_error_control="excluded")
        claim(f"excluding the sensitivities costs accuracy on {problem} (at least 100 times the gradient error)", excluded["gradient_error"] > 100 * included["gradient_error"])

    near = dae["near_singular_g_z"]["runs"]

    def ns(e, route, control, start=None):
        found = [r for r in near if r["e"] == e and r["route"] == route and r.get("sensitivity_error_control") == control and r.get("start") == start]
        if len(found) != 1:
            raise SystemExit(f"dae.json near_singular_g_z: expected one run for {(e, route, control, start)}")
        return found[0]

    pivots = [(r["e"], r["counters"]["smallest_relative_g_z_pivot"]) for r in near if r["e"] > 0 and r.get("counters") and r["counters"].get("smallest_relative_g_z_pivot")]
    claim("the relative pivot is about 1.25 e", all(abs(p / (1.25 * e) - 1) < 0.25 for e, p in pivots if e < 1))
    claim("route (a) with the sensitivities in the test solves to e = 1e-6 (gradient error at most 3e-5)", all(ns(e, a, "included")["outcome"] == "solved" for e in (1, 1e-2, 1e-4, 1e-6)) and ns(1e-6, a, "included")["gradient_error"] <= 3e-5)
    claim("route (a) with the sensitivities in the test fails at e = 1e-8", ns(1e-8, a, "included")["outcome"] != "solved")
    claim(
        "route (b) with every sensitivity in the test fails from e = 1e-4, one to two decades before route (a)",
        ns(1e-4, b, "included", "consistent")["outcome"] != "solved" and ns(1e-2, b, "included", "consistent")["outcome"] == "solved",
    )
    silent = ns(1e-8, a, "excluded")
    claim(
        "at a pivot of 1e-8 with the sensitivities excluded, route (a) reports solved with values to 2.6e-7 and a gradient 90% wrong",
        silent["outcome"] == "solved" and abs(silent["value_relative_error"] - 2.6e-7) < 0.05e-7 and 0.85 <= silent["gradient_error"] <= 0.95,
    )

    fold = dae["fold"]["runs"]

    def fold_points(**match):
        found = [r for r in fold if all(r.get(k) == v for k, v in match.items())]
        if len(found) != 1:
            raise SystemExit(f"dae.json fold: expected one run for {match}")
        return found[0]["points"]

    a_points = fold_points(route=a, method="bdf")
    before = [p for p in a_points if p["exact_upper_branch_z"] is not None]
    after = [p for p in a_points if p["exact_upper_branch_z"] is None]
    claim("route (a) BDF is as accurate as its tolerance up to the fold (z error at most 1e-12)", before and all(p["outcome"] == "solved" and p["z_error"] <= 1e-12 for p in before))
    claim(
        "past the fold route (a) BDF reports solved on the lower branch (z near -2.0055)",
        after and all(p["outcome"] == "solved" and abs(p["z"] + 2.0055) < 1e-3 for p in after),
    )
    claim("the smallest pivot over the run past the fold is 1", all(abs(p["counters"]["smallest_relative_g_z_pivot"] - 1) < 1e-9 for p in after))
    claim("the largest root jump past the fold is 1.44", all(abs(p["counters"]["largest_root_jump"] - 1.44) < 0.005 for p in after))
    tsit = fold_points(route=a, method="tsit45")
    claim("route (a) tsit45 fails past the fold with 'g is not finite'", all("g is not finite" in (p.get("failure") or "") for p in tsit if p["exact_upper_branch_z"] is None))
    for control in ("differential_only", "included"):
        points = fold_points(route=b, method="bdf", start="consistent", sensitivity_error_control=control)
        claim(f"route (b) BDF ({control}) refuses at or before the fold", all(p["outcome"] != "solved" for p in points if p["exact_upper_branch_z"] is None))
    claim(
        "route (b) BDF with every sensitivity in the error test refuses early, before t = 3.5",
        all(p["outcome"] != "solved" for p in fold_points(route=b, method="bdf", start="consistent", sensitivity_error_control="included")),
    )
    other_jumps = [r["counters"]["largest_root_jump"] for r in dae["runs"] + near if r.get("counters") and r["counters"].get("largest_root_jump") is not None]
    largest_near = max(r["counters"]["largest_root_jump"] for r in near if r.get("counters") and r["counters"].get("largest_root_jump") is not None)
    largest_tmdd = max(r["counters"]["largest_root_jump"] for r in runs(dae, problem="tmdd_quasi_equilibrium") if r.get("counters") and r["counters"].get("largest_root_jump") is not None)
    claim("runs that crossed no fold reach a root jump of 2.13 (near-singular) and 1.28 (TMDD)", abs(largest_near - 2.13) < 0.005 and abs(largest_tmdd - 1.28) < 0.005 and max(other_jumps) > 1.44)

    counts = sbml["counts"]
    claim(
        "SBML: 104 of 125 cases are conservation laws, 21 other, none nonlinear index-1 or higher index",
        counts["all_125"] == {"conservation_law": 104, "index1_semi_explicit": 0, "higher_index": 0, "other": 21, "total": 125},
    )
    suite_refused = sum(1 for case in suite["cases"] if case.get("construct") == "algebraic rule")
    claim("SBML: the cases refused for the rule are the suite study's own", counts["refused_for_the_rule"]["total"] == suite_refused)
    alone_laws = [c for c in sbml["cases"] if c["class"] == "conservation_law" and not c["other_blockers"]]
    claim(
        "SBML: every conservation law with no other blocking tag passes the suite study or is refused for another construct",
        all(c["report_outcome"] == "passed" or (c["report_outcome"] == "refused" and c["report_construct"] != "algebraic rule") for c in alone_laws),
    )
    claim("SBML: the 86 with no other blocker hold 74 conservation laws", counts["algebraic_rule_alone"]["total"] == 86 and counts["algebraic_rule_alone"]["conservation_law"] == 74)
    claim("SBML: the pinned suite release is 3.5.0", sbml["release"] == "3.5.0")


# --- PDE ---------------------------------------------------------------------------------------


def errors(run, observation):
    return [r["observations"][observation]["max_abs_error"] for r in run["rows"]]


def check_pde(pde, claim):
    cases = {c["case"]: c for c in pde["convergence"]["cases"]}

    def run(case, name):
        return next(r for r in cases[case]["runs"] if r["run"] == name)

    zero = run("zero_flux_linear_decay", "matrix_exponential")
    aligned = errors(zero, "A_0_25_0_50")
    claim("the aligned average shows order 2.0 at every doubling", all(abs(math.log2(x / y) - 2) < 0.01 for x, y in zip(aligned, aligned[1:])))
    for name, case in cases.items():
        primary = case["runs"][0]
        claim(f"{name}: the aligned average converges at mean order 2.00", abs(math.log2(errors(primary, "A_0_25_0_50")[0] / errors(primary, "A_0_25_0_50")[-1]) / (len(primary["rows"]) - 1) - 2) < 0.01)
    for case in ("zero_flux_linear_decay", "dirichlet_linear_decay"):
        exponential, bdf = run(case, "matrix_exponential"), run(case, "bdf_rtol1e-12_atol1e-14")
        same = all(
            abs(b["observations"][o]["max_abs_error"] - e["observations"][o]["max_abs_error"]) <= 1e-9
            for e, b in zip(exponential["rows"], bdf["rows"])
            for o in ("P_0_30", "P_0_02", "A_0_25_0_50", "A_0_13_0_71")
        )
        claim(f"{case}: BDF at rtol 1e-12 gives the exponential's errors up to 128 cells", same and bdf["rows"][-1]["cells"] == 128)

    point = errors(zero, "P_0_30")
    single = [math.log2(x / y) for x, y in zip(point, point[1:])]
    claim("the point at 0.30 alternates in order under single doublings", min(single) < 1.5 and max(single) > 2.5)
    double = [math.log2(point[i] / point[i + 2]) / 2 for i in range(len(point) - 2)]
    claim("the point at 0.30 converges at order 2 over two doublings", all(abs(d - 2) < 0.1 for d in double))
    robin = cases["robin_left_zero_flux_right_linear_decay_steady_state"]["runs"][0]
    p02 = {r["cells"]: r["observations"]["P_0_02"]["max_abs_error"] for r in robin["rows"]}
    claim("under Robin the point error at 0.02 grew from 64 to 128 cells before falling at 256", p02[128] > p02[64] and p02[256] < p02[128])

    times = {c["case"]: c for c in pde["time_tolerance"]["cases"]}
    for case in times.values():
        default = next(r for r in case["rows"] if r["rtol"] == 1e-8)
        error = next(v for k, v in default.items() if k.startswith("max_abs_error"))
        claim(f"{case['case']}: at rtol 1e-8 the time error is more than 1000 times below the spatial error", error * 1000 < case["spatial_error_at_this_mesh"])
    claim("the time-tolerance study is at 64 cells", all(c["cells"] == 64 for c in times.values()))

    conservation = pde["conservation"]["rows"]
    bdf_drift = [r["max_relative_drift"] for r in conservation if r["run"].startswith("bdf")]
    exponential_drift = {r["cells"]: r["max_relative_drift"] for r in conservation if r["run"] == "matrix_exponential"}
    claim("BDF conserves the amount to rounding (drift at most 4.4e-16) at every tolerance measured", max(bdf_drift) <= 4.5e-16)
    claim("the exponential's drift grows with N", list(exponential_drift.values()) == sorted(exponential_drift.values()) and max(exponential_drift.values()) < 1e-10)
    claim("the initial projection is exact", all(r["initial_discrete_mean_minus_exact"] == 0 for r in conservation))

    closed = pde["sensitivities"]["closed_form_linear"]
    d_log_d = [r["max_abs_error_dlogD"] for r in closed]
    claim("the derivative's difference from the PDE's falls at second order", abs(math.log2(d_log_d[0] / d_log_d[-1]) / (len(d_log_d) - 1) - 2) < 0.3)
    claim("the whole-domain average's derivative in log D is zero to rounding", all(r["max_abs_dA_ALL_dlogD_exact_zero"] < 1e-12 for r in closed))

    info = {c["model"]: c for c in pde["information"]["cases"]}
    mm = {m["cells"]: m for m in info["zero_flux_michaelis_menten"]["meshes"]}[128]
    single_positions = mm["per_position_over_schedule"]
    left = [e["spectrum"]["correlation_of_inverse"][0][1] for e in single_positions if e["x_cm"] < 0.49]
    right = [e["spectrum"]["correlation_of_inverse"][0][1] for e in single_positions if e["x_cm"] > 0.51]
    claim("one sensor's correlation of D with VMAX flips sign across the midpoint", all(c > 0 for c in left) and all(c < 0 for c in right))
    full = mm["full_design"]
    claim(
        "the full design separates D (|corr| at most 0.31) but not VMAX from KM (corr above 0.99), which set its condition number",
        all(abs(c) <= 0.31 for c in full["correlation_of_inverse"][0][1:]) and full["correlation_of_inverse"][1][2] > 0.99,
    )
    snapshots = [s["spectrum"]["condition_number"] for s in mm["per_time_snapshot_all_positions"]]
    claim("all positions at a single time give a nearly singular information (condition at least 1e6)", min(snapshots) >= 1e6)
    linear = {m["cells"]: m for m in info["zero_flux_linear_decay"]["meshes"]}[128]
    middle = next(e for e in linear["per_position_over_schedule"] if abs(e["x_cm"] - 0.5) < 1e-12)["spectrum"]
    claim("the midpoint is an exact structural null of the linear model (smallest eigenvalue below 1e-20)", min(middle["eigenvalues"]) < 1e-20)
    for model in info.values():
        for r in model["ranking_stability"]:
            claim(f"{model['model']} {r['meshes']}: the top designs are identical and the ranking stable", r["top3_single_identical"] and r["top3_pairs_identical"] and r["spearman_single_positions"] > 0.998 and r["spearman_position_pairs"] > 0.9999)

    cost = [r for r in pde["cost"]["rows"] if r["fixed_solves"] is None]

    def median(method, solver, order, cells):
        found = [r for r in cost if r["method"] == method and r["linear_solver"] == solver and r["order"] == order and r["cells"] == cells and r["status"] == "ok"]
        return found[0]["median_seconds"] if found else None

    value_pairs = [(median("bdf", "dense", 0, n), median("bdf", "sparse", 0, n)) for n in sorted({r["cells"] for r in cost})]
    claim("sparse is faster than dense under BDF at value at every size", all(s < d for d, s in value_pairs if d and s))
    first_pairs = [(n, median("bdf", "dense", 1, n), median("bdf", "sparse", 1, n)) for n in sorted({r["cells"] for r in cost})]
    claim("sparse is faster than dense under BDF at first order from 128 cells", all(s < d for n, d, s in first_pairs if d and s and n >= 128))
    sizes = sorted({r["cells"] for r in cost})
    ratio = {n: d / s for n, (d, s) in zip(sizes, value_pairs) if d and s}
    claim("sparse is at least 2.5x faster than dense under BDF at value at 256 cells and 4x at 512", ratio.get(256, 0) >= 2.5 and ratio.get(512, 0) >= 4)
    claim("tsit45 exceeds its step budget at 128 cells", all(r["status"] != "ok" and "StepBudgetExceeded" in r["error"] for r in cost if r["method"] == "tsit45" and r["cells"] == 128))
    retention = [r for r in pde["cost"]["rows"] if r["fixed_solves"] is not None]
    for n in (128, 256):
        series = sorted((r for r in retention if r["linear_solver"] == "sparse" and r["cells"] == n), key=lambda r: r["fixed_solves"])
        per = (series[-1]["max_rss_bytes"] - series[0]["max_rss_bytes"]) / (series[-1]["fixed_solves"] - series[0]["fixed_solves"])
        claim(f"the sparse path keeps under 1 MB per solve at {n} cells", per < 1e6)
        dense = sorted((r for r in retention if r["linear_solver"] == "dense" and r["cells"] == n), key=lambda r: r["fixed_solves"])
        claim(f"the dense path keeps under 1 MB per solve at {n} cells", (dense[-1]["max_rss_bytes"] - dense[0]["max_rss_bytes"]) / (dense[-1]["fixed_solves"] - dense[0]["fixed_solves"]) < 1e6)


# --- DDE ---------------------------------------------------------------------------------------


def check_dde(dde, claim):
    rows = dde["closed_form_convergence"]["rows"]

    def convergence(history, method, breakpoints, tolerance):
        return next(r for r in rows if r["history"] == history and r["method"] == method and r["breakpoints"] == breakpoints and r["tolerance"] == tolerance)

    cubic = [convergence("cubic_hermite", "tsit45", bp, t)["max_abs_error"] for bp in ("none", "stop") for t in (1e-8, 1e-12)]
    claim("with a cubic history tsit45 stalls near 5.7e-5 whatever the tolerance", all(abs(e - 5.7e-5) < 0.1e-5 for e in cubic))
    claim("with a cubic history tsit45 never reaches 1e-6 at tolerance 1e-12", all(convergence("cubic_hermite", "tsit45", bp, 1e-12)["max_abs_error"] > 1e-6 for bp in ("none", "stop", "stop_restart")))
    claim("a quintic history follows the tolerance to 1.7e-13 under tsit45", abs(convergence("quintic_hermite_dense_midpoint", "tsit45", "stop_restart", 1e-12)["max_abs_error"] - 1.7e-13) < 0.05e-13)
    claim("the quintic history reaches 1.4e-11 at tolerance 1e-10", abs(convergence("quintic_hermite_dense_midpoint", "tsit45", "stop_restart", 1e-10)["max_abs_error"] - 1.4e-11) < 0.05e-11)

    history = dde["history_interpolation"]["rows"]
    quintic_f = [r for r in history if r["history"] == "quintic_hermite_dense_midpoint" and r["node_derivative"] == "rhs_reevaluated"]
    claim("with f re-evaluated, the quintic interpolation error is within 3.5 times the node error", all(r["interpolation_over_node_error"] <= 3.5 for r in quintic_f))
    solver_dy = [r for r in history if r["node_derivative"] == "solver_state_dy" and r["method"] == "bdf"]
    claim("BDF's state().dy as a node derivative puts errors near 1e-1 into the interpolated derivative", all(r["max_interpolated_derivative_error"] > 5e-2 for r in solver_dy))

    for r in dde["memory"]["rows"]:
        width = r["stored_width"]
        expected = 8 * (1 + 4 * width) if r["history"] == "quintic_hermite_dense_midpoint" else 8 * (1 + 2 * width)
        claim(f"bytes per node follow 8(1 + 4w) or 8(1 + 2w) ({r['model']}, {r['history']}, w = {width})", r["bytes_per_node"] == expected)

    restart = dde["restart_cost"]["rows"]

    def restart_row(method, tolerance, first, every):
        return next(r for r in restart if r["method"] == method and r["tolerance"] == tolerance and r["first_step_after_restart"] == first and r["restart_at_every_stop"] == every)

    for method, low, high in (("tsit45", 2, 3), ("bdf", 25, 40)):
        for first in ("diffsol_estimate", "diffsol_estimate_floored_at_1e-3_carried"):
            plain, forced = restart_row(method, 1e-8, first, False), restart_row(method, 1e-8, first, True)
            extra = (forced["run"]["steps"] - plain["run"]["steps"]) / (forced["run"]["restarts"] - plain["run"]["restarts"])
            claim(f"forcing extra restarts costs {method} {low} to {high} steps per restart ({first})", low <= extra <= high)
    claim(
        "diffsol's own first-step estimate makes BDF fail at 1e-12",
        all(r.get("failure") for r in restart if r["method"] == "bdf" and r["tolerance"] == 1e-12 and r["first_step_after_restart"] == "diffsol_estimate"),
    )
    claim(
        "the floored first step solves every case",
        all(not r.get("failure") and r.get("max_abs_error") is not None for r in restart if r["first_step_after_restart"] == "diffsol_estimate_floored_at_1e-3_carried"),
    )
    claim("constructing a solver costs under 1 us", all(c["construction_ns"] < 1000 for c in dde["restart_cost"]["bare_construction_on_a_scalar_ode"]))

    dose = dde["dose_breakpoints"]["rows"]

    def dose_row(method, variant, tolerance):
        return next(r for r in dose if r["method"] == method and r["variant"] == variant and r["tolerance"] == tolerance)

    for method, before, after in (("tsit45", 4.6e-5, 1.2e-9), ("bdf", 9.1e-6, 4.3e-8)):
        without = dose_row(method, "without_bolus_propagation", 1e-6)["max_abs_error_after_td_plus_tau"]
        with_ = dose_row(method, "stop_and_restart", 1e-6)["max_abs_error_after_td_plus_tau"]
        claim(f"{method}: restarting at the bolus's breakpoints cuts the error after t_d + tau from {before:g} to {after:g}", abs(without / before - 1) < 0.05 and abs(with_ / after - 1) < 0.05)
    for method in ("tsit45", "bdf"):
        for tolerance in (1e-6, 1e-8, 1e-10, 1e-12):
            stop_only = dose_row(method, "stop_only", tolerance)["max_abs_error_after_td_plus_tau"]
            ignored = dose_row(method, "no_propagated_breakpoints", tolerance)["max_abs_error_after_td_plus_tau"]
            claim(f"{method} at {tolerance:g}: stopping without a restart is no better than ignoring the breakpoint (within a factor 3)", stop_only > ignored / 3)

    linear = [c for c in dde["linear_derivatives"]["cases"] if "sensitivity" in c]
    corrected = [c for c in linear if c["jump_correction"]]
    claim("with the jump correction every linear first-order error is at most 6e-8", all(s["max_abs_error"] <= 6e-8 for c in corrected for s in c["sensitivity"].values()))
    uncorrected = [c for c in linear if not c["jump_correction"] and c["fixture"] != "no_bolus_history_continuous"]
    claim("without the jump correction d/dtau is wrong by 0.72 to 0.74 where an order-0 source exists", uncorrected and all(0.715 <= c["sensitivity"]["tau"]["max_abs_error"] <= 0.745 for c in uncorrected))
    claim("the ordinary PK case of a zero history with a dose at t0 is a fixture", any(c["fixture"] == "history_0_initial_2_a_jump_at_t0" for c in linear))
    kink = next(c for c in dde["linear_derivatives"]["cases"] if c["fixture"] == "observation_on_the_moving_breakpoint")
    claim("at a record on the moving breakpoint the one-sided derivatives differ by the predicted jump 0.8", abs(kink["difference"] - 0.8) < 1e-4 and kink["predicted_sensitivity_jump"] == 0.8)

    feedback = dde["feedback_derivatives"]["rows"]
    claim("feedback without the jump correction: d/dtau wrong by 1.0 to 1.05", all(1.0 <= r["sensitivity"]["tau"]["max_abs_error"] <= 1.05 for r in feedback if not r["jump_correction"]))
    at_tight = [s["max_abs_error"] for r in feedback + corrected if r["jump_correction"] and r["tolerance"] == 1e-10 for s in r["sensitivity"].values()]
    at_tight += [e for r in dde["two_lags"]["rows"] if r["tolerance"] == 1e-10 for e in r["sensitivity_max_abs_error"].values()]
    claim("with the correction at 1e-10, every first-order error (linear, feedback, two lags) lies between 1e-12 and 2e-8", all(1e-12 <= e <= 2e-8 for e in at_tight))


# --- SDE ---------------------------------------------------------------------------------------


def check_sde(sde, claim):
    orders = sde["simulation"]["orders"]
    claim("OU strong order is 1 (slope within 0.05)", abs(orders["strong"]["ou_slope_levels_2_to_8"] - 1) < 0.05)
    claim("GBM strong order is 1/2 (slope within 0.05)", abs(orders["strong"]["gbm_slope_levels_2_to_8"] - 0.5) < 0.05)
    claim(
        "weak order is 1 (OU mean, OU second moment, GBM mean, within 0.05)",
        all(abs(orders["weak"][k] - 1) < 0.05 for k in ("ou_mean_slope_levels_2_to_8", "ou_second_moment_slope_levels_2_to_8", "gbm_mean_slope_levels_2_to_8")),
    )
    mc = [w for w in orders["weak"]["rows"] if "mc_minus_em_law_second_moment_z" in w]
    claim("Monte Carlo agrees with Euler-Maruyama's own law (|z| below 2)", all(abs(w["mc_minus_em_law_second_moment_z"]) < 2 for w in mc))
    claim("Monte Carlo separates the exact law at level 0 (|z| above 10)", abs(mc[0]["mc_minus_exact_second_moment_z"]) > 10)

    bridge = sde["simulation"]["bridge_invariance"]
    tree, naive = bridge["tree"], bridge["naive_sequential_stream"]
    claim(
        "inserting records changes no tree value",
        tree["grid_states_differing"] == 0 and tree["observation_states_differing"] == 0 and tree["grid_versus_point_query_nodes_differing"] == 0,
    )
    claim("the naive stream changes most values", naive["grid_states_differing"] / naive["grid_states_compared"] > 0.9 and naive["observation_states_differing"] / naive["observation_states_compared"] > 0.7)
    law = bridge["tree_law_monte_carlo"]
    claim("the tree's law at off-node times holds (|z| at most 1.2)", all(abs(m["z"]) <= 1.2 for m in law["mean_square_by_time"]) and abs(law["increment_1_7_to_1_70001"]["z"]) <= 1.2)

    threads = orders["thread_invariance"]
    claim("thread count changes no replicate", threads["replicates_differing_1_vs_2_threads"] == 0 and threads["replicates_differing_1_vs_8_threads"] == 0)

    zero = sde["simulation"]["zero_diffusion"]
    claim("with zero diffusion Euler-Maruyama equals deterministic Euler at every level", zero["em_identical_to_euler_at_every_level"] and all(r["grid_states_differing_from_euler"] == 0 and r["observation_states_differing_from_euler"] == 0 for r in zero["rows"]))
    finest = min(zero["rows"], key=lambda r: r["h"])
    claim("at h = 1/256 the zero-diffusion path is still 1e-3 from the ODE solution", abs(finest["h"] - 1 / 256) < 1e-12 and finest["max_relative_distance_to_adaptive_ode"] >= 1e-3)
    claim("the integrator backend is within 1e-6 of the exact solution", zero["adaptive_ode_integrator_max_relative_error_vs_exact"] <= 1e-6)

    likelihood = sde["likelihood"]
    van_loan = likelihood["van_loan_accuracy"]
    both = van_loan["noise_on_both_states"]["rows"]
    claim("the single block exponential fails from ka dt = 36 (error at least 1e-3 or not finite)", all((not r["finite"]) or r["central_relative_error"] >= 1e-3 for r in both))
    claim("the sub-step form holds 5e-14 everywhere measured", all(r["doubling"]["central_relative_error"] <= 5e-14 for r in both) and all(r["doubling"]["relative_error"] <= 5e-14 for r in van_loan["rows"]))
    claim("with noise on the central compartment only the single block holds (at most 3e-13)", all(r["relative_error"] <= 3e-13 for r in van_loan["rows"]))

    for d in likelihood["designs"]:
        claim(f"{d['label']}: value and Hessian agree with the oracle to 1e-12", d["value_relative_difference"] <= 1e-12 and d["hessian_max_scaled_difference_vs_oracle_observed_information"] <= 1e-12)
        claim(f"{d['label']}: gradient agrees with the oracle score to 1.2e-12", d["gradient_max_scaled_difference_vs_oracle"] <= 1.2e-12)
        third = d["third_order"]
        claim(f"{d['label']}: the third-order pass reproduces the lower passes to 1.6e-15", third["gradient_max_scaled_difference_vs_first_order_pass"] < 1.65e-15 and third["hessian_max_scaled_difference_vs_second_order_pass"] < 1.65e-15)
        fisher = d.get("fisher_information_monte_carlo_check")
        if fisher:
            claim(f"{d['label']}: the Monte Carlo mean Hessian matches the exact Fisher information (|z| at most 3)", fisher["max_abs_z_over_data_dependent_entries"] <= 3)
    claim("with zero diffusion the Kalman law equals the additive_normal records to 1e-13", likelihood["zero_diffusion_reduces_to_additive_normal"]["relative_difference"] <= 1e-13)

    ou = sde["identifiability"]["ou"]["rows"]
    corr = {r["gap_times_theta"]: r["corr_ln_sigma_w_ln_sigma_e_all_estimated"] for r in ou}
    claim("the OU noise correlation passes -0.9 between gaps 1/theta and 2/theta", corr[1] > -0.9 and corr[2] < -0.9)
    claim("the OU noise correlation reaches -0.998 at 8/theta", abs(corr[8] + 0.998) < 0.0005)
    claim("the correlation grows in magnitude with the gap", all(abs(x) < abs(y) for x, y in zip([corr[g] for g in sorted(corr)], [corr[g] for g in sorted(corr)][1:])))
    gap8 = next(r for r in ou if r["gap_times_theta"] == 8)
    claim("at 8/theta theta is lost with the noises (SE of ln theta above 50, condition above 1e8)", gap8["standard_errors_one_subject"][0] > 50 and gap8["condition_number"] > 1e8)
    pk = sde["identifiability"]["pk"]["rows"]
    claim("PK: the kinetic block stays informed (SE of ln ka and ln k at most 0.4)", all(max(r["standard_errors_one_subject"][:2]) <= 0.4 for r in pk))
    claim("PK: the sparse wide design confounds the noises (corr at most -0.9)", min(r["corr_ln_sigma_w_ln_sigma_e_all_estimated"] for r in pk) <= -0.9)

    pharmsol = sde["pharmsol"]
    claim("pharmsol is GPL-3.0 and was not executed", pharmsol["license"] == "GPL-3.0" and pharmsol["executed"] is False)


if __name__ == "__main__":
    main()
