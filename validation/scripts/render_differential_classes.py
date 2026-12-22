#!/usr/bin/env python3
"""Render the measured numbers in `validation/differential_classes/README.md` from the reports of
issue #22's four spikes (`just differential-classes-spike`; issue #174): the index-1 DAE routes and
the SBML algebraic-rule classes (`reports/dae.json`, `reports/dae_sbml_algebraic.json`), the 1D
reaction-diffusion PDE lowered to a `generic_ode` (`reports/pde.json`), delay differential equations
by the method of steps (`reports/dde.json`) and Ito SDEs with the exact Kalman law
(`reports/sde.json`). `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_differential_classes.py [ROOT] [--check]
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render  # noqa: E402
from render_parallel_readmes import table as markdown_table  # noqa: E402

LAYER = Path("validation/differential_classes")
PROBLEMS = {"linear": "linear", "robertson": "Robertson", "tmdd_quasi_equilibrium": "TMDD"}
ROUTES = {"a_nested_elimination": "a", "b_mass_matrix": "b"}
OBSERVATIONS = ["P_0_30", "P_0_02", "A_0_25_0_50", "A_0_13_0_71", "A_ALL"]
OBSERVATION_NAMES = {
    "P_0_30": "point 0.30",
    "P_0_02": "point 0.02",
    "A_0_25_0_50": "avg 0.25-0.50",
    "A_0_13_0_71": "avg 0.13-0.71",
    "A_ALL": "avg 0-L",
}
CASE_NAMES = {
    "zero_flux_linear_decay": "zero flux, linear decay (cosine series)",
    "dirichlet_linear_decay": "Dirichlet, linear decay (sine series)",
    "manufactured_michaelis_menten_source": "manufactured, Michaelis-Menten (BDF rtol 1e-12)",
    "robin_left_zero_flux_right_linear_decay_steady_state": "Robin left, zero flux right, steady state",
}
HISTORY = {"cubic_hermite": "cubic", "quintic_hermite_dense_midpoint": "quintic"}
FIRST_STEP = {
    "diffsol_estimate": "diffsol estimate",
    "carried": "carried",
    "diffsol_estimate_floored_at_1e-3_carried": "floored (default)",
}


def table(header, rows):
    """A Markdown table whose cells hold no pipe: a generated page never escapes one."""
    for cell in [*header, *(c for row in rows for c in row)]:
        if "|" in str(cell):
            raise SystemExit(f"a generated cell holds a pipe: {cell!r}")
    return markdown_table(header, ["---"] * len(header), rows)


def sci(value, digits=1):
    if value is None:
        return ""
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def ms(seconds):
    if seconds >= 1:
        return f"{seconds:.3g} s"
    return f"{seconds * 1e3:.3g} ms"


def num(value):
    """Three significant digits, in scientific notation only far from one."""
    if value != 0 and (abs(value) >= 1e3 or abs(value) < 1e-3):
        return sci(value, 2)
    return f"{value:.3g}"


def mb(size):
    return f"{size / 1e6:.0f}"


def short_failure(message):
    """A solver's failure sentence cut to its reason and the time it stopped at."""
    text = message.replace("ODE solver error: ", "").replace("setup: ", "")
    found = re.search(r"at (?:time|t) = ([-+0-9.e]+)", text)
    reason = re.split(r" at (?:time|t) = | at t$", text)[0]
    reason = re.sub(r" \(\d+\)$", "", reason).rstrip(".")
    reason = reason.replace("Exceeded maximum number of nonlinear solver failures", "nonlinear-solver failures")
    reason = reason.replace("Step size is too small", "step too small")
    reason = reason.replace("Linear algebra error: Linear solver error: ", "")
    if found:
        return f"{reason} at t = {float(found.group(1)):.3g}"
    return reason


def mean_order(errors):
    return math.log2(errors[0] / errors[-1]) / (len(errors) - 1)


# --- DAE ---------------------------------------------------------------------------------------


def dae_runs(dae, **match):
    out = []
    for run in dae["runs"]:
        if all(run.get(key) == value for key, value in match.items()):
            out.append(run)
    return out


def dae_one(dae, **match):
    found = dae_runs(dae, **match)
    if len(found) != 1:
        raise SystemExit(f"dae.json: expected one run for {match}, found {len(found)}")
    return found[0]


def dae_accuracy_block(dae):
    rows = []
    for problem, label in PROBLEMS.items():
        for route in ROUTES:
            for method, order in (("bdf", 1), ("esdirk34", 1), ("tsit45", 1), ("bdf", 2)):
                match = {"problem": problem, "route": route, "method": method, "order": order, "rtol": 1e-8}
                if route == "b_mass_matrix":
                    match["start"] = "consistent"
                if order == 1:
                    match["sensitivity_error_control"] = "included"
                else:
                    match["newton_matrix"] = "central_difference"
                found = dae_runs(dae, **match)
                refused_at_setup = False
                if method == "tsit45" and route == "b_mass_matrix" and not found:
                    found = dae_runs(dae, problem=problem, route=route, method=method, rtol=1e-8, start="consistent")
                    refused_at_setup = True
                if not found:
                    continue
                run = found[0]
                head = [label, ROUTES[route], method, "any" if refused_at_setup else f"o{run['order']}"]
                if run["outcome"] != "solved":
                    rows.append(head + [f"failed: {short_failure(run['failure'])}", "", "", "", "", ""])
                    continue
                rows.append(
                    head
                    + [
                        sci(run["value_relative_error"]),
                        sci(run.get("gradient_error")),
                        sci(run.get("hessian_error")),
                        str(run["solver_statistics"]["steps"]),
                        f"{run['solver_newton_iterations_per_step']:.1f}",
                        ms(run["wall_seconds"]),
                    ]
                )
    return table(
        ["problem", "route", "method", "order", "value error", "gradient error", "Hessian error", "steps", "Newton iterations per step", "wall"],
        rows,
    )


def dae_hessian_block(dae):
    rows = []
    for rtol in dae["tolerances"]:
        cells = [f"{rtol:g}"]
        for route in ROUTES:
            match = {"problem": "linear", "route": route, "method": "bdf", "order": 2, "rtol": rtol, "newton_matrix": "central_difference"}
            if route == "b_mass_matrix":
                match["start"] = "consistent"
            cells.append(sci(dae_one(dae, **match)["hessian_error"]))
        rows.append(cells)
    return table(["rtol", "route (a) BDF, Hessian error", "route (b) BDF, Hessian error"], rows)


def dae_tight_block(dae):
    rows = []
    for problem, label in PROBLEMS.items():
        a = dae_one(dae, problem=problem, route="a_nested_elimination", method="bdf", order=1, rtol=1e-10, sensitivity_error_control="included")
        a_off = dae_one(dae, problem=problem, route="a_nested_elimination", method="bdf", order=1, rtol=1e-10, sensitivity_error_control="excluded")
        b = dae_one(dae, problem=problem, route="b_mass_matrix", method="bdf", order=1, rtol=1e-10, sensitivity_error_control="included", start="consistent")
        resolution = a.get("reference_gradient_resolution") or 0.0
        rows.append(
            [
                label,
                sci(a["gradient_error"]),
                sci(b["gradient_error"]) if b["outcome"] == "solved" else f"failed: {short_failure(b['failure'])}",
                sci(a_off["gradient_error"]),
                "exact (closed form)" if resolution == 0 else sci(resolution),
            ]
        )
    return table(
        ["problem", "route (a) BDF, sensitivities in the test", "route (b) BDF, sensitivities in the test", "route (a) BDF, sensitivities excluded", "reference gradient resolution"],
        rows,
    )


def dae_solved_counts(dae):
    counts = {}
    for run in dae["runs"]:
        key = (run["problem"], ROUTES[run["route"]], run["method"], run.get("start"))
        solved, total = counts.get(key, (0, 0))
        counts[key] = (solved + (run["outcome"] == "solved"), total + 1)
    return counts


def dae_solved_block(dae):
    counts = dae_solved_counts(dae)

    def cell(problem, route, method, start=None):
        solved, total = counts[(problem, route, method, start)]
        return f"{solved}/{total}"

    rows = []
    for problem, label in PROBLEMS.items():
        rows.append(
            [
                label,
                cell(problem, "a", "bdf"),
                cell(problem, "a", "esdirk34"),
                cell(problem, "a", "tsit45"),
                f"{cell(problem, 'b', 'bdf', 'inconsistent_guess')}, {cell(problem, 'b', 'bdf', 'consistent')}",
                f"{cell(problem, 'b', 'esdirk34', 'inconsistent_guess')}, {cell(problem, 'b', 'esdirk34', 'consistent')}",
                f"{cell(problem, 'b', 'tsit45', 'inconsistent_guess')}, {cell(problem, 'b', 'tsit45', 'consistent')}",
            ]
        )
    return table(
        ["problem", "route (a) bdf", "route (a) esdirk34", "route (a) tsit45", "route (b) bdf", "route (b) esdirk34", "route (b) tsit45"],
        rows,
    )


def near_singular_cell(runs, **match):
    found = [r for r in runs if all(r.get(k) == v for k, v in match.items())]
    if not found:
        return ""
    run = found[0]
    if run["outcome"] != "solved":
        return short_failure(run["failure"])
    return f"gradient {sci(run['gradient_error'])}, value {sci(run['value_relative_error'])}"


def dae_near_singular_block(dae):
    runs = dae["near_singular_g_z"]["runs"]
    rows = []
    for e in sorted({r["e"] for r in runs}, reverse=True):
        pivot = next((r["counters"].get("smallest_relative_g_z_pivot") for r in runs if r["e"] == e and r.get("counters") and r["counters"].get("smallest_relative_g_z_pivot") is not None), None)
        rows.append(
            [
                f"{e:g}",
                f"{pivot:.2g}" if pivot is not None else "",
                near_singular_cell(runs, e=e, route="a_nested_elimination", sensitivity_error_control="included"),
                near_singular_cell(runs, e=e, route="a_nested_elimination", sensitivity_error_control="excluded"),
                near_singular_cell(runs, e=e, route="b_mass_matrix", sensitivity_error_control="included", start="consistent"),
                near_singular_cell(runs, e=e, route="b_mass_matrix", sensitivity_error_control="differential_only", start="consistent"),
            ]
        )
    return table(
        ["e", "relative g_z pivot", "route (a), sensitivities in the test", "route (a), sensitivities excluded", "route (b), sensitivities in the test", "route (b), differential_only"],
        rows,
    )


def fold_run(dae, **match):
    found = [r for r in dae["fold"]["runs"] if all(r.get(k) == v for k, v in match.items())]
    if len(found) != 1:
        raise SystemExit(f"dae.json fold: expected one run for {match}")
    return {round(p["t"], 9): p for p in found[0]["points"]}


def dae_fold_block(dae):
    a_bdf = fold_run(dae, route="a_nested_elimination", method="bdf")
    a_tsit = fold_run(dae, route="a_nested_elimination", method="tsit45")
    b_bdf = fold_run(dae, route="b_mass_matrix", method="bdf", start="consistent", sensitivity_error_control="differential_only")
    b_included = fold_run(dae, route="b_mass_matrix", method="bdf", start="consistent", sensitivity_error_control="included")
    rows = []
    for t, point in a_bdf.items():
        exact = point.get("exact_upper_branch_z")
        z = f"{point['z']:.6f}"
        if exact is None:
            z = f"**{z}, reported {point['outcome']}**"
        else:
            z += f" (error {sci(point['z_error'])})"

        def other(points):
            p = points[t]
            if p["outcome"] != "solved":
                return f"refused: {short_failure(p['failure'])}"
            return f"{p['z']:.6f} (error {sci(p['z_error'])})"

        rows.append(
            [
                f"{t:.7g}",
                f"{exact:.6f}" if exact is not None else "none on the upper branch",
                z,
                f"{point['dz_dr']:.4g}",
                f"{point['counters']['smallest_relative_g_z_pivot']:.2g}",
                f"{point['counters']['largest_root_jump']:.2f}",
                other(a_tsit),
                other(b_bdf),
                other(b_included),
            ]
        )
    return table(
        [
            "t",
            "exact z (upper branch)",
            "route (a) BDF z",
            "route (a) dz/dr",
            "smallest relative pivot",
            "largest root jump",
            "route (a) tsit45",
            "route (b) BDF, differential_only",
            "route (b) BDF, sensitivities in the test",
        ],
        rows,
    )


def other_kind(case):
    reason = case["sub_reason"]
    if reason.startswith("the algebraic variable is a compartment"):
        return "a compartment as the algebraic variable"
    if reason.startswith("comp package"):
        return "the comp package"
    if "rateOf" in reason:
        return "rateOf"
    if "has no math" in reason:
        return "a rule with no math"
    return reason


def dae_sbml_block(sbml):
    counts = sbml["counts"]
    subsets = [
        ("all_125", "every case with an algebraicRule"),
        ("refused_for_the_rule", "the cases the suite study refuses for the algebraic rule"),
        ("algebraic_rule_alone", "the cases with no other blocking tag"),
    ]
    rows = [
        [label, str(counts[key]["total"]), str(counts[key]["conservation_law"]), str(counts[key]["index1_semi_explicit"]), str(counts[key]["higher_index"]), str(counts[key]["other"])]
        for key, label in subsets
    ]
    conservation = [c for c in sbml["cases"] if c["class"] == "conservation_law"]
    links = sum(1 for c in conservation if "links the algebraic variables" in c["sub_reason"])
    kinds = {}
    for case in sbml["cases"]:
        if case["class"] == "other":
            kinds.setdefault(other_kind(case), []).append(case["case"])
    with_gz = [c for c in sbml["cases"] if "g_z_at_declared_values" in c]
    nonsingular = sum(1 for c in with_gz if c["g_z_at_declared_values"].get("nonsingular"))
    outcomes = sorted({o for tally in sbml["suite_outcomes"].values() for o in tally})
    other_rows = [[kind, str(len(ids)), ", ".join(ids)] for kind, ids in sorted(kinds.items(), key=lambda kv: -len(kv[1]))]
    return (
        table(["subset", "cases", "conservation law", "index-1 semi-explicit (nonlinear)", "higher index", "other"], rows)
        + "\n\n"
        + f"Of the {len(conservation)} conservation laws, {links} link an algebraic variable to a determined "
        f"symbol and {len(conservation) - links} fix it to constants (or constants and time). "
        f"$g_z$ at the declared values is nonsingular in {nonsingular} of the {len(with_gz)} cases where it applies. "
        f"SBML Test Suite {sbml['release']} (archive sha256 `{sbml['sha256'][:12]}`).\n\n"
        + table(["other, by kind", "cases", "case ids"], other_rows)
        + "\n\nThe suite study's outcome of each case (`validation/sbml_exchange`, as last committed):\n\n"
        + table(
            ["class", *outcomes],
            [[group, *(str(tally[o]) for o in outcomes)] for group, tally in sbml["suite_outcomes"].items()],
        )
    )


# --- PDE ---------------------------------------------------------------------------------------


def pde_case(pde, name):
    return next(c for c in pde["convergence"]["cases"] if c["case"] == name)


def pde_run(case, run_name):
    return next(r for r in case["runs"] if r["run"] == run_name)


def pde_primary_run(case):
    names = [r["run"] for r in case["runs"]]
    return pde_run(case, "matrix_exponential" if "matrix_exponential" in names else names[0])


def pde_zero_flux_block(pde):
    run = pde_run(pde_case(pde, "zero_flux_linear_decay"), "matrix_exponential")
    rows = [[str(r["cells"])] + [sci(r["observations"][o]["max_abs_error"], 2) for o in OBSERVATIONS] for r in run["rows"]]
    orders = []
    for o in OBSERVATIONS:
        errors = [r["observations"][o]["max_abs_error"] for r in run["rows"]]
        orders.append("exact (rounding)" if errors[-1] < 1e-9 else f"{mean_order(errors):.2f}")
    rows.append([f"mean order, {run['rows'][0]['cells']} to {run['rows'][-1]['cells']}"] + orders)
    return table(["N"] + [OBSERVATION_NAMES[o] for o in OBSERVATIONS], rows)


def pde_orders_block(pde):
    rows = []
    for case in pde["convergence"]["cases"]:
        run = pde_primary_run(case)
        cells = []
        for o in OBSERVATIONS:
            errors = [r["observations"][o]["max_abs_error"] for r in run["rows"]]
            cells.append("exact (rounding)" if errors[-1] < 1e-9 else f"{mean_order(errors):.2f}")
        rows.append([CASE_NAMES[case["case"]], run["run"].replace("_", " ")] + cells)
    return table(["case", "solve", *[OBSERVATION_NAMES[o] for o in OBSERVATIONS]], rows)


def pde_point_alternation_block(pde):
    rows_ = pde_run(pde_case(pde, "zero_flux_linear_decay"), "matrix_exponential")["rows"]
    errors = [r["observations"]["P_0_30"]["max_abs_error"] for r in rows_]
    cells = [r["cells"] for r in rows_]
    single = [f"{math.log2(a / b):.1f}" for a, b in zip(errors, errors[1:])]
    double = [f"{cells[i]} to {cells[i + 2]}: {errors[i] / errors[i + 2]:.1f}x (order {math.log2(errors[i] / errors[i + 2]) / 2:.2f})" for i in range(len(errors) - 2)]
    robin = pde_primary_run(pde_case(pde, "robin_left_zero_flux_right_linear_decay_steady_state"))["rows"]
    robin_orders = [math.log2(a["observations"][o]["max_abs_error"] / b["observations"][o]["max_abs_error"]) for o in ("P_0_30", "P_0_02") for a, b in zip(robin, robin[1:])]
    grew = [
        f"{OBSERVATION_NAMES[o]} from {sci(a['observations'][o]['max_abs_error'])} at {a['cells']} cells to {sci(b['observations'][o]['max_abs_error'])} at {b['cells']}"
        for o in OBSERVATIONS
        for a, b in zip(robin, robin[1:])
        if b["observations"][o]["max_abs_error"] > a["observations"][o]["max_abs_error"]
    ]
    return (
        f"Order of the point at 0.30 at each doubling: {', '.join(single)}. Over two doublings: {'; '.join(double)}. "
        f"Under Robin an error grew under refinement ({'; '.join(grew)}) before falling at {robin[-1]['cells']}; "
        f"the single-doubling orders of the two points there range from {min(robin_orders):.1f} to {max(robin_orders):.1f}."
    )


def pde_time_block(pde):
    cases = {c["case"]: c for c in pde["time_tolerance"]["cases"]}
    linear = cases["zero_flux_linear_decay"]
    manufactured = cases["manufactured_michaelis_menten_source"]

    def error(row):
        return next(v for k, v in row.items() if k.startswith("max_abs_error"))

    rows = []
    for a, b in zip(linear["rows"], manufactured["rows"]):
        rows.append([f"{a['rtol']:g}", f"{a['atol']:.0e}".replace("e-0", "e-"), sci(error(a)), sci(error(b))])
    rows.append(["spatial error at this mesh", "", sci(linear["spatial_error_at_this_mesh"]), sci(manufactured["spatial_error_at_this_mesh"])])
    return table(
        ["rtol", "atol", f"linear: time error against the same {linear['cells']}-cell exponential", "Michaelis-Menten with source: time error against rtol 1e-13"],
        rows,
    )


def pde_conservation_block(pde):
    rows_ = pde["conservation"]["rows"]
    runs = []
    for r in rows_:
        if r["run"] not in runs:
            runs.append(r["run"])
    cells = sorted({r["cells"] for r in rows_})
    out = []
    for n in cells:
        line = [str(n)]
        for name in runs:
            found = [r for r in rows_ if r["cells"] == n and r["run"] == name]
            line.append(sci(found[0]["max_relative_drift"]) if found else "")
        line.append(sci(max(abs(r["initial_discrete_mean_minus_exact"]) for r in rows_ if r["cells"] == n)))
        out.append(line)
    return table(["N", *[name.replace("_", " ") for name in runs], "initial discrete mean minus exact"], out)


def pde_fd_block(pde):
    rows = []
    for case in pde["sensitivities"]["finite_difference"]:
        rows.append(
            [
                case["case"],
                str(case["cells"]),
                f"{case['fd_step_in_chart']:g}",
                ", ".join(f"{c['coordinate'].replace('_', ' ')} {sci(c['max_error_relative_to_largest_derivative'])}" for c in case["coordinates"]),
            ]
        )
    eta = pde["sensitivities"]["eta_on_diffusivity_michaelis_menten_32_cells"]
    rows.append(
        [
            "random effect on D, Michaelis-Menten (bdf 1e-12)",
            "32",
            "",
            f"first order in eta {sci(eta['max_error_relative_eta_gradient'])}, second order in eta {sci(eta['max_error_relative_eta_hessian'])}",
        ]
    )
    return table(["case (solver)", "N", "difference step in the chart", "largest difference from central differences, relative to the largest derivative"], rows)


def pde_closed_form_block(pde):
    rows = [
        [str(r["cells"]), sci(r["max_abs_error_dlogD"]), sci(r["max_abs_error_dlogK"]), sci(r["max_abs_dA_ALL_dlogD_exact_zero"])]
        for r in pde["sensitivities"]["closed_form_linear"]
    ]
    return table(["N", "d/d log D, largest absolute difference", "d/d log K, largest absolute difference", "whole-domain average, d/d log D (exact zero)"], rows)


def pde_meshes(pde, model):
    case = next(c for c in pde["information"]["cases"] if c["model"] == model)
    return case, {m["cells"]: m for m in case["meshes"]}


def pde_single_block(pde):
    _, meshes = pde_meshes(pde, "zero_flux_michaelis_menten")
    finest = meshes[max(meshes)]
    rows = []
    for entry in finest["per_position_over_schedule"]:
        if round(entry["x_cm"], 2) not in (0.0, 0.25, 0.45, 0.5, 0.55, 0.75, 1.0):
            continue
        s = entry["spectrum"]
        corr = s["correlation_of_inverse"]
        rows.append([f"{entry['x_cm']:g}", f"{s['log_det']:.2f}", sci(s["condition_number"]), f"{corr[0][1]:+.2f}", f"{corr[0][2]:+.2f}", f"{corr[1][2]:.3f}"])
    return f"{max(meshes)} cells, one sensor read at every scheduled time:\n\n" + table(
        ["x (cm)", "log det", "condition number", "corr(D, VMAX)", "corr(D, KM)", "corr(VMAX, KM)"], rows
    )


def pde_full_block(pde):
    rows = []
    for model in ("zero_flux_michaelis_menten", "zero_flux_linear_decay"):
        _, meshes = pde_meshes(pde, model)
        n = max(meshes)
        name = model.replace("_", " ")

        def correlations(spectrum):
            corr = spectrum["correlation_of_inverse"]
            if corr is None:
                return "", ""
            with_d = ", ".join(f"{c:+.2f}" for c in corr[0][1:])
            return with_d, (f"{corr[1][2]:.3f}" if len(corr) > 2 else "")

        full = meshes[n]["full_design"]
        rows.append([name, str(n), "every position at every time", ", ".join(num(e) for e in full["eigenvalues"]), num(full["condition_number"]), *correlations(full)])
        middle = next(e for e in meshes[n]["per_position_over_schedule"] if abs(e["x_cm"] - 0.5) < 1e-12)["spectrum"]
        rows.append([name, str(n), "one sensor at L/2", ", ".join(num(e) for e in middle["eigenvalues"]), num(middle["condition_number"]), *correlations(middle)])
        snapshots = meshes[n]["per_time_snapshot_all_positions"]
        rows.append(
            [
                name,
                str(n),
                "all positions at one time, " + ", ".join(f"{s['time_h']:g} h" for s in snapshots),
                "",
                ", ".join(num(s["spectrum"]["condition_number"]) for s in snapshots),
                "",
                "",
            ]
        )
    return table(["model", "N", "design", "eigenvalues", "condition number", "correlation of D with the others", "corr(VMAX, KM)"], rows)


def pde_ranking_block(pde):
    rows = []
    for model in ("zero_flux_michaelis_menten", "zero_flux_linear_decay"):
        case, _ = pde_meshes(pde, model)
        for r in case["ranking_stability"]:
            rows.append(
                [
                    model.replace("_", " "),
                    f"{r['meshes'][0]} / {r['meshes'][1]}",
                    f"{r['spearman_single_positions']:.4f}",
                    f"{r['spearman_position_pairs']:.5f}",
                    "identical" if r["top3_single_identical"] else "different",
                    "identical" if r["top3_pairs_identical"] else "different",
                    sci(r["max_abs_change_single_log_det"]),
                ]
            )
    return table(["model", "meshes", "Spearman, single sensors", "Spearman, sensor pairs", "top 3 single", "top 3 pairs", "largest change in a single sensor's log det"], rows)


COST_ROWS = [
    ("BDF dense, value", "bdf", "dense", 0),
    ("BDF sparse, value", "bdf", "sparse", 0),
    ("BDF dense, first order", "bdf", "dense", 1),
    ("BDF sparse, first order", "bdf", "sparse", 1),
    ("Rodas4 dense, first order", "rodas4", "dense", 1),
    ("Rodas4 sparse, first order", "rodas4", "sparse", 1),
    ("Tsit45, value", "tsit45", "dense", 0),
    ("Tsit45, first order", "tsit45", "dense", 1),
    ("matrix exponential (linear decay), value", "exponential", "dense", 0),
    ("matrix exponential (linear decay), first order", "exponential", "dense", 1),
]


def pde_cost_rows(pde):
    return [r for r in pde["cost"]["rows"] if r["fixed_solves"] is None]


def pde_cost_block(pde):
    rows_ = pde_cost_rows(pde)
    cells = sorted({r["cells"] for r in rows_})
    out = []
    for label, method, solver, order in COST_ROWS:
        line = [label]
        for n in cells:
            found = [r for r in rows_ if r["method"] == method and r["linear_solver"] == solver and r["order"] == order and r["cells"] == n]
            if not found:
                line.append("not run")
            elif found[0]["status"] != "ok":
                line.append("fails: " + found[0]["error"].split("(")[1].split(")")[0])
            else:
                line.append(ms(found[0]["median_seconds"]))
        out.append(line)
    return f"{pde['cost']['model']}. Median wall time per solve:\n\n" + table(["solve", *[f"N = {n}" for n in cells]], out)


def pde_memory_block(pde):
    rows_ = pde_cost_rows(pde)
    cells = [n for n in sorted({r["cells"] for r in rows_}) if n >= 64]
    out = []
    for label, method, solver, order in COST_ROWS:
        line = [label]
        any_found = False
        for n in cells:
            found = [r for r in rows_ if r["method"] == method and r["linear_solver"] == solver and r["order"] == order and r["cells"] == n]
            if found:
                any_found = True
                line.append(mb(found[0]["max_rss_bytes"]))
            else:
                line.append("not run")
        if any_found:
            out.append(line)
    return f"Peak resident set of the whole child process, in MB ({pde['cost']['rss_tool']}):\n\n" + table(["solve", *[f"N = {n}" for n in cells]], out)


def pde_retention_rows(pde):
    return [r for r in pde["cost"]["rows"] if r["fixed_solves"] is not None]


def pde_retention_block(pde):
    rows_ = pde_retention_rows(pde)
    out = []
    for solver in ("dense", "sparse"):
        for n in sorted({r["cells"] for r in rows_ if r["linear_solver"] == solver}):
            series = sorted((r for r in rows_ if r["linear_solver"] == solver and r["cells"] == n), key=lambda r: r["fixed_solves"])
            peaks = ", ".join(f"{mb(r['max_rss_bytes'])} after {r['fixed_solves']}" for r in series)
            if len(series) > 1:
                first, last = series[0], series[-1]
                per = (last["max_rss_bytes"] - first["max_rss_bytes"]) / (last["fixed_solves"] - first["fixed_solves"])
                kept = f"{per / 1e6:.1f} MB ({per / (8 * n ** 3):.2f} x N^3 doubles)"
            else:
                kept = ""
            out.append([f"BDF {solver}, value", str(n), peaks, kept])
    return table(["solve", "N", "peak MB by number of solves in one process", "kept per additional solve"], out)


# --- DDE ---------------------------------------------------------------------------------------


def dde_convergence_block(dde):
    rows_ = dde["closed_form_convergence"]["rows"]
    tolerances = sorted({r["tolerance"] for r in rows_}, reverse=True)
    out = []
    for history in HISTORY:
        for method in ("tsit45", "bdf"):
            for breakpoints in ("none", "stop", "stop_restart"):
                line = [HISTORY[history], method, breakpoints.replace("_", " and ")]
                for tol in tolerances:
                    r = next(x for x in rows_ if x["history"] == history and x["method"] == method and x["breakpoints"] == breakpoints and x["tolerance"] == tol)
                    line.append(f"{sci(r['max_abs_error'])} ({r['run']['steps']})" if r.get("max_abs_error") is not None else short_failure(r.get("failure", "failed")))
                out.append(line)
    return table(["history", "stepper", "breakpoints", *[f"{t:g}" for t in tolerances]], out)


def dde_history_block(dde):
    out = []
    for r in dde["history_interpolation"]["rows"]:
        out.append(
            [
                HISTORY[r["history"]],
                r["method"],
                "f re-evaluated" if r["node_derivative"] == "rhs_reevaluated" else "solver dy",
                f"{r['tolerance']:g}",
                sci(r["max_node_error"]),
                sci(r["max_interpolation_error"]),
                sci(r["max_interpolated_derivative_error"]),
                f"{r['interpolation_over_node_error']:.1f}",
                str(r["steps"]),
            ]
        )
    return table(["history", "stepper", "node y'", "tolerance", "node error", "interpolation error", "interpolated y' error", "interpolation / node", "steps"], out)


def dde_memory_block(dde):
    out = []
    for r in dde["memory"]["rows"]:
        if r["tolerance"] != 1e-8:
            continue
        out.append(
            [
                "L0" if r["model"].startswith("y'") else "feedback",
                HISTORY[r["history"]],
                r["method"],
                "yes" if r["sensitivities"] else "no",
                str(r["stored_width"]),
                str(r["bytes_per_node"]),
                f"{r['nodes_per_unit_time']:.1f}",
                str(r["max_nodes_in_lookback_window"]),
                str(r["bytes_if_trimmed_to_lookback"]),
                str(r["bytes_untrimmed"]),
            ]
        )
    return table(["model", "history", "stepper", "sensitivities", "stored width", "bytes per node", "nodes per unit time", "nodes in the lookback window", "bytes trimmed", "bytes untrimmed"], out)


def dde_restart_block(dde):
    out = []
    for r in dde["restart_cost"]["rows"]:
        head = [r["method"], f"{r['tolerance']:g}", FIRST_STEP[r["first_step_after_restart"]], "yes" if r["restart_at_every_stop"] else "no"]
        if r.get("failure"):
            out.append(head + [f"fails: {short_failure(r['failure'].split(': ', 1)[1])}", "", "", ""])
        else:
            out.append(head + [sci(r["max_abs_error"]), str(r["run"]["steps"]), str(r["run"]["restarts"]), f"{r['run']['wall_us']:.0f}"])
    construction = ", ".join(f"{c['method']} {c['construction_ns']:.0f} ns" for c in dde["restart_cost"]["bare_construction_on_a_scalar_ode"])
    return table(["stepper", "tolerance", "first step after a restart", "restart at every stop", "max error", "steps", "restarts", "wall (us)"], out) + f"\n\nConstructing a solver from the built problem: {construction}."


def dde_dose_block(dde):
    out = []
    for r in dde["dose_breakpoints"]["rows"]:
        out.append(
            [
                r["method"],
                r["variant"],
                f"{r['tolerance']:g}",
                sci(r["max_abs_error_before_td_plus_tau"]),
                sci(r["max_abs_error_after_td_plus_tau"]),
                str(r["run"]["steps"]),
                str(r["run"]["restarts"]),
            ]
        )
    return table(["stepper", "variant", "tolerance", "max error before t_d + tau", "max error after t_d + tau", "steps", "restarts"], out)


LINEAR_FIXTURES = {
    "no_bolus_history_continuous": "no order-0 source",
    "history_0_initial_2_a_jump_at_t0": "x(0) = 2, history 0",
    "bolus_at_0.7": "bolus at 0.7",
}


def dde_linear_block(dde):
    out = []
    for c in dde["linear_derivatives"]["cases"]:
        if "sensitivity" not in c:
            continue
        s = c["sensitivity"]
        out.append(
            [
                LINEAR_FIXTURES[c["fixture"]],
                c["method"],
                "yes" if c["jump_correction"] else "no",
                f"{c['tolerance']:g}",
                sci(c["value_max_abs_error"]),
                sci(s["a"]["max_abs_error"]),
                sci(s["b"]["max_abs_error"]),
                sci(s["tau"]["max_abs_error"]),
            ]
        )
    return table(["fixture", "stepper", "jump correction", "tolerance", "value", "d/da", "d/db", "d/dtau"], out)


def dde_kink(dde):
    return next(c for c in dde["linear_derivatives"]["cases"] if c["fixture"] == "observation_on_the_moving_breakpoint")


def dde_kink_block(dde):
    k = dde_kink(dde)
    side = k["one_sided_derivative_in_tau"]
    return (
        f"At an observation on the moving breakpoint ($t_{{obs}} = t_d + \\tau = {k['t_obs']:g}$) the closed form's one-sided "
        f"derivatives in $\\tau$ are {side['forward']:.3f} (forward) and {side['backward']:.3f} (backward). They differ by "
        f"{k['difference']:.6f}, the predicted sensitivity jump {k['predicted_sensitivity_jump']:g}: the record is continuous in "
        "$\\tau$ with no derivative there."
    )


def dde_feedback_block(dde):
    out = []
    for r in dde["feedback_derivatives"]["rows"]:
        s = r["sensitivity"]
        out.append(
            [
                r["method"],
                "yes" if r["jump_correction"] else "no",
                f"{r['tolerance']:g}",
                sci(r["value_max_abs_error"]),
                *[sci(s[p]["max_abs_error"]) for p in ("k", "r", "K", "tau")],
                str(r["run"]["steps"]),
                f"{r['run']['wall_us']:.0f}",
            ]
        )
    oracle = dde["feedback_derivatives"]["oracle"]
    return (
        f"Oracle: fixed-step RK4, Richardson estimate {sci(oracle['richardson_error_estimate'])}, {oracle['steps']} steps; "
        f"finite-difference reference estimate {sci(oracle['finite_difference_error_estimate'])}.\n\n"
        + table(["stepper", "jump correction", "tolerance", "value", "k", "r", "K", "tau", "steps", "wall (us)"], out)
    )


def dde_two_lags_block(dde):
    t = dde["two_lags"]
    out = [
        [r["method"], f"{r['tolerance']:g}", sci(r["value_max_abs_error"]), *[sci(r["sensitivity_max_abs_error"][p]) for p in ("a1", "tau1", "tau2")], str(r["run"]["steps"])]
        for r in t["rows"]
    ]
    return (
        f"Oracle estimate {sci(t['oracle_richardson_error_estimate'])}, finite-difference reference {sci(t['finite_difference_error_estimate'])}.\n\n"
        + table(["stepper", "tolerance", "value", "a1", "tau1", "tau2", "steps"], out)
    )


def dde_api_block(dde):
    out = [[f"`{x['where'].replace('diffsol-0.16.2/src/', '')}`", re.sub(r"\|([^|]+)\|", r"abs(\1)", x["finding"])] for x in dde["diffsol_api_evidence"]]
    return f"Paths under `diffsol-{dde['diffsol_version']}/src/`:\n\n" + table(["where", "finding"], out)


# --- SDE ---------------------------------------------------------------------------------------


def sde_orders_block(sde):
    orders = sde["simulation"]["orders"]
    strong = {r["level"]: r for r in orders["strong"]["rows"]}
    weak = {r["level"]: r for r in orders["weak"]["rows"]}
    out = []
    for level in sorted(strong):
        s, w = strong[level], weak[level]
        out.append([str(level), f"{s['h']:.3g}", f"{s['ou_strong_error']:.3g}", f"{s['gbm_strong_error']:.3g}", f"{w['ou_weak_error_mean']:.3g}", f"{w['ou_weak_error_second_moment']:.3g}", f"{w['gbm_weak_error_mean']:.3g}"])
    out.append(
        [
            "**fitted slope, levels 2 to 8**",
            "",
            f"**{orders['strong']['ou_slope_levels_2_to_8']:.3f}**",
            f"**{orders['strong']['gbm_slope_levels_2_to_8']:.3f}**",
            f"**{orders['weak']['ou_mean_slope_levels_2_to_8']:.3f}**",
            f"**{orders['weak']['ou_second_moment_slope_levels_2_to_8']:.3f}**",
            f"**{orders['weak']['gbm_mean_slope_levels_2_to_8']:.3f}**",
        ]
    )
    mc = [w for w in orders["weak"]["rows"] if "mc_minus_em_law_second_moment_z" in w]
    em_z = [w["mc_minus_em_law_second_moment_z"] for w in mc]
    exact_z = [w["mc_minus_exact_second_moment_z"] for w in mc]
    return (
        f"{orders['strong']['replicates']} replicates on one tree per replicate; base grid h = {orders['base_grid']['h']:g}.\n\n"
        + table(["level", "h", "OU strong error", "GBM strong error", "OU weak error, E[X]", "OU weak error, E[X^2]", "GBM weak error, E[X]"], out)
        + f"\n\n{orders['weak']['replicates']} Monte Carlo replicates at levels 0 to {len(mc) - 1}: the z-score of E[X^2] against "
        f"Euler-Maruyama's own law lies between {min(em_z):.2f} and {max(em_z):.2f}; against the exact law it runs from "
        f"{exact_z[0]:.1f} at level 0 to {exact_z[-1]:.2f} at level {len(mc) - 1}."
    )


def sde_insertion_block(sde):
    b = sde["simulation"]["bridge_invariance"]
    tree, naive = b["tree"], b["naive_sequential_stream"]
    out = [
        ["tree: solver-grid states", str(tree["grid_states_compared"]), f"**{tree['grid_states_differing']}**"],
        ["tree: original observation states", str(tree["observation_states_compared"]), f"**{tree['observation_states_differing']}**"],
        ["tree: level-grid value against point query, every node", str(tree["grid_versus_point_query_nodes_compared"]), f"**{tree['grid_versus_point_query_nodes_differing']}**"],
        ["naive (one stream per driver, observations as step boundaries): grid states", str(naive["grid_states_compared"]), str(naive["grid_states_differing"])],
        ["naive: observation states", str(naive["observation_states_compared"]), str(naive["observation_states_differing"])],
    ]
    law = b["tree_law_monte_carlo"]
    zs = [abs(m["z"]) for m in law["mean_square_by_time"]]
    inc = law["increment_1_7_to_1_70001"]
    return (
        f"{b['replicates']} replicates, base grid h = {b['base_grid_h']:g}, solver level {b['solver_level']}; inserted records at "
        + ", ".join(f"{t:g}" for t in b["inserted_observations"])
        + ".\n\n"
        + table(["compared", "values", "differing"], out)
        + f"\n\nThe tree's law at off-node times over {law['replicates']} replicates: E[W(t)^2] = t at "
        + ", ".join(f"{m['time']:g}" for m in law["mean_square_by_time"])
        + f" with largest absolute z {max(zs):.2f}; the increment from 1.7 to 1.70001 has mean square {sci(inc['mean_square'], 4)} "
        f"against {sci(inc['gap'], 1)} (z = {inc['z']:.2f})."
    )


def sde_threads_block(sde):
    t = sde["simulation"]["orders"]["thread_invariance"]
    return table(
        ["replicates", "differing, 1 against 2 threads", "differing, 1 against 8 threads"],
        [[str(t["replicates"]), str(t["replicates_differing_1_vs_2_threads"]), str(t["replicates_differing_1_vs_8_threads"])]],
    )


def sde_zero_block(sde):
    z = sde["simulation"]["zero_diffusion"]
    out = [
        [f"{r['h']:g}", str(r["grid_states_differing_from_euler"] + r["observation_states_differing_from_euler"]), f"{r['max_relative_distance_to_exact']:.3g}", f"{r['max_relative_distance_to_adaptive_ode']:.3g}"]
        for r in z["rows"]
    ]
    return (
        table(["h", "states differing from deterministic Euler", "max relative distance to exact", "to simulate_subject, integrator"], out)
        + f"\n\nSlope {z['euler_relative_error_slope']:.3f}. `simulate_subject` with the integrator backend is "
        f"{sci(z['adaptive_ode_integrator_max_relative_error_vs_exact'], 2)} from the exact solution; the auto backend (matrix exponential) "
        f"{sci(z['auto_backend_max_relative_error_vs_exact'], 1)}."
    )


def sde_van_loan_block(sde):
    v = sde["likelihood"]["van_loan_accuracy"]
    out = []
    for r in v["noise_on_both_states"]["rows"]:
        if r["finite"]:
            single = sci(r["central_relative_error"])
            if r["van_loan_central_variance"] < 0:
                single += f" (variance {sci(r['van_loan_central_variance'])})"
        else:
            single = "not finite"
        out.append([f"{r['ka']:g}", f"{r['dt']:g}", f"{r['ka_dt']:g}", single, f"{sci(r['doubling']['central_relative_error'])} ({r['doubling']['doublings']})"])
    central = v["rows"]
    return (
        f"{v['noise_on_both_states']['model']}; reference: {v['noise_on_both_states']['reference']}.\n\n"
        + table(["ka", "dt", "ka dt", "single block: central variance relative error", "sub-step and doublings: relative error (doublings)"], out)
        + f"\n\nWith noise on the central compartment only, the single block's largest relative error up to ka dt = "
        f"{max(r['ka_dt'] for r in central):g} is {sci(max(r['relative_error'] for r in central))}; the sub-step form's is "
        f"{sci(max(r['doubling']['relative_error'] for r in central))}."
    )


SDE_DESIGNS = {
    "ou_gap_0_25": "OU, gap 0.25",
    "ou_gap_2": "OU, gap 2",
    "pk_rich_11": "PK, rich, 11 records",
    "pk_sparse_wide_to_48": "PK, sparse to 48 h",
}


def sde_kalman_block(sde):
    out = []
    for d in sde["likelihood"]["designs"]:
        third = d["third_order"]
        out.append(
            [
                SDE_DESIGNS[d["label"]],
                str(len(d["records"])),
                sci(d["value_relative_difference"]),
                sci(d["gradient_max_scaled_difference_vs_oracle"]),
                sci(d["gradient_max_scaled_difference_vs_central_differences"]),
                sci(d["hessian_max_scaled_difference_vs_oracle_observed_information"]),
                sci(d["hessian_max_scaled_difference_vs_central_differences_of_gradient"]),
                f"{sci(third['third_derivative_max_scaled_difference_vs_central_differences_of_hessian'])} ({third['third_derivatives']})",
                ms(d["seconds_gradient_pass"]),
                ms(d["seconds_hessian_pass"]),
                ms(third["seconds"]),
            ]
        )
    zero = sde["likelihood"]["zero_diffusion_reduces_to_additive_normal"]
    reproduce = max(
        max(d["third_order"]["gradient_max_scaled_difference_vs_first_order_pass"], d["third_order"]["hessian_max_scaled_difference_vs_second_order_pass"])
        for d in sde["likelihood"]["designs"]
    )
    return (
        table(
            [
                "design",
                "records",
                "value against the oracle",
                "gradient against the oracle score",
                "gradient against differences",
                "Hessian against the oracle observed information",
                "Hessian against differences of the gradient",
                "third derivatives against differences of the Hessian",
                "gradient pass",
                "Hessian pass",
                "third-order pass",
            ],
            out,
        )
        + f"\n\nThe third-order pass reproduces the first- and second-order passes' gradient and Hessian to {sci(reproduce)}. "
        f"With the diffusion at zero ({zero['design']}) the Kalman law and the independent `additive_normal` records agree to "
        f"{sci(zero['relative_difference'])} relative."
    )


def sde_fisher_block(sde):
    out = []
    for d in sde["likelihood"]["designs"]:
        f = d.get("fisher_information_monte_carlo_check")
        if not f:
            continue
        out.append([SDE_DESIGNS[d["label"]], str(f["replicates"]), f"{f['max_abs_z_over_data_dependent_entries']:.2f}", f"{f['max_deviation_over_sqrt_diagonal_product']:.3f}"])
    return table(["design", "record sets", "largest absolute z over data-dependent entries", "largest deviation over sqrt(I_ii I_jj)"], out)


def sde_ou_block(sde):
    ou = sde["identifiability"]["ou"]
    out = []
    for r in ou["rows"]:
        se = r["standard_errors_one_subject"]
        out.append(
            [
                f"{r['gap_times_theta']:g}",
                ", ".join(num(e) for e in r["eigenvalues"]),
                num(r["condition_number"]),
                f"{r['corr_ln_sigma_w_ln_sigma_e_all_estimated']:.3f}",
                f"{r['corr_ln_sigma_w_ln_sigma_e_others_known']:.3f}",
                f"{se[0]:.3g}",
                f"{se[2]:.3g}",
                f"{se[3]:.3g}",
                "(" + ", ".join(f"{c:.2f}" for c in r["smallest_eigenvector"]) + ")",
            ]
        )
    t = ou["truth"]
    return (
        f"Coordinates ({', '.join(ou['coordinates'])}); truth theta {t['theta']:g}, mu {t['mu']:g}, sigma_w {t['sigma_w']:g}, "
        f"sigma_e {t['sigma_e']:g}, X0 {t['x0']:g}; {ou['design']}.\n\n"
        + table(
            [
                "gap x theta",
                "eigenvalues",
                "condition number",
                "corr(ln sigma_w, ln sigma_e), all estimated",
                "same, theta and mu known",
                "SE ln theta",
                "SE ln sigma_w",
                "SE ln sigma_e",
                "smallest eigenvector",
            ],
            out,
        )
    )


PK_DESIGNS = {
    "dense_every_0_25_h_to_24_h": "every 0.25 h to 24 h",
    "rich_11_samples": "rich, 11 samples",
    "sparse_4_samples": "sparse: 1, 4, 12, 24 h",
    "sparse_wide_4_samples_to_48_h": "sparse: 2, 12, 24, 48 h",
}


def sde_pk_block(sde):
    pk = sde["identifiability"]["pk"]
    out = []
    for r in pk["rows"]:
        se = r["standard_errors_one_subject"]
        out.append(
            [
                PK_DESIGNS.get(r["design"], r["design"]),
                str(r["records"]),
                ", ".join(num(e) for e in r["eigenvalues"]),
                f"{r['condition_number']:.0f}",
                f"{r['corr_ln_sigma_w_ln_sigma_e_all_estimated']:.2f}",
                f"{max(se[0], se[1]):.2f}",
                f"{se[2]:.2f}",
                f"{se[3]:.2f}",
            ]
        )
    return f"Coordinates ({', '.join(pk['coordinates'])}).\n\n" + table(
        ["design", "records", "eigenvalues", "condition number", "corr(ln sigma_w, ln sigma_e)", "largest SE of ln ka, ln k", "SE ln sigma_w", "SE ln sigma_e"], out
    )


def sde_pharmsol_block(sde):
    p = sde["pharmsol"]
    return table(
        ["repository", "version", "commit", "license", "executed", "files read"],
        [[p["repository"], p["version"], f"`{p['commit'][:12]}`", p["license"], "no" if not p["executed"] else "yes", ", ".join(f"`{f}`" for f in p["files_read"])]],
    ) + f"\n\nNot executed: {p['not_executed_reason']}."


# --- headline ----------------------------------------------------------------------------------


def headline_block(dae, sbml, pde, dde, sde):
    counts = dae_solved_counts(dae)
    a_bdf = [counts[k] for k in counts if k[1] == "a" and k[2] == "bdf"]
    zf = pde_run(pde_case(pde, "zero_flux_linear_decay"), "matrix_exponential")["rows"]
    aligned = mean_order([r["observations"]["A_0_25_0_50"]["max_abs_error"] for r in zf])
    quintic = next(r for r in dde["closed_form_convergence"]["rows"] if r["history"] == "quintic_hermite_dense_midpoint" and r["method"] == "tsit45" and r["breakpoints"] == "stop_restart" and r["tolerance"] == 1e-10)
    corrected = [
        s["max_abs_error"]
        for c in dde["linear_derivatives"]["cases"] + dde["feedback_derivatives"]["rows"]
        if "sensitivity" in c and c["jump_correction"] and c["tolerance"] == 1e-10
        for s in c["sensitivity"].values()
    ]
    designs = sde["likelihood"]["designs"]
    kalman = max(max(d["value_relative_difference"], d["gradient_max_scaled_difference_vs_oracle"], d["hessian_max_scaled_difference_vs_oracle_observed_information"]) for d in designs)
    rows = [
        [
            "DAE (index 1)",
            "route (a), nested elimination",
            f"route (a) BDF solved {sum(s for s, _ in a_bdf)} of {sum(t for _, t in a_bdf)} runs; {sbml['counts']['all_125']['conservation_law']} of {sbml['counts']['all_125']['total']} SBML algebraic-rule cases are affine conservation laws",
        ],
        [
            "PDE (1D reaction-diffusion)",
            "cell-centred finite volumes lowered to `generic_ode`",
            f"aligned average converges at order {aligned:.2f}; mass drift at most {sci(max(r['max_relative_drift'] for r in pde['conservation']['rows'] if r['run'] != 'matrix_exponential'))} under BDF",
        ],
        [
            "DDE (constant lags)",
            "method of steps over diffsol, quintic history",
            f"{sci(quintic['max_abs_error'])} against the closed form at tolerance 1e-10; first order with the jump correction {sci(min(corrected))} to {sci(max(corrected))} at 1e-10",
        ],
        [
            "SDE (affine, constant diffusion)",
            "Euler-Maruyama on a keyed Brownian tree; exact Kalman law",
            f"strong order {sde['simulation']['orders']['strong']['ou_slope_levels_2_to_8']:.2f} on OU; Kalman against the joint Gaussian within {sci(kalman)}",
        ],
    ]
    return table(["track", "method under test", "headline"], rows)


def blocks(root):
    reports = Path(root) / LAYER / "reports"
    dae = json.loads((reports / "dae.json").read_text())
    sbml = json.loads((reports / "dae_sbml_algebraic.json").read_text())
    pde = json.loads((reports / "pde.json").read_text())
    dde = json.loads((reports / "dde.json").read_text())
    sde = json.loads((reports / "sde.json").read_text())
    return {
        "headline": headline_block(dae, sbml, pde, dde, sde),
        "dae-accuracy": dae_accuracy_block(dae),
        "dae-hessian": dae_hessian_block(dae),
        "dae-tight": dae_tight_block(dae),
        "dae-solved": dae_solved_block(dae),
        "dae-near-singular": dae_near_singular_block(dae),
        "dae-fold": dae_fold_block(dae),
        "dae-sbml": dae_sbml_block(sbml),
        "pde-zero-flux": pde_zero_flux_block(pde),
        "pde-orders": pde_orders_block(pde),
        "pde-points": pde_point_alternation_block(pde),
        "pde-time": pde_time_block(pde),
        "pde-conservation": pde_conservation_block(pde),
        "pde-fd": pde_fd_block(pde),
        "pde-closed-form": pde_closed_form_block(pde),
        "pde-single": pde_single_block(pde),
        "pde-full": pde_full_block(pde),
        "pde-ranking": pde_ranking_block(pde),
        "pde-cost": pde_cost_block(pde),
        "pde-memory": pde_memory_block(pde),
        "pde-retention": pde_retention_block(pde),
        "dde-convergence": dde_convergence_block(dde),
        "dde-history": dde_history_block(dde),
        "dde-memory": dde_memory_block(dde),
        "dde-restart": dde_restart_block(dde),
        "dde-dose": dde_dose_block(dde),
        "dde-linear": dde_linear_block(dde),
        "dde-kink": dde_kink_block(dde),
        "dde-feedback": dde_feedback_block(dde),
        "dde-two-lags": dde_two_lags_block(dde),
        "dde-api": dde_api_block(dde),
        "sde-orders": sde_orders_block(sde),
        "sde-insertion": sde_insertion_block(sde),
        "sde-threads": sde_threads_block(sde),
        "sde-zero": sde_zero_block(sde),
        "sde-van-loan": sde_van_loan_block(sde),
        "sde-kalman": sde_kalman_block(sde),
        "sde-fisher": sde_fisher_block(sde),
        "sde-ou": sde_ou_block(sde),
        "sde-pk": sde_pk_block(sde),
        "sde-pharmsol": sde_pharmsol_block(sde),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    render(
        Path(args.root) / LAYER / "README.md",
        blocks(args.root),
        args.check,
        "python3 validation/scripts/render_differential_classes.py",
    )


if __name__ == "__main__":
    main()
