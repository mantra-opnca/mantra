#!/usr/bin/env python3
"""Render the measured numbers of `validation/damped_newton_high_omega_spike/README.md` from its two
reports (issue #174): `reports/spike_52a0b20b.json`, the run against the search before the
`relax_on_good_rho` change (sections 6 and 7, and the "was" side of 8.1), and
`reports/spike_post_fix.json`, the same tooling after it (section 8.1). `--check` writes nothing and
fails when the page is out of date.

    python3 validation/scripts/render_damped_newton_high_omega_spike.py [ROOT] [--check]
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

OPTIMIZERS = ["damped_newton", "fisher_scoring", "trust_region"]
FAILING_POINTS = ["shash_kurtosis_only_identity", "sweep_data_omega_0p09", "sweep_data_omega_3p26"]
SWEEP_DATASETS = FAILING_POINTS
OMEGA_KEYS = ["omega_cl=0.05", "omega_cl=0.1", "omega_cl=0.3", "omega_cl=1", "omega_cl=3.26", "omega_cl=10"]
CENSUS_ROWS = [
    ("optimizer_scaling/tier1_1cmt_add/truth", "tier1 `1cmt_add` (truth)"),
    ("optimizer_scaling/tier3_1cmt_full_iiv/truth", "tier3 `1cmt_full_iiv` (truth)"),
    ("optimizer_scaling/tier4_2cmt_mammillary/truth", "tier4 `2cmt_mammillary` (truth)"),
    ("optimizer_scaling/tier5_3cmt_mammillary/truth", "tier5 `3cmt_mammillary` (truth)"),
    ("basic/simple/initial", "`basic/simple` (initial)"),
    ("fixtures/one_compartment_oral_iov_same", "`one_compartment_oral_iov_same`"),
    ("shash_kurtosis_only_identity", "`shash_kurtosis_only` identity"),
]
VARIANTS = [
    ("production_replica", "production replica"),
    ("rho_against_damped", "`rho` against the damped model"),
    ("relax_on_good_rho", "**damping also relaxes on `rho > 0.75`** (`relax_on_good_rho`)"),
    ("local_floor", "Cholesky-floor damping local to the step (`local_floor`)"),
    ("reset_damping_when_pd", "reset damping when the raw Hessian is PD"),
]
TIER5 = ["optimizer_scaling/tier5_3cmt_mammillary/initial", "optimizer_scaling/tier5_3cmt_mammillary/truth"]
BASIC = ["basic/simple/initial", "basic/simple/truth"]
IOV_SAME = "fixtures/one_compartment_oral_iov_same"


def require(condition, message):
    if not condition:
        raise SystemExit(f"damped_newton_high_omega_spike: the page's prose no longer holds: {message}")


def sig(value, digits=2):
    """Plain decimal with `digits` significant figures."""
    if value == 0:
        return "0"
    decimals = max(0, digits - 1 - math.floor(math.log10(abs(value))))
    return f"{value:.{decimals}f}"


def sci(value, digits=2):
    """`1.7e-6`-style scientific notation."""
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.{digits - 1}e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def pct(fraction):
    value = 100 * fraction
    if value == 0:
        return "0%"
    if value >= 10:
        return f"{value:.0f}%"
    return f"{sig(value, 1)}%"


def ratio(a, b):
    return f"{a / b:.1f}×" if a / b < 10 else f"{a / b:.0f}×"


def span(values, fmt):
    lo, hi = min(values), max(values)
    return fmt(lo) if fmt(lo) == fmt(hi) else f"{fmt(lo)}–{fmt(hi)}"


def fixture_points(report):
    return [key for key in report["variants"] if key not in FAILING_POINTS]


def checked_in_census(report):
    """Census points that are checked-in fixtures (not the #190 failing point), with results."""
    return {
        key: value
        for key, value in report["census"].items()
        if not key.startswith("shash_kurtosis_only") and "error" not in value["damped_newton"]
    }


def method_check_block(pre):
    trace = pre["trace"]
    points = list(trace)
    mismatches = sum(trace[p]["replica_production_mismatches"] for p in points)
    subjects = [trace[p]["subjects"] for p in points]
    converged = [trace[p]["subjects"] - trace[p]["production_failed"] for p in points]
    require(mismatches == 0, "replica and production disagree")
    return (
        "The local replica of `damped_newton_eta_search` agrees with production "
        "`evaluate_subject_detailed` on **every** subject: "
        f"{mismatches} mismatches in converged flag or iteration count over {span(subjects, str)} subjects "
        f"at each of {len(points)} points ({sum(subjects)} runs), and bitwise-identical converged etas for the "
        f"{' + '.join(str(c) for c in converged)} converged subjects. The replica's constants and step rules "
        "are therefore the production ones, and the variants in §6.4 are measured on a faithful copy."
    )


def mechanism_block(pre):
    point = pre["trace"]["shash_kurtosis_only_identity"]
    nu0 = pre["trace"]["shash_kurtosis_only_nu0"]
    failing = point["aggregate"]["failing"]
    exits = point["aggregate"]["failing_exit_reasons"]
    n_fail = failing["subjects"]
    require(point["aggregate"] == nu0["aggregate"], "the nu = 0 and identity points differ")
    detailed_failing = [d for d in point["detailed"] if d["kind"] == "failing"]
    first = detailed_failing[0]
    rows = first["rows"]
    k0, k5, last = rows[0], rows[1], rows[-1]
    floors = [d["rows"][0]["damping_after"] for d in detailed_failing]
    rho_good = [d["summary"]["fraction_rho_above_three_quarters"] for d in detailed_failing]
    warm = pre["warm_start"]["shash_kurtosis_only_identity"]
    require(exits == {"iteration_cap": n_fail}, "not every failure is an iteration-cap exit")
    require(k0["min_hessian_eigenvalue"] < 0 and k5["min_hessian_eigenvalue"] > 0, "subject trace shape")
    require(failing["mean_fraction_rho_below_quarter"] < 0.01, "rho is poor on failing traces")
    subject = first["subject"].rsplit("-", 1)[-1]
    return "\n".join(
        [
            f"At the failing point (`shash_kurtosis_only`, `nu = 0` and transform-free identity, identical "
            f"numbers), {n_fail} of {point['subjects']} subjects fail. For those {n_fail}:",
            "",
            f"- **The cold start is the trigger.** At `eta = 0` the exact Hessian is indefinite for "
            f"{round(failing['share_with_indefinite_hessian_at_eta_zero'] * n_fail)}/{n_fail} of them (e.g. subject "
            f"{subject}: minimum eigenvalue {sci(k0['min_hessian_eigenvalue'])}, gradient norm "
            f"{sci(k0['gradient_norm'])}, objective {sci(k0['objective'])}). `cholesky_with_damping_floor` "
            "responds by raising the *persistent* Levenberg-Marquardt damping to its Gershgorin floor: "
            f"{sci(floors[0])} for subject {subject}, {span(floors, sci)} over the {len(detailed_failing)} failing "
            "subjects traced in detail.",
            f"- **Indefiniteness is over after the first step.** Only {pct(failing['mean_fraction_indefinite_iterates'])} "
            f"of the iterates of a failing subject have an indefinite Hessian; for subject {subject} the minimum "
            f"eigenvalue is {sci(k5['min_hessian_eigenvalue'])} at `k = {k5['k']}` and "
            f"{sci(last['min_hessian_eigenvalue'])} at `k = {last['k']}`.",
            "- **Damping never comes back down.** It shrinks only in the branch `rho > 0.75 && (capped || "
            f"step_norm >= 0.8 * radius)`. With damping at {sci(k5['damping_after'])} subject {subject}'s steps are "
            f"tiny (norm {sig(k5['newton_direction_norm'])} at `k = {k5['k']}` falling to "
            f"{sig(last['newton_direction_norm'])} at `k = {last['k']}`, against a radius of "
            f"{sig(last['radius'])}), so that branch never fires. `rho ≈ 1` (`rho > 0.75` on "
            f"{span(rho_good, pct)} of iterations for the {len(detailed_failing)} failing subjects traced in detail; "
            f"across all {n_fail} failing subjects `rho < 0.25` on {pct(failing['mean_fraction_rho_below_quarter'])} "
            f"of iterations and `alpha < 1` on {pct(failing['mean_fraction_alpha_below_one'])}) and the line search "
            "accepts `alpha = 1`: the quadratic model is excellent, and the step is essentially "
            "`gradient / damping`, steepest descent at a fixed tiny step length. Subject "
            f"{subject}'s gradient norm falls {sci(k0['gradient_norm'])} → {sig(first['summary']['final_gradient_norm'])} "
            f"in {first['summary']['iterations']} iterations and the cap is hit.",
            f"- **All {exits['iteration_cap']} are iteration-cap exits.** None leave through the damping ceiling, the "
            "radius floor, a Cholesky failure or a line-search error.",
            "- **Warm starts fix it instantly.** `DampedNewton` seeded at the `FisherScoring` mode converges in "
            f"≤ 3 iterations for {warm['warm_converged_within_3_iterations']}/{warm['cold_failing_subjects']} "
            "(both points). The exact Hessian at the mode is fine.",
        ]
    )


def sweep_table_block(pre):
    sweep = pre["omega_sweep"]
    rows = []
    for key in OMEGA_KEYS:
        cells = [key.split("=", 1)[1]]
        for dataset in SWEEP_DATASETS:
            entry = sweep[dataset][key]
            cells.append(" / ".join(str(entry[o]["failed"]) for o in OPTIMIZERS))
        rows.append(cells)
    return table(
        [
            "raw Ω_CL of the model",
            "shash data, identity model",
            "ordinary data, generated at Ω_CL = 0.09",
            "ordinary data, generated at Ω_CL = 3.26",
        ],
        ["---", "---", "---", "---"],
        rows,
    )


def sweep_summary_block(pre):
    sweep = pre["omega_sweep"]
    parts = []
    for dataset, label in zip(SWEEP_DATASETS, ["the shash data", "data generated at Ω_CL = 0.09", "data generated at Ω_CL = 3.26"]):
        dn = [sweep[dataset][k]["damped_newton"]["failed"] for k in OMEGA_KEYS]
        others = [sweep[dataset][k][o]["failed"] for k in OMEGA_KEYS for o in OPTIMIZERS[1:]]
        require(max(others) == 0, f"FisherScoring or TrustRegion fails on {dataset}")
        require(max(dn) - min(dn) <= 0.05 * max(dn) + 1, f"DampedNewton failures vary with Omega on {dataset}")
        parts.append(f"{span(dn, str)} on {label}")
    low = sweep["sweep_data_omega_0p09"]["omega_cl=0.05"]["damped_newton"]["failed"]
    return (
        "`DampedNewton` failures are flat in the model's Ω ("
        + "; ".join(parts)
        + "), and `FisherScoring` and `TrustRegion` fail none anywhere. What matters is how far the subjects' modes "
        "sit from the `eta = 0` cold start on high-precision data (proportional error 5.8%, additive 0.022): the "
        "data term dominates the prior at every Ω in the grid, so the prior scale barely moves the Hessian at "
        "`eta = 0`. The \"high-ω\" reading of the heavy_tail_inner census was a misattribution: the base point's "
        "large Ω was incidental; the heavy-tailed data were the cause. **Even ordinary data generated at "
        f"Ω_CL = 0.09 (SD 0.3) fail {low}/150 subjects at the smallest Ω in the grid.**"
    )


def census_table_block(pre):
    census = pre["census"]
    rows = []
    for key, label in CENSUS_ROWS:
        entry = census[key]
        dn = entry["damped_newton"]
        iterations = []
        for o in OPTIMIZERS:
            text = f"{entry[o]['mean_iterations_evaluated']:.1f}"
            if entry[o]["failed"]:
                text += f", **{entry[o]['failed']} failed**"
            iterations.append(text)
        rows.append(
            [
                label,
                str(dn["subjects"]),
                " / ".join(iterations),
                " / ".join(sig(entry[o]["seconds"]) for o in OPTIMIZERS),
            ]
        )
    return table(["point", "subjects", "iterations", "wall time, s (noisy)"], ["---", "---:", "---", "---"], rows)


def census_constraints_block(pre):
    census = pre["census"]
    checked = checked_in_census(pre)
    dn_failures = sum(v["damped_newton"]["failed"] for v in checked.values())
    require(dn_failures == 0, "a checked-in fixture point has a DampedNewton failure")
    lumped = census["iov_lumped_eta/truth"]["fisher_scoring"]
    lumped_fixture = census["fixtures/one_compartment_oral_iov_lumped"]["fisher_scoring"]
    message = next(iter(lumped["failure_messages"]))
    occasion = census["iov_lumped_eta/initial_occasion"]
    require(all("error" in occasion[o] for o in OPTIMIZERS), "occasion-block point evaluates")
    return "\n".join(
        [
            f"No checked-in fixture point has a `DampedNewton` failure ({dn_failures} over {len(checked)} points). "
            "The ratchet is still visible as **cost** on converging fits; mean iterations per subject "
            "(`DampedNewton` / `FisherScoring` / `TrustRegion`) are in the table above.",
            "",
            "Two constraints on the alternatives, both found here:",
            "- **`FisherScoring` was unsupported for `iov_lumped` models in this run.** All "
            f"{lumped['failed']} (`iov_lumped_eta`) and {lumped_fixture['failed']} (`one_compartment_oral_iov_lumped`) "
            f"subjects failed with `{message}…`. Issue #192 has since lifted that guard; see "
            "[`validation/iov_lumped_eta`](../iov_lumped_eta/README.md).",
            "- **Occasion-block models are out of scope of this census**: `evaluate_population` rejects them "
            "under every optimizer (`unsupported feature: evaluate_population_with_predicted_seed does not support "
            "occasion-level random effects`); they take a different path.",
        ]
    )


def variant_totals(pre, variant):
    v = pre["variants"]
    fix = fixture_points(pre)
    return {
        "failed": [v[p][variant]["failed"] for p in FAILING_POINTS],
        "iterations": [v[p][variant]["total_iterations"] for p in FAILING_POINTS],
        "fixture_iterations": sum(v[p][variant]["total_iterations"] for p in fix),
        "identical": sum(v[p][variant]["of_those_bitwise_identical_eta"] for p in fix),
        "converged": sum(v[p][variant]["production_converged_subjects"] for p in fix),
        "max_diff": max(v[p][variant]["of_those_max_abs_eta_difference"] for p in fix),
        "newly_failed": sum(v[p][variant]["of_those_newly_failed"] for p in v),
        "points": len(fix),
    }


def variants_table_block(pre):
    base = variant_totals(pre, "production_replica")
    rows = []
    for variant, label in VARIANTS:
        t = variant_totals(pre, variant)
        failed = " / ".join(str(x) for x in t["failed"])
        if t["newly_failed"]:
            failed += f" (+{t['newly_failed']} newly failed subject{'s' if t['newly_failed'] > 1 else ''})"
        if variant == "relax_on_good_rho":
            failed = f"**{failed}**"
        rows.append(
            [
                label,
                failed,
                " / ".join(str(x) for x in t["iterations"]),
                str(t["fixture_iterations"]),
                f"{t['identical']}/{t['converged']}",
                sci(t["max_diff"]),
            ]
        )
    intro = (
        "**(a) Fix `DampedNewton`.** Variants of the replica, on the three failing datasets and on all "
        f"{base['converged']} subject-fits at the {base['points']} checked-in non-IOV-lumped fixture points where "
        "production converges:\n\n"
    )
    return intro + table(
        [
            "variant",
            "failing points: failed (of 150 each)",
            "failing points: total iterations",
            f"checked-in fixtures: total iterations (production {base['fixture_iterations']})",
            "checked-in: bitwise-identical etas",
            "max abs eta difference",
        ],
        ["---", "---", "---", "---", "---", "---"],
        rows,
    )


def point_ratio(pre, points, a="production_replica", b="relax_on_good_rho"):
    v = pre["variants"]
    return [v[p][a]["total_iterations"] / v[p][b]["total_iterations"] for p in points]


def fold(values):
    return span(values, lambda x: f"{x:.1f}" if x < 10 else f"{x:.0f}") + "×"


def variants_summary_block(pre):
    base = variant_totals(pre, "production_replica")
    relax = variant_totals(pre, "relax_on_good_rho")
    local = variant_totals(pre, "local_floor")
    rho = variant_totals(pre, "rho_against_damped")
    damping = [variant_totals(pre, k) for k in ("relax_on_good_rho", "local_floor", "reset_damping_when_pd")]
    require(all(max(t["failed"]) == 0 for t in damping), "a damping variant leaves failures")
    require(all(t["newly_failed"] == 0 for t in damping), "a damping variant regresses a subject")
    v = pre["variants"]
    identical_points = [
        p
        for p in fixture_points(pre)
        if v[p]["relax_on_good_rho"]["of_those_bitwise_identical_eta"]
        == v[p]["relax_on_good_rho"]["production_converged_subjects"]
    ]
    falls = ", ".join(fold([r]) for r in point_ratio(pre, FAILING_POINTS))
    removed = [(b - r) / b for b, r in zip(base["failed"], rho["failed"])]
    local_gap = abs(sum(relax["iterations"]) - sum(local["iterations"])) / sum(local["iterations"])
    names = ", ".join(f"`{p}`" for p in identical_points)
    return (
        f"Failures on the three failing datasets go to zero and iterations fall {falls}. On converging "
        f"checked-in fits iterations fall {base['fixture_iterations']} → {relax['fixture_iterations']} "
        f"(tier5 {fold(point_ratio(pre, TIER5))}, `one_compartment_oral_iov_same` "
        f"{fold(point_ratio(pre, [IOV_SAME]))}, basic {fold(point_ratio(pre, BASIC))}). **No "
        "production-converged subject regresses** (0 newly failed for the three damping variants). "
        f"{names} are bitwise identical; the other {relax['converged'] - relax['identical']} of "
        f"{relax['converged']} subjects that had been through the ratchet take a different (shorter) path and end "
        f"within {sci(relax['max_diff'])} of the old eta (the convergence tolerance is a gradient norm of 1e-5). "
        "The one-line form, `relax_on_good_rho`, keeps the Levenberg-Marquardt semantics and differs from "
        f"`local_floor` by {pct(local_gap)} in total iterations on the failing points. The `rho`-against-damped "
        f"idea from P8 is not it: it removes {span(removed, pct)} of failures and costs {rho['newly_failed']} "
        "regression."
    )


def fallback_block(pre):
    base = variant_totals(pre, "production_replica")
    relax = variant_totals(pre, "relax_on_good_rho")
    lumped = pre["census"]["iov_lumped_eta/truth"]["fisher_scoring"]["failed"]
    require(lumped > 0, "FisherScoring supports iov_lumped in this run")
    return (
        "**(b) `retry_captured_subjects` falls back to `FisherScoring` / `TrustRegion`.** Not implemented (it "
        "needs a per-subject fallback hook in the engine; `retry_captured_subjects` today only re-evaluates "
        "captured subjects at the population level). It would fix the "
        f"{'/'.join(str(x) for x in base['failed'])} failures, but only after each failing subject has burned the "
        f"200-iteration cap: measured {base['iterations'][0]} iterations against {relax['iterations'][0]} for (a) "
        f"at the failing point ({fold([base['iterations'][0] / relax['iterations'][0]])}), it does nothing for the "
        f"slow converging cases above (tier5 {fold(point_ratio(pre, TIER5))}, iov_same "
        f"{fold(point_ratio(pre, [IOV_SAME]))}), and a `FisherScoring` fallback would have had to skip "
        "`iov_lumped` models in this run (§6.3; lifted by #192). A failed-flag fallback also cannot catch the "
        "silent wrong-mode collapse that the "
        "[heavy_tail_inner spike](../random_effect_transforms/heavy_tail_inner/README.md) describes."
    )


def fisher_default_block(pre):
    census = pre["census"]
    large = ["optimizer_scaling/tier3_1cmt_full_iiv/truth", "optimizer_scaling/tier4_2cmt_mammillary/truth", "optimizer_scaling/tier5_3cmt_mammillary/truth"]
    speed = [census[p]["damped_newton"]["seconds"] / census[p]["fisher_scoring"]["seconds"] for p in large]
    diffs = [
        v["fisher_scoring"]["vs_damped_newton"]["max_abs_eta_difference"]
        for v in checked_in_census(pre).values()
        if v["fisher_scoring"]["vs_damped_newton"]["subjects_converged_in_both"] > 0
    ]
    shash = census["shash_kurtosis_only_identity"]["fisher_scoring"]["failed"]
    sweep_fs = [pre["omega_sweep"][d][k]["fisher_scoring"]["failed"] for d in SWEEP_DATASETS for k in OMEGA_KEYS]
    require(shash == 0 and max(sweep_fs) == 0, "FisherScoring fails at a #190 point")
    tier5 = census["optimizer_scaling/tier5_3cmt_mammillary/truth"]["fisher_scoring"]["vs_damped_newton"]["max_abs_eta_difference"]
    return (
        "**(c) Default `eta_optimizer` becomes `FisherScoring`.** It converges all 150 at every point here and "
        f"was {fold(speed)} faster than `DampedNewton` (as it then was) on tiers 3–5 at the truth point, but: it "
        "was **unsupported for `iov_lumped` models** when measured (§6.3; lifted by #192); it is never bitwise "
        f"identical to `DampedNewton` (converged etas differ by {sci(min(diffs), 1)} to {sci(max(diffs), 1)} on "
        f"every fixture, e.g. {sci(tier5, 1)} at tier5), so every default-policy result in `validation/` would "
        "move; and it changes the algorithm behind every default fit. `TrustRegion` shows the same pattern (works "
        "on `iov_lumped`; fewest iterations; its failures at `nu ≥ 1` on the heavy-tailed data remain, see the "
        "[heavy_tail_inner spike](../random_effect_transforms/heavy_tail_inner/README.md))."
    )


def scorecard_block(pre):
    point = pre["trace"]["shash_kurtosis_only_identity"]
    failing = point["aggregate"]["failing"]
    passing = point["aggregate"]["passing"]
    exits = point["aggregate"]["failing_exit_reasons"]
    warm = pre["warm_start"]["shash_kurtosis_only_identity"]
    n_fail, n_pass = failing["subjects"], passing["subjects"]
    census = pre["census"]
    sweep = pre["omega_sweep"]
    checked = checked_in_census(pre)
    tier5_iter = [census[p]["damped_newton"]["mean_iterations_evaluated"] / census[p]["fisher_scoring"]["mean_iterations_evaluated"] for p in TIER5]
    iov_iter = census[IOV_SAME]["damped_newton"]["mean_iterations_evaluated"] / census[IOV_SAME]["fisher_scoring"]["mean_iterations_evaluated"]
    diffs = [
        v[o]["vs_damped_newton"]["max_abs_eta_difference"]
        for v in checked.values()
        for o in OPTIMIZERS[1:]
        if v[o]["vs_damped_newton"]["subjects_converged_in_both"] > 0
    ]
    bitwise = [
        (key, o)
        for key, v in checked.items()
        for o in OPTIMIZERS[1:]
        if v[o]["vs_damped_newton"]["etas_bitwise_identical"]
    ]
    require(
        all(checked[k][o]["failed"] == checked[k][o]["subjects"] for k, o in bitwise),
        "a bitwise-equal cell is not an all-failed cell",
    )
    base = variant_totals(pre, "production_replica")
    rho = variant_totals(pre, "rho_against_damped")
    removed = [(b - r) / b for b, r in zip(base["failed"], rho["failed"])]
    secs = {
        p: census[p]["damped_newton"]["seconds"] / census[p]["fisher_scoring"]["seconds"]
        for p in ("optimizer_scaling/tier4_2cmt_mammillary/truth", "optimizer_scaling/tier5_3cmt_mammillary/truth")
    }
    passing_indefinite_start = round(passing["share_with_indefinite_hessian_at_eta_zero"] * n_pass)
    at_326 = [sweep[d]["omega_cl=3.26"]["damped_newton"]["failed"] for d in SWEEP_DATASETS[1:]]
    at_005 = [sweep[d]["omega_cl=0.05"]["damped_newton"]["failed"] for d in SWEEP_DATASETS[1:]]
    require(min(at_326) >= 5, "P5's refutation criterion now fires")
    require(failing["median_of_median_radius"] >= 0.5, "P3's radius criterion no longer refutes it")
    lines = [
        f"- **P1 — held for the start, not for the path.** {round(failing['share_with_indefinite_hessian_at_eta_zero'] * n_fail)}/{n_fail} "
        f"failing subjects have an indefinite Hessian at `eta = 0` and {pct(failing['share_with_any_indefinite_hessian'])} "
        f"at some iterate, but only {pct(failing['mean_fraction_indefinite_iterates'])} of their iterates are indefinite; "
        f"passing subjects too ({pct(passing['share_with_any_indefinite_hessian'])} have an indefinite iterate, "
        f"{pct(passing['share_with_indefinite_hessian_at_eta_zero'])} at `eta = 0`). Indefiniteness at the start is "
        f"necessary for failure here, not sufficient: {passing_indefinite_start} of the {n_pass} converging subjects "
        "also start with an indefinite Hessian, and pass because their floor is smaller and the search escapes the "
        "ratchet.",
        f"- **P2 — held.** {exits['iteration_cap']}/{n_fail} iteration-cap exits.",
        f"- **P3 — refuted.** The radius is not small (median {sig(failing['median_of_median_radius'])}), `rho` is not "
        f"poor (`rho < 0.25` on {pct(failing['mean_fraction_rho_below_quarter'])} of iterations across all {n_fail} "
        f"failing subjects), `alpha < 1` on {pct(failing['mean_fraction_alpha_below_one'])}. The predicted `0 × 10` "
        "no-op was moot. The real mechanism is the opposite: an excellent model with a huge fixed damping that never "
        "decays.",
        f"- **P4 — held.** {warm['warm_converged_within_3_iterations']}/{warm['cold_failing_subjects']} warm starts "
        "converge in ≤ 3 iterations.",
        "- **P5 — refuted on its substance.** The prediction was that counts rise with Ω and are ≈ 0 for Ω ≤ 0.3; "
        "they are flat in Ω (§6.2) and high at every value. The stated refutation criterion (< 5/150 at Ω = 3.26 on "
        "both datasets) is not met, because it was written for the wrong failure shape: counts are "
        f"{' and '.join(str(x) for x in at_326)} there, and {' and '.join(str(x) for x in at_005)} at Ω = 0.05.",
        f"- **P6 — held for failures, and the ratchet costs iterations on fixtures anyway.** "
        f"{sum(v['damped_newton']['failed'] for v in checked.values())} failures on all checked-in fixtures; tier5 and "
        f"iov_same run {fold(tier5_iter)} and {fold([iov_iter])} the iterations of `FisherScoring`.",
        "- **P7 — held.** `FisherScoring` and `TrustRegion` etas are never bitwise equal to `DampedNewton`'s on the "
        f"fixtures (differences {sci(min(diffs), 1)}…{sci(max(diffs), 1)}"
        + (
            "; the bitwise-equal `iov_lumped` cells are `FisherScoring` reporting all subjects failed)."
            if bitwise
            else ")."
        ),
        f"- **P8 — the prediction failed.** `rho` against the damped model cut failures by {span(removed, pct)}, not "
        f"\"at least half\", and introduced {rho['newly_failed']} regression on the Ω = 3.26 data. Neither stated "
        "refutation criterion (removes essentially all / removes none) fired; the prediction was aimed at the wrong "
        "mechanism.",
        f"- **P9 — refuted, against `DampedNewton` as it then was.** `FisherScoring` is "
        f"{fold(list(secs.values()))} *faster* than `DampedNewton` on the larger tiers (tier4 "
        f"{fold([secs['optimizer_scaling/tier4_2cmt_mammillary/truth']])}, tier5 "
        f"{fold([secs['optimizer_scaling/tier5_3cmt_mammillary/truth']])}), not slower.",
    ]
    return "\n".join(lines)


def recommendation_block(pre):
    relax = variant_totals(pre, "relax_on_good_rho")
    return (
        "The spike recommended **(a) with `relax_on_good_rho`**: in `damped_newton_eta_search`, shrink the damping "
        "by 10× on every `rho > 0.75` step, and keep the radius doubling gated on the step using the radius. It "
        "removes all three failure populations, cuts iterations on converging fits, needs no new configuration, "
        "keeps `DampedNewton` as the default and supports `iov_lumped`, and is bitwise identical wherever the "
        f"ratchet never engaged. It changes converged etas by up to {sci(relax['max_diff'])} on the "
        f"{relax['converged'] - relax['identical']} of {relax['converged']} checked-in subject-fits that had been "
        "through the ratchet, so `just validation` reports that contain those fits move at that level."
    )


def post_fix_block(pre, post):
    trace = post["trace"]
    mismatches = sum(t["fixed_replica_production_mismatches"] for t in trace.values())
    subjects = [t["subjects"] for t in trace.values()]
    # The replica is the spike's copy of the fix as designed. Production has moved since (whitened mode
    # searches, issue #280), so the cross-check is reported, not required: it ties the replica to the
    # shipped code only while the two agree.
    now = post["census"]["shash_kurtosis_only_identity"]["damped_newton"]
    was = pre["census"]["shash_kurtosis_only_identity"]["damped_newton"]
    sweep_failed = [post["omega_sweep"][d][k]["damped_newton"]["failed"] for d in SWEEP_DATASETS for k in OMEGA_KEYS]
    sweep_iters = [post["omega_sweep"][d][k]["damped_newton"]["mean_iterations_evaluated"] for d in SWEEP_DATASETS for k in OMEGA_KEYS]
    was_failed = [pre["omega_sweep"][d][k]["damped_newton"]["failed"] for d in SWEEP_DATASETS for k in OMEGA_KEYS]
    require(max(sweep_failed) == 0, "post-fix sweep has failures")
    checked_post = checked_in_census(post)
    post_failures = sum(v["damped_newton"]["failed"] for v in checked_post.values())
    require(post_failures == 0, "post-fix checked-in fixtures fail")
    tier5_now = [post["census"][p]["damped_newton"]["mean_iterations_evaluated"] for p in TIER5]
    tier5_was = [pre["census"][p]["damped_newton"]["mean_iterations_evaluated"] for p in TIER5]
    unchanged = [
        (key, o)
        for key in post["census"]
        for o in OPTIMIZERS[1:]
        if "error" not in post["census"][key][o]
    ]
    same = [
        (key, o)
        for key, o in unchanged
        if key in pre["census"] and post["census"][key][o].get("objective_bits") == pre["census"][key][o].get("objective_bits")
    ]
    one = lambda x: f"{x:.1f}"  # noqa: E731
    return "\n".join(
        [
            (
                f"- The fixed replica (`relax_on_good_rho`) agrees with post-fix production on every subject: {mismatches} "
                f"mismatches in converged flag or iteration count over {span(subjects, str)} subjects at each of the "
                f"{len(subjects)} points, the cross-check that ties §6.4's variant numbers to the shipped code."
                if mismatches == 0
                else f"- The fixed replica (`relax_on_good_rho`) no longer agrees with production: {mismatches} "
                f"mismatches in converged flag or iteration count over {span(subjects, str)} subjects at each of the "
                f"{len(subjects)} points. `DampedNewton` has changed since the fix (the whitened mode searches, issue "
                "#280), so the replica is the record of the fix as designed and §6.4's variant numbers are its, not "
                "the shipped code's."
            ),
            f"- The failing point: **{now['failed']}** failed subjects under `DampedNewton` (was {was['failed']}), mean "
            f"{one(now['mean_iterations_evaluated'])} iterations (was {one(was['mean_iterations_evaluated'])}), against "
            f"`TrustRegion`'s {one(post['census']['shash_kurtosis_only_identity']['trust_region']['mean_iterations_evaluated'])}. "
            f"The Ω sweep: {max(sweep_failed)} failures at every Ω on all three datasets (was {span(was_failed, str)}), "
            f"{span(sweep_iters, one)} mean iterations.",
            f"- Checked-in fixtures: still {post_failures} failures; tier5 mean iterations {span(tier5_now, one)} at the "
            f"initial and truth points (was {span(tier5_was, one)}), `basic/simple` and `one_compartment_oral_iov_same` "
            f"correspondingly lower. `FisherScoring` and `TrustRegion` objectives are bitwise unchanged at "
            f"{len(same)} of their {len(unchanged)} census cells.",
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "damped_newton_high_omega_spike"
    pre = json.loads((layer / "reports" / "spike_52a0b20b.json").read_text())
    post = json.loads((layer / "reports" / "spike_post_fix.json").read_text())
    render(
        layer / "README.md",
        {
            "method-check": method_check_block(pre),
            "mechanism": mechanism_block(pre),
            "omega-sweep": sweep_table_block(pre),
            "omega-sweep-summary": sweep_summary_block(pre),
            "census": census_table_block(pre),
            "census-constraints": census_constraints_block(pre),
            "variants": variants_table_block(pre),
            "variants-summary": variants_summary_block(pre),
            "fallback": fallback_block(pre),
            "fisher-default": fisher_default_block(pre),
            "scorecard": scorecard_block(pre),
            "recommendation": recommendation_block(pre),
            "post-fix": post_fix_block(pre, post),
        },
        args.check,
        "python3 validation/scripts/render_damped_newton_high_omega_spike.py",
    )


if __name__ == "__main__":
    main()
