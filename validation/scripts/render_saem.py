#!/usr/bin/env python3
"""Render `validation/saem/README.md`'s tables from its report (issue #54), and fail when a bound
the page states no longer holds. `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_saem.py [ROOT] [--check]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

# The bounds the page states.
SAMPLER_MEAN_Z = 5.0          # a chain mean within this many of its own standard errors
SAMPLER_COVARIANCE = 0.1      # a covariance entry within this of the exact, scaled
SAMPLER_R_HAT = 1.05
SAEM_EXACT = 0.03             # the stage's estimate from the exact one, full retention
SAEM_NONLINEAR_RMS = 0.35     # the stage's estimate from the AGQ fit, rms over coordinates, in standard errors
IMPORTANCE_EXACT = 1e-8       # the estimate from the exact value with the exact posterior as proposal, nats
IMPORTANCE_Z = 4.0            # an importance-sampling objective within this many of its own standard errors
LOUIS_ENTRY_Z = 10.0          # a Louis entry within this many of its own standard errors (a t with 3 df)
LOUIS_SCALED = 0.15           # and within this of the exact, scaled
LOUIS_NONLINEAR_SCALED = 0.1  # the Louis matrix from the AGQ Hessian on the informative fixture, scaled
LOUIS_SKEWED_Z = 4.0          # a Louis diagonal entry from the AGQ Hessian's on the skewed fixture, in standard errors
LOUIS_WITHIN_THREE = 0.85     # the share of entries within three standard errors, over seeds (0.94 expected)


RECORDS_SHARE = (0.2, 0.4)    # the censored fixture's share of records below the limit
RECORDS_RMS = 0.35            # a draw-based stage's estimate from the exact one, rms, in exact standard errors
RECORDS_CONTROL_RMS = 0.35    # the control that leaves the censored records out is at least this far
RECORDS_IMPORTANCE_Z = 4.0    # the importance-sampling objective from the exact, in its own standard errors
RECORDS_LOUIS_SCALED = 0.05   # every Louis entry from the exact observed information, scaled
RECORDS_LOUIS_Z = 6.0         # every Louis diagonal entry, in its own standard errors (a t with 7 df)


def fail(message):
    raise SystemExit(f"validation/saem: {message}")


def records_blocks(report, threads_table):
    """Section 7 (issue #355): the draw-based stages, the importance-sampling evaluation and the
    Louis information on left-censored and count records, against the exact marginal likelihood."""
    recovery, coordinates, importance_rows, louis_blocks, threads = [], [], [], [], []
    for family in report["families"]:
        key = family["family"]
        share = family["censored_share"]
        if key == "censored" and not RECORDS_SHARE[0] <= share <= RECORDS_SHARE[1]:
            fail(f"records: {share:.2f} of the censored fixture's records are censored")
        rows = []
        for fit in family["fits"]:
            control = "control" in fit["method"]
            draw_based = fit["method"] in ("SAEM", "importance-sampling EM")
            if draw_based and fit["distance_rms"] > RECORDS_RMS:
                fail(f"records, {key}, {fit['method']} seed {fit.get('seed')}: {fit['distance_rms']:.3f} "
                     "standard errors from the exact estimate")
            if draw_based and fit.get("failed_subjects", 0):
                fail(f"records, {key}, {fit['method']}: a failed subject")
            if control and fit["distance_rms"] < RECORDS_CONTROL_RMS:
                fail(f"records, {key}: the control is no further from the exact estimate than the bound")
            if fit["method"] == "importance-sampling EM":
                # `stationary` is the stage's only converged stop, and it needs an iterate with no
                # failed draw; a run whose late iterates kept failing draws spends its draw budget.
                if fit["stop"] != "stationary" and not (fit["stop"] == "draw_budget" and fit["failed_draws"] > 0):
                    fail(f"records, {key}, importance-sampling EM seed {fit['seed']}: stopped at {fit['stop']}")
                first = fit.get("first_failed_draw")
                if first is not None and "non-positive value" not in first:
                    fail(f"records, {key}, importance-sampling EM seed {fit['seed']}: a failed draw that is not "
                         f"the rate's underflow: {first}")
            failed = fit.get("failed_proposals")
            if failed is not None:
                failed = f"{failed} of {fit['proposals']} proposals"
            elif "failed_draws" in fit:
                failed = f"{fit['failed_draws']} of {fit['draws_evaluated']} draws"
            rows.append([
                fit["method"], "-" if fit.get("seed") is None else str(fit["seed"]), f"`{fit['stop']}`",
                f"{fit['distance_rms']:.3f}",
                f"{fit['worst_in_standard_errors']:+.3f} (`{fit['worst_coordinate']}`)",
                f"{fit['exact_nll_above_optimum']:.4f}",
                "-" if failed is None else failed,
            ])
        # What the page's prose states about these fits.
        laplace_fit = next(fit for fit in family["fits"] if fit["method"].startswith("Laplace"))
        saem_fits = [fit for fit in family["fits"] if fit["method"] == "SAEM"]
        if key == "censored":
            control_fit = next(fit for fit in family["fits"] if "control" in fit["method"])
            if laplace_fit["distance_rms"] > 0.01:
                fail("records: the censored fixture's Laplace fit is not within a hundredth of a standard error")
            if control_fit["worst_coordinate"] != "log_V":
                fail("records: the control is not furthest off in the volume")
        if key == "poisson":
            omega = family["parameters"].index("omega_log_cholesky_0_0")
            if any(abs(fit["in_standard_errors"][omega]) >= abs(laplace_fit["in_standard_errors"][omega])
                   for fit in saem_fits):
                fail("records: a SAEM run's variance is further from the exact estimate than the Laplace fit's")
            if any(row["laplace_minus_exact"] <= 0.5 for row in family["importance"]):
                fail("records: the Laplace value on the counts is not more than half a nat above the exact")
            if not all(fit["first_failed_proposal"] is None
                       or "non-positive value" in fit["first_failed_proposal"] for fit in saem_fits):
                fail("records: a failed proposal on the counts is not the rate's underflow")
        importance_em_fits = [fit for fit in family["fits"] if fit["method"] == "importance-sampling EM"]
        if len(importance_em_fits) != 3:
            fail(f"records, {key}: {len(importance_em_fits)} importance-sampling EM runs, not three")
        title = (f"**{family['label']}** ({family['subjects']} subjects, {family['records']} records"
                 + (f", {100 * share:.0f}% of them below the limit" if share > 0 else "")
                 + f"; exact negative log-likelihood at its optimum {family['reference']['objective']:.4f}).")
        recovery.append(
            title + "\n\n"
            + table(["fit", "seed", "stop", "distance from the exact estimate (rms, SE)", "worst coordinate (SE)",
                     "exact negative log-likelihood above its optimum (nats)", "failed proposals or draws"],
                    ["---", "---:", "---", "---:", "---:", "---:", "---:"], rows))
        reference = family["reference"]
        laplace = next(fit for fit in family["fits"] if fit["method"].startswith("Laplace"))
        saem = [fit for fit in family["fits"] if fit["method"] == "SAEM"]
        coordinate_rows = []
        for k, name in enumerate(family["parameters"]):
            coordinate_rows.append(
                [f"`{name}`", f"{family['truth'][k]:.4f}", f"{reference['chart'][k]:.4f}",
                 f"{reference['standard_errors'][k]:.4f}", f"{laplace['in_standard_errors'][k]:+.3f}"]
                + [f"{fit['in_standard_errors'][k]:+.3f}" for fit in saem])
        coordinates.append(
            f"**{family['label']}**\n\n"
            + table(["coordinate", "truth", "exact estimate", "exact standard error", "Laplace (SE)"]
                    + [f"SAEM seed {fit['seed']} (SE)" for fit in saem],
                    ["---", "---:", "---:", "---:", "---:"] + ["---:"] * len(saem), coordinate_rows))
        for row in family["importance"]:
            if abs(row["in_standard_errors"]) > RECORDS_IMPORTANCE_Z:
                fail(f"records, {key}, importance sampling seed {row['seed']}: {row['in_standard_errors']:.1f} "
                     "standard errors from the exact")
            if row["qualified"] != (row["failed_draws"] == 0):
                fail(f"records, {key}: a qualification that is not the failed-draw rule here")
            importance_rows.append([
                key, str(row["seed"]), f"{row['minus_exact']:+.4f} ± {row['standard_error']:.4f}",
                f"{row['in_standard_errors']:+.2f}", f"{row['laplace_minus_exact']:+.4f}",
                f"{row['smallest_effective_sample_size']:.0f}", f"{row['failed_draws']} of "
                f"{row['draws'] * family['subjects']}", "yes" if row["qualified"] else "no",
            ])
        louis = family["louis"]
        if louis["worst_scaled"] > RECORDS_LOUIS_SCALED:
            fail(f"records, {key}: a Louis entry {louis['worst_scaled']:.3f} from the exact, scaled")
        diagonal = []
        for row in louis["diagonal"]:
            if abs(row["in_standard_errors"]) > RECORDS_LOUIS_Z:
                fail(f"records, {key}: Louis {row['parameter']} is {row['in_standard_errors']:.1f} standard errors out")
            diagonal.append([f"`{row['parameter']}`", f"{row['exact']:.3f}",
                             f"{row['louis']:.3f} ± {row['standard_error']:.3f}",
                             f"{row['in_standard_errors']:+.2f}"])
        request = louis["request"]
        louis_blocks.append(
            f"**{family['label']}** ({request['chains']} chains of {request['draws']} draws per subject; worst split "
            f"R-hat {louis['worst_split_r_hat']:.3f}; {louis['failed_proposals']} failed proposals; the matrix is "
            f"`{louis['factorization_status']}`). Largest entry difference from the exact, scaled by "
            f"`sqrt(I_aa I_bb)`: {louis['worst_scaled']:.4f}; largest in its own standard errors: "
            f"{louis['worst_in_standard_errors']:.2f}.\n\n"
            + table(["coordinate", "exact observed information", "Louis ± standard error", "difference (SE)"],
                    ["---", "---:", "---:", "---:"], diagonal))
        threads.append(f"**{family['label']}**, a SAEM stage of 6 + 6 iterations:\n\n"
                       + threads_table(family["thread_invariance"]))
    return {
        "records_recovery": "\n\n".join(recovery),
        "records_coordinates": "\n\n".join(coordinates),
        "records_importance": table(
            ["fixture", "seed", "importance sampling minus exact ± SE (nats)", "in standard errors",
             "Laplace minus exact (nats)", "smallest effective sample size", "failed draws", "qualified"],
            ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---"], importance_rows),
        "records_louis": "\n\n".join(louis_blocks),
        "records_threads": "\n\n".join(threads),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "saem"
    report = json.loads((layer / "reports" / "evidence.json").read_text())

    sampler = report["sampler"]
    rows = []
    for subject in sampler["subjects"]:
        if (subject["worst_mean_error_in_standard_errors"] > SAMPLER_MEAN_Z
                or subject["worst_covariance_error_scaled"] > SAMPLER_COVARIANCE
                or subject["worst_split_r_hat"] > SAMPLER_R_HAT):
            fail(f"sampler: subject {subject['subject']} is outside its bound")
        rates = " / ".join(f"{kernel['rate']:.2f}" for kernel in subject["acceptance"])
        rows.append([
            f"`{subject['subject']}`", f"{subject['worst_mean_error_in_standard_errors']:.2f}",
            f"{subject['worst_covariance_error_scaled']:.3f}", f"{subject['worst_split_r_hat']:.3f}",
            f"{subject['smallest_effective_sample_size']:.0f}", rates,
        ])
    sampler_table = table(
        ["subject", "mean error (standard errors)", "covariance error (scaled)", "split R-hat",
         "effective sample size", "acceptance: prior / walk / coordinate"],
        ["---", "---:", "---:", "---:", "---:", "---"], rows)

    lg = report["saem_linear_gaussian"]

    def saem_row(case):
        decrement = case["newton_decrement"]
        return [case["case"], f"`{case['stop']}`", f"{case['worst_difference_from_exact_estimate']:.4f}",
                "-" if decrement is None else f"{decrement:.1e}"]

    for case in lg["seeds"]:
        if case["worst_difference_from_exact_estimate"] > SAEM_EXACT:
            fail(f"SAEM, {case['case']}: {case['worst_difference_from_exact_estimate']} from the exact estimate")
    headers = ["case", "stop", "largest difference from the exact estimate", "Newton decrement of the averaged score"]
    seeds_table = table(headers, ["---", "---", "---:", "---:"], [saem_row(c) for c in lg["seeds"]])
    variants_table = table(headers, ["---", "---", "---:", "---:"], [saem_row(c) for c in lg["variants"]])

    def threads_table(rows):
        if not all(row["identical_to_one_thread"] for row in rows):
            fail("a result differs between thread counts")
        return table(["threads", "identical to one thread, byte for byte"], ["---:", "---"],
                     [[str(row["threads"]), "yes"] for row in rows])

    nonlinear_tables = []
    for case in report["saem_nonlinear"]:
        rows = []
        for run in case["runs"]:
            if run["rms_from_agq_in_standard_errors"] > SAEM_NONLINEAR_RMS:
                fail(f"SAEM, {case['case']}, seed {run['seed']}, exponent {run['step_exponent']}: "
                     f"{run['rms_from_agq_in_standard_errors']:.2f} standard errors (rms) from the AGQ fit")
            decrement = run["newton_decrement"]
            rows.append([
                str(run["seed"]), f"{run['step_exponent']:g}", f"`{run['stop']}`",
                f"{run['rms_from_agq_in_standard_errors']:.3f}", f"{run['worst_from_agq_in_standard_errors']:.3f}",
                f"{run['laplace_objective_above_laplace_fit']:+.3f}",
                "-" if decrement is None else f"{decrement:.3f}",
                " / ".join(f"{rate:.2f}" for rate in run["acceptance"]),
            ])
        schedule = case["schedule"]
        text = (
            f"**{case['case']}** ({case['subjects']} subjects; {schedule['burn_in_iterations']} burn-in and "
            f"{schedule['accumulation_iterations']} averaging iterations, {schedule['chains']} chains per subject).\n\n"
            + table(["seed", "step exponent", "stop", "distance from the AGQ fit (rms, SE)", "worst coordinate (SE)",
                     "Laplace value above the Laplace fit (nats)", "Newton decrement", "acceptance: prior / walk / coordinate"],
                    ["---:", "---:", "---", "---:", "---:", "---:", "---:", "---"], rows))
        shown = case["shown"]
        rows = []
        for parameter in shown["parameters"]:
            rows.append([
                f"`{parameter['parameter']}`", f"{parameter['laplace']:.4f}", f"{parameter['agq']:.4f}",
                f"{parameter['saem']:.4f}", f"{parameter['laplace_standard_error']:.4f}",
                f"{parameter['agq_minus_laplace_in_standard_errors']:+.3f}",
                f"{parameter['saem_minus_agq_in_standard_errors']:+.3f}",
            ])
        pipeline = case["pipeline"]
        text += (
            f"\n\nCoordinate by coordinate, for seed {shown['seed']} at step exponent {shown['step_exponent']:g}:\n\n"
            + table(["coordinate", "Laplace fit", "AGQ fit (7 nodes)", "SAEM", "Laplace standard error",
                     "AGQ minus Laplace (SE)", "SAEM minus AGQ (SE)"],
                    ["---", "---:", "---:", "---:", "---:", "---:", "---:"], rows)
            + f"\n\nA Laplace stage started from that SAEM stage's model and latent seed converges in "
              f"{pipeline['laplace_after_saem']['iterations']} iterations to an objective "
              f"{abs(pipeline['laplace_after_saem']['objective'] - pipeline['direct_laplace']['objective']):.1e} "
              f"nats from the direct fit's ({pipeline['direct_laplace']['iterations']} iterations from the same start).")
        nonlinear_tables.append(text)

    # The on-demand schedule study.
    study = json.loads((layer / "reports" / "schedules.json").read_text())["study"]
    rows = []
    for cell in study["cells"]:
        runs = cell["runs"]
        distances = [run["rms_from_agq_in_standard_errors"] for run in runs]
        excess = [run["laplace_objective_above_laplace_fit"] for run in runs]
        stationary = sum(run["stop"] == "stationary" for run in runs)
        worst = max(runs, key=lambda run: run["rms_from_agq_in_standard_errors"])
        rows.append([
            str(cell["chains"]), f"{cell['burn_in_iterations']} + {cell['accumulation_iterations']}",
            f"{cell['step_exponent']:g}", f"{sum(distances) / len(distances):.3f}",
            f"{max(distances):.3f} (seed {worst['seed']})", f"{sum(excess) / len(excess):+.3f}",
            f"{stationary} of {len(runs)}",
        ])
    schedules_table = (
        f"{study['case']}; {len(study['seeds'])} seeds per row.\n\n"
        + table(["chains", "burn-in + averaging", "step exponent", "distance from the AGQ fit (mean rms, SE)",
                 "worst seed (rms, SE)", "Laplace value above the Laplace fit (mean, nats)", "`stationary`"],
                ["---:", "---:", "---:", "---:", "---:", "---:", "---:"], rows))
    wander_rows = []
    names = [row["parameter"] for row in study["burn_in_wander"][0]["coordinates"]]
    for index, name in enumerate(names):
        cells = [f"`{name}`"]
        for wander in study["burn_in_wander"]:
            row = wander["coordinates"][index]
            cells += [f"{row['time_spread_in_standard_errors']:.2f}", f"{row['lag_one_autocorrelation']:.2f}"]
        wander_rows.append(cells)
    headers = ["coordinate"]
    for wander in study["burn_in_wander"]:
        headers += [f"spread (SE), {wander['chains']} chains", f"lag-1 autocorrelation, {wander['chains']} chains"]
    wander_table = table(headers, ["---"] + ["---:"] * (len(headers) - 1), wander_rows)

    # The on-demand comparison with nlmixr2's SAEM.
    external = json.loads((layer / "reports" / "nlmixr2.json").read_text())
    names = external["parameters"]
    rows = [["MANTRA `LaplaceContinuous` (`rtr`)"] + [f"{v:.4f}" for v in external["mantra"]["laplace"]]
            + [f"{external['mantra']['laplace_rms_from_agq_in_standard_errors']:.3f}"],
            ["MANTRA adaptive Gauss-Hermite, 7 nodes (`rtr`)"] + [f"{v:.4f}" for v in external["mantra"]["agq_7"]] + ["0"],
            [f"MANTRA SAEM (default schedule, seed {external['mantra']['saem_rules']['seed']})"]
            + [f"{v:.4f}" for v in external["mantra"]["saem"]]
            + [f"{external['mantra']['saem_rms_from_agq_in_standard_errors']:.3f}"]]
    for fit in external["nlmixr2"]["fits"]:
        rows.append([f"nlmixr2 SAEM, seed {fit['seed']}"] + [f"{v:.4f}" for v in fit["chart"]]
                    + [f"{fit['rms_from_agq_in_standard_errors']:.3f}"])
    rows.append(["Laplace standard error"] + [f"{v:.4f}" for v in external["laplace_standard_errors"]] + ["-"])
    versions = external["versions"]
    # What each side ran with: nothing is matched but the model, the data and the start.
    ours = external["mantra"]["saem_rules"]
    theirs = external["nlmixr2"]["settings_in_force"]
    seeds = [fit["seed"] for fit in external["nlmixr2"]["fits"]]
    settings_rows = [
        ["chains per subject", str(ours["chains"]), f"{theirs['chains']} (`nmc`)"],
        ["transitions per sweep of the three kernels",
         f"{ours['prior_independence_proposals']} / {ours['random_walk_proposals']} / "
         f"{ours['coordinate_walk_passes']} (prior independence / random walk / coordinate walk)",
         " / ".join(str(n) for n in theirs["kernel_transitions"])
         + " (`nu`; its documentation multiplies these by 20 in the first iterations)"],
        ["burn-in + averaging iterations",
         f"{ours['burn_in_iterations']} + {ours['accumulation_iterations']}",
         " + ".join(str(n) for n in theirs["iterations"])],
        ["averaging step size", f"`k^-{ours['step_exponent']}`",
         "nlmixr2's own (`saemControl` declares no step exponent)"],
        ["random-walk scale adaptation",
         f"toward an acceptance of {ours['acceptance_target']}, first {ours['adaptation_iterations']} iterations",
         "nlmixr2's own"],
        ["`KM`, the parameter without a random effect", "the shared M-step's surrogate",
         f"`nonMuTheta = \"{theirs['non_mu_theta']}\"`"],
        ["seeds", str(ours["seed"]), ", ".join(str(s) for s in seeds)],
    ]
    nlmixr2_table = (
        f"{external['case']}. nlmixr2 {versions['nlmixr2']} (nlmixr2est {versions['nlmixr2est']}, rxode2 "
        f"{versions['rxode2']}, R {versions['R']}), `saemControl(nBurn = {external['nlmixr2']['burn_in_iterations']}, "
        f"nEm = {external['nlmixr2']['em_iterations']})` and its defaults otherwise.\n\n"
        + table(["setting", "MANTRA SAEM (its defaults)", "nlmixr2 SAEM (its defaults, read back)"],
                ["---", "---", "---"], settings_rows)
        + "\n\n"
        + table(["fit"] + [f"`{name}`" for name in names] + ["distance from the AGQ fit (rms, SE)"],
                ["---"] + ["---:"] * (len(names) + 1), rows))

    louis = report["louis"]["linear_gaussian"]
    rows = []
    for seed in louis["seeds"]:
        if (seed["worst_entry_error_in_standard_errors"] > LOUIS_ENTRY_Z
                or seed["worst_scaled_difference"] > LOUIS_SCALED
                or seed["factorization_status"] != "positive_definite"):
            fail(f"Louis, seed {seed['seed']}: outside its bound")
        rows.append([
            str(seed["seed"]), f"{seed['worst_scaled_difference']:.3f}",
            f"{seed['worst_entry_error_in_standard_errors']:.2f}",
            f"{seed['worst_score_error_in_standard_errors']:.2f}", f"{seed['worst_split_r_hat']:.3f}",
            f"{seed['smallest_effective_sample_size']:.0f}",
            f"{seed['failed_proposals']} of {seed['proposals']}",
        ])
    calibration = louis["calibration"]
    share = calibration["within_three_standard_errors"] / calibration["entries"]
    if share < LOUIS_WITHIN_THREE:
        fail(f"Louis: only {share:.2f} of entries are within three standard errors")
    louis_table = table(
        ["seed", "largest difference from the exact (scaled)", "largest entry error (standard errors)",
         "largest score error (standard errors)", "worst split R-hat", "smallest effective sample size",
         "failed proposals"],
        ["---:", "---:", "---:", "---:", "---:", "---:", "---:"], rows)
    louis_table += (
        f"\n\nOver the {len(louis['seeds'])} seeds, {calibration['within_two_standard_errors']} of "
        f"{calibration['entries']} entries are within two of their own standard errors and "
        f"{calibration['within_three_standard_errors']} within three.")

    rows = []
    for centred, plain in zip(louis["with_centering"], louis["without_centering"]):
        rows.append([
            f"`{centred['parameter']}`", f"{centred['exact']:.2f}",
            f"{centred['expected_complete_information']:.2f}", f"{centred['information']:.2f} ± {centred['standard_error']:.2f}",
            f"{plain['expected_complete_information']:.2f}", f"{plain['information']:.2f} ± {plain['standard_error']:.2f}",
        ])
    centering_table = table(
        ["coordinate", "exact information", "first term, individual parameter held",
         "Louis ± standard error", "first term, random effect held", "Louis ± standard error"],
        ["---", "---:", "---:", "---:", "---:", "---:"], rows)
    centering_table = f"Centred coordinates: {', '.join(f'`{c}`' for c in louis['centered'])}.\n\n" + centering_table

    # The importance-sampling evaluation.
    importance = report["importance"]
    lg_importance = importance["linear_gaussian"]
    exact_proposal = lg_importance["exact_posterior_as_proposal"]
    if abs(exact_proposal["objective_minus_exact"]) > IMPORTANCE_EXACT:
        fail(f"importance sampling: {exact_proposal['objective_minus_exact']:.1e} from the exact value with the "
             f"exact posterior as proposal")
    rows = [["normal at the exact posterior", str(exact_proposal["draws"]), "-",
             f"{exact_proposal['objective_minus_exact']:.1e}", "0", f"{exact_proposal['smallest_effective_sample_size']:.1f}"]]
    student = lg_importance["student_t"]
    for seed in student["seeds"]:
        if abs(seed["objective_minus_exact"]) > IMPORTANCE_Z * seed["standard_error"] or not seed["qualified"]:
            fail(f"importance sampling, seed {seed['seed']}: outside its bound")
        rows.append([f"Student's t, {student['degrees_of_freedom']:g} degrees of freedom", str(student["draws"]),
                     str(seed["seed"]), f"{seed['objective_minus_exact']:+.4f}", f"{seed['standard_error']:.4f}",
                     f"{seed['smallest_effective_sample_size']:.0f}"])
    importance_exact_table = table(
        ["proposal", "draws per subject", "seed", "objective minus exact (nats)", "standard error",
         "smallest effective sample size"],
        ["---", "---:", "---:", "---:", "---:", "---:"], rows)
    rows = []
    for case in importance["nonlinear"]:
        if abs(case["importance_minus_agq"]) > IMPORTANCE_Z * case["standard_error"] or not case["qualified"]:
            fail(f"importance sampling, {case['case']}: outside its bound")
        worst = max(case["by_subject"], key=lambda row: abs(row["laplace_minus_agq"]))
        rows.append([case["case"], str(case["subjects"]), f"{case['agq_15_objective']:.4f}",
                     f"{case['importance_minus_agq']:+.4f} ± {case['standard_error']:.4f}",
                     f"{case['laplace_minus_agq']:+.4f}",
                     f"{worst['laplace_minus_agq']:+.4f} ({worst['subject']})",
                     f"{case['smallest_effective_sample_size']:.0f}", str(case["failed_draws"])])
    importance_nonlinear_table = table(
        ["fixture", "subjects", "AGQ (15 nodes) objective", "importance sampling minus AGQ ± standard error",
         "Laplace minus AGQ", "largest Laplace subject term minus AGQ", "smallest effective sample size",
         "failed draws"],
        ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"], rows)
    pair = importance["saem_then_importance"]
    if abs(pair["importance_objective"] - pair["agq_15_objective_at_saem_estimates"]) > IMPORTANCE_Z * pair["standard_error"]:
        fail("SAEM then importance sampling: the evaluation is outside its bound of the quadrature value")
    pipeline_table = (
        f"{pair['case']}; SAEM stop `{pair['saem_stop']}`; the pipeline's authoritative stage: "
        f"{'none' if pair['authoritative_stage'] is None else pair['authoritative_stage']}.\n\n"
        + table(["objective at the SAEM stage's estimates", "value (nats)"], ["---", "---:"], [
            ["`ImportanceSamplingContinuous` (the pipeline's second stage)",
             f"{pair['importance_objective']:.4f} ± {pair['standard_error']:.4f}"],
            ["adaptive Gauss-Hermite, 15 nodes", f"{pair['agq_15_objective_at_saem_estimates']:.4f}"],
            ["`LaplaceContinuous` (the SAEM stage's own one evaluation)",
             f"{pair['laplace_objective_at_saem_estimates']:.4f}"],
            ["adaptive Gauss-Hermite, 15 nodes, at its own optimum (an `rtr` fit)",
             f"{pair['agq_15_objective_at_its_own_optimum']:.4f}"],
        ]))

    blocks = []
    informative, skewed = report["louis"]["nonlinear"]
    if informative["louis_against_agq_scaled"] > LOUIS_NONLINEAR_SCALED:
        fail(f"Louis, {informative['case']}: {informative['louis_against_agq_scaled']:.3f} from the AGQ Hessian (scaled)")
    if skewed["laplace_against_agq_scaled"] <= skewed["louis_against_agq_scaled"]:
        fail(f"Louis, {skewed['case']}: the Laplace Hessian is no further from the AGQ Hessian than the Louis matrix")
    for row in skewed["diagonal"]:
        if row["parameter"] not in skewed["uninformed"] and abs(row["louis_minus_agq_in_standard_errors"]) > LOUIS_SKEWED_Z:
            fail(f"Louis, {skewed['case']}: {row['parameter']} is "
                 f"{row['louis_minus_agq_in_standard_errors']:.1f} standard errors from the AGQ Hessian")
    for case in report["louis"]["nonlinear"]:
        rows = []
        for row in case["diagonal"]:
            if row["parameter"] in case["uninformed"]:
                continue
            rows.append([
                f"`{row['parameter']}`", f"{row['laplace']:.3f}", f"{row['agq_15']:.3f}",
                f"{row['louis']:.3f} ± {row['louis_standard_error']:.3f}",
                f"{row['laplace_minus_agq_in_standard_errors']:+.1f}",
                f"{row['louis_minus_agq_in_standard_errors']:+.1f}",
            ])
        errors = case["standard_errors"]

        def cells(values):
            return ["-"] * len(errors["parameters"]) if values is None else [f"{v:.4f}" for v in values]
        blocks.append(
            f"**{case['case']}** ({case['subjects']} subjects, {case['request']['chains']} chains of "
            f"{case['request']['draws']} draws; worst split R-hat {case['worst_split_r_hat']:.3f}, smallest effective "
            f"sample size {case['smallest_effective_sample_size']:.0f}, {case['failed_proposals']} failed proposals; the "
            f"Louis matrix is `{case['louis_factorization_status']}`"
            + (f"; the model does not read {', '.join(f'`{name}`' for name in case['uninformed'])}, whose information is "
               f"zero in all three and which is left out" if case["uninformed"] else "")
            + "). Largest scaled difference from the AGQ Hessian: "
            f"Laplace {case['laplace_against_agq_scaled']:.3f}, Louis {case['louis_against_agq_scaled']:.3f}.\n\n"
            + table(["coordinate", "Laplace observed Hessian", "AGQ (15 nodes)", "Louis ± standard error",
                     "Laplace minus AGQ (Louis SE)", "Louis minus AGQ (Louis SE)"],
                    ["---", "---:", "---:", "---:", "---:", "---:"], rows)
            + ("\n\nNone of the three matrices is positive definite at this point, so none gives standard errors."
               if all(errors[key] is None for key in ("laplace", "agq_15", "louis")) else
               "\n\nStandard errors of the coordinates (square roots of the inverse's diagonal):\n\n"
               + table(["information"] + [f"`{p}`" for p in errors["parameters"]],
                       ["---"] + ["---:"] * len(errors["parameters"]),
                       [["Laplace observed Hessian"] + cells(errors["laplace"]),
                        ["AGQ (15 nodes) observed Hessian"] + cells(errors["agq_15"]),
                        ["Louis information"] + cells(errors["louis"])])))

    records = records_blocks(json.loads((layer / "reports" / "records.json").read_text()), threads_table)

    render(layer / "README.md", {
        **records,
        "sampler": sampler_table,
        "saem_seeds": seeds_table,
        "saem_variants": variants_table,
        "saem_threads": threads_table(lg["thread_invariance"]),
        "saem_nonlinear": "\n\n".join(nonlinear_tables),
        "schedules": schedules_table,
        "burn_in_wander": wander_table,
        "nlmixr2": nlmixr2_table,
        "importance_exact": importance_exact_table,
        "importance_nonlinear": importance_nonlinear_table,
        "importance_pipeline": pipeline_table,
        "importance_threads": threads_table(lg_importance["thread_invariance"]),
        "louis_exact": louis_table,
        "louis_centering": centering_table,
        "louis_threads": threads_table(louis["thread_invariance"]),
        "louis_nonlinear": "\n\n".join(blocks),
    }, args.check, "python3 validation/scripts/render_saem.py")


if __name__ == "__main__":
    main()
