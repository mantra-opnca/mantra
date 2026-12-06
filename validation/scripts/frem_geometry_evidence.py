#!/usr/bin/env python3
"""FREM association geometry and observed-data information (issue #213): the study's runner.

`python3 validation/scripts/frem_geometry_evidence.py . --mode smoke|full [--phase pilot|held_out]`
reads the cells, the truth, the seeds and every count from `validation/frem_geometry/protocol.json`
and, for each replicate of each cell:

1. simulates a population with numpy under the cell's fixed covariate mask;
2. runs `mantra frem construct` and `mantra fit` (the default `Rtr`) as a user would;
3. runs the research example `frem_geometry` at the fit's estimates: the association summaries
   with their chart gradients, the production Laplace objective and observed Hessian, the exact
   marginal's value, gradient and observed information by the oracle's quadrature, and, on the
   declared first replicates of a cell, the production Louis information;
4. runs the same example at the truth, for the exact score's outer product (the expected
   observed-data information of the cell's experiment, averaged over replicates) and the exact
   observed information there;
5. scores the fitted conditional law of the effects given each covariate subset on fresh draws of
   `(eta, z)` from the truth, which a simulation knows and a fit never sees.

Every replicate keeps its place: a failed construction, fit or example is a status, an information
matrix with no Cholesky factor gives no interval, and each summary states its denominator.

The smoke tier runs the protocol's `smoke` phase and writes only smoke-marked files. The full tier
runs `--phase pilot` (development seeds, `reports/pilot.json`) or `--phase held_out` (held-out
seeds, `reports/study.json`), the latter only under a frozen protocol whose digest is its own.
"""
import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_provenance  # noqa: E402
import evidence_tier  # noqa: E402
import frem_geometry_common as common  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("root", nargs="?", default=".")
evidence_tier.add_mode_argument(parser)
parser.add_argument("--phase", choices=["pilot", "held_out"])
parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
args = parser.parse_args()
ROOT = Path(args.root).resolve()
MODE = args.mode
if MODE == "smoke":
    if args.phase:
        parser.error("the smoke tier has one phase")
    PHASE = "smoke"
else:
    if not args.phase:
        parser.error("the full tier needs --phase pilot or --phase held_out")
    PHASE = args.phase
DIR = ROOT / "validation/frem_geometry"
FIX, REP = DIR / "fixtures", DIR / "reports"
WORK = ROOT / "target/frem_geometry" / PHASE
REP.mkdir(parents=True, exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)
MANTRA = ROOT / "target/release/mantra"
EXAMPLE = ROOT / "target/release/examples/frem_geometry"
PROTOCOL = common.load_protocol(DIR)
if PHASE == "held_out":
    common.require_frozen(PROTOCOL)
PLAN = PROTOCOL["phases"][PHASE]
SUBJECTS = PLAN.get("subjects", PROTOCOL["subjects"])
STEM = {"smoke": "study", "pilot": "pilot", "held_out": "study"}[PHASE]
SOURCES = ["laplace", "exact", "louis"]
LOUIS = PROTOCOL["louis"]
# The settings this phase runs: the smoke tier leaves the long one to the full tier.
SETTINGS = {name: LOUIS["settings"][name] for name in PLAN.get("louis_settings", LOUIS["settings"])}


def run(command):
    start = time.perf_counter()
    result = subprocess.run([str(part) for part in command], capture_output=True, text=True)
    return result, time.perf_counter() - start


def truth_package(constructed, cell):
    """The constructed package at the cell's truth: what the data were simulated from."""
    truth = PROTOCOL["truth"]
    package = json.loads(json.dumps(constructed))
    model = package["scientific_model"]
    values = {"CL": truth["CL"], "V": truth["V"], "SIGMA_PROP": cell["sigma_prop"],
              "MU_WT": truth["covariate_means"][0], "MU_AGE": truth["covariate_means"][1]}
    for parameter in model["parameters"]:
        parameter["value"] = values[parameter["id"]]
    block = model["random_effects"][0]
    assert block["effects"] == ["ETA_CL", "ETA_V", "Z_WT", "Z_AGE"], block["effects"]
    omega = common.joint_covariance(PROTOCOL, cell["correlation"])
    block["covariance"] = omega.tolist()
    block.pop("covariance_cholesky", None)
    return package


def fitted_omega(report):
    return np.array(report["association"]["joint_covariance"])


def summaries(report):
    """Every estimand's estimate and chart gradient from the example's association section."""
    out = {}
    for subset in report["association"]["subsets"]:
        name = subset["subset"]
        out[f"A[{name}]"] = subset["nats"]
        for effect in subset["effects"]:
            out[f"V[{effect['effect']}|{name}]"] = effect["remaining_variance"]
            out[f"R2[{effect['effect']}|{name}]"] = effect["fraction_explained"]
            for coefficient in effect["coefficients"]:
                out[f"B[{effect['effect']},{coefficient['covariate']}|{name}]"] = coefficient["coefficient"]
    for increment in report["association"]["incremental"]:
        out[f"A[{increment['name']}]"] = increment["nats"]
    return out


def oracle_agreement(report):
    """The largest difference between the production-side association values and the oracle's."""
    worst = 0.0
    for subset in report["association"]["subsets"]:
        oracle = subset["oracle"]
        if oracle is None:
            return None
        worst = max(worst, abs(subset["nats"]["value"] - oracle["nats"]))
        for a, b in zip(subset["squared_canonical_correlations"], oracle["squared_canonical_correlations"]):
            worst = max(worst, abs(a - b))
    for increment in report["association"]["incremental"]:
        if increment["oracle"] is None:
            return None
        worst = max(worst, abs(increment["nats"]["value"] - increment["oracle"]))
    return worst


def log_score_gain(omega_hat, mu_hat, fresh, subset):
    """The mean gain in log predictive density of the effects from conditioning on `subset`, on
    fresh draws from the truth, under the fitted joint law: what `A(S)` promises, realized."""
    eta, z = fresh
    b, v = common.conditioning(omega_hat, subset)
    marginal = omega_hat[:2, :2]

    def density(residual, covariance):
        solved = np.linalg.solve(covariance, residual.T).T
        return -0.5 * np.einsum("ij,ij->i", residual, solved) - 0.5 * np.linalg.slogdet(covariance)[1]

    conditional = density(eta - (z[:, subset] - mu_hat[subset]) @ b.T, v)
    return float(np.mean(conditional - density(eta, marginal)))


def replicate(job):
    cell_name, index = job
    cell = PROTOCOL["cells"][cell_name]
    split = PLAN["split"]
    work = WORK / cell_name / f"r{index:04d}"
    work.mkdir(parents=True, exist_ok=True)
    events, oracle, known = common.simulate(PROTOCOL, cell_name, split, index, SUBJECTS)
    common.write_json(work / "events.json", events)
    common.write_json(work / "oracle.json", oracle)
    outcome = {"replicate": index, "status": "ok"}
    built, _ = run([MANTRA, "frem", "construct", FIX / "base.model.json", work / "events.json",
                    "--request", FIX / "construction.request.json",
                    "--package", work / "frem.model.json", "--overwrite"])
    if built.returncode != 0:
        return {**outcome, "status": "construct_failed", "error": built.stderr[-400:]}
    constructed = json.loads((work / "frem.model.json").read_text())
    fit, fit_seconds = run([MANTRA, "fit", work / "frem.model.json", work / "events.json",
                            "--output", work / "fit.json",
                            "--max-iterations", str(PROTOCOL["fit"]["max_iterations"])])
    if fit.returncode != 0:
        return {**outcome, "status": "fit_failed", "error": fit.stderr[-400:]}
    fit_json = json.loads((work / "fit.json").read_text())
    fitted = json.loads(json.dumps(constructed))
    fitted["scientific_model"] = fit_json["model"]
    common.write_json(work / "fitted.model.json", fitted)
    common.write_json(work / "truth.model.json", truth_package(constructed, cell))

    command = [EXAMPLE, work / "fitted.model.json", work / "events.json", work / "oracle.json",
               work / "at_fit.json", "--nodes", str(cell.get("quadrature_nodes", PROTOCOL["quadrature_nodes"])),
               "--threads", str(LOUIS["threads"])]
    if index < PLAN["louis_replicates"]:
        command += ["--louis", ";".join(
            f"{setting['chains']},{setting['burn_in_sweeps']},{setting['draws']},{LOUIS['seed'] + index}"
            for setting in SETTINGS.values())]
    at_fit, example_seconds = run(command)
    if at_fit.returncode != 0:
        return {**outcome, "status": "example_failed", "error": at_fit.stderr[-400:]}
    at_truth, _ = run([EXAMPLE, work / "truth.model.json", work / "events.json", work / "oracle.json",
                       work / "at_truth.json", "--nodes", str(cell.get("quadrature_nodes", PROTOCOL["quadrature_nodes"]))])
    if at_truth.returncode != 0:
        return {**outcome, "status": "example_failed", "error": at_truth.stderr[-400:]}
    report = json.loads((work / "at_fit.json").read_text())
    truth_report = json.loads((work / "at_truth.json").read_text())

    informations = {"laplace": None, "exact": None, "louis": None}
    if report["laplace"]["status"] == "ok":
        informations["laplace"] = report["laplace"]["hessian"]
    if not report["exact"]["failed_subjects"]:
        informations["exact"] = report["exact"]["observed_information"]
    # The intervals a Louis metric gives are read from the protocol's reference setting.
    by_setting = dict(zip(SETTINGS, report["louis"]))
    reference = by_setting.get(LOUIS["interval_setting"])
    if reference and reference["status"] == "ok":
        informations["louis"] = reference["information"]
    covariances = {source: (None if matrix is None else common.covariance_of(matrix))
                   for source, matrix in informations.items()}

    estimates, errors = {}, {source: {} for source in SOURCES}
    for name, dual in summaries(report).items():
        estimates[name] = dual["value"]
        for source in SOURCES:
            if covariances[source] is not None:
                errors[source][name] = common.delta_se(dual["gradient"], covariances[source])
    # The chart coordinates themselves, with their standard errors.
    for position, label in enumerate(report["parameters"]):
        estimates[label] = report["point"][position]
        for source in SOURCES:
            if covariances[source] is not None:
                errors[source][label] = float(np.sqrt(max(covariances[source][position, position], 0.0)))

    outcome.update({
        "converged": bool(fit_json.get("converged")),
        "objective": fit_json.get("objective"),
        "boundary_diagnostics": len(fit_json.get("boundary_diagnostics") or []),
        "estimates": estimates,
        "standard_errors": errors,
        "information_status": {source: ("absent" if informations[source] is None else
                                        "positive_definite" if covariances[source] is not None else
                                        "not_positive_definite") for source in SOURCES},
        "association_against_oracle": oracle_agreement(report),
        "smallest_unexplained": min((subset["oracle"] or {}).get("smallest_unexplained", float("nan"))
                                    for subset in report["association"]["subsets"]),
        "seconds": {"fit": fit_seconds, "example": example_seconds},
        "exact": {
            "failed_subjects": len(report["exact"]["failed_subjects"]),
            "nodes_without_density": report["exact"]["nodes_without_density"],
            "integration_error": report["exact"]["integration_error"],
        },
    })
    # The Laplace approximation against the exact marginal at the same point.
    if informations["laplace"] is not None and informations["exact"] is not None:
        laplace = np.array(informations["laplace"])
        exact = np.array(informations["exact"])
        outcome["laplace_against_exact"] = {
            "objective_difference_nats": report["laplace"]["objective"] - report["exact"]["nll"],
            "exact_gradient_norm_at_the_laplace_estimate": float(np.linalg.norm(report["exact"]["gradient"])),
            "information_relative_frobenius": float(np.linalg.norm(laplace - exact) / np.linalg.norm(exact)),
        }
        # How far the Laplace estimate is from the exact likelihood's own maximum, in that
        # likelihood's standard errors: the length of one Newton step in its information.
        if covariances["exact"] is not None:
            gradient = np.array(report["exact"]["gradient"])
            outcome["laplace_against_exact"]["newton_decrement"] = float(
                np.sqrt(max(gradient @ covariances["exact"] @ gradient, 0.0)))
        # Louis' missing-information fraction: how much of the complete-data information the
        # unobserved effects carry away, on the diagonal.
        complete = np.diag(np.array(report["exact"]["expected_complete_information"]))
        missing = np.diag(np.array(report["exact"]["missing_information"]))
        outcome["missing_information_fraction"] = {
            label: (float(missing[i] / complete[i]) if complete[i] > 0 else None)
            for i, label in enumerate(report["parameters"])}
    outcome["louis"] = {}
    for name, entry in by_setting.items():
        if entry["status"] != "ok":
            outcome["louis"][name] = {"status": "failed", "error": entry["error"][-300:]}
        elif informations["exact"] is None:
            outcome["louis"][name] = {"status": "no_exact_reference"}
        else:
            estimate = np.array(entry["information"])
            se = np.array(entry["standard_error"])
            exact = np.array(informations["exact"])
            floor = 1e-9 * np.abs(exact).max()
            distance = np.abs(estimate - exact) / (se + floor)
            quantile = SETTINGS[name]["t_quantile"]
            diagonal = (np.diag(estimate) - np.diag(exact)) / np.diag(exact)
            outcome["louis"][name] = {
                "status": "ok",
                "entries": int(distance.size),
                "largest_distance_in_standard_errors": float(distance.max()),
                "entries_within_the_t_interval": int(np.sum(distance <= quantile)),
                "relative_frobenius": float(np.linalg.norm(estimate - exact) / np.linalg.norm(exact)),
                "mean_relative_diagonal_error": float(diagonal.mean()),
                "positive_definite": common.covariance_of(estimate) is not None,
                "worst_r_hat": entry["worst_r_hat"],
                "smallest_effective_sample_size": entry["smallest_effective_sample_size"],
                "failed_proposals": entry["failed_proposals"],
                "seconds": entry["seconds"],
            }
    # The cell's expected information: the exact score's outer product and the exact observed
    # information at the truth, both per replicate, averaged by the summary.
    if not truth_report["exact"]["failed_subjects"]:
        outcome["at_truth"] = {
            "score_outer_product": truth_report["exact"]["score_outer_product"],
            "observed_information": truth_report["exact"]["observed_information"],
            "laplace_hessian": (truth_report["laplace"]["hessian"]
                                if truth_report["laplace"]["status"] == "ok" else None),
            "parameters": truth_report["parameters"],
            "point": truth_report["point"],
        }
    # Held-out prediction of the effects on fresh draws from the truth.
    fresh_rng = np.random.default_rng([PROTOCOL["seeds"][split], 7919, list(PROTOCOL["cells"]).index(cell_name), index])
    omega_true = common.joint_covariance(PROTOCOL, cell["correlation"])
    mu_true = np.array(PROTOCOL["truth"]["covariate_means"])
    draws = fresh_rng.multivariate_normal(np.r_[np.zeros(2), mu_true], omega_true, PROTOCOL["fresh_subjects"])
    fresh = (draws[:, :2], draws[:, 2:])
    omega_hat = fitted_omega(report)
    mu_hat = np.array([estimates["frem_mean_WT"], estimates["frem_mean_AGE"]])
    outcome["log_score_gain"] = {name: log_score_gain(omega_hat, mu_hat, fresh, subset)
                                 for name, subset in common.SUBSETS.items()}
    outcome["oracle_log_score_gain"] = {name: log_score_gain(omega_true, mu_true, fresh, subset)
                                        for name, subset in common.SUBSETS.items()}
    return outcome


def association_values(report):
    return {name: dual["value"] for name, dual in summaries(report).items() if name.startswith("A[")}


def refit(work, name, events, request, iterations):
    """Construct, fit and summarize one variant of a replicate; `None` with the reason on failure."""
    common.write_json(work / f"{name}.events.json", events)
    common.write_json(work / f"{name}.request.json", request)
    built, _ = run([MANTRA, "frem", "construct", FIX / "base.model.json", work / f"{name}.events.json",
                    "--request", work / f"{name}.request.json",
                    "--package", work / f"{name}.model.json", "--overwrite"])
    if built.returncode != 0:
        return None, "construct: " + built.stderr[-300:]
    fit, _ = run([MANTRA, "fit", work / f"{name}.model.json", work / f"{name}.events.json",
                  "--output", work / f"{name}.fit.json", "--max-iterations", str(iterations)])
    if fit.returncode != 0:
        return None, "fit: " + fit.stderr[-300:]
    fit_json = json.loads((work / f"{name}.fit.json").read_text())
    package = json.loads((work / f"{name}.model.json").read_text())
    package["scientific_model"] = fit_json["model"]
    common.write_json(work / f"{name}.fitted.json", package)
    done, _ = run([EXAMPLE, work / f"{name}.fitted.json", work / f"{name}.events.json", work / "oracle.json",
                   work / f"{name}.out.json", "--nodes", "2"])
    if done.returncode != 0:
        return None, "example: " + done.stderr[-300:]
    report = json.loads((work / f"{name}.out.json").read_text())
    return {"converged": bool(fit_json.get("converged")), "objective": fit_json.get("objective"),
            "association": association_values(report), "omega": fitted_omega(report).tolist(),
            "coefficients": {key: dual["value"] for key, dual in summaries(report).items()
                             if key.startswith("B[") and key.endswith("|WT+AGE]")}}, None


def invariance(cell_name):
    """One replicate of a cell refitted under changes of the same model (recorded units, the
    transforms' references) and under changes that are another model or another estimate (a
    nonlinear change of a covariate's coordinate, a fit stopped early, a covariance with a ridge
    or with its covariate block truncated to rank one)."""
    work = WORK / cell_name / "r0000"
    events = json.loads((work / "events.json").read_text())
    request = json.loads((FIX / "construction.request.json").read_text())
    iterations = PROTOCOL["fit"]["max_iterations"]
    base, error = refit(work, "base", events, request, iterations)
    if base is None:
        return {"cell": cell_name, "status": "failed", "error": error}
    rows = []

    def compare(name, kind, result, error):
        if result is None:
            rows.append({"variant": name, "kind": kind, "status": "failed", "error": error})
            return
        rows.append({
            "variant": name, "kind": kind, "status": "ok", "converged": result["converged"],
            "association": result["association"],
            "largest_association_change": max(abs(result["association"][key] - base["association"][key])
                                              for key in base["association"]),
            "coefficients": result["coefficients"]})

    # The same model in other recorded units: weight in grams, age in months.
    rescaled = json.loads(json.dumps(events))
    factors = {"WT": 1000.0, "AGE": 12.0}
    for record in rescaled["records"]:
        if record["kind"] == "covariate_value" and "value" in record:
            record["value"] = record["value"] * factors[record["covariate"]]
    for declaration in rescaled["covariates"]:
        declaration["value"]["unit"] = {"WT": "g", "AGE": "mo_j"}[declaration["id"]]
        if "lower" in declaration["value"]:
            declaration["value"]["lower"] *= factors[declaration["id"]]
    compare("recorded units (g, months)", "same model", *refit(work, "units", rescaled, request, iterations))
    # The same model about other references: an affine change of each covariate coordinate.
    shifted = json.loads(json.dumps(request))
    shifted["covariates"][0]["transform"]["reference"] = 85.0
    shifted["covariates"][1]["transform"]["reference"] = 55.0
    compare("references (85 kg, 55 a)", "same model", *refit(work, "references", events, shifted, iterations))
    # Another model: weight untransformed, a nonlinear change of its coordinate.
    untransformed = json.loads(json.dumps(request))
    untransformed["covariates"][0]["transform"] = {"kind": "identity", "reference": 70.0}
    compare("weight untransformed", "another model", *refit(work, "identity", events, untransformed, iterations))
    # Another estimate: the same fit stopped after a few iterations.
    compare("stopped at 3 iterations", "another estimate", *refit(work, "stopped", events, request, 3))
    # Another matrix: a ridge on the joint covariance, and its covariate block cut to rank one.
    omega = np.array(base["omega"])
    scale = np.sqrt(np.diag(omega))
    ridged = omega + PROTOCOL["invariance"]["relative_ridge"] * np.diag(scale ** 2)
    values, vectors = np.linalg.eigh(omega[2:, 2:] / np.outer(scale[2:], scale[2:]))
    truncated = omega.copy()
    kept = values[-1] * np.outer(vectors[:, -1], vectors[:, -1]) * np.outer(scale[2:], scale[2:])
    truncated[2:, 2:] = kept
    for name, matrix, subsets in (("relative ridge on the joint covariance", ridged, common.SUBSETS),
                                  ("covariate block truncated to rank one", truncated, {"WT": [0], "AGE": [1]})):
        values_of = {f"A[{key}]": common.association(matrix, subset) for key, subset in subsets.items()}
        rows.append({"variant": name, "kind": "another matrix", "status": "ok", "association": values_of,
                     "largest_association_change": max(abs(values_of[key] - base["association"][key])
                                                       for key in values_of)})
    return {"cell": cell_name, "status": "ok", "base": base, "variants": rows}


def covered(estimate, se, truth, scale):
    bounds = common.interval(estimate, se, scale)
    return None if bounds is None else bool(bounds[0] <= truth <= bounds[1])


def summarize(cell_name, outcomes):
    cell = PROTOCOL["cells"][cell_name]
    omega = common.joint_covariance(PROTOCOL, cell["correlation"])
    truth = common.estimands(omega)
    planned = len(outcomes)
    ok = [o for o in outcomes if o["status"] == "ok"]
    usable = [o for o in ok if o["converged"]]
    summary = {
        "cell": cell_name, "stress": bool(cell.get("stress")),
        "planned": planned,
        "statuses": {status: sum(o["status"] == status for o in outcomes)
                     for status in sorted({o["status"] for o in outcomes})},
        "converged": len(usable),
        "truth": truth,
        "estimands": {},
    }
    for name, value in truth.items():
        estimates = np.array([o["estimates"][name] for o in usable])
        entry = {"truth": value, "n": len(usable)}
        if len(usable):
            entry.update({"mean": float(estimates.mean()), "median": float(np.median(estimates)),
                          # The central 68% of the estimates: a spread one fit at a boundary
                          # does not set, as it sets a standard deviation.
                          "p16": float(np.quantile(estimates, 0.16)),
                          "p84": float(np.quantile(estimates, 0.84)),
                          "bias": float(estimates.mean() - value),
                          "empirical_sd": float(estimates.std(ddof=1)) if len(usable) > 1 else None,
                          "rmse": float(np.sqrt(np.mean((estimates - value) ** 2)))})
        scales = ["identity", "log"] if name.startswith(("A[", "V[")) else ["identity"]
        entry["coverage"] = {}
        for source in SOURCES:
            for scale in scales:
                # The denominator is every planned replicate that was to carry this source: a
                # failed or unconverged fit, or a matrix with no factor, is a miss, not an absence.
                eligible = [o for o in outcomes
                            if source != "louis" or o["replicate"] < PLAN["louis_replicates"]]
                hits, intervals, ses = 0, 0, []
                for o in eligible:
                    if o["status"] != "ok" or not o["converged"]:
                        continue
                    se = o["standard_errors"][source].get(name)
                    result = covered(o["estimates"][name], se, value, scale)
                    if result is None:
                        continue
                    intervals += 1
                    hits += int(result)
                    ses.append(se)
                entry["coverage"][f"{source}/{scale}"] = {
                    "covered": hits, "with_interval": intervals, "planned": len(eligible),
                    "coverage_of_planned": hits / len(eligible) if eligible else None,
                    "coverage_of_intervals": hits / intervals if intervals else None,
                    "wilson_of_planned": common.wilson(hits, len(eligible)),
                    "mean_standard_error": float(np.mean(ses)) if ses else None,
                }
        summary["estimands"][name] = entry
    # The experiment's expected information at the truth, and what it says each estimate's
    # standard deviation should be.
    at_truth = [o["at_truth"] for o in ok if "at_truth" in o]
    if at_truth:
        outer = np.mean([np.array(t["score_outer_product"]) for t in at_truth], axis=0)
        observed = np.mean([np.array(t["observed_information"]) for t in at_truth], axis=0)
        labels = at_truth[0]["parameters"]
        entry = {"replicates": len(at_truth), "parameters": labels,
                 "score_outer_product": outer.tolist(), "mean_observed_information": observed.tolist(),
                 "information_equality_relative_frobenius":
                     float(np.linalg.norm(outer - observed) / np.linalg.norm(observed))}
        covariance = common.covariance_of(observed)
        if covariance is not None:
            entry["asymptotic_sd"] = {label: float(np.sqrt(covariance[i, i])) for i, label in enumerate(labels)}
            entry["empirical_sd"] = {
                label: (float(np.std([o["estimates"][label] for o in usable], ddof=1)) if len(usable) > 1 else None)
                for label in labels}
        laplace = [np.array(t["laplace_hessian"]) for t in at_truth if t["laplace_hessian"] is not None]
        if laplace:
            mean_laplace = np.mean(laplace, axis=0)
            entry["laplace_against_exact_at_truth_relative_frobenius"] = float(
                np.linalg.norm(mean_laplace - observed) / np.linalg.norm(observed))
        summary["expected_information"] = entry

    def collect(path):
        values = []
        for o in usable:
            value = o
            for key in path:
                value = value.get(key) if isinstance(value, dict) else None
                if value is None:
                    break
            if value is not None:
                values.append(value)
        return values

    def spread(values):
        if not values:
            return None
        return {"n": len(values), "median": float(np.median(values)), "max": float(np.max(values)),
                "min": float(np.min(values))}

    summary["laplace_against_exact"] = {
        key: spread(collect(["laplace_against_exact", key]))
        for key in ["objective_difference_nats", "information_relative_frobenius",
                    "exact_gradient_norm_at_the_laplace_estimate", "newton_decrement"]}
    summary["standard_error_ratio_laplace_over_exact"] = {}
    for name in list(truth) + ["log_CL", "log_V", "log_SIGMA_PROP"]:
        ratios = [o["standard_errors"]["laplace"][name] / o["standard_errors"]["exact"][name]
                  for o in usable
                  if name in o["standard_errors"]["laplace"] and o["standard_errors"]["exact"].get(name)]
        summary["standard_error_ratio_laplace_over_exact"][name] = spread(ratios)
    fractions = [o["missing_information_fraction"] for o in usable if "missing_information_fraction" in o]
    if fractions:
        summary["missing_information_fraction"] = {
            label: float(np.mean([f[label] for f in fractions if f[label] is not None]))
            for label in fractions[0] if any(f[label] is not None for f in fractions)}
    summary["integration_error"] = {
        "nll": spread(collect(["exact", "integration_error", "nll"])),
        "information": spread(collect(["exact", "integration_error", "information_over_largest_entry"])),
        # A subject the quadrature refuses at a converged fit is a defect of the oracle; at a fit
        # that stopped at a boundary it is that point's, and both are counted.
        "failed_subjects": int(sum(o["exact"]["failed_subjects"] for o in usable)),
        "failed_subjects_at_unconverged_fits": int(sum(o["exact"]["failed_subjects"] for o in ok
                                                         if not o["converged"])),
        "nodes_without_density": int(sum(o["exact"]["nodes_without_density"] for o in usable)),
    }
    # A converged fit whose joint covariance all but determines an effect from the covariates.
    limit = PROTOCOL["thresholds"]["boundary_unexplained"]
    summary["near_singular"] = {
        "limit": limit,
        "fits": int(sum(o["smallest_unexplained"] < limit for o in usable)),
        "of": len(usable)}
    summary["association_against_oracle"] = spread(collect(["association_against_oracle"]))
    summary["smallest_unexplained"] = spread(collect(["smallest_unexplained"]))
    summary["information_status"] = {
        source: {status: sum(o["information_status"][source] == status for o in ok)
                 for status in ["positive_definite", "not_positive_definite", "absent"]}
        for source in SOURCES}
    summary["louis"] = {}
    for name in SETTINGS:
        requested = [o["louis"][name] for o in ok if name in o.get("louis", {})]
        good = [entry for entry in requested if entry["status"] == "ok"]
        if not requested:
            continue
        summary["louis"][name] = {
            "requested": len(requested), "ok": len(good),
            "entries": int(sum(entry["entries"] for entry in good)),
            "entries_within_the_t_interval": int(sum(entry["entries_within_the_t_interval"] for entry in good)),
            "largest_distance_in_standard_errors": max(
                (entry["largest_distance_in_standard_errors"] for entry in good), default=None),
            "relative_frobenius": spread([entry["relative_frobenius"] for entry in good]),
            "mean_relative_diagonal_error": spread([entry["mean_relative_diagonal_error"] for entry in good]),
            "positive_definite": int(sum(entry["positive_definite"] for entry in good)),
            "worst_r_hat": max((entry["worst_r_hat"] for entry in good if entry["worst_r_hat"]), default=None),
            "smallest_effective_sample_size": min(
                (entry["smallest_effective_sample_size"] for entry in good
                 if entry["smallest_effective_sample_size"]), default=None),
            "failed_proposals": int(sum(entry["failed_proposals"] for entry in good)),
            "seconds": spread([entry["seconds"] for entry in good]),
        }
    summary["log_score_gain"] = {}
    for name in common.SUBSETS:
        realized = [o["log_score_gain"][name] for o in usable]
        promised = [o["estimates"][f"A[{name}]"] for o in usable]
        best = [o["oracle_log_score_gain"][name] for o in usable]
        if realized:
            # Medians beside the means: one fit at a near-singular covariance promises without
            # bound and delivers a log density without bound the other way.
            summary["log_score_gain"][name] = {
                "truth": truth[f"A[{name}]"],
                "mean_realized": float(np.mean(realized)),
                "mean_promised": float(np.mean(promised)),
                "mean_at_the_true_law": float(np.mean(best)),
                "mean_optimism": float(np.mean(np.array(promised) - np.array(realized))),
                "median_realized": float(np.median(realized)),
                "median_promised": float(np.median(promised)),
                "median_optimism": float(np.median(np.array(promised) - np.array(realized))),
            }
    # What adding marginal summaries would report for the pair.
    if usable:
        summary["redundancy"] = {
            "truth": {"sum_of_marginals": truth["A[WT]"] + truth["A[AGE]"], "joint": truth["A[WT+AGE]"]},
            "mean_estimate": {
                "sum_of_marginals": float(np.mean([o["estimates"]["A[WT]"] + o["estimates"]["A[AGE]"] for o in usable])),
                "joint": float(np.mean([o["estimates"]["A[WT+AGE]"] for o in usable]))},
            "r2_cl": {"truth_sum_of_marginals": truth["R2[ETA_CL|WT]"] + truth["R2[ETA_CL|AGE]"],
                      "truth_joint": truth["R2[ETA_CL|WT+AGE]"]},
        }
    summary["seconds"] = {"fit": spread(collect(["seconds", "fit"])),
                          "example": spread(collect(["seconds", "example"]))}
    return summary


def main():
    for binary in (MANTRA, EXAMPLE):
        if not binary.exists():
            raise SystemExit(f"{binary} is missing: build it first (the recipe does)")
    started = time.perf_counter()
    jobs = [(cell, index) for cell in PLAN["cells"] for index in range(PLAN["replicates"])]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(replicate, jobs, chunksize=1))
    by_cell = {cell: [] for cell in PLAN["cells"]}
    for (cell, _), outcome in zip(jobs, results):
        by_cell[cell].append(outcome)
    # Per replicate the report keeps what the figures draw: the association estimates with their
    # standard errors, and each comparison's scalars. The cell summaries above carry the rest.
    def slim_outcome(outcome):
        kept = {k: v for k, v in outcome.items()
                if k not in ("at_truth", "estimates", "standard_errors", "missing_information_fraction")}
        if "estimates" in outcome:
            kept["estimates"] = {k: v for k, v in outcome["estimates"].items() if k.startswith("A[")}
            kept["standard_errors"] = {
                source: {k: v for k, v in errors.items() if k.startswith("A[")}
                for source, errors in outcome["standard_errors"].items()}
        return kept

    slim = {cell: [slim_outcome(outcome) for outcome in outcomes] for cell, outcomes in by_cell.items()}
    report = {
        "schema": "mantra.frem-geometry-study/v1alpha1",
        "issue": 213,
        "mode": MODE,
        "phase": PHASE,
        "protocol": {"status": PROTOCOL.get("status"), "digest": common.protocol_digest(PROTOCOL),
                     "frozen_digest": PROTOCOL.get("frozen_digest")},
        "subjects": SUBJECTS,
        "replicates": PLAN["replicates"],
        "louis_replicates": PLAN["louis_replicates"],
        "cells": {cell: summarize(cell, outcomes) for cell, outcomes in by_cell.items()},
        "invariance": [invariance(cell) for cell in PLAN.get("invariance_cells", [])],

        "wall_seconds": time.perf_counter() - started,
        "cpu_workers": args.workers,
    }
    # Every replicate's outcome stays beside its work files; the report carries the summaries.
    common.write_json(WORK / "outcomes.json", slim)
    evidence_provenance.stamp(report, ROOT)
    path = evidence_tier.report_path(REP, STEM, MODE)
    common.write_json(path, report)
    print(f"wrote {path.relative_to(ROOT)}")
    for cell, summary in report["cells"].items():
        print(f"  {cell}: {summary['statuses']}, converged {summary['converged']}/{summary['planned']}")


if __name__ == "__main__":
    main()
