#!/usr/bin/env python3
"""Where each information operator can be trusted for discrete, count and event-time data (#57).

    python3 validation/scripts/discrete_geometry_evidence.py [ROOT] --mode smoke|full [--cells A,B]

Each cell is a small design whose outcomes can all be listed (`discrete_geometry_oracle.py`). At
the truth MANTRA's operators are evaluated on a document holding one subject per outcome, and
weighted by the outcomes' exact probabilities: their expectation, with no simulation error. Data
sets are then drawn and fitted, and each fit's reported information is compared with the exact one
of the same data at the same point, and its intervals with the truth. Last, the exact metric's
curvature is asked whether it says anything about a Wald interval's error that the metric does not.

Smoke mode (every `just validation`) fits two data sets in three cells and writes
`reports/study_smoke.json`; full mode writes `reports/study.json`. The classes, criteria and the
rule for curvature below were fixed before the full run.
"""

import argparse
import json
import math
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parent))
import discrete_geometry_oracle as oracle  # noqa: E402
from evidence_provenance import provenance  # noqa: E402
from evidence_tier import add_mode_argument, report_path  # noqa: E402

LAYER = Path("validation/discrete_geometry")
SEED = 57
SUBJECTS = 200
REPLICATES = {"smoke": 2, "full": 200}
SMOKE_CELLS = ["binary_even", "count_rare", "event_common"]
MONTE_CARLO = {"smoke": 100, "full": 2000}
NODES = 15
# The classes of the Laplace information study (issue #53), by the largest ratio between an
# operator's information and the exact one in any direction.
CLASSES = [("supported", 1.1), ("degraded", 1.5)]
CRITERIA = {
    # The conditional operators at a zero random effect, against the reference's own law there.
    "conditional_relative": 1e-6,
    # The Monte Carlo score information against the expectation it estimates, entry by entry, in
    # exact standard errors.
    "monte_carlo_z": 5.0,
    # An adaptive-quadrature fit's observed information against the exact one, where its report is
    # qualified: the median factor over a cell's data sets. For a cell whose exact information has
    # an inverse; a singular one has its own table.
    "quadrature_factor": 1.02,
    # The curvature of the conditional metric, zero for a design whose arms do not interact.
    "conditional_scalar_curvature": 1e-3,
}
# Curvature "adds" where, beyond the metric's own two numbers (the largest standard error in the
# chart and the smallest eigenvalue at unit diagonal), it lowers the error of predicting a Wald
# interval's departure in a cell left out by at least this share.
CURVATURE_ADDS = 0.20
CURVATURE_SUBJECTS = [50, 200, 800, 3200]
ARMS = {"laplace": [], "quadrature": ["--agq-nodes", str(NODES)]}
# A design that cannot identify its variance is also fitted with more nodes: whether the curvature a
# report finds along the null is the quadrature's own error.
MORE_NODES = 40


def arms(cell):
    more = {"quadrature_more": ["--agq-nodes", str(MORE_NODES)]} if singular(cell) else {}
    return {**ARMS, **more}




def fixed(name):
    return {"op": "fixed", "id": name}


def parameter(name, value, unit="1", domain="real", role="structural"):
    return {"id": name, "value": value, "unit": {"symbol": unit}, "domain": domain, "role": role}


def model(cell, theta):
    """The cell's package at chart point `theta`."""
    family = oracle.CELLS[cell]["family"]
    t = dict(zip(oracle.names(cell), theta))
    shift = [{"op": "multiply", "args": [fixed("B1"), {"op": "covariate", "id": "X"}]},
             {"op": "random_effect", "id": "ETA"}]
    unit = "1"
    parameters = [parameter("B1", t["B1"])]
    if family == "event":
        # `ln H0` is the chart's B0.
        parameters.insert(0, parameter("H0", math.exp(t["B0"]), "1/h", "positive"))
        unit = "1/h"
        expression = {"op": "multiply", "args": [
            fixed("H0"), {"op": "exp", "arg": {"op": "add", "args": shift}}]}
        likelihood = {"kind": "time_to_event", "end_of_follow_up": "FU"}
    else:
        if family != "ordinal":
            parameters.insert(0, parameter("B0", t["B0"]))
            shift.insert(0, fixed("B0"))
        expression = {"op": "add", "args": shift}
        name, bound = {
            "binary": ("bernoulli", {"theta": {"prediction": {"link": "logit"}}}),
            "count": ("poisson", {"lambda": {"prediction": {"link": "log"}}}),
            "ordinal": ("ordered_logistic", {"eta": {"prediction": {"link": "identity"}},
                                             "c1": {"residual": {"id": "C1"}},
                                             "d2": {"residual": {"id": "D2"}}}),
        }[family]
        if family == "ordinal":
            parameters += [parameter("C1", t["C1"], role="residual"),
                           parameter("D2", math.exp(t["D2"]), domain="positive", role="residual")]
        likelihood = {"kind": "distribution", "family": name, "parameters": bound}
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": f"discrete-geometry-{cell.replace('_', '-')}",
            "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": ["ETA"],
                                "covariance": [[math.exp(2 * t["OMEGA"])]]}],
            "individual_parameters": [
                {"id": "L_i", "unit": {"symbol": unit}, "expression": expression}],
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["A"],
                "derivatives": [{"op": "negate", "arg": {"op": "state", "id": "A"}}],
                "dosing": {"mode": "direct", "dose_compartment": "A"}}],
            "interface": {"outputs": [
                {"id": "PRED", "expression": {"op": "individual", "id": "L_i"}}]},
            "endpoints": [{"id": "Y", "component": "PK", "unit": {"symbol": "h" if family == "event" else "1"},
                "prediction": {"output": {"id": "PRED"}}, "likelihood": likelihood}],
        },
    }


def events(cell, subjects):
    """An event document of `subjects`, each (arm, its records in order)."""
    records = []
    event = oracle.CELLS[cell]["family"] == "event"

    def add(subject, time, kind, **fields):
        records.append({"subject": subject, "source_row": len(records), "time": time,
                        "order": None, "kind": kind, **fields})

    for index, (x, values) in enumerate(subjects):
        name = f"S{index + 1:04d}"
        add(name, 0.0, "covariate_value", covariate="X", value=x)
        if event:
            add(name, 0.0, "covariate_value", covariate="FU", value=oracle.HORIZON)
        for position, value in enumerate(values):
            if not event:
                add(name, 1.0 + position, "observation", value=float(value), endpoint="Y")
            elif math.isfinite(value):
                add(name, value, "observation", value=value, endpoint="Y")
            else:
                add(name, oracle.HORIZON, "censored_observation", direction="right",
                    uloq=oracle.HORIZON, endpoint="Y")
    covariates = [("X", "1"), ("FU", "h")] if event else [("X", "1")]
    return {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": name, "value": {"type": "numeric", "unit": unit},
                        "missingness": {"policy": "forbidden"}} for name, unit in covariates],
        "records": records,
    }


def records_of(cell, outcome):
    """One order of the records whose sufficient statistic is `outcome`."""
    c = oracle.CELLS[cell]
    if c["family"] == "binary":
        return [1] * outcome + [0] * (c["records"] - outcome)
    if c["family"] == "ordinal":
        return [k + 1 for k, count in enumerate(outcome) for _ in range(count)]
    if c["family"] == "count":
        return [outcome] + [0] * (c["records"] - 1)
    return [outcome]


class Mantra:
    def __init__(self, binary, scratch):
        self.binary, self.scratch = str(binary), Path(scratch)

    def write(self, name, value):
        path = self.scratch / name
        path.write_bytes((json.dumps(value)).encode())
        return str(path)

    def run(self, *arguments, output):
        target = self.scratch / output
        # `geometry` takes no thread count.
        threads = [] if arguments[0] == "geometry" else ["--threads", "1"]
        done = subprocess.run([self.binary, *arguments, *threads, "--output", str(target)],
                              capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError(f"mantra {arguments[0]}: {done.stderr.strip()[-1200:]}")
        report = json.loads(target.read_text())
        target.unlink()
        return report


COORDINATE = {"H0": "B0", "log_H0": "B0", "log_D2": "D2", "omega_log_cholesky_0_0": "OMEGA",
              "omega_cholesky_log_diag[ETA]": "OMEGA"}


def matrix(cell, report):
    """A report's information as (the chart coordinates it covers, its matrix in their order)."""
    found = [COORDINATE.get(name, name) for name in report["parameters"]]
    order = [name for name in oracle.names(cell) if name in found]
    if sorted(order) != sorted(found):
        raise RuntimeError(f"{cell}: unexpected coordinates {report['parameters']}")
    index = [found.index(name) for name in order]
    return order, np.array(report["values"], float)[np.ix_(index, index)]


def conditional_kind(cell):
    return ("event_time_expected_information_at_eta_zero"
            if oracle.CELLS[cell]["family"] == "event" else "individual_expected_fim_at_eta_zero")


OPERATORS = {
    "conditional_at_zero": conditional_kind,
    "conditional_at_modes": lambda _: "conditional_gauss_newton",
    "laplace_score": lambda _: "subject_score_outer_product",
    "laplace_hessian": lambda _: "population_laplace_nll_observed_hessian",
}


def one_outcome(job):
    """Every operator on one subject showing one outcome."""
    binary, scratch, cell, index, x, outcome = job
    mantra = Mantra(binary, scratch)
    stem = f"{cell}-{index}"
    package = mantra.write(f"{stem}.model.json", model(cell, oracle.truth(cell)))
    document = mantra.write(f"{stem}.events.json", events(cell, [(x, records_of(cell, outcome))]))
    out = {}
    for name, kind in OPERATORS.items():
        try:
            order, values = matrix(cell, mantra.run(
                "information", package, document, "--kind", kind(cell), output=f"{stem}.json"))
            out[name] = (order, values.tolist())
        except RuntimeError as error:
            out[name] = str(error)
    return out


def classify(factor):
    return next((name for name, limit in CLASSES if factor <= limit), "unsupported")


def against(cell, exact, order, candidate):
    """`candidate` over the coordinates `order`, against the exact information of the same
    coordinates. An operator that covers some of them holds the rest as known, so its class is by
    the exact block, and `rest_estimated_factor` adds what holding them costs."""
    index = [oracle.names(cell).index(name) for name in order]
    block, efficient = exact[np.ix_(index, index)], oracle.efficient(exact, index)
    worst, _ = oracle.factor(candidate, block)
    rest, _ = oracle.factor(candidate, efficient)
    ratio = (np.sqrt(np.diag(np.linalg.inv(candidate)) / np.diag(np.linalg.inv(efficient)))
             if math.isfinite(worst) else None)
    return {"factor": worst if math.isfinite(worst) else None, "class": classify(worst),
            "rest_estimated_factor": rest if math.isfinite(rest) else None,
            "standard_error_ratio": None if ratio is None else dict(zip(order, ratio.tolist()))}


def singular(cell):
    return oracle.smallest_unit_eigenvalue(
        oracle.expected_information(cell, oracle.truth(cell), 1)) < 1e-10


def expected(pool, binary, scratch, cell, mode):
    """Each operator's exact expectation at the truth."""
    theta = oracle.truth(cell)
    exact = oracle.expected_information(cell, theta, 1)
    jobs, weights = [], []
    for x in (0.0, 1.0):
        labels, measure, p, _ = oracle.law(cell, theta, x)
        for label, m, q in zip(labels, measure, p):
            # What is left out is under 1e-12 of the probability.
            if m * q > 1e-14:
                jobs.append((binary, scratch, cell, len(jobs), x, label))
                weights.append(0.5 * m * q)
    weights = np.array(weights)
    results = list(pool.map(one_outcome, jobs, chunksize=4))
    out = {"outcomes": len(jobs), "probability": float(weights.sum()),
           "exact_information": exact.tolist(),
           "smallest_unit_eigenvalue": oracle.smallest_unit_eigenvalue(exact),
           "operators": {}}
    matrices = {}
    for name in OPERATORS:
        failed = [r[name] for r in results if isinstance(r[name], str)]
        if failed:
            # Refused for the family, or failed on some outcome: no expectation, and which it was.
            out["operators"][name] = {
                "class": "unavailable" if all("unsupported feature" in f for f in failed) else "failed",
                "failed_outcomes": len(failed), "first_failure": failed[0][-400:]}
            continue
        order = results[0][name][0]
        values = np.array([r[name][1] for r in results])
        total = np.einsum("s,sij->ij", weights, values)
        matrices[name] = (order, total, values)
        row = {"information": total.tolist(), "coordinates": order,
               "smallest_unit_eigenvalue": oracle.smallest_unit_eigenvalue(total)}
        if not singular(cell):
            row.update(against(cell, exact, order, total))
        out["operators"][name] = row
    # The conditional operator against the reference's law with the effect held at zero.
    if "conditional_at_zero" in matrices:
        order, total, _ = matrices["conditional_at_zero"]
        names = oracle.names(cell)
        still = theta.copy()
        still[names.index("OMEGA")] = -25.0
        index = [names.index(name) for name in order]
        reference = oracle.expected_information(cell, still, 1)[np.ix_(index, index)]
        out["conditional_relative"] = float(np.abs(total / reference - 1).max())
    # The sampled score information against its own expectation, on one subject an arm.
    if "laplace_score" in matrices:
        order, total, values = matrices["laplace_score"]
        samples = MONTE_CARLO[mode]
        mantra = Mantra(binary, scratch)
        package = mantra.write(f"{cell}-mc.model.json", model(cell, theta))
        some = {"event": [oracle.HORIZON]}.get(oracle.CELLS[cell]["family"])
        template = [(x, some or records_of(cell, oracle.law(cell, theta, x)[0][0])) for x in (0.0, 1.0)]
        document = mantra.write(f"{cell}-mc.events.json", events(cell, template))
        report = mantra.run("information", package, document, "--kind", "monte_carlo_expected_fim",
                            "--samples", str(samples), "--seed", str(SEED), output=f"{cell}-mc.json")
        _, sampled = matrix(cell, report)
        # A replicate is one subject an arm. Its score is the sum of theirs, so the outer product
        # carries the arms' cross term, whose mean is the product of the arms' mean scores.
        out["monte_carlo"] = {"samples": samples, "information": sampled.tolist()}
        spread = np.einsum("s,sij->ij", weights * 2, values**2) - 2 * total**2
        error = np.sqrt((spread + 2 * np.outer(np.diag(total), np.diag(total))) / samples)
        out["monte_carlo"]["largest_z"] = float(np.abs((sampled - 2 * total) / error).max())
    return out


def reported(cell, uncertainty):
    """An uncertainty report's information and standard errors in the oracle's order."""
    order, values = matrix(cell, uncertainty["metric"])
    summary = uncertainty["coordinate_matrix_summary"]
    found = [COORDINATE.get(name, name) for name in summary["parameters"]]
    covariance = np.array(summary["covariance"], float)
    se = [math.sqrt(covariance[i, i]) for i in (found.index(name) for name in order)]
    qualification = uncertainty["qualification"]
    return {"order": order, "information": values, "standard_error": se,
            "qualified": bool(qualification["qualified"]), "metric": qualification["metric"]}


BLOCKS = {
    "schema_version": "mantra.parameter-uncertainty-request/v1alpha1", "provider": "geometry",
    "metric_operator": "expected_block_product_information", "chart": "model_declared_product",
    "finite_difference_step": 0.0001,
    "regularization": {"initial_relative_ridge": 1e-6, "multiplier": 10.0, "maximum_attempts": 14},
}


def refusal(error):
    """The command's own sentence, without the notices printed before it."""
    text = str(error)
    return text[text.index("Error:"):][:400] if "Error:" in text else text[-400:]


def estimate(cell, package):
    package = package["scientific_model"]
    values = {p["id"]: p["value"] for p in package["parameters"]}
    values["OMEGA"] = math.sqrt(package["random_effects"][0]["covariance"][0][0])
    if "H0" in values:
        values["B0"] = math.log(values.pop("H0"))
    return [math.log(values[n]) if n in ("OMEGA", "D2") else values[n] for n in oracle.names(cell)]


def one_data_set(job):
    """One data set, fitted under each objective, with every report beside the exact information."""
    binary, scratch, cell, replicate = job
    mantra = Mantra(binary, scratch)
    rng = np.random.default_rng([SEED, list(oracle.CELLS).index(cell), replicate])
    drawn = oracle.draw(cell, SUBJECTS, rng)
    data = oracle.sufficient(cell, drawn)
    stem = f"{cell}-r{replicate}"
    theta = oracle.truth(cell)
    start = theta + 0.2
    package = mantra.write(f"{stem}.model.json", model(cell, start))
    document = mantra.write(f"{stem}.events.json", events(cell, drawn))
    request = mantra.write(f"{stem}.request.json", BLOCKS)
    row = {"replicate": replicate, "arms": {}}
    for arm, flags in arms(cell).items():
        entry = row["arms"][arm] = {}
        try:
            fit = mantra.run("fit", package, document, *flags, "--max-iterations", "100",
                             output=f"{stem}.{arm}.json")
        except RuntimeError as error:
            entry["failure"] = str(error)
            continue
        entry["converged"] = bool(fit["converged"])
        fitted = {"scientific_model": fit["model"]}
        point = np.array(estimate(cell, fitted))
        entry["estimate"] = point.tolist()
        exact = oracle.observed_information(cell, point, data)
        smallest = oracle.smallest_unit_eigenvalue(exact)
        # The differenced exact Hessian of a singular design is zero to about 1e-8.
        resolved = smallest is not None and smallest > 1e-6
        entry["exact_smallest_unit_eigenvalue"] = smallest
        reports = {}
        if "uncertainty_unavailable" in fit:
            entry["uncertainty_failure"] = str(fit["uncertainty_unavailable"])[:300]
        else:
            reports["observed"] = fit["uncertainty"]
        if arm == "laplace":
            try:
                result = mantra.write(f"{stem}.fit.json", fit)
                reports["blocks"] = mantra.run("uncertainty", package, document, "--fit-result", result,
                                               "--request", request, output=f"{stem}.blocks.json")
                Path(result).unlink()
            except RuntimeError as error:
                entry["blocks_failure"] = refusal(error)
        for name, uncertainty in reports.items():
            seen = reported(cell, uncertainty)
            errors = np.array(seen["standard_error"])
            fit_says = uncertainty["qualification"]["fit"]["boundary_diagnostics"]
            entry[name] = {
                "qualified": seen["qualified"], "metric": seen["metric"],
                "fit_diagnostics": [line.split("(")[0].split(",")[0].strip() for line in fit_says],
                "smallest_unit_eigenvalue": oracle.smallest_unit_eigenvalue(seen["information"]),
                "standard_error": errors.tolist(),
                "covers": [bool(abs(p - t) <= 1.959963984540054 * s)
                           for p, t, s in zip(point, theta, errors)]}
            if resolved:
                worst, _ = oracle.factor(seen["information"], exact)
                entry[name]["factor"] = worst if math.isfinite(worst) else None
    for left in Path(scratch).glob(f"{stem}.*"):
        left.unlink()
    return row


def clopper_pearson(k, n):
    return [float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0,
            float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0]


def summarize(cell, rows):
    """Every count is out of the planned data sets."""
    names, out = oracle.names(cell), {}
    for arm in arms(cell):
        entries = [r["arms"][arm] for r in rows]
        summary = {"planned": len(rows), "failed": sum("failure" in e for e in entries),
                   "converged": sum(e.get("converged", False) for e in entries)}
        for report in ("observed", "blocks") if arm == "laplace" else ("observed",):
            seen = [e[report] for e in entries if report in e]
            good = [s for s, e in ((e.get(report), e) for e in entries)
                    if s and s["qualified"] and e["converged"]]
            # A data set whose exact information is itself singular or indefinite decides nothing.
            compared = [s["factor"] for s in good if "factor" in s]
            factors = sorted(math.inf if f is None else f for f in compared)
            item = {"reported": len(seen), "qualified": len(good), "compared": len(factors)}
            if factors:
                median, tail = (factors[max(0, math.ceil(q * len(factors)) - 1)] for q in (0.5, 0.9))
                item.update(median_factor=median if math.isfinite(median) else None,
                            factor_90=tail if math.isfinite(tail) else None, **{"class": classify(tail)})
            # What a cell's reports would say if the fit's own diagnostics were set aside: reported
            # beside the qualified ones, never in their place.
            whole = sorted(math.inf if e[report]["factor"] is None else e[report]["factor"]
                           for e in entries if e.get("converged") and "factor" in e.get(report, {}))
            if whole:
                tail = whole[max(0, math.ceil(0.9 * len(whole)) - 1)]
                item["converged_factor_90"] = tail if math.isfinite(tail) else None
            why = [line for e in entries if report in e for line in set(e[report]["fit_diagnostics"])]
            item["fit_diagnostics"] = {line: why.count(line) for line in sorted(set(why))}
            if good:
                item["coverage"] = {}
                for i, name in enumerate(names):
                    k = sum(s["covers"][i] for s in good)
                    item["coverage"][name] = {"covered": k, "of": len(good), "rate": k / len(good),
                                              "interval": clopper_pearson(k, len(good))}
            summary[report] = item
        out[arm] = summary
    return out


def wald(cell):
    """The exact metric's own numbers, its curvature, and how far a Wald limit is from the
    likelihood, over the sample sizes."""
    theta = oracle.truth(cell)
    exact = oracle.expected_information(cell, theta, 1)
    coarse, fine = (oracle.scalar_curvature(cell, theta, h) for h in (1e-2, 5e-3))
    curvature = (4 * fine - coarse) / 3
    out = {"scalar_curvature_one_subject": curvature,
           "curvature_step_difference": abs(fine - coarse) / max(abs(fine), 1e-12), "sizes": []}
    for n in CURVATURE_SUBJECTS:
        departure = oracle.wald_departure(cell, theta, n)
        out["sizes"].append({
            "subjects": n,
            "largest_standard_error": float(np.sqrt(np.diag(np.linalg.inv(n * exact)).max())),
            "smallest_unit_eigenvalue": oracle.smallest_unit_eigenvalue(exact),
            "absolute_scalar_curvature": abs(curvature) / n,
            "departure": departure,
            "largest_log_departure": float(np.abs(np.log(departure)).max())})
    return out


def left_out_error(rows, columns):
    """Root mean square error of the log largest departure in each cell, predicted by least squares
    from the other cells."""
    cells = sorted({r["cell"] for r in rows})
    errors = []
    for cell in cells:
        design = lambda rs: np.array([[1.0, *(math.log(r[c]) for c in columns)] for r in rs])  # noqa: E731
        train = [r for r in rows if r["cell"] != cell]
        test = [r for r in rows if r["cell"] == cell]
        target = lambda rs: np.array([math.log(r["largest_log_departure"]) for r in rs])  # noqa: E731
        beta_hat = np.linalg.lstsq(design(train), target(train), rcond=None)[0]
        errors.extend(design(test) @ beta_hat - target(test))
    return float(np.sqrt(np.mean(np.square(errors))))


def curvature_verdict(cells):
    rows = [{"cell": cell, **size} for cell, c in cells.items() if "wald" in c
            for size in c["wald"]["sizes"]]
    if len({r["cell"] for r in rows}) < 6:
        return {"verdict": "not_assessed", "reason": "fewer than six cells"}
    metric = ["largest_standard_error", "smallest_unit_eigenvalue"]
    out = {"metric_alone": left_out_error(rows, metric),
           "metric_and_curvature": left_out_error(rows, [*metric, "absolute_scalar_curvature"]),
           "curvature_alone": left_out_error(rows, ["absolute_scalar_curvature"]),
           "largest_standard_error_alone": left_out_error(rows, metric[:1]),
           "cells": len({r["cell"] for r in rows}), "rows": len(rows)}
    out["error_reduction"] = 1 - out["metric_and_curvature"] / out["metric_alone"]
    out["verdict"] = "adds" if out["error_reduction"] >= CURVATURE_ADDS else "adds_nothing"
    return out


def conditional_curvature(mantra, cell):
    """The scalar curvature MANTRA reports for the conditional metric over (B0, B1)."""
    theta = oracle.truth(cell)
    family = oracle.CELLS[cell]["family"]
    if family == "ordinal":
        # Its conditional operator covers one coordinate, which has no curvature.
        return None
    subjects = [(x, records_of(cell, oracle.law(cell, theta, x)[0][0])) for x in (0.0, 1.0)]
    request = {
        "schema_version": "mantra.geometry-request/v1alpha2", "information_kind": conditional_kind(cell),
        "finite_difference_step": 1e-5, "rank_relative_tolerance": 1e-10,
        "ill_condition_threshold": 1e8, "fixed_chart_radius": 0.1, "information_distance": 1.0,
        "information_scaled_chart_radius_cap": 0.5, "weak_direction_count": 1,
        "curvature": {
            "metric_derivative_step": 2.5e-3, "refinement_factor": 2.0, "stability_tolerance": 0.05,
            "stability_absolute_floor": 1e-3, "sectional_plane_rule": "weak_vs_strongest",
            "direction_count": 1, "geodesic_information_distance": None,
            "geodesic_integration_steps": 16, "max_path_samples": 9,
            "regularization": {"policy": "none"}}}
    report = mantra.run(
        "geometry", mantra.write(f"{cell}-g.model.json", model(cell, theta)),
        mantra.write(f"{cell}-g.events.json", events(cell, subjects)),
        "--request", mantra.write(f"{cell}-g.request.json", request), output=f"{cell}-g.json")
    return report["curvature"]["scalar_curvature"]


def verdicts(cells):
    """What must hold for the page to be written."""
    failed = []
    for name, c in cells.items():
        e = c["expected"]
        if abs(e["probability"] - 1) > 1e-9:
            failed.append(f"{name}: the outcomes sum to {e['probability']}")
        if any(o["class"] == "failed" for o in e["operators"].values() if "class" in o):
            failed.append(f"{name}: an operator failed on some outcome")
        if e.get("conditional_relative", 0) > CRITERIA["conditional_relative"]:
            failed.append(f"{name}: conditional information off by {e['conditional_relative']:.1e}")
        if e.get("monte_carlo", {}).get("largest_z", 0) > CRITERIA["monte_carlo_z"]:
            failed.append(f"{name}: Monte Carlo information z = {e['monte_carlo']['largest_z']:.1f}")
        quadrature = c["fits"]["quadrature"]["observed"].get("median_factor", 1.0)
        if not c["singular"] and (quadrature is None or quadrature > CRITERIA["quadrature_factor"]):
            failed.append(f"{name}: quadrature information's median factor {quadrature}")
        r = c.get("conditional_scalar_curvature")
        if r is not None and abs(r) > CRITERIA["conditional_scalar_curvature"]:
            failed.append(f"{name}: conditional metric's scalar curvature {r}")
    return failed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--cells")
    parser.add_argument("--replicates", type=int, help="a trial run: prints, writes no report")
    parser.add_argument("--binary")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    root = Path(args.root)
    binary = Path(args.binary or root / "target/release/mantra").resolve()
    oracle.self_check()
    chosen = (args.cells.split(",") if args.cells
              else SMOKE_CELLS if args.mode == "smoke" else list(oracle.CELLS))
    replicates = args.replicates or REPLICATES[args.mode]
    cells = {}
    with tempfile.TemporaryDirectory() as scratch, ProcessPoolExecutor(args.workers) as pool:
        for cell in chosen:
            rows = list(pool.map(one_data_set, [(binary, scratch, cell, r) for r in range(replicates)]))
            entry = cells[cell] = {
                "design": oracle.CELLS[cell], "singular": singular(cell),
                "expected": expected(pool, binary, scratch, cell, args.mode),
                "fits": summarize(cell, rows), "data_sets": rows,
                "conditional_scalar_curvature": conditional_curvature(Mantra(binary, scratch), cell)}
            if not entry["singular"]:
                entry["wald"] = wald(cell)
            print(cell, json.dumps({
                "expected": {k: (v.get("factor"), v["class"]) if "class" in v else v["smallest_unit_eigenvalue"]
                             for k, v in entry["expected"]["operators"].items()},
                "mc": entry["expected"].get("monte_carlo", {}).get("largest_z"),
                "conditional": entry["expected"].get("conditional_relative"),
                "R": entry["conditional_scalar_curvature"],
                "fits": {a: {k: (v if not isinstance(v, dict) else
                                 {m: v.get(m) for m in ("qualified", "compared", "median_factor", "factor_90")})
                             for k, v in f.items()} for a, f in entry["fits"].items()}}), flush=True)
    curvature = curvature_verdict(cells)
    failed = verdicts(cells)
    print(json.dumps(curvature), "\nfailed:", failed)
    if args.replicates or args.cells:
        return
    report = {
        "schema_version": "mantra.validation.discrete-geometry/v1alpha1", "issue": 57,
        "mode": args.mode, "provenance": provenance(root), "seed": SEED, "subjects": SUBJECTS,
        "replicates": replicates, "quadrature_nodes": NODES, "more_quadrature_nodes": MORE_NODES,
        "classes": dict(CLASSES),
        "criteria": CRITERIA, "curvature_adds": CURVATURE_ADDS, "cells": cells,
        "curvature": curvature, "failed": failed}
    path = report_path(root / LAYER / "reports", "study", args.mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    if failed:
        raise SystemExit("\n".join(failed))


if __name__ == "__main__":
    main()
