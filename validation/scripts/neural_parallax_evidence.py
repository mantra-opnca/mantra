"""Issue #488: what an amortized encoder should read of a record, and what a frozen read is worth.

Two parts, under `validation/neural_inference/predeclared_parallax.json`:

- `cell`: simulated one- and two-compartment data sets with a known truth. One encoder is trained for
  each observation input on the same subjects, seed and budget, then read frozen on new subjects of the
  same design and of a shifted one. Every posterior is held to an exact one computed here in NumPy.
- `theophylline`: R's Theoph data, a within-dataset split: the last three observations of each held-out
  subject are forecast from its earlier ones.

    python3 validation/scripts/neural_parallax_evidence.py --mode smoke|full [--mantra PATH] [--workers N]

A finished piece is kept under `target/neural_parallax/<tier>/<key>`, for the same program and plan.
"""

import argparse
import concurrent.futures
import copy
import hashlib
import json
import math
import os
import time
from pathlib import Path

import neural_published_evidence as published
import neural_published_models as m
import numpy as np
from evidence_provenance import stamp
from evidence_tier import add_mode_argument, report_path
from neural_inference_evidence import (
    BOUND,
    Program,
    amortized,
    covariance_of,
    forecasts,
    modes,
    parameter,
    result_of,
    values_of,
)
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "validation/neural_inference"
WORK = ROOT / "target/neural_parallax"
LEVELS = (0.5, 0.8, 0.9, 0.95)
NORMAL_QUANTILE = {0.5: 0.6744897501960817, 0.8: 1.2815515655446004, 0.9: 1.6448536269514722, 0.95: 1.959963984540054}

# ------------------------------------------------------------------------------------------------
# Models. Every individual parameter is its population value times exp(effect).

MODELS = {
    "one_compartment_oral": {
        "effects": {"CL": "ETA_CL", "V": "ETA_V", "KA": "ETA_KA"},
        "truth": {"CL": (4.0, "L/h"), "V": (30.0, "L"), "KA": (1.0, "1/h")},
        "component": {"kind": "one_compartment_linear", "id": "PK", "administration": "extravascular_first_order",
                      "clearance": "CL_i", "volume": "V_i", "absorption_rate": "KA_i"},
        "route": "extravascular", "variances": (0.09, 0.04, 0.16),
        "requirements": ["pk.one_compartment", "route.extravascular_first_order", "iiv.lognormal"]},
    "two_compartment_iv": {
        "effects": {"CL": "ETA_CL", "V1": "ETA_V1", "V2": "ETA_V2"},
        "truth": {"CL": (4.0, "L/h"), "V1": (15.0, "L"), "V2": (30.0, "L"), "Q": (6.0, "L/h")},
        "component": {"kind": "mammillary_linear", "id": "PK", "dosing": {"mode": "direct", "route": "iv_bolus"},
                      "central_clearance": "CL_i", "central_volume": "V1_i",
                      "peripherals": [{"clearance": "Q_i", "volume": "V2_i"}]},
        "route": "iv", "variances": (0.09, 0.04, 0.09),
        "requirements": ["pk.mammillary_n_compartment", "route.iv_bolus", "iiv.lognormal"]}}
CORRELATION = 0.5  # of the first two effects, where a cell declares `correlated`
SIGMAS = {"additive": {"SIGMA_ADD": 0.3}, "proportional": {"SIGMA_PROP": 0.15},
          "combined": {"SIGMA_ADD": 0.1, "SIGMA_PROP": 0.1}}
# Where every fit starts: the truth's fixed effects times these, and variances and scales of their own.
START_FACTORS = (1.4, 0.75, 1.5, 0.8)
START_VARIANCE = 0.15
START_SIGMA_FACTOR = 2.0


def package(cell, start=False):
    """The cell's true package, or the misspecified start every arm is fitted from."""
    spec = MODELS[cell["model"]]
    parameters = [parameter(k, v * (f if start else 1), unit, "positive")
                  for (k, (v, unit)), f in zip(spec["truth"].items(), START_FACTORS)]
    sigmas = SIGMAS[cell["error"]]
    parameters += [parameter(k, v * (START_SIGMA_FACTOR if start else 1), "mg/L" if k == "SIGMA_ADD" else "1",
                             "nonnegative", "residual") for k, v in sigmas.items()]
    variances = [START_VARIANCE] * 3 if start else spec["variances"]
    covariance = np.diag(variances)
    effects = list(spec["effects"].values())
    block = {"id": "IIV", "effects": effects}
    if cell["omega"] == "correlated":
        off = 0.0 if start else CORRELATION * math.sqrt(variances[0] * variances[1])
        covariance[0, 1] = covariance[1, 0] = off
        block["structure"] = {"kind": "block_diagonal", "blocks": [effects[:2], effects[2:]]}
    else:
        block["structure"] = {"kind": "block_diagonal", "blocks": [[e] for e in effects]}
    individuals = [{"id": f"{k}_i", "unit": {"symbol": unit},
                    "expression": m.times(m.fixed(k), m.exp(m.eta(spec["effects"][k]))) if k in spec["effects"]
                    else m.fixed(k)} for k, (_, unit) in spec["truth"].items()]
    likelihood = {"kind": f"{cell['error']}_normal"} | {
        {"SIGMA_ADD": "sigma_add", "SIGMA_PROP": "sigma_prop"}[k]: k for k in sigmas}
    return {"schema_version": "mantra.model-package/v1alpha5", "data_bindings": [], "extensions": {},
            "capability_requirements": spec["requirements"], "scientific_model": {
                "id": f"parallax-{cell['model']}", "parameters": parameters,
                "random_effects": [block | {"covariance": covariance.tolist()}],
                "individual_parameters": individuals, "components": [spec["component"]],
                "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                               "likelihood": likelihood}]}}


def design(model, setting, subjects, first=0):
    """Subjects take the setting's regimens in turn; a dose at a sampling time is given first."""
    records = []
    for i in range(first, first + subjects):
        common = {"subject": f"s{i + 1:05d}"}
        regimen = setting["regimens"][i % len(setting["regimens"])]
        rows = [(float(t), 0, {"kind": "dose", "administration": MODELS[model]["route"], "amount": float(a)})
                for t, a in regimen]
        rows += [(float(t), 1, {"kind": "observation", "value": 0.0}) for t in setting["times"]]
        for t, rank, record in sorted(rows, key=lambda r: r[:2]):
            records.append(common | {"time": t, "order": rank, "source_row": len(records)} | record)
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}


def simulate(program, truth_file, name, cell, setting, subjects, first, seed):
    """`(events with simulated observations, {subject: its true effects})`."""
    document = design(cell["model"], setting, subjects, first)
    drawn, reason, _ = program.run(["simulate", truth_file, program.file(f"{name}.design.json", document), "--seed",
                                    seed, "--with-variability", "--threads", program.threads], 600)
    if drawn is None:
        raise RuntimeError(reason)
    replicate = drawn.get("replicates", [drawn])[0]
    values = {r["source_row"]: r["simulated_observation"] for r in replicate["records"]}
    for r in document["records"]:
        if r["kind"] == "observation":
            r["value"] = float(f"{values[r['source_row']]:.8g}")
    return document, {r["subject"]: r["eta"] for r in replicate["records"]}


# ------------------------------------------------------------------------------------------------
# The exact posterior, independent of the program: closed forms by superposition, in NumPy.


def concentrations(model, individual, doses, times):
    """Predictions of shape `(draws, times)`; `individual` maps a parameter to its draws. A bolus acts
    at its own time."""
    out = 0.0
    for at, amount in doses:
        since = times - at
        on = since >= 0
        since = np.where(on, since, 0.0)[None, :]
        if model == "one_compartment_oral":
            k, ka, v = individual["CL"] / individual["V"], individual["KA"], individual["V"]
            k, ka, v = k[:, None], ka[:, None], v[:, None]
            # `(e^-kt - e^-ka t) / (ka - k)`, from the slower rate, without the quotient's loss at ka = k.
            gap, slower = np.abs(ka - k), np.minimum(k, ka)
            ratio = np.where(np.abs(gap * since) > 1e-8, -np.expm1(-gap * since) / np.where(gap == 0, 1, gap), since)
            curve = amount * ka / v * np.exp(-slower * since) * ratio
        else:
            k10, k12, k21 = (individual[a] / individual[b] for a, b in (("CL", "V1"), ("Q", "V1"), ("Q", "V2")))
            total = k10 + k12 + k21
            root = np.sqrt(total ** 2 - 4 * k10 * k21)
            fast = (total + root) / 2
            slow = k10 * k21 / fast
            weight = ((fast - k21) / (fast - slow))[:, None]
            curve = amount / individual["V1"][:, None] * (
                weight * np.exp(-fast[:, None] * since) + (1 - weight) * np.exp(-slow[:, None] * since))
        out = out + np.where(on[None, :], curve, 0.0)
    return out


class Subject:
    """One subject's records and the fitted law, read at many effects at once."""

    def __init__(self, cell, fitted, records):
        self.model, self.values = cell["model"], values_of(fitted)
        self.effects = MODELS[self.model]["effects"]
        self.doses = [(r["time"], r["amount"]) for r in records if r["kind"] == "dose"]
        seen = [r for r in records if r["kind"] == "observation"]
        self.times, self.observed = (np.array([r[k] for r in seen]) for k in ("time", "value"))
        self.factor = np.linalg.cholesky(np.array(covariance_of(fitted)))

    def predictions(self, eta):
        names = list(self.effects)
        individual = {k: self.values[k] * np.exp(eta[:, names.index(k)]) if k in names
                      else np.full(len(eta), self.values[k]) for k in MODELS[self.model]["truth"]}
        return concentrations(self.model, individual, self.doses, self.times)

    def log_densities(self, w):
        """`(draws, records)` log densities at whitened effects."""
        f = self.predictions(w @ self.factor.T)
        variance = self.values.get("SIGMA_ADD", 0.0) ** 2 + (self.values.get("SIGMA_PROP", 0.0) * f) ** 2
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            found = -0.5 * ((self.observed - f) ** 2 / variance + np.log(2 * np.pi * variance))
        return np.where(np.isfinite(found), found, -np.inf)

    def log_joint(self, w, upto):
        return self.log_densities(w)[:, self.times <= upto].sum(axis=1) - 0.5 * (w ** 2).sum(axis=1)

    def mode(self, upto):
        """The conditional mode in `w` and the inverse Hessian there, from several starts."""
        def value(w):
            found = -self.log_joint(w[None, :], upto)[0]
            return found if np.isfinite(found) else 1e12
        starts = [np.zeros(3)] + [s * e for e in np.eye(3) for s in (-1.5, 1.5)]
        best = min((minimize(value, s, method="BFGS", options={"gtol": 1e-7}) for s in starts), key=lambda r: r.fun)
        h, eye = 1e-4, np.eye(3)
        hessian = np.array([[(value(best.x + h * (a + b)) - value(best.x + h * (a - b))
                              - value(best.x - h * (a - b)) + value(best.x - h * (a + b))) / (4 * h * h)
                             for b in eye] for a in eye])
        spectrum, vectors = np.linalg.eigh((hessian + hessian.T) / 2)
        # The prior alone gives one along every direction; a flat or noisy one is held there.
        return best.x, (vectors / np.maximum(spectrum, 1.0)) @ vectors.T

    def reference(self, upto, draws, rng):
        """The exact posterior from the records at or before `upto`: self-normalized importance
        sampling from a Student t at the mode, then from one fitted to those draws."""
        center, spread = self.mode(upto)
        for count in (draws // 4, draws):
            root = np.linalg.cholesky(1.5 * spread)
            z = rng.standard_normal((count, 3)) / np.sqrt(rng.chisquare(5, (count, 1)) / 5)
            w = center + z @ root.T
            log_weight = self.log_joint(w, upto) + 4.0 * np.log1p((z ** 2).sum(axis=1) / 5)
            weight = np.exp(log_weight - log_weight.max())
            weight /= weight.sum()
            center = weight @ w
            spread = (w - center).T @ ((w - center) * weight[:, None]) + 1e-12 * np.eye(3)
        return {"mean": center, "covariance": spread, "w": w, "weight": weight, "ess": 1 / (weight ** 2).sum()}

    def predictive(self, w, weight, after):
        """Log predictive density of the records later than `after`, jointly, over weighted draws."""
        log = self.log_densities(w)[:, self.times > after].sum(axis=1)
        with np.errstate(divide="ignore"):
            log = log + np.log(weight)
        top = log.max()
        return float(top + np.log(np.exp(log - top).sum())) if np.isfinite(top) else -math.inf


# ------------------------------------------------------------------------------------------------
# Runs


def read_request(request, encoder, verification=None, forecast=None):
    rules = copy.deepcopy(request) | {"iterations": 0}
    rules["amortization"] |= {"pretraining_iterations": 0, "warmup_iterations": 0, "gap_steps": 0, "start": encoder,
                              "read_only": True}
    rules["amortization"] |= {"verification": verification} if verification else {}
    rules["amortization"] |= {"forecast": forecast} if forecast else {}
    return rules


def frozen_read(program, name, model_file, events, rules, limit):
    document, reason, cost = program.run(
        ["fit", model_file, events, "--no-uncertainty", "--threads", program.threads, *BOUND, "--variational-request",
         program.file(f"{name}.read.request.json", rules)], limit)
    if document is None:
        return None, reason, cost
    return result_of(document), None, cost


def request_for(name, number, declared, iterations, plan):
    """The training request of an arm; every arm of a data set shares the seed and the budget."""
    input_name = "typical_standardized" if name in declared["ablations"] else name
    return amortized(number, iterations, plan["pretraining_iterations"],
                     0 if name == "no_warmup" else plan["warmup_iterations"], observation_input=input_name,
                     reads_doses=name != "no_dose_tokens", encoder=declared["encoder"], gap_steps=0)


def rounded(values, digits=5):
    return [float(f"{v:.{digits}g}") for v in np.ravel(values)]


def judge(program, name, cell, declared, plan, fitted, cohort, request=None, encoder=None):
    """One fitted package on one cohort: its score, its individual inference and, with an encoder,
    the frozen read against the exact posterior of every subject."""
    setting, truths, document, events, _ = cohort
    model_file, limit = program.file(f"{name}.model.json", fitted), plan["limit_seconds"]
    read_plan = declared["read"] | plan.get("read", {})
    out = {"score": program.score(f"{name}", fitted, events, limit)}
    try:
        found_modes = modes(program, name, fitted, events, limit)
    except RuntimeError as error:
        return out | {"status": "failed", "reason": str(error)[-300:]}
    posteriors, forecast, importance, refinement = {}, {}, {}, {}
    if encoder:
        cutoff = setting["prediction_time"]
        rules = read_request(request, encoder, read_plan["verification"],
                             {"prediction_time": cutoff, "draws": read_plan["forecast_draws"],
                              "level": read_plan["level"]})
        found, reason, _ = frozen_read(program, name, model_file, events, rules, limit)
        if found is None:
            return out | {"status": "failed", "reason": reason}
        report = found["frozen_read"]
        posteriors = {p["subject"]: p for p in found["posteriors"]}
        forecast = {s["subject"]: s for s in report["forecast"]["subjects"]}
        importance = {s["subject"]: s for s in report["verification"]["importance"]["subjects"]}
        refinement = {s["subject"]: s for s in report["verification"]["refinement"]["subjects"]}
        out["read"] = {k: v for k, v in report["forecast"].items() if k != "subjects"} | {
            "read_failures": len(report.get("failures", [])),
            "importance": {k: v for k, v in report["verification"]["importance"].items() if k != "subjects"},
            "refinement_failures": len(report["verification"]["refinement"].get("failures", []))}
    names = list(MODELS[cell["model"]]["effects"])
    effects = list(MODELS[cell["model"]]["effects"].values())
    truth = MODELS[cell["model"]]["truth"]
    prior_sd = np.sqrt(np.array(MODELS[cell["model"]]["variances"]))
    values, by_subject = values_of(fitted), {}
    for r in document["records"]:
        by_subject.setdefault(r["subject"], []).append(r)
    # The fitted population's own error, on the log scale, moves every subject alike.
    offset = np.array([math.log(values[k] / truth[k][0]) for k in names])
    rows, bad = [], declared["rule"]["bad_read"]
    for index, (subject, records) in enumerate(by_subject.items()):
        true = np.array(truths[subject])
        view = Subject(cell, fitted, records)
        rng = np.random.default_rng([488, plan["number"], index])
        exact = view.reference(math.inf, declared["reference_draws"], rng)
        row = {"subject": subject, "ess": round(exact["ess"], 1),
               "usable": bool(exact["ess"] >= declared["reference_minimum_ess"])}

        def eta_of(mean, covariance):
            spread = view.factor @ np.array(covariance) @ view.factor.T
            return view.factor @ np.array(mean), np.sqrt(np.diag(spread))

        def error(eta):
            return rounded((offset + eta - true) / prior_sd)

        exact_eta, exact_sd = eta_of(exact["mean"], exact["covariance"])
        mode = np.array([found_modes[subject][e] for e in effects])
        row |= {"exact_error": error(exact_eta), "mode_error": error(mode),
                "mode_from_exact": rounded((mode - exact_eta) / exact_sd),
                "exact_z": rounded((offset + exact_eta - true) / exact_sd),
                "exact_sd_prior": rounded(exact_sd / prior_sd)}
        if encoder and subject in posteriors:
            p = posteriors[subject]
            eta, sd = eta_of(p["mean"], p["covariance"])
            distance, ratio = (eta - exact_eta) / exact_sd, sd / exact_sd
            row |= {"read_error": error(eta), "from_exact": rounded(distance), "sd_ratio": rounded(ratio),
                    "z": rounded((offset + eta - true) / sd),
                    "bad": bool(np.abs(distance).max() > bad["mean_error"] or ratio.min() < bad["sd_ratio"][0]
                                or ratio.max() > bad["sd_ratio"][1])}
            check = importance.get(subject)
            row["escalated"] = check is None or not check["qualified"] or check["posterior_sd_ratio"] > read_plan[
                "verification"]["maximum_posterior_sd_ratio"]
            if check:
                row |= {"check_qualified": check["qualified"], "check_sd_ratio": check["posterior_sd_ratio"]}
            row["check_ess"] = check and round(check["effective_sample_size"], 1)
            row["bound_gain"] = subject in refinement and rounded([refinement[subject]["bound_gain"]])[0]
        if encoder and subject in forecast:
            past = view.reference(cutoff, declared["reference_draws"], rng)
            best = view.predictive(past["w"], past["weight"], cutoff)
            count = declared["reference_draws"]
            read = forecast[subject]
            root = np.linalg.cholesky(np.array(read["conditioned_covariance"]))
            w = np.array(read["conditioned_mean"]) + rng.standard_normal((count, 3)) @ root.T
            center, spread = view.mode(cutoff)
            laplace = center + rng.standard_normal((count, 3)) @ np.linalg.cholesky(spread).T
            even = np.full(count, 1 / count)
            row |= {"past_ess": round(past["ess"], 1), "log_predictive_exact": best,
                    "predictive_loss": best - view.predictive(w, even, cutoff),
                    "laplace_predictive_loss": best - view.predictive(laplace, even, cutoff)}
            row["bad_forecast"] = bool(row["predictive_loss"] > declared["rule"]["bad_forecast"])
        rows.append(row)
    return out | {"status": "ok", "subjects": rows}


def population_of(fitted, cell):
    """The fitted population beside the truth: log ratios of fixed effects and scales, variances, correlation."""
    values, true = values_of(fitted), values_of(package(cell))
    omega = np.array(covariance_of(fitted))
    return {"log_ratio": {k: math.log(values[k] / true[k]) if values[k] > 0 else None for k in true},
            "variance_ratio": rounded(np.diag(omega) / np.array(MODELS[cell["model"]]["variances"])),
            "correlation": float(omega[0, 1] / math.sqrt(omega[0, 0] * omega[1, 1]))}


def cell_piece(task):
    mantra, cell_name, number, plan, declared, folder = task
    done = Path(folder) / f"{cell_name}_{number}.json"
    if done.exists():
        return json.loads(done.read_text())
    plan = plan | {"number": number}
    program = Program(mantra, Path(folder) / f"{cell_name}_{number}", plan["threads"])
    cell, limit = declared["cells"][cell_name], plan["limit_seconds"]
    truth_file = program.file("truth.json", package(cell))
    cohorts = {}
    for name, setting, count, first in (("train", cell, plan["training_subjects"], 0),
                                        ("same_design", cell, plan["test_subjects"], 20000),
                                        ("simulated_study_shift", cell["shift"], plan["test_subjects"], 40000)):
        document, truths = simulate(program, truth_file, name, cell, setting, count, first, 100 * number + first // 20000)
        cohorts[name] = (setting, truths, document, program.file(f"{name}.json", document), name)
    start = program.file("start.json", package(cell, start=True))
    row = {"cell": cell_name, "number": number, "arms": {}}
    names = ["laplace"] + declared["inputs"] + (list(declared["ablations"])
                                                if cell_name in declared["ablation_cells"] else [])
    base = package(cell, start=True)
    for name in names:
        request = encoder = None
        args = ["fit", start, cohorts["train"][3], "--no-uncertainty", "--threads", plan["threads"]]
        if name == "laplace":
            args += ["--optimizer", "bfgs", "--max-iterations", 200]
        else:
            request = request_for(name, number, declared, plan["iterations"], plan)
            args += [*BOUND, "--variational-request", program.file(f"{name}.request.json", request)]
        document, reason, cost = program.run(args, limit)
        if document is None:
            row["arms"][name] = {"status": "failed", "reason": reason, "cost": cost}
            continue
        found = result_of(document)
        fitted = copy.deepcopy(base) | {"scientific_model": found["model"]}
        encoder = found.get("amortized_encoder")
        arm = {"status": "ok", "cost": cost, "converged": found["converged"], "iterations": len(found["iterations"]),
               "notes": found.get("boundary_diagnostics", []), "population": population_of(fitted, cell),
               "cohorts": {c: judge(program, f"{name}.{c}", cell, declared, plan, fitted, cohorts[c], request, encoder)
                           for c in ("same_design", "simulated_study_shift")}}
        if number == 1 and name in ("laplace", *declared["inputs"]):
            arm["latency"] = latency(program, name, cell, declared, plan, fitted, truth_file, request, encoder)
        row["arms"][name] = arm
        print(cell_name, number, name, round(cost["seconds"]), flush=True)
    done.write_bytes(json.dumps(row).encode())
    return row


def latency(program, name, cell, declared, plan, fitted, truth_file, request, encoder):
    """CPU seconds of each way to read one cohort at the fitted package, the least of three runs."""
    model_file, limit = program.file(f"{name}.cost.model.json", fitted), plan["limit_seconds"]
    out = {"subjects": plan["cost_subjects"]}

    def least(run):
        costs = [run() for _ in range(3)]
        return None if any(c is None for c in costs) else min(costs)

    for size, count in (("one", 1), ("cohort", plan["cost_subjects"])):
        document, _ = simulate(program, truth_file, f"{name}.cost.{size}", cell, cell, count, 60000, 9)
        events = program.file(f"{name}.cost.{size}.json", document)

        def modes_cost():
            found, _, cost = program.run(["evaluate-population", model_file, events], limit)
            return found and cost["cpu_seconds"]

        out[f"modes_{size}"] = least(modes_cost)
        if encoder:
            for kind, verification in (("read", None), ("verified", declared["read"]["verification"])):
                rules = read_request(request, encoder, verification)

                def read_cost(rules=rules):
                    found, _, cost = frozen_read(program, f"{name}.cost", model_file, events, rules, limit)
                    return found and cost["cpu_seconds"]

                out[f"{kind}_{size}"] = least(read_cost)
    return out


def theophylline_piece(task):
    mantra, number, plan, declared, held, folder, subjects = task
    done = Path(folder) / f"theophylline_{number}.json"
    if done.exists():
        return json.loads(done.read_text())
    program = Program(mantra, Path(folder) / f"theophylline_{number}", plan["threads"])
    spec, held, limit = declared["theophylline"], held[number], plan["limit_seconds"]
    hidden, cutoff = spec["hidden"], spec["prediction_time"]
    testing = [next(s for s in subjects if int(s["id"]) == i) for i in held]
    for s in testing:
        if s["times"][-hidden] <= cutoff or s["times"][-hidden - 1] > cutoff:
            raise SystemExit(f"subject {s['id']}: the prediction time does not hide its last {hidden} observations")
    training = program.file("train.json", m.event_document([s for s in subjects if int(s["id"]) not in held], False))
    test = program.file("test.json", m.event_document(testing, False))
    shown = program.file("shown.json", m.event_document(
        [dict(s, times=s["times"][:-hidden], values=s["values"][:-hidden]) for s in testing], False))
    asked = program.file("asked.json", m.event_document([dict(s, values=[0.0] * len(s["times"])) for s in testing], False))
    model = m.mechanistic_package()
    row, read_plan = {"number": number, "held_out": held, "arms": {}}, declared["read"] | plan.get("read", {})
    for name in ("laplace", *spec["inputs"]):
        request = None
        args = ["fit", program.file("start.json", model), training, "--no-uncertainty", "--threads", program.threads]
        if name == "laplace":
            args += ["--optimizer", "bfgs", "--max-iterations", 300]
        else:
            request = request_for(name, number, declared, plan["theophylline_iterations"], plan)
            args += [*BOUND, "--variational-request", program.file(f"{name}.request.json", request)]
        document, reason, cost = program.run(args, limit)
        if document is None:
            row["arms"][name] = {"status": "failed", "reason": reason, "cost": cost}
            continue
        found = result_of(document)
        fitted, forecast = model | {"scientific_model": found["model"]}, {}
        arm = {"status": "ok", "cost": cost, "notes": found.get("boundary_diagnostics", []),
               "score": program.score(name, fitted, test, limit)}
        try:
            predicted = forecasts(program, name, fitted, asked, modes(program, name, fitted, shown))
            forecast["mode"] = [[int(s["id"]), t, y, predicted[(str(s["id"]), round(t, 4))]]
                                for s in testing for t, y in list(zip(s["times"], s["values"]))[-hidden:]]
        except (RuntimeError, KeyError) as error:
            forecast["mode"] = {"status": "failed", "reason": str(error)[-300:]}
        if request:
            rules = read_request(request, found["amortized_encoder"], read_plan["verification"],
                                 {"prediction_time": cutoff, "draws": read_plan["forecast_draws"],
                                  "level": read_plan["level"]})
            read, reason, _ = frozen_read(program, name, program.file(f"{name}.model.json", fitted), test, rules, limit)
            if read is None:
                forecast["read"] = {"status": "failed", "reason": reason}
            else:
                report = read["frozen_read"]
                forecast["read"] = [[int(s["subject"]), r["time"], r["observed"], r["latent"]["median"],
                                     r["observation"]["lower"], r["observation"]["upper"]]
                                    for s in report["forecast"]["subjects"] for r in s["records"]]
                arm["read"] = {k: v for k, v in report["forecast"].items() if k != "subjects"} | {
                    "importance": {k: v for k, v in report["verification"]["importance"].items() if k != "subjects"},
                    "read_failures": len(report.get("failures", []))}
        row["arms"][name] = arm | {"forecast": forecast}
        print("theophylline", number, name, round(cost["seconds"]), flush=True)
    done.write_bytes(json.dumps(row).encode())
    return row


def batch_dependence():
    """The batch-normalized residual feature as issue #488 describes the article's code: residuals
    clipped, then centred and scaled over every observation of the supplied batch. One subject's own
    feature is read alone, with one observation, and in cohorts it does not control. NumPy alone."""
    rng = np.random.default_rng(488)
    clip, size = 5.0, 8
    own = np.array([0.4, 0.9, 1.3, 0.8, 0.5, 0.2, -0.1, -0.4])
    cohorts = {"typical cohort": rng.standard_normal((40, size)), "cohort of low responders":
               rng.standard_normal((40, size)) - 1.5, "cohort with a wide spread": 3 * rng.standard_normal((40, size))}

    def feature(batch):
        r = np.clip(batch, -clip, clip)
        return (r - r.mean()) / (r.std(ddof=1) if r.size > 1 and r.std(ddof=1) > 0 else 1.0)

    out = {"residuals": own.tolist(), "clip": clip, "read": {"alone": feature(own[None, :])[0].tolist()}}
    for name, others in cohorts.items():
        out["read"][name] = feature(np.vstack([own, others]))[0].tolist()
    out["one_observation"] = {"residual": float(own[2]), "feature": float(feature(own[None, 2:3])[0, 0])}
    out["largest_move"] = float(max(abs(a - b) for f in out["read"].values() for g in out["read"].values()
                                    for a, b in zip(f, g)))
    return out


def run_piece(task):
    return (cell_piece if task[0] == "cell" else theophylline_piece)(task[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_mode_argument(parser)
    parser.add_argument("--mantra", default=str(ROOT / "target/release/mantra"))
    parser.add_argument("--workers", type=int, default=2,
                        help="pieces at once, each on the plan's `threads`")
    parser.add_argument("--pilot", metavar="CELL", help="one full piece of this cell alone, to size budgets; no report")
    parser.add_argument("--iterations", type=int, help="with --pilot: another training length")
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    declared = json.loads((STUDY / "predeclared_parallax.json").read_text())
    if args.mode == "full" and not args.pilot and declared["status"] != "frozen":
        raise SystemExit("predeclared_parallax.json is a draft; the full mode starts only from a frozen plan")
    plan = dict(declared[args.mode])
    # `diagnostics` and `evaluate-population` take no `--threads`; this caps them the same.
    os.environ["RAYON_NUM_THREADS"] = str(plan["threads"])
    if args.pilot:
        # A pilot reads a data set of its own, never one of the study's.
        plan |= {"cells": [args.pilot], "replicates": 1, "theophylline_splits": []}
        plan["iterations"] = args.iterations or plan["iterations"]
    published.WORK = WORK
    WORK.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(Path(args.mantra).read_bytes() + json.dumps([declared, plan], sort_keys=True).encode()
                         + Path(__file__).read_bytes()).hexdigest()[:12]
    folder = WORK / ("pilot" if args.pilot else args.mode) / key
    folder.mkdir(parents=True, exist_ok=True)
    first = 101 if args.pilot else 1
    tasks = [("cell", (args.mantra, c, n, plan, declared, str(folder)))
             for c in plan["cells"] for n in range(first, first + plan["replicates"])]
    if plan["theophylline_splits"]:
        held = json.loads((ROOT / "validation/neural_published/predeclared.json").read_text())
        held = held["arm_b"]["splits"]["held_out"]
        subjects = published.theoph()
        tasks += [("theophylline", (args.mantra, n, plan, declared, held, str(folder), subjects))
                  for n in plan["theophylline_splits"]]
    start = time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run_piece, tasks))
    report = {"schema": "mantra.neural-parallax/v1", "issues": [488], "mode": args.mode}
    report = report if args.pilot else stamp(report, ROOT)
    report |= {"plan": plan, "rule": declared["rule"], "cells": [r for (k, _), r in zip(tasks, rows) if k == "cell"],
               "theophylline": [r for (k, _), r in zip(tasks, rows) if k == "theophylline"],
               "batch_dependence": batch_dependence(), "seconds": time.monotonic() - start}
    path = folder / "pilot.json" if args.pilot else report_path(STUDY / "reports", "parallax", args.mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(report, separators=(",", ":")) + "\n").encode())
    print(path)


if __name__ == "__main__":
    main()
