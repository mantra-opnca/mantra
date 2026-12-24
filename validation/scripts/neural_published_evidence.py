#!/usr/bin/env python3
"""The published neural ODE benchmark (issue #448): checks, smoke fits and the arm A study.

    python3 validation/scripts/neural_published_evidence.py --mode smoke [--baaz-work DIR]
    python3 validation/scripts/neural_published_evidence.py --mode full --splits 0-9 --seeds 1-3

`smoke` verifies every right-hand side, then runs short fits on split 0's training subjects and
rehearses the scoring on simulated subjects. It fits and scores no held-out subject. `full` scores held-out
subjects, so it refuses to start until `predeclared.json` has the status `frozen`.
"""

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neural_published_models as models  # noqa: E402
import neural_published_reference as reference  # noqa: E402
from evidence_provenance import stamp  # noqa: E402
from evidence_tier import add_mode_argument, report_path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "validation/neural_published"
WORK = ROOT / "target/neural_published"
TIMES = [0.25, 0.5, 1.0, 2.0, 4.0, 7.0, 12.0, 24.0]
SCALE = 0.01
TRAIN = 8
# The effects of the reduced Laplace fit, whose other 54 weights stay at their pooled values: the
# absorption network's output layer, the elimination network's output bias and first output weight.
# No more than eight, the training subjects: MANTRA refuses a Laplace fit with more variances.
REDUCED = [f"AA_W2_{i}" for i in range(1, 6)] + ["AA_B2", "CC_B2", "CC_W2_1"]


# ------------------------------------------------------------------ data and tools


def theoph():
    """R's datasets::Theoph, exported at run time; the samples at time zero are left out (Monolix's
    copy has none, and no model here can predict a nonzero one)."""
    path = WORK / "Theoph.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["Rscript", "-e", f'write.csv(datasets::Theoph, "{path}", row.names = FALSE)'],
                   check=True, capture_output=True)
    subjects = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            s = subjects.setdefault(int(r["Subject"]), {"id": int(r["Subject"]),
                                                        "dose": float(r["Dose"]), "times": [],
                                                        "values": []})
            if float(r["Time"]) > 0:
                s["times"].append(float(r["Time"]))
                s["values"].append(float(r["conc"]))
    return [subjects[k] for k in sorted(subjects)]


def split(ids, number):
    """Training and held-out subjects of a split: the subjects ordered by a keyed hash."""
    order = sorted(ids, key=lambda i: hashlib.sha256(f"neural_published:{number}:{i}".encode()).digest())
    return sorted(order[:TRAIN]), sorted(order[TRAIN:])


def peak_of(path):
    """The peak resident bytes `/usr/bin/time -l` wrote (macOS), or None."""
    lines = [line.split() for line in path.read_text().splitlines()] if path.exists() else []
    return next((int(w[0]) for w in lines if "maximum resident set size" in " ".join(w)), None)


class Mantra:
    def __init__(self, binary, folder, memory=False):
        self.binary, self.folder, self.memory = str(binary), Path(folder), memory
        self.folder.mkdir(parents=True, exist_ok=True)

    def write(self, name, document):
        path = self.folder / name
        path.write_bytes(json.dumps(document).encode())
        return str(path)

    def call(self, argv, timeout):
        start = time.monotonic()
        try:
            timed = ["/usr/bin/time", "-l", "-o", str(self.folder / "time.txt")] if self.memory else []
            done = subprocess.run([*timed, self.binary, *argv], capture_output=True, text=True,
                                  timeout=timeout)
        except subprocess.TimeoutExpired:
            return None, f"stopped at the {timeout} s limit", time.monotonic() - start
        seconds = time.monotonic() - start
        if done.returncode:
            return None, done.stderr.strip()[-600:], seconds
        return json.loads(done.stdout), None, seconds

    def simulate(self, package, dose, times=TIMES, covariate=True):
        """Typical concentrations: every random effect at zero."""
        events = models.event_document([{"id": "s", "dose": dose, "times": times,
                                         "values": [1.0] * len(times)}], covariate)
        records, error, _ = self.call(["simulate", self.write("sim.model.json", package),
                                       self.write("sim.events.json", events)], 120)
        if error:
            return error
        return np.array([r["prediction"] for r in records])

    def fit(self, name, package, subjects, options, timeout, covariate=True, threads=4):
        document, error, seconds = self.call(
            ["fit", self.write(f"{name}.model.json", package),
             self.write(f"{name}.events.json", models.event_document(subjects, covariate)),
             "--no-uncertainty", "--threads", str(threads), *options], timeout)
        entry = {"name": name, "options": [o for o in options if "/" not in o], "seconds": seconds,
                 "subjects": len(subjects)}
        if self.memory:
            entry["peak_rss_bytes"] = peak_of(self.folder / "time.txt")
        if error:
            return entry | {"status": "failed", "reason": error}
        (self.folder / f"{name}.fit.json").write_bytes(json.dumps(document).encode())
        return entry | summary(document)


def summary(document):
    """What a fit result or a pipeline stage's result (the variational one) says of itself."""
    if "payload" in document:
        document = document["payload"]["result"]
    return {"status": "converged" if document["converged"] else "not_converged",
            "stop": document.get("stop"), "objective_name": document.get("objective_name"),
            "objective": document.get("objective"), "optimizer": document["optimizer"],
            "iterations": len(document.get("iterations", [])),
            "observation_trace": [i["observation"] for i in document.get("iterations", [])
                                  if "observation" in i],
            "estimates": estimates(document)}


def estimates(document):
    """{"parameters": {id: value}, "omega": {effect: variance}} of a fit result's model."""
    model = document["model"].get("scientific_model", document["model"])
    omega = {}
    for block in model["random_effects"]:
        for i, effect in enumerate(block["effects"]):
            omega[effect] = block["covariance"][i][i]
    return {"parameters": {p["id"]: p["value"] for p in model["parameters"]}, "omega": omega}


def nlmixr2(folder, name, values, random, subjects, settings, timeout, memory=False):
    """The exact ReLU model in nlmixr2, a different tool standing in for Monolix."""
    request = {"values": dict(zip(reference.NAMES, map(float, values), strict=True)),
               "random": list(random), "predict": [{"id": 1, "dose": 4.4, "time": t} for t in TIMES],
               "data": [{"id": s["id"], "dose": s["dose"], "time": t, "dv": y} for s in subjects
                        for t, y in zip(s["times"], s["values"], strict=True)],
               "omega_sd": 0.1, "sigma_add": 0.5, "sigma_prop": 0.1, "cores": 4, "seed": 1,
               "simulate_only": False} | settings
    source, target = Path(folder) / f"{name}.request.json", Path(folder) / f"{name}.result.json"
    source.write_bytes(json.dumps(request).encode())
    target.unlink(missing_ok=True)
    start, note = time.monotonic(), Path(folder) / "time.txt"
    timed = ["/usr/bin/time", "-l", "-o", str(note)] if memory else []
    try:
        done = subprocess.run([*timed, "Rscript", str(ROOT / "validation/scripts/neural_published_nlmixr2.R"),
                               str(source), str(target)], capture_output=True, text=True,
                              timeout=timeout)
        reason = done.stderr.strip()[-600:]
    except subprocess.TimeoutExpired:
        reason = f"stopped at the {timeout} s limit"
    if not target.exists():
        return {"status": "failed", "reason": reason, "seconds": time.monotonic() - start}
    return json.loads(target.read_text()) | ({"peak_rss_bytes": peak_of(note)} if memory else {})


# ------------------------------------------------------------------ scoring


def neural_scorer(parameters, sds, sigma_add, sigma_prop, activation, scale):
    """(typical, forecast): the typical concentrations, and those at `later` given a subject's
    observations. Both tools' fits are scored by this one independent program."""
    values = np.array([parameters[n] for n in reference.NAMES])

    def typical(dose, times):
        return reference.predict_with_sensitivities(values, dose, times, activation, scale)[0]

    def forecast(dose, times, observed, later):
        eta, _, converged = reference.conditional_mode(
            values, sds, sigma_add, sigma_prop,
            {"dose": dose, "times": times, "values": observed}, activation, scale)
        full = values.copy()
        full[[reference.NAMES.index(n) for n in sds]] += eta
        return reference.predict_with_sensitivities(full, dose, later, activation, scale)[0], converged

    return typical, forecast


def mechanistic_scorer(parameters, omega, sigma_add, sigma_prop):
    names = list(models.MECHANISTIC)
    typical_values = np.array([parameters[n] for n in names])
    sds = np.array([omega[f"ETA_{n}"] ** 0.5 for n in names])

    def typical(dose, times):
        return reference.oral_two_compartment(*typical_values, dose, times)

    def forecast(dose, times, observed, later):
        observed = np.asarray(observed)

        def objective(x):
            c = reference.oral_two_compartment(*(typical_values * np.exp(sds * x)), dose, times)
            v = sigma_add**2 + (sigma_prop * c) ** 2
            return 0.5 * np.sum((observed - c) ** 2 / v + np.log(2 * np.pi * v)) + 0.5 * x @ x

        found = reference.minimize(objective, np.zeros(len(names)), method="BFGS")
        return (reference.oral_two_compartment(*(typical_values * np.exp(sds * found.x)), dose,
                                               later), bool(np.abs(found.jac).max() < 1e-2))

    return typical, forecast


def score(scorer, subjects):
    """The source's two evaluations. Primary: typical predictions of every observation. Secondary:
    for each m, each subject's observations after its first m are predicted from its conditional mode
    given those m alone; the errors at one m are pooled, and the median over m is the summary."""
    typical, forecast = scorer
    primary = [typical(s["dose"], s["times"]) for s in subjects]
    observed = np.concatenate([s["values"] for s in subjects])
    out = {"primary": {"mse": reference.mse(np.concatenate(primary), observed),
                       "mrae": reference.mrae(np.concatenate(primary), observed)},
           "prefix": [], "searches": 0, "searches_not_converged": 0}
    for m in range(1, max(len(s["times"]) for s in subjects)):
        predicted, later = [], []
        for s in subjects:
            if len(s["times"]) <= m:
                continue
            p, converged = forecast(s["dose"], s["times"][:m], s["values"][:m], s["times"][m:])
            out["searches"] += 1
            out["searches_not_converged"] += not converged
            predicted.extend(p)
            later.extend(s["values"][m:])
        out["prefix"].append({"m": m, "records": len(later), "mse": reference.mse(predicted, later),
                              "mrae": reference.mrae(predicted, later)})
    out["secondary"] = {k: float(np.median([p[k] for p in out["prefix"]])) for k in ("mse", "mrae")}
    return out


# ------------------------------------------------------------------ smoke


def largest(a, b):
    """The largest difference, or the reason one side has no solution."""
    for side in (a, b):
        if isinstance(side, str):
            return side
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def check_right_hand_sides(mantra, folder):
    """Every writing of the model against the exact piecewise solution, and controls: a deliberately
    wrong equation must differ by far more than the tolerance."""
    rows, controls, grid = [], [], []
    tolerance = {"reference": 1e-9, "mantra": 1e-5, "nlmixr2": 1e-6}
    for seed in range(1, 6):
        values, dose = reference.initial_values(seed), 4.4
        exact = reference.exact_flow(values, dose, TIMES)[:, 1]
        smooth = reference.integrate(values, dose, TIMES, reference.scaled_softplus(SCALE))[:, 1]
        dense = mantra.simulate(models.dense_package(values, SCALE), dose)
        scalar = mantra.simulate(models.scalar_package(values, scale=SCALE), dose)
        effects = mantra.simulate(models.scalar_package(values, scale=SCALE, random=REDUCED), dose)
        r = nlmixr2(folder, "check", values, [], [], {"simulate_only": True}, 300)
        found = {
            "reference: adaptive solve against the exact ReLU solution":
                ("reference", largest(reference.integrate(values, dose, TIMES)[:, 1], exact)),
            "MANTRA, scalar relu, against the exact ReLU solution":
                ("mantra", largest(mantra.simulate(models.scalar_package(values, "relu"), dose), exact)),
            "MANTRA, scalar softplus, against the reference at the same scale":
                ("mantra", largest(scalar, smooth)),
            "MANTRA, scalar form with effects at zero, against the same without":
                ("mantra", largest(effects, scalar)),
            "MANTRA, four declared networks, against the scalar form":
                ("mantra", largest(dense, scalar)),
            "nlmixr2 (rxode2), ReLU, against the exact ReLU solution":
                ("nlmixr2", largest(r["start_prediction"], exact))}
        rows += [{"seed": seed, "check": k, "tolerance": tolerance[t],
                  "largest_difference": None if isinstance(d, str) else d,
                  "failure": d if isinstance(d, str) else None,
                  "passed": not isinstance(d, str) and d <= tolerance[t]}
                 for k, (t, d) in found.items()]
        for s in (0.1, 0.03, 0.01, 0.003):
            d = largest(reference.integrate(values, dose, TIMES, reference.scaled_softplus(s))[:, 1],
                        exact)
            grid.append({"seed": seed, "scale": s, "largest_difference": d,
                         "largest_concentration": float(np.max(np.abs(exact)))})
        for name, wrong in wrong_equations(values, dose).items():
            d = largest(wrong, exact)
            controls.append({"seed": seed, "control": name, "largest_difference": d,
                             "detected": d > 100 * tolerance["mantra"]})
    mechanistic = {k: v for k, (v, _) in models.MECHANISTIC.items()}
    d = largest(mantra.simulate(models.mechanistic_package(), 4.4, covariate=False),
                reference.oral_two_compartment(*mechanistic.values(), 4.4, TIMES))
    rows.append({"seed": None, "check": "MANTRA, two-compartment model, against a matrix exponential",
                 "largest_difference": d, "tolerance": 1e-8, "passed": d <= 1e-8})
    return {"checks": rows, "controls": controls, "smoothing": grid}


def wrong_equations(values, dose):
    from scipy.integrate import solve_ivp

    nets = reference.layers(values)

    def solve(f, start=(dose, 0.0)):
        return solve_ivp(f, (0, TIMES[-1]), start, method="DOP853", rtol=1e-9, atol=1e-11,
                         t_eval=TIMES).y[1]

    def flux(t, y):
        return reference.fluxes(nets, t, y[0], y[1])

    def absorbed(f):
        return dose * f["AT"] + f["AA"]

    def reversed_flux(t, y):
        f = flux(t, y)
        return [-absorbed(f), absorbed(f) - f["CC"] + dose * f["CT"]]

    def no_dose_factor(t, y):
        f = flux(t, y)
        return [-absorbed(f), f["AT"] + f["AA"] + f["CC"] + dose * f["CT"]]

    def absorption_reads_central(t, y):
        f = flux(t, y) | {"AA": reference.fluxes(nets, t, y[1], y[1])["AA"]}
        return [-absorbed(f), absorbed(f) + f["CC"] + dose * f["CT"]]

    def right(t, y):
        f = flux(t, y)
        return [-absorbed(f), absorbed(f) + f["CC"] + dose * f["CT"]]

    return {"elimination network's sign reversed": solve(reversed_flux),
            "dose factor missing from the central balance (the R script's comment)":
                solve(no_dose_factor),
            "absorption network reads the central state (the NONMEM file)":
                solve(absorption_reads_central),
            "dose counted twice": solve(right, (2 * dose, 0.0))}


def simulated_subjects():
    """Two subjects from the mechanistic model with 10% noise: the scoring's rehearsal data."""
    rng, times = np.random.default_rng(448), TIMES[2:7]
    out = []
    for k in range(2):
        p = [v * np.exp(0.2 * rng.standard_normal()) for v, _ in models.MECHANISTIC.values()]
        dose = 3.5 + 0.5 * k
        c = reference.oral_two_compartment(*p, dose, times)
        out.append({"id": k + 1, "dose": dose, "times": times,
                    "values": list(c * (1 + 0.1 * rng.standard_normal(len(c))))})
    return out


def check_scoring(fits):
    """The scoring on simulated subjects, and that a forecast cannot read a later observation."""
    subjects, out = simulated_subjects(), {}
    for name, scorer in fits.items():
        out[name] = score(scorer, subjects)
        altered = [dict(s, values=s["values"][:3] + [9.9] * (len(s["times"]) - 3)) for s in subjects]
        a, b = ([scorer[1](s["dose"], s["times"][:3], s["values"][:3], s["times"][3:])[0]
                 for s in group] for group in (subjects, altered))
        out[name]["forecast_unchanged_by_later_observations"] = bool(np.array_equal(a, b))
    return out


def variability_cost(mantra, values, subject):
    """One subject's LaplaceContinuous evaluation as the number of random effects grows."""
    rows = []
    order = REDUCED + [n for n in reference.NAMES if n not in REDUCED]
    for q in (2, 8, 16, 31, 62):  # stops at the first failure
        document, error, seconds = mantra.call(
            ["evaluate-population", mantra.write("cost.model.json", models.scalar_package(
                values, scale=SCALE, random=order[:q])),
             mantra.write("cost.events.json", models.event_document([subject]))], 120)
        rows.append({"effects": q, "seconds": seconds, "status": "failed" if error else "evaluated",
                     "reason": error, "objective": document and document["objective"]})
        if error:
            break
    return rows


def held(mantra, targets):
    return ["--held-request", mantra.write("held.json", {
        "schema_version": "mantra.held-parameter-request/v1alpha1", "held": targets})]


def fit_reduced(mantra, pooled, training, iterations, timeout, threads=4):
    """LaplaceContinuous with eight effects. The gradient is a fourth-order solve in every free weight,
    so the weights without an effect are held at the pooled fit's values."""
    package = models.scalar_package([pooled[n] for n in reference.NAMES], scale=SCALE, random=REDUCED)
    keep = [{"kind": "parameter", "id": n} for n in reference.NAMES if n not in REDUCED]
    return mantra.fit("reduced", package, training,
                      ["--optimizer", "lbfgs", "--max-iterations", str(iterations),
                       *held(mantra, keep)], timeout, True, threads)


# Where every fit with effects starts its residual SDs, in both tools. The pooled fit's own are not
# handed on: it ends with a proportional SD near 1e-6, and a fit that steps in its logarithm has
# almost no gradient there and stays, while one that steps in the SD itself leaves.
RESIDUAL_START = {"sigma_add": 0.5, "sigma_prop": 0.1}


def all_effects_package(pooled, activation):
    """The model with an additive effect on every weight, at the pooled estimates of the weights and
    `RESIDUAL_START`."""
    package = models.scalar_package([pooled[n] for n in reference.NAMES], activation, SCALE,
                                    random=reference.NAMES)
    for parameter in package["scientific_model"]["parameters"]:
        if parameter["id"] in ("SIGMA_ADD", "SIGMA_PROP"):
            parameter["value"] = RESIDUAL_START[parameter["id"].lower()]
    return package


def fit_all_effects(mantra, pooled, training, iterations, seed, timeout, threads=4,
                    activation="softplus"):
    """Every weight with its own additive effect, as the source. The objective is a variational bound,
    not a marginal likelihood, and fresh draws never give a convergence test."""
    package = all_effects_package(pooled, activation)
    rules = {"seed": seed, "family": {"kind": "mean_field"}, "draws": 2, "draw_rule": "fresh",
             "schedule": {"kind": "joint", "optimizer": "adam"},
             "posterior_optimizer": "natural_gradient",
             "adam": {"learning_rate": 0.02, "final_learning_rate": 0.002},
             "posterior_start": "prior", "iterations": iterations, "gradient_tolerance": 1e-3,
             "posterior_tolerance": 1e-5, "evaluation_draws": 20}
    return mantra.fit("all_effects", package, training,
                      ["--optimizer", "variational", "--population-objective",
                       "gaussian-variational-bound", "--ode-gradient", "checkpointed_adjoint",
                       "--variational-request", mantra.write("variational.json", rules)],
                      timeout, True, threads)


def fit_saem(mantra, pooled, training, schedule, seed, timeout, threads=4, activation="relu", prior=None):
    """MANTRA's SAEM on nlmixr2's settings: its relative solver tolerance (1e-6), three chains, two proposals of each of three kernels, a
    burn-in at step one, then steps 1/k, and its annealing of the variances (0.95 an iteration,
    over the first three quarters of the burn-in). No marginal objective is evaluated: ten subjects cannot support 62 variances'."""
    package = all_effects_package(pooled, activation)
    burn_in, averaging = schedule
    rules = {"seed": seed, "chains": 3, "sweeps_per_iteration": 1, "prior_independence_proposals": 2,
             "random_walk_proposals": 2, "coordinate_walk_passes": 2, "acceptance_target": 0.4,
             "adaptation_iterations": burn_in, "burn_in_iterations": burn_in,
             "accumulation_iterations": averaging, "step_exponent": 1.0,
             "retained_iterations": max(averaging, 1), "conditional_maximization_steps": 3,
             "stationarity_test": False, "stationarity_tolerance": 0.01, "marginal_evaluation": False}
    if round(0.75 * burn_in):
        rules["annealing"] = {"iterations": round(0.75 * burn_in), "factor": 0.95}
    name, under = ("mantra_saem", []) if prior is None else (
        "mantra_saem_prior", ["--population-prior", mantra.write("residual_prior.json", prior)])
    return mantra.fit(name, package, training,
                      ["--generic-ode-solver-value-only", "tsit45_jet",
                       "--generic-ode-rtol", "1e-6", "--optimizer", "saem",
                       "--population-objective", "stochastic-approximation-em",
                       "--saem-request", mantra.write("saem_request.json", rules), *under],
                      timeout, True, threads)


NO_START = {"status": "failed", "reason": "the pooled fit gave no start"}
ADJOINT = ["--optimizer", "lbfgs", "--ode-gradient", "checkpointed_adjoint"]


def smoke(args, mantra, folder):
    subjects = {s["id"]: s for s in theoph()}
    train, held = split(sorted(subjects), 0)
    training = [subjects[i] for i in train]
    print("right-hand sides", flush=True)
    report = {"right_hand_sides": check_right_hand_sides(mantra, folder)}
    report["initialization"] = [
        {"seed": seed, "convention": name, "active": reference.active_fractions(v)}
        for seed in range(1, 11) for name, v in (
            ("paper", reference.initial_values(seed)),
            ("r_script", reference.script_bias_convention(reference.initial_values(seed))))]
    report["split_0"] = {"train": train, "held_out": held}
    values = reference.initial_values(1)
    print("fits", flush=True)
    fits = {"mechanistic": mantra.fit("mechanistic", models.mechanistic_package(), training,
                                      ["--optimizer", "bfgs", "--max-iterations", "200"], 300, False),
            "population": mantra.fit("population", models.scalar_package(values, scale=SCALE),
                                     training, [*ADJOINT, "--max-iterations",
                                                str(args.iterations)], 850)}
    pooled = fits["population"].get("estimates", {}).get("parameters")
    fits["reduced"] = fit_reduced(mantra, pooled, training, args.reduced, 600) if pooled else NO_START
    fits["all_effects"] = (fit_all_effects(mantra, pooled, training, args.variational, 1, 850)
                           if pooled else NO_START)
    print("nlmixr2", flush=True)
    fits["nlmixr2_saem"] = nlmixr2(folder, "saem", values, reference.NAMES, training,
                                   {"nBurn": args.saem[0], "nEm": args.saem[1]}, 850)
    report["fits"] = fits
    print("cost", flush=True)
    report["variability_cost"] = variability_cost(mantra, values, training[0])
    print("scoring", flush=True)
    report["scoring_rehearsal"] = check_scoring(scorers(fits))
    report["curves"] = curves(fits, training)
    if args.baaz_work:
        import neural_published_baaz as baaz

        rows = baaz.theoph(WORK / "Theoph.csv")
        summary = json.loads((Path(args.baaz_run) / "summary.json").read_text())
        ours = baaz.recompute(args.baaz_run, rows, summary["requested_random_splits"])
        history = []
        for path in sorted(Path(args.baaz_run).glob("splits/*/training_history.csv")):
            with open(path, newline="") as f:
                history.append([float(r["duration"]) for r in csv.DictReader(f, delimiter=";")
                                if r["split"] == "train"])
        report["baaz_pilot"] = {
            "commit": baaz.LATER, "authors_summary": summary, "recomputed": ours,
            "largest_difference": max(abs(ours[k] - summary[k]) for k in ours
                                      if k in summary and isinstance(ours[k], float)),
            "epoch_seconds": [float(np.median(h)) for h in history],
            "paper_tag": baaz.probe_tag(args.baaz_work)}
    return report


def scorers(fits, activation="softplus"):
    """A scorer for every fit that ended with estimates; `activation` is MANTRA's fits' unit."""
    out = {}
    for name, effects in (("reduced", REDUCED), ("all_effects", reference.NAMES),
                          ("mantra_saem", reference.NAMES), ("mantra_saem_prior", reference.NAMES),
                          ("mechanistic", None)):
        fit = fits.get(name, {})
        if "estimates" in fit:
            p, omega = fit["estimates"]["parameters"], fit["estimates"]["omega"]
            sigmas = p["SIGMA_ADD"], p["SIGMA_PROP"]
            out[name] = (mechanistic_scorer(p, omega, *sigmas) if name == "mechanistic" else
                         neural_scorer(p, {n: omega[f"ETA_{n}"] ** 0.5 for n in effects}, *sigmas,
                                       activation, SCALE))
    for name in ("nlmixr2_saem", "nlmixr2_saem_raw_start"):
        saem = fits.get(name, {})
        if saem.get("status") != "completed_schedule":
            continue
        p, omega = saem["estimates"], saem["omega"]
        out[name] = neural_scorer(
            p, {n: omega[f"eta_{n}"] ** 0.5 for n in reference.NAMES}, p["add_sd"], p["prop_sd"],
            "relu", None)
    return out


def curves(fits, training):
    """Typical curves at the training subjects' mean dose, for the figure."""
    dose = float(np.mean([s["dose"] for s in training]))
    grid = np.linspace(0.05, 24.5, 200)
    lines = {}
    if "estimates" in fits["population"]:
        p = fits["population"]["estimates"]["parameters"]
        lines["population"] = reference.integrate(np.array([p[n] for n in reference.NAMES]), dose, grid,
                                                  reference.scaled_softplus(SCALE))[:, 1].tolist()
    for name, (typical, _) in scorers(fits).items():
        lines[name] = np.asarray(typical(dose, grid)).tolist()
    return {"dose": dose, "times": grid.tolist(), "typical": lines, "training": training}


# ------------------------------------------------------------------ full (refused until frozen)


DOSE = 4.56  # mg/kg, near the subjects' mean; every split's typical curve is drawn at it


def one(task):
    """One split: every arm fitted on its training subjects and scored on the others. Both tools' 62
    effect fits start at the same pooled estimates; nlmixr2 also runs from the raw starting weights."""
    binary, number, budget, key, subjects, *confirmation = task
    prior = confirmation[0] if confirmation else None
    folder = WORK / f"full/{key}/split_{number:02d}"
    done = folder / "result.json"
    if done.exists():
        return json.loads(done.read_text())
    train, held = split(sorted(subjects), number)
    training, testing = ([subjects[i] for i in group] for group in (train, held))
    seed, limit, threads = number + 1, budget["seconds"], budget["threads"]
    mantra, values = Mantra(binary, folder), reference.initial_values(seed)
    saem = {"nBurn": budget["saem"][0], "nEm": budget["saem"][1], "seed": seed, "cores": threads}
    fits = {"mechanistic": mantra.fit("mechanistic", models.mechanistic_package(), training,
                                      ["--optimizer", "bfgs", "--max-iterations", "500"], limit, False,
                                      threads),
            "population": mantra.fit("population", models.scalar_package(values, "relu"), training,
                                     [*ADJOINT, "--max-iterations", str(budget["population"])], limit,
                                     True, threads)}
    if prior is None:
        fits["nlmixr2_saem_raw_start"] = nlmixr2(folder, "saem_raw", values, reference.NAMES, training,
                                                 saem, limit)
    pooled = fits["population"].get("estimates", {}).get("parameters")
    if pooled:
        start = [pooled[n] for n in reference.NAMES]
        fits["nlmixr2_saem"] = nlmixr2(folder, "saem", start, reference.NAMES, training,
                                       saem | RESIDUAL_START, limit)
        fits["mantra_saem"] = fit_saem(mantra, pooled, training, budget["saem"], seed, limit, threads)
        if prior is None:
            fits["all_effects"] = fit_all_effects(mantra, pooled, training, budget["variational"], seed,
                                                  limit, threads, "relu")
        else:
            fits["mantra_saem_prior"] = fit_saem(mantra, pooled, training, budget["saem"], seed, limit,
                                                 threads, prior=prior)
    else:
        for name in ("nlmixr2_saem", "mantra_saem", "all_effects" if prior is None else "mantra_saem_prior"):
            fits[name] = NO_START
    result = {"split": number, "seed": seed, "train": train, "held_out": held, "fits": fits,
              "scores": {}, "training_scores": {}, "curves": {}, "observations": testing}
    grid = np.linspace(0.05, 24.5, 100)
    result["curve_times"] = grid.tolist()
    for name, scorer in scorers(fits, "relu").items():
        try:
            result["scores"][name] = score(scorer, testing)
            result["training_scores"][name] = score_typical(scorer, training)
            result["curves"][name] = np.asarray(scorer[0](DOSE, grid)).tolist()
        except (ArithmeticError, ValueError) as error:
            result["scores"][name] = {"status": "failed", "reason": str(error)}
    done.write_bytes(json.dumps(result).encode())
    return result


def score_typical(scorer, subjects):
    observed = np.concatenate([s["values"] for s in subjects])
    predicted = np.concatenate([scorer[0](s["dose"], s["times"]) for s in subjects])
    return {"mse": reference.mse(predicted, observed), "mrae": reference.mrae(predicted, observed)}


def verdict(runs, declared, tested=("mantra_saem", "all_effects")):
    """The declared rule for each of MANTRA's two fits of the network: in both evaluations, the median
    over splits of its error divided by each comparator's. A split without both scores is missing from
    the ratio and counted as failed."""
    failed = {name: sum("primary" not in r["scores"].get(name, {}) for r in runs)
              for name in (*tested, "nlmixr2_saem", "mechanistic")}
    out = {}
    for ours in tested:
        found = {}
        for other in ("nlmixr2_saem", "mechanistic"):
            for evaluation in ("primary", "secondary"):
                ratios = [r["scores"][ours][evaluation]["mse"] / r["scores"][other][evaluation]["mse"]
                          for r in runs if all(evaluation in r["scores"].get(n, {}) for n in (ours, other))]
                found[f"{other}/{evaluation}"] = {
                    "ratios": ratios, "median": float(np.median(ratios)) if ratios else None,
                    "within": bool(ratios) and float(np.median(ratios)) <= declared["ratio"]}
        usable = all(failed[n] <= declared["failed_splits"] for n in (ours, "nlmixr2_saem", "mechanistic"))
        out[ours] = {"comparisons": found, "usable": usable,
                     "holds_up": usable and all(c["within"] for c in found.values())}
    return {"arms": out, "failed_splits": failed}


def full(args, _mantra, _folder):
    plan = STUDY / "predeclared.json"
    declared = json.loads(plan.read_text())
    if declared["status"] != "frozen":
        raise SystemExit("predeclared.json is a draft: its margins and failure limits are not "
                         "reviewed, so no held-out subject may be scored")
    arm = declared["arm_a"]
    # A finished split is kept, and only for the same binary and the same plan.
    key = hashlib.sha256(Path(args.mantra).read_bytes() + plan.read_bytes()).hexdigest()[:12]
    subjects = {s["id"]: s for s in theoph()}
    tasks = [(args.mantra, n, arm["budget"], key, subjects) for n in arm["splits"]["numbers"]]
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        runs = list(pool.map(one, tasks))
    report = {"dose": DOSE, "runs": runs, "verdict": verdict(runs, arm["rule"])}
    if args.baaz_run:
        report["baaz"] = arm_b(args.baaz_run)
    return report


def confirmation(args):
    """The residual prior on new splits, by arm A's rule: a section beside arm A's record."""
    plan = STUDY / "predeclared.json"
    declared = json.loads(plan.read_text())
    if declared["status"] != "frozen":
        raise SystemExit("predeclared.json is a draft")
    arm, again = declared["arm_a"], declared["arm_a_confirmation"]
    key = hashlib.sha256(Path(args.mantra).read_bytes() + plan.read_bytes()).hexdigest()[:12]
    subjects = {s["id"]: s for s in theoph()}
    tasks = [(args.mantra, n, arm["budget"], key, subjects, again["prior"]) for n in again["splits"]["numbers"]]
    start = time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        runs = list(pool.map(one, tasks))
    return stamp({}, ROOT) | {"runs": runs, "seconds": time.monotonic() - start,
                              "verdict": verdict(runs, arm["rule"], ("mantra_saem_prior", "mantra_saem"))}


CURVATURE_SECONDS = 600


def out_of_time(*_):
    raise TimeoutError(f"stopped at the limit of {CURVATURE_SECONDS} s of processor time")


def curvature_of(task):
    """The smallest eigenvalue, at one training subject's conditional mode, of the Hessian of its
    conditional objective in the coordinates where the prior is the identity: MANTRA's own audit
    statistic (`conditional_hessian_audit`), here in NumPy from central differences of the gradient. A subject past `CURVATURE_SECONDS`
    of processor time is a row with that reason."""
    split_number, name, subject, values, sds, sigmas = task
    sd = np.array(list(sds.values()))
    where = [reference.NAMES.index(n) for n in sds]
    scale = SCALE if name != "nlmixr2_saem" else None
    row = {"split": split_number, "fit": name, "subject": subject["id"]}
    signal.signal(signal.SIGPROF, out_of_time)
    signal.setitimer(signal.ITIMER_PROF, CURVATURE_SECONDS)
    try:
        eta, _, converged = reference.conditional_mode(values, sds, *sigmas, subject, "relu", scale)

        def gradient(x):
            full = np.array(values, float)
            full[where] += sd * x
            c, dc = reference.predict_with_sensitivities(full, subject["dose"], subject["times"],
                                                         "relu", scale)
            v, r = sigmas[0]**2 + (sigmas[1] * c)**2, c - np.asarray(subject["values"], float)
            return ((r / v + sigmas[1]**2 * c / v * (1 - r**2 / v)) @ dc)[where] * sd + x

        at, h = eta / sd, 1e-4
        columns = [(gradient(at + h * e) - gradient(at - h * e)) / (2 * h) for e in np.eye(len(sd))]
        hessian = np.array(columns)
        return row | {"mode_converged": converged, "smallest": float(np.linalg.eigvalsh(
            (hessian + hessian.T) / 2)[0]), "asymmetry": float(np.abs(hessian - hessian.T).max()
                                                               / np.abs(hessian).max())}
    except (ArithmeticError, ValueError, TimeoutError) as error:
        return row | {"reason": str(error)}
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)


def start_of(task):
    """One start of one split: arm A's four fits of the network from the starting weights of
    `weights_seed`, the algorithms' own seeds unchanged, each fit's peak memory measured."""
    binary, number, weights_seed, budget, subjects = task
    folder = WORK / f"starts/split_{number:02d}_start_{weights_seed}"
    train, held = split(sorted(subjects), number)
    training, testing = ([subjects[i] for i in group] for group in (train, held))
    seed, limit, threads = number + 1, budget["seconds"], budget["threads"]
    mantra, values = Mantra(binary, folder, True), reference.initial_values(weights_seed)
    fits = {"population": mantra.fit("population", models.scalar_package(values, "relu"), training,
                                     [*ADJOINT, "--max-iterations", str(budget["population"])], limit,
                                     True, threads)}
    pooled = fits["population"].get("estimates", {}).get("parameters")
    if pooled:
        saem = {"nBurn": budget["saem"][0], "nEm": budget["saem"][1], "seed": seed, "cores": threads}
        fits["nlmixr2_saem"] = nlmixr2(folder, "saem", [pooled[n] for n in reference.NAMES],
                                       reference.NAMES, training, saem | RESIDUAL_START, limit, True)
        fits["mantra_saem"] = fit_saem(mantra, pooled, training, budget["saem"], seed, limit, threads)
        fits["all_effects"] = fit_all_effects(mantra, pooled, training, budget["variational"], seed,
                                              limit, threads, "relu")
    scores = {}
    for name, scorer in scorers(fits, "relu").items():
        try:
            scores[name] = score(scorer, testing)
        except (ArithmeticError, ValueError) as error:
            scores[name] = {"status": "failed", "reason": str(error)}
    kept = ("status", "stop", "reason", "seconds", "peak_rss_bytes", "objective", "iterations", "estimates")
    return {"split": number, "weights_seed": weights_seed, "recorded_start": weights_seed == seed,
            "fits": {n: {k: f[k] for k in kept if k in f} for n, f in fits.items()}, "scores": scores}


def additions(args):
    """Added after arm A's result, with no rule: the conditional Hessians at its recorded estimates,
    and three starting points on its first three splits, with each fit's peak memory."""
    budget = json.loads((STUDY / "predeclared.json").read_text())["arm_a"]["budget"]
    recorded = json.loads(report_path(STUDY / "reports", "neural_published", "full").read_text())["runs"]
    subjects = {s["id"]: s for s in theoph()}
    tasks = []
    for run in recorded:
        for name in ("mantra_saem", "all_effects", "nlmixr2_saem"):
            fit = run["fits"][name]
            if "estimates" not in fit or (name == "nlmixr2_saem" and fit["status"] != "completed_schedule"):
                continue
            theirs = name == "nlmixr2_saem"
            p = fit["estimates"] if theirs else fit["estimates"]["parameters"]
            omega = fit["omega"] if theirs else fit["estimates"]["omega"]
            sds = {n: omega[("eta_" if theirs else "ETA_") + n] ** 0.5 for n in reference.NAMES}
            sigmas = (p["add_sd"], p["prop_sd"]) if theirs else (p["SIGMA_ADD"], p["SIGMA_PROP"])
            tasks += [(run["split"], name, subjects[i], [p[n] for n in reference.NAMES], sds, sigmas)
                      for i in run["train"]]
    numbers, offsets = (0, 1, 2), (0, 100, 200)
    if args.quick:
        tasks, numbers, offsets = tasks[::60], (0,), (100,)
        budget = budget | {"saem": [20, 10], "variational": 20, "population": 20}
    start = time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(3 * args.workers) as pool:
        curvature = []
        for row in pool.map(curvature_of, tasks):
            curvature.append(row)
            if "reason" in row or len(curvature) % 30 == 0:
                print(f"curvature {len(curvature)} of {len(tasks)}: {row}", flush=True)
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        starts = list(pool.map(start_of, [(args.mantra, n, n + 1 + o, budget, subjects)
                                          for n in numbers for o in offsets]))
    return stamp({}, ROOT) | {"starts": starts, "curvature": curvature, "flag_below": 0.3,
                              "curvature_seconds": CURVATURE_SECONDS,
                              "budget": budget, "seconds": time.monotonic() - start}


def conventional_split(task):
    """The two-compartment model on one of arm B's splits: [observed, predicted] of the hidden records,
    in the order arm B's predictions have, or the reason there is none."""
    binary, number, held, subjects = task
    mantra = Mantra(binary, WORK / f"conventional/split_{number:02d}")
    training = [s for i, s in sorted(subjects.items()) if i not in held]
    fit = mantra.fit("mechanistic", models.mechanistic_package(), training,
                     ["--optimizer", "bfgs", "--max-iterations", "300"], 600, False, 1)
    if fit["status"] == "failed":
        return {"split": number, "reason": fit["reason"]}
    p = fit["estimates"]["parameters"]
    scorer = mechanistic_scorer(p, fit["estimates"]["omega"], p["SIGMA_ADD"], p["SIGMA_PROP"])
    pairs = []
    try:
        for s in (subjects[i] for i in held):
            times, values = np.array(s["times"]), np.array(s["values"])
            predicted, _ = scorer[1](s["dose"], times[:-3], values[:-3], times[-3:])
            pairs += [[float(y), float(f)] for y, f in zip(values[-3:], predicted, strict=True)]
    except (ArithmeticError, ValueError) as error:
        return {"split": number, "reason": str(error)}
    return {"split": number, "observed_and_predicted": pairs}


def conventional(args):
    """Added after arm B's result (predeclared.json says so): a compartment model on its 100 splits."""
    held = json.loads((STUDY / "predeclared.json").read_text())["arm_b"]["splits"]["held_out"]
    subjects = {s["id"]: s for s in theoph()}
    tasks = [(args.mantra, n, [int(i) for i in (held[n] if isinstance(held, list) else held[str(n)])], subjects)
             for n in range(len(held))]
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        return stamp({}, ROOT) | {"splits": list(pool.map(conventional_split, tasks))}


def arm_b(run_dir):
    """Arm B from its finished run directory, with a stamp of its own: it uses no MANTRA binary."""
    import neural_published_baaz as baaz

    return stamp({"commit": baaz.LATER}, ROOT) | {
        "recomputed": baaz.recompute(run_dir, baaz.theoph(WORK / "Theoph.csv"), baaz.SPLITS)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_mode_argument(parser)
    parser.add_argument("--mantra", default=str(ROOT / "target/release/mantra"))
    parser.add_argument("--iterations", type=int, default=300, help="smoke: population iterations")
    parser.add_argument("--reduced", type=int, default=5, help="smoke: Laplace iterations")
    parser.add_argument("--variational", type=int, default=100, help="smoke: Adam steps")
    parser.add_argument("--saem", type=int, nargs=2, default=(60, 30), help="smoke: burn-in, EM")
    parser.add_argument("--baaz-work", help="smoke: the directory `neural_published_baaz.py` prepared")
    parser.add_argument("--baaz-run", help="the directory of its finished run")
    parser.add_argument("--only-baaz", action="store_true",
                        help="full: add arm B to the recorded report and leave arm A as it was recorded")
    parser.add_argument("--only", choices=("confirmation", "conventional", "additions"),
                        help="full: run one later section and leave the rest of the report as recorded")
    parser.add_argument("--quick", action="store_true",
                        help="with --only additions: one short start and a few subjects, printed and not recorded")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.only_baaz:
        path = report_path(STUDY / "reports", "neural_published", "full")
        report = json.loads(path.read_text()) | {"baaz": arm_b(args.baaz_run)}
        path.write_bytes((json.dumps(report, indent=1) + "\n").encode())
        print(path)
        return
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if args.only:
        path = report_path(STUDY / "reports", "neural_published", "full")
        found = {"confirmation": confirmation, "conventional": conventional,
                 "additions": additions}[args.only](args)
        if args.quick:
            print(json.dumps(found, indent=1))
            return
        report = json.loads(path.read_text()) | {args.only: found}
        path.write_bytes((json.dumps(report, indent=1) + "\n").encode())
        print(path)
        return
    folder = WORK / args.mode
    folder.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    body = (smoke if args.mode == "smoke" else full)(args, Mantra(args.mantra, folder), folder)
    report = stamp({"schema": "mantra.neural-published/v1", "issue": 448, "mode": args.mode}, ROOT)
    report |= body | {"seconds": time.monotonic() - start}
    path = report_path(STUDY / "reports", "neural_published", args.mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(path)


if __name__ == "__main__":
    main()
