"""Issues #55 and #177: what each way to fit a neural ODE with random effects costs and buys.

Two parts, each arm's last point scored by the same importance-sampling evaluation:

- `hybrid`: simulated data sets of a one-compartment model whose whole elimination is a network of the
  amount and of renal function. The true elimination, variances and held-out scores are known.
- `theophylline`: a latent neural ODE on R's Theoph data, on the splits of the EB-VAE authors' own
  program, which hides each held-out subject's last three observations. Their recorded predictions
  (`validation/neural_published`) are read, never rerun.

    python3 validation/scripts/neural_inference_evidence.py --mode smoke|full [--mantra PATH] [--workers N]

A finished piece is kept under `target/neural_inference/<mode>/<key>`, for the same program and plan.
"""

import argparse
import concurrent.futures
import copy
import hashlib
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

import neural_published_evidence as published
import neural_published_models as m
import numpy as np
from evidence_provenance import stamp
from evidence_tier import add_mode_argument, report_path
from network_eval import evaluate as network_values

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "validation/neural_inference"
WORK = ROOT / "target/neural_inference"
ONE = {"symbol": "1"}
# One stepper at every derivative order for every fit, so an arm's cost is its own and not its
# solver default's. Scoring keeps the default solver: it checks a fit with another integrator.
SOLVER = [x for order in ("value-only", "first-order", "second-order", "higher-order")
          for x in (f"--generic-ode-solver-{order}", "vern7_jet")]
BOUND = ["--population-objective", "gaussian-variational-bound", "--optimizer", "variational"]

# ------------------------------------------------------------------------------------------------
# Models


def parameter(name, value, unit="1", domain="real", role="structural"):
    return {"id": name, "value": float(value), "unit": {"symbol": unit}, "domain": domain, "role": role}


def network(name, inputs, hidden, outputs, seed, output_gain):
    """`(declaration, weights)`: tanh layers, Glorot-uniform weights, the last layer's scaled down so
    that the untrained network is nearly flat."""
    rng, sizes, weights, layers = np.random.default_rng(seed), [len(inputs), *hidden, len(outputs)], [], []

    def slot(ident, value):
        weights.append(parameter(ident, value))
        return {"parameter": ident}

    for level, (reads, width) in enumerate(zip(sizes, sizes[1:])):
        last = level == len(sizes) - 2
        bound = math.sqrt(6 / (reads + width)) * (output_gain if last else 1)
        layers.append({
            "kind": "dense", "width": width, "activation": "identity" if last else "tanh",
            "weights": [slot(f"{name}_L{level + 1}_W{i + 1}_{j + 1}", rng.uniform(-bound, bound))
                        for i in range(width) for j in range(reads)],
            "bias": [slot(f"{name}_L{level + 1}_B{i + 1}", 0) for i in range(width)]})
    return {"id": name, "layers": layers,
            "inputs": [{"id": i, "unit": {"symbol": u}, "center": c, "scale": s} for i, u, c, s in inputs],
            "outputs": [{"id": i, "unit": {"symbol": u}, "transform": t, "offset": 0.0, "scale": s}
                        for i, u, t, s in outputs]}, weights


def call(name, output, *inputs):
    return {"op": "network", "network": name, "output": output, "inputs": list(inputs)}


def state(name):
    return {"op": "state", "id": name}


TRUTH = {"KLIN": 0.05, "VMAX": 8.0, "KM": 20.0, "V": 20.0, "KA": 1.0, "SIGMA_ADD": 0.1, "SIGMA_PROP": 0.1}
TRUE_VARIANCES = {"ETA_KE": 0.09, "ETA_V": 0.04}


def true_rate(amount, renal):
    """The true elimination rate constant (1/h), which the network has to learn."""
    return TRUTH["KLIN"] + TRUTH["VMAX"] * np.sqrt(np.asarray(renal) / 60) / (TRUTH["KM"] + np.asarray(amount))


def hybrid_package(kind, seed=1, hidden=(8,)):
    """Absorption and volume are written out; elimination is `k(amount, renal function) exp(eta)`."""
    amount, renal = state("Central"), {"op": "covariate", "id": "RENAL"}
    networks = None
    if kind == "truth":
        values, variances = TRUTH, TRUE_VARIANCES
        parameters = [parameter("KLIN", values["KLIN"], "1/h", "positive"),
                      parameter("VMAX", values["VMAX"], "mg/h", "positive"),
                      parameter("KM", values["KM"], "mg", "positive")]
        ratio = m.over(renal, {"op": "individual", "id": "RENAL_REF"})
        rate = m.plus(m.fixed("KLIN"), m.over(m.times(m.fixed("VMAX"), {"op": "sqrt", "arg": ratio}),
                                              m.plus(m.fixed("KM"), amount)))
    elif kind == "linear":
        # What an analyst without the network would write: a clearance linear in the amount.
        values, variances = dict(TRUTH, V=30.0, KA=0.6, SIGMA_ADD=0.3, SIGMA_PROP=0.2), {"ETA_KE": 0.2, "ETA_V": 0.2}
        parameters = [parameter("K", 0.15, "1/h", "positive"), parameter("K_RENAL", 0.3)]
        ratio = m.over(renal, {"op": "individual", "id": "RENAL_REF"})
        rate = m.times(m.fixed("K"), {"op": "pow", "base": ratio, "exponent": m.fixed("K_RENAL")})
    else:
        values, variances = dict(TRUTH, V=30.0, KA=0.6, SIGMA_ADD=0.3, SIGMA_PROP=0.2), {"ETA_KE": 0.2, "ETA_V": 0.2}
        declared, parameters = network("RATE", [("A", "mg", 60, 60), ("RENAL", "mL/min", 60, 30)], list(hidden),
                                       [("K", "1/h", "positive", 0.3)], seed, 0.1)
        networks, rate = [declared], call("RATE", "K", amount, renal)
    parameters += [parameter("V", values["V"], "L", "positive"), parameter("KA", values["KA"], "1/h", "positive")]
    individuals = [
        {"id": "RENAL_REF", "unit": {"symbol": "mL/min"}, "expression": m.number(60)},
        {"id": "KE_FACTOR", "unit": ONE, "expression": m.exp(m.eta("ETA_KE"))},
        {"id": "V_i", "unit": {"symbol": "L"}, "expression": m.times(m.fixed("V"), m.exp(m.eta("ETA_V")))},
        {"id": "KA_i", "unit": {"symbol": "1/h"}, "expression": m.fixed("KA")}]
    absorbed = m.times(m.individual("KA_i"), state("Depot"))
    component = {
        "kind": "generic_ode", "id": "PK", "compartments": ["Depot", "Central"],
        "state_units": {"Depot": {"symbol": "mg"}, "Central": {"symbol": "mg"}},
        "derivatives": [m.times(m.number(-1), absorbed),
                        m.minus(absorbed, m.times(rate, m.individual("KE_FACTOR"), amount))],
        "dosing": {"mode": "routes", "iv": {"compartment": "Central"},
                   "extravascular": {"kind": "direct", "compartment": "Depot"}}}
    document = m.package(f"hybrid-{kind}", parameters, variances, individuals, component,
                         ["pk.generic_ode", "route.iv", "route.extravascular"]
                         + (["model.neural_network"] if networks else []), networks)
    science = document["scientific_model"]
    del science["random_effects"][0]["structure"]
    science["interface"] = {"inputs": [], "outputs": [{
        "id": "CONC", "unit": {"symbol": "mg/L"}, "expression": m.over(amount, m.individual("V_i"))}]}
    science["endpoints"][0]["prediction"] = {"output": {"id": "CONC"}}
    for p in science["parameters"]:
        if p["id"] in ("SIGMA_ADD", "SIGMA_PROP"):
            p["value"] = values[p["id"]]
    return document


HYBRID_TIMES = (0.5, 1, 2, 4, 6, 9, 12, 18)
HYBRID_DOSES = ((30.0, 400.0), (120.0, 30.0), (400.0, 120.0))


def hybrid_design(subjects, first=0):
    """Every subject takes an intravenous and, a day later, an oral dose of another size."""
    records = []
    for i in range(first, first + subjects):
        renal = round(30 + 90 * math.fmod(0.5 + (i + 1) * 0.6180339887498949, 1), 1)
        common = {"subject": f"s{i + 1:04d}"}
        records.append(common | {"time": 0.0, "order": None, "kind": "covariate_value", "covariate": "RENAL",
                                 "value": renal})
        for start, route, amount in zip((0.0, 24.0), ("iv", "extravascular"), HYBRID_DOSES[i % 3]):
            records.append(common | {"time": start, "order": 0, "kind": "dose", "administration": route,
                                     "amount": amount})
            records += [common | {"time": start + t, "order": None, "kind": "observation", "value": 0.0}
                        for t in HYBRID_TIMES]
    for row, record in enumerate(records):
        record["source_row"] = row
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records,
            "covariates": [{"id": "RENAL", "value": {"type": "numeric", "unit": "mL/min", "lower": 5.0,
                                                     "upper": 150.0}, "missingness": {"policy": "forbidden"}}]}


TRANSFER_TIMES, TRANSFER_INTERVAL, TRANSFER_DOSES = (0.5, 1.5, 3, 5, 7.5), 8.0, 5


def transfer_design(subjects, first=9000):
    """A regimen no arm is fitted to: five oral doses, one every eight hours, at one size a subject.
    Issue #448's third benchmark asks for it; the clinical data it names are not public."""
    records = []
    for i in range(first, first + subjects):
        renal = round(30 + 90 * math.fmod(0.5 + (i + 1) * 0.6180339887498949, 1), 1)
        common = {"subject": f"s{i + 1:04d}"}
        records.append(common | {"time": 0.0, "order": None, "kind": "covariate_value", "covariate": "RENAL",
                                 "value": renal})
        for dose in range(TRANSFER_DOSES):
            start = dose * TRANSFER_INTERVAL
            records.append(common | {"time": start, "order": 0, "kind": "dose", "administration": "extravascular",
                                     "amount": (60.0, 120.0, 200.0)[i % 3]})
            records += [common | {"time": start + t, "order": None, "kind": "observation", "value": 0.0}
                        for t in TRANSFER_TIMES]
    for row, record in enumerate(records):
        record["source_row"] = row
    return dict(hybrid_design(0), records=records)


def first_interval(design):
    """What a forecast may read: the records of the first dosing interval."""
    return dict(design, records=[r for r in design["records"] if r["time"] < TRANSFER_INTERVAL])


def transfer(program, name, model, design):
    """Later doses predicted from the first interval: each subject's effects at its conditional mode
    given that interval, the error on the log scale over every later observation."""
    try:
        effects = modes(program, f"{name}.transfer", model, program.file("transfer.shown.json", first_interval(design)))
        predicted = forecasts(program, f"{name}.transfer", model, program.file("transfer.asked.json", dict(
            design, records=[r | {"value": 0.0} if r["kind"] == "observation" else r for r in design["records"]])), effects)
    except RuntimeError as error:
        return {"status": "failed", "reason": str(error)[-300:]}
    pairs = [(r["subject"], r["time"], r["value"], predicted[(r["subject"], round(r["time"], 4))])
             for r in design["records"] if r["kind"] == "observation" and r["time"] >= TRANSFER_INTERVAL]
    usable = [p for p in pairs if p[2] > 0 and p[3] > 0]
    errors = [math.log(p[3] / p[2]) for p in usable]
    return {"status": "ok", "observations": len(pairs), "not_positive": len(pairs) - len(usable),
            "rmse_log": float(np.sqrt(np.mean(np.square(errors)))), "bias_log": float(np.mean(errors)),
            "pairs": [list(p) for p in pairs]}


def latent_package(seed=1, hidden=(16, 16)):
    """The concentration is one state of a two-state network whose start and dynamics read three
    random effects: nothing in it is a pharmacokinetic parameter. The dose enters as an input."""
    declared, weights = network(
        "F", [("Z1", "1", 4, 4), ("Z2", "1", 0, 1), ("K1", "1", 0, 1), ("K2", "1", 0, 1), ("D", "1", 4.5, 1)],
        list(hidden), [("R1", "1", "identity", 4), ("R2", "1", "identity", 1)], seed, 0.1)
    start = parameter("G0", 0.5, "mg/L", "positive")
    individuals = m.shared_definitions() + [
        {"id": "K1_i", "unit": ONE, "expression": m.eta("K1")},
        {"id": "K2_i", "unit": ONE, "expression": m.eta("K2")},
        {"id": "C0_i", "unit": {"symbol": "mg/L"}, "expression": m.times(m.fixed("G0"), m.exp(m.eta("K0")))}]

    def read(output):
        return call("F", output, m.input_of("central"), state("Z2"), m.individual("K1_i"), m.individual("K2_i"),
                    m.DOSE)

    hour = m.individual("ONE_H")
    component = {
        "kind": "generic_ode", "id": "PK", "compartments": ["Central", "Z2", "Depot"],
        "state_units": {"Z2": ONE, "Depot": {"symbol": "mg/kg"}},
        "derivatives": [m.times(m.over(m.individual("ONE_MG_PER_L"), hour), read("R1")), m.over(read("R2"), hour),
                        m.over(m.times(m.number(-1), state("Depot")), hour)],
        "initial_state": {"Central": {"source": "individual", "id": "C0_i"}},
        "dosing": {"mode": "routes", "extravascular": {"kind": "direct", "compartment": "Depot"}}}
    document = m.package("latent-neural-ode", [*weights, start], {"K0": 0.25, "K1": 1.0, "K2": 1.0}, individuals,
                         component, ["pk.generic_ode", "route.extravascular", "model.neural_network"], [declared])
    del document["scientific_model"]["random_effects"][0]["structure"]
    for p in document["scientific_model"]["parameters"]:
        if p["id"] == "SIGMA_ADD":
            p["value"] = 0.3
    return document


# ------------------------------------------------------------------------------------------------
# Requests


def variational(seed, **changes):
    return {"seed": seed, "family": {"kind": "structured"}, "draws": 16, "draw_rule": "fixed",
            "schedule": {"kind": "profiled", "posterior_steps": 10}, "posterior_optimizer": "natural_gradient",
            "adam": {"learning_rate": 0.01, "final_learning_rate": 0.0005}, "posterior_start": "laplace",
            "iterations": 200, "gradient_tolerance": 1e-3, "posterior_tolerance": 1e-5,
            "evaluation_draws": 200} | changes


def amortized(seed, iterations, pretraining, warmup, **changes):
    encoder = {"observation_input": "typical_difference", "reads_doses": False, "initial_sd": 0.1,
               "adam": {"learning_rate": 0.002, "final_learning_rate": 0.0002},
               "pretraining_iterations": pretraining, "warmup_iterations": warmup, "gap_steps": 20}
    return variational(seed, draws=4, draw_rule="fresh", schedule={"kind": "joint", "optimizer": "adam"},
                       posterior_start="prior", iterations=iterations, amortization=encoder | changes)


def importance_em(iterations):
    rules = json.loads((ROOT / "docs/requests/importance-em-mode-refreshed-normal.json").read_text())
    rules |= {"draws": 50, "iterations": iterations, "conditional_maximization": "first_order",
              "conditional_maximization_steps": 10}
    rules["ascent"]["maximum_draws"] = 1000
    return rules


IMPORTANCE = {"seed": 9, "draws": 2000, "proposal": {"kind": "student_t", "degrees_of_freedom": 4.0},
              "proposal_scale": 1.0, "minimum_effective_sample_size": 100.0, "population_updates": 0}


def hybrid_arms(b, seed):
    """{arm: (flags, request flag, request)} for the budgets `b`."""
    likelihood = lambda name, *more: (["--optimizer", name, "--max-iterations", str(b["laplace"]), *more],  # noqa: E731
                                      None, None)
    bound = lambda **k: (BOUND, "--variational-request", variational(seed, iterations=b["variational"], **k))  # noqa: E731
    return {
        "laplace_bfgs": likelihood("bfgs"),
        "laplace_contracted": likelihood("bfgs", "--ode-gradient", "contracted_adjoint"),
        "laplace_rbfgs": likelihood("rbfgs"),
        "laplace_alternating": likelihood("lbfgs", "--block-schedule", "20,5"),
        "importance_em": (["--optimizer", "importance-em", "--population-objective", "importance-sampling-em"],
                          "--importance-em-request", importance_em(b["em"])),
        "bound_mean_field": bound(family={"kind": "mean_field"}),
        "bound_low_rank": bound(family={"kind": "low_rank", "rank": 1}, posterior_optimizer="lbfgs"),
        "bound_structured": bound(),
        "bound_natural_gradient": (BOUND, "--variational-request", variational(
            seed, iterations=b["stochastic"], draw_rule="fresh", draws=4, posterior_start="laplace",
            schedule={"kind": "joint", "optimizer": "natural_gradient_adam"})),
        "amortized": (BOUND, "--variational-request", amortized(
            seed, b["stochastic"], b["pretraining"], b["stochastic"] // 4, reads_doses=True,
            covariates=["RENAL"])),
    }


HELD_PRIOR = {"schema_version": "mantra.held-parameter-request/v1alpha1",
              "held": [{"kind": "random_effect_group", "block": "IIV", "effects": ["K0", "K1", "K2"]}]}


def theophylline_arms(b, seed):
    """Every arm at the plan's training length, and the three main ones at the longer one."""
    long = _theophylline_arms(b | {"stochastic": b["stochastic_long"]}, seed)
    return _theophylline_arms(b, seed) | {f"{a}_long": long[a] for a in
                                          ("learned_prior", "fixed_prior", "free_posteriors")}


def _theophylline_arms(b, seed):
    s, p, w = b["stochastic"], b["pretraining"], b["stochastic"] // 4
    request = "--variational-request"
    return {
        "learned_prior": (BOUND, request, amortized(seed, s, p, w), None),
        "fixed_prior": (BOUND, request, amortized(seed, s, p, w), HELD_PRIOR),
        "free_posteriors": (BOUND, request, variational(
            seed, draws=4, draw_rule="fresh", iterations=s, posterior_start="laplace",
            schedule={"kind": "joint", "optimizer": "natural_gradient_adam"}), None),
        "no_pretraining": (BOUND, request, amortized(seed, s, 0, w), None),
        "no_warmup": (BOUND, request, amortized(seed, s, p, 0), None),
        "raw_input": (BOUND, request, amortized(seed, s, p, w, observation_input="raw"), None),
    }


# ------------------------------------------------------------------------------------------------
# Runs


class Program:
    def __init__(self, path, folder, threads):
        self.path, self.folder, self.threads = str(path), Path(folder), threads
        self.folder.mkdir(parents=True, exist_ok=True)

    def file(self, name, document):
        path = self.folder / name
        path.write_bytes(json.dumps(document).encode())
        return str(path)

    def run(self, args, limit):
        """`(document or None, reason, cost)`. A failure is a row of the report, never an exception."""
        start = time.monotonic()
        command = ["/usr/bin/time", "-l", self.path, *map(str, args)]
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=limit)
        except subprocess.TimeoutExpired:
            return None, f"over the limit of {limit} s", {"seconds": time.monotonic() - start}
        cpu = re.search(r"([\d.]+) user", done.stderr)
        memory = re.search(r"(\d+)\s+maximum resident", done.stderr)
        cost = {"seconds": time.monotonic() - start, "cpu_seconds": float(cpu[1]) if cpu else None,
                "peak_bytes": int(memory[1]) if memory else None}
        if done.returncode:
            text = re.sub(r"\n\s+[\d.]+ real[\s\S]*", "", done.stderr).strip()
            return None, text.replace(f"{self.folder}/", "").replace(f"{ROOT}/", "")[-400:], cost
        return json.loads(done.stdout), None, cost

    def fit(self, name, model, events, arm, limit, prior=None):
        """One arm's fit: its cost, how it stopped, and the fitted package."""
        flags, option, request, held = (*arm, None)[:4]
        args = ["fit", self.file(f"{name}.model.json", model), events, "--no-uncertainty", "--threads",
                self.threads, *flags]
        if option:
            args += [option, self.file(f"{name}.request.json", request)]
        if held:
            args += ["--held-request", self.file(f"{name}.held.json", held)]
        if prior:
            args += ["--population-prior", prior]
        args += SOLVER
        if "variational" in flags:
            args += ["--ode-gradient", "checkpointed_adjoint"]
        document, reason, cost = self.run(args, limit)
        if document is None:
            return {"status": "failed", "reason": reason, "cost": cost}
        found = result_of(document)
        fitted = copy.deepcopy(model)
        fitted["scientific_model"] = found["model"]
        self.file(f"{name}.fitted.json", fitted)
        return {"status": "ok", "cost": cost, "stop": found.get("stop") or found.get("stop_reason"),
                "converged": found["converged"], "iterations": len(found["iterations"]),
                "own_objective": found.get("objective"),
                "notes": found.get("boundary_diagnostics", []), "fitted": fitted,
                "encoder": found.get("amortized_encoder"),
                "amortization_gap": (found.get("amortization_gap") or {}).get("total")}

    def score(self, name, model, events, limit, draws=2000):
        """-ln L of a data set at a fitted point, by importance sampling: every arm's one yardstick."""
        rules = self.file("importance.json", IMPORTANCE | {"draws": draws})
        document, reason, _ = self.run(
            ["fit", self.file(f"{name}.scored.json", model), events, "--threads", self.threads, "--optimizer",
             "importance-sampling", "--population-objective", "importance-sampling-continuous",
             "--importance-request", rules], limit)
        if document is None:
            return {"status": "failed", "reason": reason}
        found = result_of(document)
        return {"status": "ok", **{k: found.get(k) for k in
                                   ("objective", "standard_error", "qualified", "smallest_effective_sample_size")}}


def result_of(document):
    payload = document.get("payload", document)
    if "model" in payload:
        return payload
    return next(v for v in payload.values() if isinstance(v, dict) and "model" in v)


def count(model):
    return len(model["scientific_model"]["parameters"])


def values_of(model):
    return {p["id"]: p["value"] for p in model["scientific_model"]["parameters"]}


def covariance_of(model):
    return model["scientific_model"]["random_effects"][0]["covariance"]


def simulated(program, model, design, seed, replicates=1):
    document, reason, _ = program.run(["simulate", model, design, "--seed", seed, "--replicates", replicates,
                                       "--with-variability", "--threads", program.threads], 600)
    if document is None:
        raise RuntimeError(reason)
    return document


def replicate_values(document):
    """{source row: every replicate's simulated observation}."""
    out = {}
    for replicate in document.get("replicates", [document]):
        for r in replicate.get("records") or []:
            out.setdefault(r["source_row"], []).append(r["simulated_observation"])
    return out


def coverage(program, name, model, events, observed, replicates, level=0.9):
    """The share of observations of new subjects inside the fitted model's prediction interval."""
    try:
        drawn = replicate_values(simulated(program, program.file(f"{name}.vpc.json", model), events, 77, replicates))
    except RuntimeError as error:
        return {"status": "failed", "reason": str(error)[-300:]}
    edge = (1 - level) / 2
    inside = [np.quantile(drawn[row], edge) <= y <= np.quantile(drawn[row], 1 - edge) for row, y in observed.items()]
    return {"status": "ok", "level": level, "share": float(np.mean(inside)), "observations": len(inside)}


AMOUNTS = np.geomspace(3, 400, 25)
RENALS = (35.0, 60.0, 110.0)


def rate_error(model, conventional=False):
    """The fitted elimination rate against the truth: log-scale RMSE, and the curves."""
    grid = np.array([(a, r) for r in RENALS for a in AMOUNTS])
    if conventional:
        found = values_of(model)
        learned = found["K"] * (grid[:, 1] / 60) ** found["K_RENAL"]
    else:
        learned = network_values(model["scientific_model"], "RATE", grid)[:, 0]
    truth = true_rate(grid[:, 0], grid[:, 1])
    with np.errstate(divide="ignore"):
        error = np.log(learned) - np.log(truth)
    return {"rmse_log": float(np.sqrt(np.mean(error ** 2))), "curves": learned.reshape(len(RENALS), -1).tolist()}


def weight_prior(model, sd):
    return {"schema_version": "mantra.population-prior/v1alpha1", "description": "The weights' penalty",
            "factors": [{"kind": "scalar", "parameter": p["id"], "measure": "chart", "chart": "identity_euclidean",
                         "family": {"kind": "normal", "mean": 0.0, "dispersion": {"sd": sd}}}
                        for p in model["scientific_model"]["parameters"] if re.search(r"_L\d_[WB]", p["id"])]}


def hybrid(task):
    mantra, number, plan, folder, size = task
    network_plan = plan["networks"][size]
    done = Path(folder) / f"hybrid_{size}_{number}.json"
    if done.exists():
        return json.loads(done.read_text())
    program = Program(mantra, Path(folder) / f"hybrid_{size}_{number}", plan["threads"])
    truth, start = hybrid_package("truth"), hybrid_package("network", number, network_plan["hidden"])
    truth_file, sets = program.file("truth.json", truth), {}
    for name, subjects, first, seed in (("train", plan["train"], 0, 1000), ("held_out", plan["held_out"], 5000, 2000)):
        design = hybrid_design(subjects, first)
        drawn = replicate_values(simulated(program, truth_file, program.file(f"{name}.design.json", design),
                                           seed + number))
        for r in design["records"]:
            if r["kind"] == "observation":
                r["value"] = round(drawn[r["source_row"]][0], 6)
        sets[name] = (program.file(f"{name}.json", design),
                      {r["source_row"]: r["value"] for r in design["records"] if r["kind"] == "observation"})
    regimen = transfer_design(plan["transfer"])
    drawn = replicate_values(simulated(program, truth_file, program.file("transfer.design.json", regimen), 3000 + number))
    for r in regimen["records"]:
        if r["kind"] == "observation":
            r["value"] = round(drawn[r["source_row"]][0], 6)
    prior = program.file("prior.json", weight_prior(start, plan["weight_sd"]))
    limit = plan["limit_seconds"]

    def judged(name, model):
        return {"held_out": program.score(name, model, sets["held_out"][0], limit),
                "train": program.score(name, model, sets["train"][0], limit),
                "coverage": coverage(program, name, model, *sets["held_out"], plan["replicates"]),
                "transfer": transfer(program, name, model, regimen)}

    row = {"number": number, "size": size, "weights": sum(p["id"].startswith("RATE_") for p in
                                                          start["scientific_model"]["parameters"]),
           "truth": judged("truth", truth), "arms": {}}
    arms = hybrid_arms(plan["budget"], number) | {
        "linear": (["--optimizer", "bfgs", "--max-iterations", "300"], None, None)}
    for name in network_plan["arms"]:
        arm = arms[name]
        conventional = name == "linear"
        found = program.fit(name, hybrid_package("linear") if conventional else start, sets["train"][0], arm, limit,
                            None if conventional else prior)
        found.pop("encoder", None)
        fitted = found.pop("fitted", None)
        if fitted:
            found |= judged(name, fitted) | {"rate": rate_error(fitted, conventional), "omega": covariance_of(fitted),
                                             "values": {k: v for k, v in values_of(fitted).items() if k in TRUTH}}
        row["arms"][name] = found
        print("hybrid", size, number, name, found["status"], round(found["cost"]["seconds"]),
              (found.get("held_out") or {}).get("objective"), flush=True)
    done.write_bytes(json.dumps(row).encode())
    return row


HIDDEN = 3


def effects_of(encoder_posterior, model):
    """A subject's random effects at its posterior's mean: `eta = B w`, B the lower factor of Omega."""
    names = model["scientific_model"]["random_effects"][0]["effects"]
    eta = np.linalg.cholesky(np.array(covariance_of(model))) @ np.array(encoder_posterior["mean"])
    return dict(zip(names, eta.tolist()))


def forecasts(program, name, model, events, effects, limit=300):
    """Every record's prediction at the given random effects, {(subject, time): value}."""
    draws = {"schema": "mantra.simulation-draws/v1alpha1",
             "subjects": [{"subject": s, "random_effects": e} for s, e in effects.items()]}
    document, reason, _ = program.run(
        ["simulate", program.file(f"{name}.forecast.json", model), events, "--seed", "1", "--no-residual-noise",
         "--supplied-draws", program.file(f"{name}.draws.json", draws), "--threads", program.threads], limit)
    if document is None:
        raise RuntimeError(reason)
    records = document.get("replicates", [document])[0]["records"]
    return {(r["subject"], round(r["time"], 4)): r["simulated_observation"] for r in records}


def modes(program, name, model, events, limit=300):
    """Each subject's conditional mode at a fitted model, from the records it is shown."""
    document, reason, _ = program.run(["diagnostics", program.file(f"{name}.modes.json", model), events], limit)
    if document is None:
        raise RuntimeError(reason)
    names = model["scientific_model"]["random_effects"][0]["effects"]
    return {s["subject"]: dict(zip(names, s["eta"])) for s in document["subjects"]}


def theophylline(task):
    mantra, number, plan, folder, subjects = task
    done = Path(folder) / f"theophylline_{number}.json"
    if done.exists():
        return json.loads(done.read_text())
    program = Program(mantra, Path(folder) / f"theophylline_{number}", plan["threads"])
    held = plan["held_out"][number]
    by_id = {int(s["id"]): s for s in subjects}
    training = [s for s in subjects if int(s["id"]) not in held]
    testing = [by_id[i] for i in held]
    shown = [dict(s, times=s["times"][:-HIDDEN], values=s["values"][:-HIDDEN]) for s in testing]
    # What `simulate` is asked to predict. It reads no observed value, and gives a missing record no
    # prediction, so every record holds a placeholder and the hidden values stay out of the file.
    asked = [dict(s, values=[0.0] * len(s["times"])) for s in testing]
    limit, row = plan["limit_seconds"], {"number": number, "held_out": held, "arms": {}}

    def judged(name, model, dose, encoder=None, request=None, held_request=None):
        document = lambda which, tag: program.file(f"{name}.{tag}.json", m.event_document(which, dose))  # noqa: E731
        found = {"train": program.score(name, model, document(training, "train"), limit),
                 "held_out": program.score(name, model, document(testing, "test"), limit, plan["held_out_draws"])}
        asked_file, shown_file = document(asked, "asked"), document(shown, "shown")
        ways = {"mode": lambda: modes(program, name, model, shown_file)}
        if encoder:
            rules = copy.deepcopy(request) | {"iterations": 0}
            rules["amortization"] |= {"pretraining_iterations": 0, "warmup_iterations": 0, "gap_steps": 0,
                                      "start": encoder, "read_only": True}

            def read():
                flags = ["fit", program.file(f"{name}.read.json", model), shown_file, "--no-uncertainty",
                         "--threads", program.threads, *BOUND, "--variational-request",
                         program.file(f"{name}.read.request.json", rules), *SOLVER, "--ode-gradient", "checkpointed_adjoint"]
                if held_request:
                    flags += ["--held-request", program.file(f"{name}.held.json", held_request)]
                document, reason, _ = program.run(flags, limit)
                if document is None:
                    raise RuntimeError(reason)
                return {p["subject"]: effects_of(p, model) for p in result_of(document)["posteriors"]}

            ways["encoder"] = read
        found["forecast"] = {}
        for way, find in ways.items():
            try:
                predicted = forecasts(program, f"{name}.{way}", model, asked_file, find())
                found["forecast"][way] = [
                    [int(s["id"]), t, y, predicted[(str(s["id"]), round(t, 4))]]
                    for s in testing for t, y in list(zip(s["times"], s["values"]))[-HIDDEN:]]
            except (RuntimeError, KeyError) as error:
                found["forecast"][way] = {"status": "failed", "reason": str(error)[-300:]}
        return found

    start = latent_package(number + 1, plan["hidden"])
    arms = theophylline_arms(plan["budget"], number + 1)
    events = program.file("train.json", m.event_document(training, True))
    prior = program.file("prior.json", weight_prior(start, plan["weight_sd"]))
    for name in plan["arms"] + (plan["ablations"] if number in plan["ablation_splits"] else []):
        arm = arms[name]
        found = program.fit(name, start, events, arm, limit, prior)
        fitted, encoder = found.pop("fitted", None), found.pop("encoder", None)
        if fitted:
            found |= judged(name, fitted, True, encoder, arm[2], arm[3])
            found |= {"omega": covariance_of(fitted), "bands": bands(program, name, fitted, subjects, plan)}
        row["arms"][name] = found
        print("theophylline", number, name, found["status"], round(found["cost"]["seconds"]),
              (found.get("train") or {}).get("objective"), flush=True)
    plain = program.file("train.plain.json", m.event_document(training, False))
    found = program.fit("mechanistic", m.mechanistic_package(), plain, (["--optimizer", "bfgs", "--max-iterations", "300"],
                                                                        None, None), limit)
    fitted = found.pop("fitted", None)
    found.pop("encoder", None)
    if fitted:
        found |= judged("mechanistic", fitted, False)
    row["arms"]["mechanistic"] = found
    done.write_bytes(json.dumps(row).encode())
    return row


def bands(program, name, model, subjects, plan):
    """The fitted population's 5th, 50th and 95th percentiles over time at the median dose."""
    grid = [0.05, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 7, 9, 12, 16, 20, 24]
    dose = float(np.median([s["dose"] for s in subjects]))
    one = [{"id": 1, "dose": dose, "times": grid, "values": [0.0] * len(grid)}]
    try:
        document = simulated(program, program.file(f"{name}.bands.json", model),
                             program.file(f"{name}.bands.events.json", m.event_document(one, True)), 5,
                             plan["replicates"])
    except RuntimeError as error:
        return {"status": "failed", "reason": str(error)[-300:]}
    drawn = replicate_values(document)
    rows = sorted(drawn)
    return {"times": grid, "dose": dose,
            "percentiles": [[float(np.quantile(drawn[r], q)) for r in rows] for q in (0.05, 0.5, 0.95)]}


def authors_predictions(splits):
    """The EB-VAE authors' recorded predictions of the same hidden observations."""
    report = json.loads((ROOT / "validation/neural_published/reports/neural_published.json").read_text())
    recorded = report["baaz"]["recomputed"]["observed_and_predicted"]
    return {str(n): recorded[str(n)] for n in splits}


def run_piece(task):
    return (hybrid if task[0] == "hybrid" else theophylline)(task[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_mode_argument(parser)
    parser.add_argument("--mantra", default=str(ROOT / "target/release/mantra"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--part", choices=("hybrid", "theophylline"), help="one part alone; writes no report")
    parser.add_argument("--pilot", action="store_true", help="the pilot plan, to size budgets; writes no report")
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    declared = json.loads((STUDY / "predeclared.json").read_text())
    if args.mode == "full" and not args.pilot and declared["status"] != "frozen":
        raise SystemExit("predeclared.json is a draft; the full mode starts only from a frozen plan")
    tier = "pilot" if args.pilot else args.mode
    plan = declared[tier]
    published.WORK = WORK
    WORK.mkdir(parents=True, exist_ok=True)
    subjects = published.theoph()
    held = json.loads((ROOT / "validation/neural_published/predeclared.json").read_text())["arm_b"]["splits"]["held_out"]
    key = hashlib.sha256(Path(args.mantra).read_bytes() + json.dumps(plan, sort_keys=True).encode()
                         + Path(__file__).read_bytes()).hexdigest()[:12]
    folder = WORK / tier / key
    folder.mkdir(parents=True, exist_ok=True)
    tasks = [("hybrid", (args.mantra, n, plan["hybrid"], str(folder), size))
             for size, network_plan in plan["hybrid"]["networks"].items()
             for n in range(1, network_plan["data_sets"] + 1)]
    tasks += [("theophylline", (args.mantra, n, plan["theophylline"] | {"held_out": held}, str(folder), subjects))
              for n in plan["theophylline"]["splits"]]
    if args.part:
        tasks = [t for t in tasks if t[0] == args.part]
    start = time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run_piece, tasks))
    if args.part or args.pilot:
        return
    report = stamp({"schema": "mantra.neural-inference/v1", "issues": [55, 177], "mode": args.mode}, ROOT)
    report |= {"plan": plan, "hybrid": [r for (k, _), r in zip(tasks, rows) if k == "hybrid"],
               "theophylline": [r for (k, _), r in zip(tasks, rows) if k == "theophylline"],
               "authors": authors_predictions(plan["theophylline"]["splits"]),
               "observations": subjects, "seconds": time.monotonic() - start}
    path = report_path(STUDY / "reports", "neural_inference", args.mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(path)


if __name__ == "__main__":
    main()
