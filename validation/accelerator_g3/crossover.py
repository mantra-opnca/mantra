#!/usr/bin/env python3
"""Issues #425, #88 and #480: where `mantra --device cuda` overtakes the host's threads on one command.

Each cell runs one command of the shipped binary twice per device, `off` and `cuda`, in fresh
processes, and records each process's wall time, whether the two outputs are the same bytes once wall
times are removed, and the device's own account (items solved there, items left to the engine and
why, its compiler's version). A cold time is the whole process; a warm one leaves out the device's
start and compilation, which the binary reports. Nothing is dropped: a cell that fails or times out
is a row with its reason.

Standard library only, so that it runs on a machine with the binary and the fixtures alone.

Usage: crossover.py --mantra BIN --models DIR[;DIR] --work DIR --out FILE
                    (--protocol FILE --mode smoke|full |
                     [--subjects 32,256] [--draws 64,1024] [--workloads importance,simulate]
                     [--cases a,b] [--repeats 2] [--limit SECONDS])
                    [--stand-in off]

A recorded run reads its cells, repeats and limit from the committed protocol, and stops at a cell whose
two outputs differ, as one started again over such a row does; the free grid is for exploring. `--stand-in off` tries the runner on a machine without a device: the second arm passes
`--device off` too, and the renderer refuses its rows.
"""

import argparse
import copy
import json
import math
import re
import subprocess
import time
from pathlib import Path



def solver(*orders):
    return [word for order in orders for word in (f"--generic-ode-solver-{order}", "tsit45_jet")]


SOLVER = solver("value-only")
RUN_FIELDS = re.compile(r"(seconds$|^threads$|^execution$)")


def population(events, subjects):
    """The document with its own subjects repeated, under new names, until there are `subjects`."""
    by_subject, order = {}, []
    for record in events["records"]:
        if record["subject"] not in by_subject:
            order.append(record["subject"])
        by_subject.setdefault(record["subject"], []).append(record)
    records, row = [], 0
    for index in range(subjects):
        for record in by_subject[order[index % len(order)]]:
            record = copy.deepcopy(record)
            record["subject"] = f"n{index:06d}"
            row += 1
            if "source_row" in record:
                record["source_row"] = row
            records.append(record)
    return {**events, "records": records}


def without_run_fields(value):
    if isinstance(value, dict):
        return {k: without_run_fields(v) for k, v in value.items() if not RUN_FIELDS.search(k)}
    if isinstance(value, list):
        return [without_run_fields(v) for v in value]
    return value


PROPOSAL = {"kind": "student_t", "degrees_of_freedom": 4.0}


def evaluation(draws):
    return {"seed": 54, "draws": draws, "proposal": PROPOSAL, "proposal_scale": 1.0,
            "minimum_effective_sample_size": 2.0, "population_updates": 0}


POSTERIOR = {"chains": 4, "draws": 64}


def items(workload, subjects, draws):
    """A cell's size on the study's axis: what its `subjects` and `draws` stand for."""
    kept = POSTERIOR["chains"] * POSTERIOR["draws"]
    if workload == "sensitivity":
        return 8 * 2 ** draws
    if workload == "predictive":
        return subjects * kept // draws
    if workload == "held-out":
        return subjects * kept * draws
    if workload == "ess":
        return subjects * draws * (draws - 1)
    return subjects * draws


def population_prior(model):
    """A prior centred on the package's own values, for the samplers."""
    source = json.loads(Path(model).read_text())["scientific_model"]
    factors = [{"kind": "scalar", "parameter": p["id"], "measure": "natural",
                "family": {"kind": "lognormal", "mu": math.log(p["value"]), "sigma": 0.3}}
               for p in source["parameters"]]
    factors += [{"kind": "inverse_wishart", "block": b["id"], "effects": b["effects"],
                 "input": {"convention": "mode", "df": 8.0, "matrix": b["covariance"]}}
                for b in source["random_effects"]]
    return {"schema_version": "mantra.population-prior/v1alpha1", "factors": factors}


def variational(draws, encoder):
    """A stated number of steps, never a converged fit: 100 of the encoder's, 20 without one."""
    adam = {"learning_rate": 1e-4, "final_learning_rate": 5e-5}
    request = {"seed": 7, "family": {"kind": "structured"}, "draws": draws, "draw_rule": "fresh",
               "schedule": {"kind": "joint", "optimizer": "adam"},
               "posterior_optimizer": "natural_gradient", "adam": adam, "posterior_start": "prior",
               "iterations": 100 if encoder else 20, "gradient_tolerance": 1e-3,
               "posterior_tolerance": 1e-5, "evaluation_draws": 2}
    if encoder:
        request["amortization"] = {
            "observation_input": "typical_difference", "reads_doses": True, "initial_sd": 0.1,
            "adam": adam, "pretraining_iterations": 0, "warmup_iterations": 0, "gap_steps": 0}
    return request


def population_search(workload, model, draws):
    """A stated number of candidates over the structural parameters, each a factor of two either
    way, scored by `LaplaceContinuous`. `draws` is the generation; for `ess` the reference set, whose
    ordered pairs are the generation. Local fits run only where the request must have one."""
    stops = {"sigma_tolerance": 1e-6, "flat_window": 10, "flat_resolution": 1e-6,
             "max_consecutive_refusals": 2}
    polish = {"optimizer": "rtr", "representatives": 1, "alternative_optimum_tolerance": 0.01}
    algorithm, evaluations, rest = {
        "cma-es": ({"kind": "cma_es", "population": draws, "initial_step": 0.3,
                    "initial_mean": "package_start", "restarts": {"kind": "none"}},
                   2 * draws, {"stops": stops}),
        "gage": ({"kind": "gage", "population": draws, "elite_fraction": 0.25,
                  "max_parents": max(2, draws // 4), "archive_size": draws,
                  "initial_population": "sobol", "include_package_start": True,
                  "crossover": {"kind": "uniform", "split": 0.5},
                  "mutation": {"kind": "random_reset", "per_gene_probability": 0.2},
                  "engineering": {}}, 2 * draws, {"stops": stops}),
        "multistart": ({"kind": "multistart", "starts": draws - 1, "include_package_start": True,
                        "same_optimum_radius": 0.05}, draws, {"polish": polish}),
        "ess": ({"kind": "ess", "refset_size": draws, "diverse_points": 5 * draws,
                 "include_package_start": True, "go_beyond": True, "stagnation": 20,
                 "proximity": 0.001}, 5 * draws + 1 + draws * draws,
                {"inventory": {"cluster_radius": 0.05, "value_quantile": 0.05}, "polish": polish}),
    }[workload]
    source = json.loads(Path(model).read_text())["scientific_model"]
    return {"schema_version": "mantra.global-search-request/v1alpha2", "algorithm": algorithm,
            "coordinates": [{"target": {"kind": "parameter", "id": p["id"]}, "range": {"chart_offset": [-0.7, 0.7]}}
                            for p in source["parameters"] if p.get("role") == "structural"],
            "held": "package_values", "box_policy": {"kind": "reflect"},
            "budget": {"evaluations": evaluations}, "seed": 485, **rest}


def command(workload, model, events, draws, work):
    """The command line of a workload, without its device and output."""
    if workload == "simulate":
        return ["simulate", model, events, "--replicates", str(draws)] + SOLVER
    rules = work / f"{workload}-{draws}.json"
    if workload == "importance":
        rules.write_bytes(json.dumps(evaluation(draws)).encode())
        return ["fit", model, events, "--optimizer", "importance-sampling", "--population-objective",
                "importance-sampling-continuous", "--importance-request", str(rules)] + SOLVER
    if workload in ("importance-em", "importance-em-second"):
        # `-second` names the M-step's method, without which the M-step stays on the threads.
        rules.write_bytes(json.dumps({
            "seed": 304, "draws": draws, "proposal": PROPOSAL, "proposal_scale": 1.0,
            "proposal_policy": {"kind": "mode_curvature"}, "iterations": 3,
            "ascent": {"alpha": 0.25, "beta": 0.25, "gamma": 0.05, "tolerance": 0.01,
                       "growth_divisor": 3, "maximum_draws": draws},
            "conditional_maximization_steps": 1, "failed_subject": "refuse_iteration",
            "final_evaluation": evaluation(draws)}).encode())
        return ["fit", model, events, "--optimizer", "importance-em", "--population-objective",
                "importance-sampling-em", "--importance-em-request", str(rules)] + (
                    SOLVER if workload == "importance-em" else solver("value-only", "second-order"))
    if workload == "saem":
        # `draws` chains a subject; two iterations of adaptation, three of burn-in, two after them.
        rules.write_bytes(json.dumps({
            "seed": 54, "chains": draws, "sweeps_per_iteration": 1,
            "prior_independence_proposals": 2, "random_walk_proposals": 2,
            "coordinate_walk_passes": 2, "acceptance_target": 0.4, "adaptation_iterations": 2,
            "burn_in_iterations": 3, "accumulation_iterations": 2, "step_exponent": 1.0,
            "retained_iterations": 2, "conditional_maximization_steps": 3,
            "stationarity_test": True, "stationarity_tolerance": 0.01}).encode())
        return ["fit", model, events, "--optimizer", "saem", "--population-objective",
                "stochastic-approximation-em", "--saem-request",
                str(rules)] + solver("value-only", "second-order")
    if workload == "metropolis-gibbs":
        # `draws` chains of 20 sweeps each.
        prior = work / f"{Path(model).parent.name}-prior.json"
        prior.write_bytes(json.dumps(population_prior(model)).encode())
        rules.write_bytes(json.dumps({"seed": 480, "chains": draws, "warmup": 10,
                                      "draws": 10}).encode())
        return ["fit", model, events, "--optimizer", "metropolis-gibbs", "--population-objective",
                "bayesian-joint-continuous", "--population-prior", str(prior),
                "--sampling-request", str(rules)] + solver("value-only", "second-order")
    if workload in ("variational", "variational-encoder"):
        encoder = workload == "variational-encoder"
        rules.write_bytes(json.dumps(variational(draws, encoder)).encode())
        return ["fit", model, events, "--no-uncertainty", "--optimizer", "variational",
                "--population-objective", "gaussian-variational-bound", "--variational-request",
                str(rules), "--ode-gradient",
                "checkpointed_adjoint"] + solver("value-only", "first-order")
    if workload in ("cma-es", "gage", "multistart", "ess"):
        # One iteration for the local fit `multistart` and `ess` must end in.
        rules.write_bytes(json.dumps(population_search(workload, model, draws)).encode())
        return ["fit", model, events, "--no-uncertainty", "--optimizer", workload,
                "--search-request", str(rules), "--max-iterations",
                "1"] + solver("value-only", "second-order")
    if workload == "npag":
        effects = random_effects(json.loads(Path(model).read_text()))
        rules.write_bytes(json.dumps({
            "box": {"lower": [-1.0] * effects, "upper": [1.0] * effects}, "initial_points": draws,
            "probes": 8, "grid": {"max_cycles": 3}, "shared": {"update": False}}).encode())
        return ["fit", model, events, "--optimizer", "npag", "--population-objective",
                "discrete-mixing-continuous", "--support-request", str(rules)] + SOLVER
    if workload == "cohort":
        protocol = Path(model).parent / "protocol.json"
        rules.write_bytes(json.dumps(cohort(json.loads(Path(model).read_text()),
                                           json.loads(protocol.read_text()), draws)).encode())
        return ["qsp", "cohort", model, str(protocol), str(rules),
                "--ledger", str(work / "ledger.ndjson")] + SOLVER
    if workload in ("surrogate", "abc", "sensitivity", "search"):
        return qsp(workload, model, draws, rules, work)
    if workload == "draw-bank":
        source = json.loads(Path(model).read_text())["scientific_model"]
        effects = [e for block in source["random_effects"] for e in block["effects"]]
        rules.write_bytes(json.dumps({
            "schema_version": "mantra.postre-request/v1alpha1",
            "bank": {"axes": [location(source, effect) for effect in effects], "seed": 318,
                     "design": {"kind": "importance_draws", "draws": draws}}}).encode())
        return ["postre", "bank", model, events, "--fit-result", str(prepared(events, "fit")),
                "--request", str(rules)] + SOLVER
    if workload in ("surface-bank", "sir"):
        # Mode searches of every subject at `draws` parameter points: every order of solve.
        orders = solver("value-only", "first-order", "second-order", "higher-order")
        fitted = ["--fit-result", str(prepared(events, "fit")), "--request", str(rules)]
        if workload == "sir":
            rules.write_bytes(json.dumps({
                "schema_version": "mantra.sir-request/v1alpha1",
                "proposal_source": "expected_product_geometry",
                "schedule": [{"candidates": draws, "resamples": draws // 2}],
                "maximum_failure_fraction": 0.0}).encode())
            return ["sir", model, events, *fitted] + orders
        source = json.loads(Path(model).read_text())["scientific_model"]
        effects = [e for block in source["random_effects"] for e in block["effects"]]
        rules.write_bytes(json.dumps({
            "schema_version": "mantra.postre-request/v1alpha1",
            "bank": {"axes": [location(source, effect) for effect in effects], "seed": 318,
                     "cold_start_control_points": 3,
                     "design": {"kind": "sobol_covariance", "points_per_scramble": draws // 2,
                                "scrambles": 2, "diagnostic_scrambles": 1,
                                "inflation": 3.0}}}).encode())
        return ["postre", "bank", model, events, *fitted] + orders
    if workload == "held-out":
        # The prepared sample's draws, so many effect draws at each.
        rules.write_bytes(json.dumps({
            "schema_version": "mantra.held-out-density-request/v1alpha1", "seed": 379,
            "effect_draws": draws, "proposal": PROPOSAL,
            "minimum_effective_sample_size": 2.0}).encode())
        return ["held-out-density", model, events, "--posterior-sample",
                str(prepared(events, "sample")), "--request", str(rules)] + SOLVER
    if workload == "predictive":
        # `draws` is the thinning: a larger number is a smaller cell.
        return ["simulate", model, events, "--posterior-sample", str(prepared(events, "sample")),
                "--posterior-thin", str(draws)] + SOLVER
    raise SystemExit(f"no workload `{workload}`")


def location(model, effect):
    """The fixed effect whose individual parameter carries `effect`."""
    for parameter in model["individual_parameters"]:
        text = json.dumps(parameter)
        if f'"{effect}"' in text:
            return re.search(r'\{"id": "(\w+)", "op": "fixed"\}|"op": "fixed", "id": "(\w+)"', text)[1]
    raise SystemExit(f"no location of {effect}")


def prepared(events, kind):
    """What a workload reads of an earlier run on the same events: `prepare` makes it."""
    return Path(events).with_suffix(f".{kind}.json")


PREPARED = {"draw-bank": "fit", "surface-bank": "fit", "sir": "fit", "held-out": "sample",
            "predictive": "sample"}


def prepare(binary, workload, model, events):
    """The base fit or the posterior sample a workload reads, made once on the host."""
    kind = PREPARED.get(workload)
    if kind is None or prepared(events, kind).exists():
        return
    arguments = ["fit", model, events] + SOLVER
    if kind == "sample":
        prior, rules = (prepared(events, name) for name in ("prior", "sampling"))
        prior.write_bytes(json.dumps(population_prior(model)).encode())
        rules.write_bytes(json.dumps({"seed": 304, "warmup": 20, **POSTERIOR}).encode())
        arguments += ["--optimizer", "metropolis-gibbs", "--population-objective",
                      "bayesian-joint-continuous", "--population-prior", str(prior),
                      "--sampling-request", str(rules)]
    output = prepared(events, kind)
    done = subprocess.run([binary, *arguments, "--output", str(output)], capture_output=True,
                          text=True)
    if not output.exists():
        raise SystemExit(f"{kind} for {events}: {done.stderr[-600:]}")


def qsp(workload, model, draws, rules, work):
    """The other batched `mantra qsp` commands, over the cohort's axes."""
    directory = Path(model).parent
    protocol, measurements = directory / "protocol.json", directory / "measurements.json"
    package = json.loads(Path(model).read_text())
    base = cohort(package, json.loads(protocol.read_text()), draws)
    request, extra = None, []
    if workload == "surrogate":
        # A tenth simulated for the surrogate, whose margin then screens few of the rest.
        request = {"schema_version": "mantra.qsp-surrogate-cohort-request/v1alpha1",
                   "cohort": base, "pilot": 200, "holdout": 50,
                   "surrogate": {"length_scales": [0.3, 1.0], "sweeps": 1, "nugget": 1e-6,
                                 "z": 3.0}}
        extra = ["--ledger", str(work / "ledger.ndjson")]
    elif workload == "abc":
        # `draws` particles; one replicate of each experiment, the tolerances loose then tight.
        rows = json.loads(measurements.read_text())
        first = rows["rows"][0]["replicate"]
        rows["rows"] = [r for r in rows["rows"] if r["replicate"] == first]
        measurements = work / "one-replicate.json"
        measurements.write_bytes(json.dumps(rows).encode())
        request = {"schema_version": "mantra.qsp-abc-request/v1alpha1", "axes": base["axes"][:4],
                   "distance": {"kind": "scaled_euclidean",
                                "scales": {"COMPLEX": 1.0, "SIGNAL": 1.0}},
                   "schedule": {"kind": "fixed", "tolerances": [16.0, 11.0, 8.0]},
                   "kernel": {"kind": "gaussian", "covariance_scale": 2.0}, "particles": draws,
                   "max_attempts_per_particle": 2000, "levels": [0.05, 0.5, 0.95], "seed": 5}
    elif workload == "sensitivity":
        # Saltelli's design over six coordinates: 8 times 2^`draws` points.
        experiment, output = base["rules"][0]["experiment"], base["rules"][0]
        time_ = output["read"]["time"]
        request = {"schema_version": "mantra.surface-exploration-request/v1alpha2",
                   "anchor": {"kind": "model"},
                   "axes": [{"target": {"kind": "parameter", "id": a["parameter"]},
                             "range": {"chart_offset": [-1.6, 1.6]}} for a in base["axes"]],
                   "nuisance_treatment": {"kind": "held_at_anchor"},
                   "evaluands": [{"id": "q", "kind": "supplied_quantity", "supplied": {
                       "name": f"protocol_output:{experiment}/{output['endpoint']}@{time_}",
                       "likelihood_scale": False}}],
                   "design": {"kind": "saltelli_sobol", "log2_points": draws, "replicates": 1,
                              "max_candidates": 8 * 2 ** draws, "seed": 3},
                   "summaries": []}
        extra = ["--experiment", experiment, "--endpoint", output["endpoint"], "--time",
                 str(time_)]
    elif workload == "search":
        # `draws` starts scored, one polished: the scoring is the batch.
        request = json.loads((directory / "request-wrc.json").read_text())
        request["optimizer"] = "multistart"
        request["global_search"] = {
            "schema_version": "mantra.global-search-request/v1alpha2",
            "algorithm": {"kind": "multistart", "starts": draws, "include_package_start": True,
                          "same_optimum_radius": 0.001},
            "coordinates": [{"target": {"kind": "parameter", "id": a["parameter"]},
                             "range": {"chart_offset": [-1.6, 1.6]}}
                            for a in base["axes"] if a["parameter"] != "V"],
            "held": "package_values", "box_policy": {"kind": "reflect"},
            "budget": {"evaluations": draws + 1}, "seed": 480,
            "polish": {"optimizer": "rtr", "representatives": 1,
                       "alternative_optimum_tolerance": 0.01}}
    rules.write_bytes(json.dumps(request).encode())
    name = {"surrogate": "surrogate-cohort", "search": "fit"}.get(workload, workload)
    read = [str(measurements)] if workload in ("abc", "search") else []
    return ["qsp", name, model, str(protocol), *read, str(rules), *extra] + SOLVER


def random_effects(model):
    """How many random effects a package has."""
    return sum(len(block["effects"]) for block in model["scientific_model"]["random_effects"])


def cohort(model, protocol, candidates):
    """Candidates over the first six structural parameters, each a factor of five either way, and
    one rule on the first experiment's last output."""
    experiment = protocol["experiments"][0]
    output = experiment["outputs"][0]
    parameters = [p for p in model["scientific_model"]["parameters"]
                  if p["domain"] == "positive" and p.get("role") != "residual"][:6]
    return {"schema_version": "mantra.qsp-cohort-request/v1alpha1", "seed": 11,
            "candidates": candidates,
            "rules": [{"id": "not_negative", "experiment": experiment["id"],
                       "endpoint": output["endpoint"],
                       "read": {"kind": "at", "time": output["times"][-1]}, "lower": 0.0}],
            "axes": [{"parameter": p["id"], "unit": p["unit"]["symbol"], "lower": p["value"] / 5,
                      "upper": p["value"] * 5, "measure": {"kind": "uniform", "chart": "log"}}
                     for p in parameters]}


def run(binary, arguments, device, output, limit):
    start = time.perf_counter()
    try:
        done = subprocess.run([binary, "--device", device, *arguments, "--output", str(output)],
                              capture_output=True, text=True, timeout=limit)
    except subprocess.TimeoutExpired:
        return {"seconds": limit, "failure": f"over the limit of {limit} s"}
    seconds = time.perf_counter() - start
    found = {"seconds": seconds}
    if done.returncode != 0:
        found["failure"] = done.stderr.strip()[-600:]
    account = re.search(r"(\d+) of (\d+) items solved on the device", done.stderr)
    if account:
        found["solved"], found["items"] = int(account[1]), int(account[2])
    started = re.search(r"started and compiled in ([\d.]+) s(?: \(NVRTC ([\d.]+)\))?", done.stderr)
    if started:
        found["start_seconds"], found["compiler"] = float(started[1]), started[2]
    phases = re.search(
        r"([\d.]+) s before the solves, ([\d.]+) s in them, ([\d.]+) s after", done.stderr
    )
    if phases:
        found["phase_seconds"] = [float(value) for value in phases.groups()]
    left = re.findall(r"^  (\d+) on this machine's threads: (.*)$", done.stderr, re.M)
    if left:
        found["engine"] = {reason: int(items) for items, reason in left}
    return found


def declared(protocol, mode):
    """The protocol's cells in its order: (case, workload, subjects, draws)."""
    return [(block["case"], block["workload"], subjects, draws)
            for block in protocol[mode] for subjects, draws in block["cells"]]


def stop_at_difference(row):
    """One cell that differs fails the study: nothing after it is run."""
    if row["same_bytes"] is False:
        raise SystemExit("STOPPED, the two arms differ: {case} {workload} {subjects} x {draws}".format(**row))


def explored(a):
    return [(case, workload, subjects, draws)
            for case in a.cases.split(",") for subjects in map(int, a.subjects.split(","))
            for workload in a.workloads.split(",") for draws in map(int, a.draws.split(","))]


def directory_of(models, case):
    """The case's directory: under the first of `models` that has it, or a path of its own."""
    for root in models.split(";"):
        if (Path(root) / case / "model.json").exists():
            return Path(root) / case
    raise SystemExit(f"no case `{case}` under {models}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("mantra", "models", "work", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--subjects", default="32,256")
    parser.add_argument("--draws", default="64,1024")
    parser.add_argument("--workloads", default="importance,simulate")
    # A case is a directory of `--models`, or a path of its own (`neural_case.py` writes one).
    parser.add_argument("--cases", default="friberg-myelosuppression,indirect-response-type-1")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--limit", type=float, default=600)
    parser.add_argument("--protocol")
    parser.add_argument("--mode", choices=("smoke", "full"))
    parser.add_argument("--stand-in", choices=("off",))
    a = parser.parse_args()
    if (a.protocol is None) != (a.mode is None):
        parser.error("--protocol and --mode go together")
    if a.protocol:
        protocol = json.loads(Path(a.protocol).read_text())
        a.repeats, a.limit = protocol["repeats"], protocol["cell_limit_seconds"]
        cells = declared(protocol, a.mode)
    else:
        cells = explored(a)
    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    # One row a cell, appended as it ends: a run that stops goes on from where it was.
    done = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    known = {(r["case"], r["workload"], r["subjects"], r["draws"]) for r in done}
    if a.protocol:
        for row in done:
            stop_at_difference(row)
    for number, (name, workload, subjects, draws) in enumerate(cells, 1):
        directory = directory_of(a.models, name)
        case = directory.name
        if (case, workload, subjects, draws) in known:
            continue
        model = str(directory / "model.json")
        events = work / f"{case}-{subjects}.json"
        if not events.exists():
            source = json.loads((directory / "events.json").read_text())
            events.write_bytes(json.dumps(population(source, subjects)).encode())
        prepare(a.mantra, workload, model, str(events))
        arguments = command(workload, model, str(events), draws, work)
        row = {"case": case, "workload": workload, "subjects": subjects, "draws": draws,
               "items": items(workload, subjects, draws)}
        if a.stand_in:
            row["stand_in"] = a.stand_in
        outputs, ledger = {}, work / "ledger.ndjson"
        for device in ("off", "cuda"):
            output = work / f"out-{device}.json"
            output.unlink(missing_ok=True)
            ledger.unlink(missing_ok=True)
            passed = a.stand_in or device if device == "cuda" else device
            runs = [run(a.mantra, arguments, passed, output, a.limit)
                    for _ in range(a.repeats)]
            row[device] = min(runs, key=lambda r: ("failure" in r, r["seconds"]))
            row[device]["all_seconds"] = [r["seconds"] for r in runs]
            if device == "cuda":
                row[device]["all_start_seconds"] = [r.get("start_seconds") for r in runs]
            if output.exists():
                outputs[device] = [without_run_fields(json.loads(output.read_text())),
                                   ledger.read_text() if ledger.exists() else None]
        row["same_bytes"] = (json.dumps(outputs["off"]) == json.dumps(outputs["cuda"])
                             if len(outputs) == 2 else None)
        warm = row["cuda"]["seconds"] - row["cuda"].get("start_seconds", 0.0)
        # A run that failed has no speed.
        ended = not any("failure" in row[device] for device in ("off", "cuda"))
        row["cold_ratio"] = row["off"]["seconds"] / row["cuda"]["seconds"] if ended else None
        row["warm_ratio"] = row["off"]["seconds"] / warm if ended else None
        with out.open("a", newline="\n") as handle:
            handle.write(json.dumps(row) + "\n")
        print(f"{number:3}/{len(cells)} {case[:28]:28} {workload:20} {subjects:5} x {draws:6} off "
              f"{row['off']['seconds']:8.2f} cuda {row['cuda']['seconds']:8.2f} "
              + (f"cold x{row['cold_ratio']:.2f} warm x{row['warm_ratio']:.2f} " if ended else "")
              + f"same {row['same_bytes']} "
              + " | ".join(f"{d}: {row[d]['failure'][:160]}" for d in ("off", "cuda")
                           if "failure" in row[d]), flush=True)
        if a.protocol:
            stop_at_difference(row)


if __name__ == "__main__":
    main()
