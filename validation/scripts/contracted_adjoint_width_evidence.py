#!/usr/bin/env python3
"""Issue #502: what limits the contracted adjoint beyond six random effects, as
`validation/contracted_adjoint_width/protocol.json` declares it.

Per cell (a network size and a width, or the conventional model at a width) it runs every route
alone under the protocol's caps for its gradient, one-pass time and peak resident set, then the
routes that ended together for the within-round ratios. It bisects the least thread stack a
subject's pass ends on, runs whole `lbfgs` fits, compares the gradients at the widths compiled
before against the example built before the extension, and reads the two build records.
Writes `reports/contracted_adjoint_width.json`. On demand (`just on-demand
contracted-adjoint-width`); `--preview` runs a few small cells into
`target/contracted_adjoint_width_preview.json`, never the committed report.

The build before the extension is not something a clean tree can make again. It is read from
`target/contracted_adjoint_width/before/` (`contracted_adjoint_cost`, `build.jsonl`), made at the
protocol's commit by `validation/scripts/contracted_adjoint_width_build.sh before`; the README says how.
"""

import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "validation/scripts"))
from evidence_provenance import provenance  # noqa: E402

STUDY = ROOT / "validation/contracted_adjoint_width"
PROFILE = "heavy"
EXAMPLE = ROOT / f"target/{PROFILE}/examples/contracted_adjoint_cost"
MANTRA = ROOT / f"target/{PROFILE}/mantra"
BUILDS = ROOT / "target/contracted_adjoint_width"
TIMES = (0.5, 2.0, 6.0, 11.0, 13.0, 16.0, 20.0, 24.0)
CARRIERS = ("CL", "Ka", "V1", "Q", "V2")
CONTRACTED = ("contracted:tsit45_jet", "contracted:vern7_jet")
FORWARD = ("network_forward:tsit45_jet", "network_forward:vern7_jet")
PLAIN = ("direct:tsit45_jet",)
REPEATED_UNDER = 20.0
# Where the run departs from protocol.json, which was committed before any of it.
DEVIATIONS = [
    "The release profile's rebuild is timed once, as the whole binary, and its engine rebuild not at all: one "
    "took 25 minutes. The heavy profile's rebuilds are timed three times each, as declared.",
    "A fit with fewer subjects than Omega has free coordinates is refused by mantra-fit, which the protocol did "
    "not foresee: 21, 36 and 136 coordinates against 8 subjects. The fits run under the option this issue "
    "added for it, `--allow-fewer-subjects-than-omega-coordinates`, and say so in their boundary diagnostics.",
    f"An existing route whose single pass took more than {REPEATED_UNDER:.0f} s is not run again in rounds; its "
    "one pass is its time, and the row says so.",
    "The conventional model is linear, so its plan is executed by the matrix exponential, which the contracted "
    "adjoint refuses by name. Its cells keep it on the stepper (`GenericOdeBackendChoice::Integrator`) for "
    "every route.",
]
JET = [flag for order in ("value-only", "first-order", "second-order", "higher-order")
       for flag in (f"--generic-ode-solver-{order}", "tsit45_jet")]


def effect_ids(q):
    return [f"ETA_{name.upper()}" for name in CARRIERS[:q]] + [f"ETA_Z{z}" for z in range(q - 5)]


def covariance(q, correlated):
    sd = [0.3 + 0.02 * e for e in range(q)]
    return [[sd[a] * sd[b] * (1.0 if a == b else 0.2 if correlated else 0.0) for b in range(q)]
            for a in range(q)]


def network_model(hidden, q, correlated):
    """The fixture with its network's hidden layers replaced and `q` random effects: lognormal on
    the first five structural parameters, then each a network input of its own."""
    package = json.loads((ROOT / "fixtures/neural_hybrid_ode.model.json").read_text())
    science = package["scientific_model"]
    rng = np.random.default_rng([502, sum(hidden), q])
    parameters = [p for p in science["parameters"] if not p["id"].startswith("FLUX_")]
    network = science["networks"][0]
    network.pop("initialization")
    extra = max(0, q - len(CARRIERS))
    for z in range(extra):
        network["inputs"].append({"id": f"Z{z}", "center": 0.0, "scale": 1.0, "unit": {"symbol": "1"}})
    layers, before = [], len(network["inputs"])
    for index, width in enumerate([*hidden, 1], start=1):
        limit = (6.0 / (before + width)) ** 0.5
        layer = {"kind": "dense", "width": width, "weights": [], "bias": [],
                 "activation": "tanh" if index <= len(hidden) else "identity"}
        for j in range(width):
            for k in range(before):
                name = f"FLUX_L{index}_W{j}_{k}"
                layer["weights"].append({"parameter": name})
                parameters.append({"id": name, "domain": "real", "role": "structural",
                                   "unit": {"symbol": "1"},
                                   "value": float(rng.uniform(-limit, limit))})
        for j in range(width):
            name = f"FLUX_L{index}_B{j}"
            layer["bias"].append({"parameter": name})
            parameters.append({"id": name, "domain": "real", "role": "structural",
                               "unit": {"symbol": "1"}, "value": 0.0})
        layers.append(layer)
        before = width
    network["layers"] = layers
    science["parameters"] = parameters
    ids = effect_ids(q)
    for individual in science["individual_parameters"]:
        name = individual["id"].removesuffix("_i")
        if name in CARRIERS:
            fixed = {"op": "fixed", "id": name}
            at = CARRIERS.index(name)
            individual["expression"] = fixed if at >= q else {
                "op": "multiply", "args": [fixed, {"op": "exp", "arg": {
                    "op": "random_effect", "id": ids[at]}}]}

    def extend(node):
        if isinstance(node, dict):
            if node.get("op") == "network":
                node["inputs"].extend({"op": "random_effect", "id": f"ETA_Z{z}"} for z in range(extra))
            for value in node.values():
                extend(value)
        elif isinstance(node, list):
            for value in node:
                extend(value)

    extend(science["components"])
    science["random_effects"] = [{"id": "IIV", "effects": ids, "covariance": covariance(q, correlated)}]
    return package, sum(p["id"].startswith("FLUX_") for p in parameters)


def network_data(q, correlated, subjects):
    """The design with placeholder observations, and each subject's drawn effects and residuals."""
    rng = np.random.default_rng([502, 1000 + q])
    factor = np.linalg.cholesky(np.array(covariance(q, correlated)))
    records, draws = [], {}
    for s in range(subjects):
        subject = f"s{s + 1:02d}"
        renal = 90.0 - 4.0 * s

        def add(at, order, body):
            records.append({"subject": subject, "time": at, "order": order,
                            "source_row": len(records), **body})

        for at, value in ((0.0, renal), (12.0, round(renal / 1.5, 1))):
            add(at, 0, {"kind": "series_event", "series": "RENAL", "value": value})
        for at, route in ((0.0, "iv"), (12.0, "extravascular")):
            add(at, 1, {"kind": "dose", "administration": route, "amount": 100.0})
        for at in TIMES:
            add(at, None, {"kind": "observation", "value": 1.0})
        draws[subject] = {"eta": (factor @ rng.standard_normal(q)).tolist(),
                          "residual": rng.standard_normal(len(TIMES)).tolist()}
    events = json.loads((ROOT / "fixtures/neural_hybrid_ode.events.json").read_text())
    return {**{k: v for k, v in events.items() if k != "records"}, "records": records}, draws


def conventional_model(q, correlated):
    """`ceil(q/2)` one-compartment terms summed in one output, an effect on each clearance and
    volume in turn, every start reading its volume: the oracle test's model."""
    terms = (q + 1) // 2
    fixed = lambda name: {"op": "fixed", "id": name}  # noqa: E731
    own = lambda name: {"op": "individual", "id": name}  # noqa: E731
    positive = lambda name, value, unit, role: {  # noqa: E731
        "id": name, "value": value, "unit": {"symbol": unit}, "domain": "positive", "role": role}
    parameters, individuals, effects, compartments, derivatives, outputs, starts = [], [], [], [], [], [], {}
    for k in range(terms):
        parameters += [positive(f"CL{k}", 2.0 + 1.5 * k, "L/h", "structural"),
                       positive(f"V{k}", 10.0 + 3.0 * k, "L", "structural")]
    for k in range(terms):
        parameters.append(positive(f"C0{k}", 1.0 + 5.0 / (k + 1), "mg/L", "structural"))
        for name, unit, effect in (("CL", "L/h", 2 * k), ("V", "L", 2 * k + 1)):
            expression = fixed(f"{name}{k}")
            if effect < q:
                effects.append(f"ETA_{name}{k}")
                expression = {"op": "multiply", "args": [expression, {"op": "exp", "arg": {
                    "op": "random_effect", "id": f"ETA_{name}{k}"}}]}
            individuals.append({"id": f"{name}{k}_i", "unit": {"symbol": unit}, "expression": expression})
        individuals.append({"id": f"A{k}", "unit": {"symbol": "mg"}, "expression": {
            "op": "multiply", "args": [fixed(f"C0{k}"), own(f"V{k}_i")]}})
        compartments.append(f"P{k}")
        derivatives.append({"op": "negate", "arg": {"op": "multiply", "args": [
            {"op": "divide", "numerator": own(f"CL{k}_i"), "denominator": own(f"V{k}_i")},
            {"op": "state", "id": f"P{k}"}]}})
        starts[f"P{k}"] = {"source": "individual", "id": f"A{k}"}
        outputs.append({"op": "divide", "numerator": {"op": "state", "id": f"P{k}"},
                        "denominator": own(f"V{k}_i")})
    parameters += [positive("S_ADD", 0.05, "mg/L", "residual"), positive("S_PROP", 0.1, "1", "residual")]
    sd = [(0.04 + 0.01 * e) ** 0.5 for e in range(q)]
    omega = [[sd[a] * sd[b] * (1.0 if a == b else 0.2 if correlated else 0.0) for b in range(q)]
             for a in range(q)]
    package = {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "summed", "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": effects, "covariance": omega}],
            "individual_parameters": individuals,
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": compartments,
                            "derivatives": derivatives, "initial_state": starts,
                            "dosing": {"mode": "routes", "iv": {"compartment": "P0"}}}],
            "interface": {"outputs": [{"id": "CONC", "unit": {"symbol": "mg/L"},
                                       "expression": {"op": "add", "args": outputs}}]},
            "endpoints": [{"id": "DV", "component": "PK", "prediction": {"output": {"id": "CONC"}},
                           "likelihood": {"kind": "combined_normal", "sigma_add": "S_ADD",
                                          "sigma_prop": "S_PROP"}}]},
        "data_bindings": [], "capability_requirements": [], "extensions": {}}
    return package, omega


def conventional_data(q, omega, subjects):
    rng = np.random.default_rng([502, 2000 + q])
    factor = np.linalg.cholesky(np.array(omega))
    samples = (0.25, 0.5, 1.0, 2.0, 3.5, 5.0, 8.0, 12.0, 16.0, 24.0)
    records, draws = [], {}
    for s in range(subjects):
        subject = f"s{s + 1:02d}"
        for at in samples:
            records.append({"subject": subject, "time": at, "order": None, "source_row": len(records),
                            "kind": "observation", "value": 1.0})
        draws[subject] = {"eta": (factor @ rng.standard_normal(q)).tolist(),
                          "residual": (0.1 * rng.standard_normal(len(samples))).tolist()}
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}, draws


class Files:
    """A cell's model, events and draws on disk."""

    def __init__(self, package, events, draws):
        self.folder = tempfile.TemporaryDirectory()
        self.paths = []
        for name, value in (("model", package), ("events", events), ("draws", draws)):
            self.paths.append(Path(self.folder.name) / f"{name}.json")
            self.paths[-1].write_bytes(json.dumps(value).encode())
        self.events = events


def run(files, routes, *options, threads, example=EXAMPLE, limit=None, gib=None):
    """One process of the example. A run past `limit` seconds or `gib` GiB is a budget stop."""
    command = [example, "--model", files.paths[0], "--events", files.paths[1], "--draws", files.paths[2],
               "--routes", ",".join(routes), "--threads", str(threads), *map(str, options)]
    if gib:
        command += ["--memory-limit-gib", str(gib)]
    start = time.monotonic()
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=limit)
    except subprocess.TimeoutExpired:
        return {"budget_stop": f"past {limit} s of wall time"}
    seconds = time.monotonic() - start
    if done.returncode != 0:
        last = (done.stderr.strip().splitlines() or [f"exit {done.returncode}"])[-1]
        if "over the memory limit" in last:
            return {"budget_stop": f"past {gib} GiB resident", "seconds_to_stop": seconds}
        return {"error": last, "exit": done.returncode}
    return json.loads(done.stdout)


def gap(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def cell(label, files, routes, caps, threads, rounds, options=()):
    """Every route alone under the caps, then those that ended together for the ratios."""
    alone, ended = {}, []
    for route in routes:
        result = run(files, [route], "--rounds", 0, "--single", *options, threads=threads,
                     limit=caps["route_run_wall_seconds"], gib=caps["route_run_resident_gib"])
        row = {"route": route}
        if "routes" in result:
            only = result["routes"][0]
            row.update(one_pass_seconds=only["seconds"][0], one_pass_processor_seconds=only["processor_seconds"][0],
                       peak_rss_bytes=result["peak_rss_bytes"], gradient=only["gradient"],
                       counts=only["counts"])
            shape = {k: result[k] for k in ("fixed_effects", "random_effects", "compartments", "subjects")}
            ended.append(route)
        else:
            row.update(result)
        alone[route] = row
        print(f"  {label} {route}: " + (f"{row['one_pass_seconds']:.3f} s" if route in ended
                                       else row.get("budget_stop") or row.get("error")), flush=True)
    out = {"label": label, "routes": list(alone.values())}
    if not ended:
        return out
    out.update(shape)
    # Rounds are for routes a round can afford: one whose single pass took longer than
    # REPEATED_UNDER seconds keeps that pass as its measurement, and says so.
    repeated = [r for r in ended if alone[r]["one_pass_seconds"] <= REPEATED_UNDER]
    together = run(files, repeated, "--rounds", rounds, *options, threads=threads,
                   limit=4 * caps["route_run_wall_seconds"]) if repeated else {}
    if "routes" in together:
        for row in together["routes"]:
            target = alone[row["route"]]
            if row["gradient"] != target["gradient"]:
                raise SystemExit(f"{label}, {row['route']}: together it gave another gradient")
            target.update(seconds=row["seconds"], processor_seconds=row["processor_seconds"],
                          median_seconds=statistics.median(row["seconds"]),
                          median_processor_seconds=statistics.median(row["processor_seconds"]),
                          cold_seconds=row["cold_seconds"])
    elif repeated:
        out["together"] = together
    for route in ended:
        alone[route].setdefault("median_seconds", alone[route]["one_pass_seconds"])
        alone[route]["rounds"] = len(alone[route].get("seconds", [])) or "one pass"
    gradients = {route: alone[route].pop("gradient") for route in ended}
    for route in ended:
        same = route.replace("contracted", "network_forward" if FORWARD[0] in routes else "direct")
        if route.startswith("contracted") and same in gradients:
            alone[route]["gap_to_same_stepper_forward"] = gap(gradients[route], gradients[same])
    existing = [r for r in ended if not r.startswith("contracted")]
    ours = [r for r in ended if r.startswith("contracted")]
    if existing and ours:
        fastest = min(existing, key=lambda r: alone[r]["median_seconds"])
        best = min(ours, key=lambda r: alone[r]["median_seconds"])
        out.update(fastest_existing=fastest, contracted=best,
                   median_ratio=alone[best]["median_seconds"] / alone[fastest]["median_seconds"])
        if "seconds" in alone[fastest] and "seconds" in alone[best]:
            out["ratios"] = [a / b for a, b in zip(alone[best]["seconds"], alone[fastest]["seconds"])]
    out["gradients"] = {route: gradients[route] for route in ended if route.startswith("contracted")}
    return out


def least_stack(files, threads, most_kib):
    """The least stack, in KiB, one subject's pass ends on, by bisection up to the workers' stack."""
    def ends(kib):
        return "ended" in run(files, [CONTRACTED[0]], "--stack-kib", kib, threads=threads, limit=600)

    if not ends(most_kib):
        return {"ends_on_worker_stack": False, "worker_stack_kib": most_kib}
    low, high = 16, most_kib
    while high - low > max(16, high // 50):
        middle = (low + high) // 2
        low, high = (low, middle) if ends(middle) else (middle, high)
    return {"ends_on_worker_stack": True, "worker_stack_kib": most_kib, "least_stack_kib": high}


def with_observations(files, threads):
    """The cell's events with the observations the example scores, for a whole fit."""
    values = run(files, [CONTRACTED[0]], "--observations", threads=threads, limit=600)["observations"]
    events = json.loads(json.dumps(files.events))
    taken = {subject: iter(rows) for subject, rows in values.items()}
    for record in events["records"]:
        if record["kind"] == "observation":
            record["value"] = next(taken[record["subject"]])
    return events


def fit(files, threads, limit):
    """A whole `lbfgs` fit under the contracted adjoint: wall and processor time and what it records."""
    with tempfile.TemporaryDirectory() as folder:
        events, out = Path(folder) / "events.json", Path(folder) / "fit.json"
        events.write_bytes(json.dumps(with_observations(files, threads)).encode())
        command = [MANTRA, "fit", files.paths[0], events, *JET, "--ode-gradient", "contracted_adjoint",
                   "--optimizer", "lbfgs", "--max-iterations", "30", "--no-uncertainty",
                   "--allow-fewer-subjects-than-omega-coordinates",
                   "--threads", str(threads), "--output", out]
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        start = time.monotonic()
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=limit)
        except subprocess.TimeoutExpired:
            return {"budget_stop": f"past {limit} s of wall time"}
        wall = time.monotonic() - start
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        row = {"wall_seconds": wall,
               "processor_seconds": after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime}
        if done.returncode != 0:
            return {**row, "error": (done.stderr.strip().splitlines() or ["no message"])[-1]}
        result = json.loads(out.read_text())
        iterations = result["iterations"]
        row.update(converged=result["converged"], objective=result["objective"], iterations=len(iterations),
                   evaluations={k: sum(i["evaluations"][k] for i in iterations)
                                for k in ("objective", "gradient")},
                   execution=result.get("execution"),
                   gradient_realization=result.get("gradient_realization"),
                   last_iteration={k: iterations[-1].get(k) for k in ("gradient_norm", "step")}
                   if iterations else None,
                   boundary_diagnostics=result.get("boundary_diagnostics", []),
                   said=done.stderr.strip().splitlines()[-3:],
                   declared_few_subjects=[line for line in result.get("boundary_diagnostics", [])
                                          if line.startswith("fewer_subjects")])
        return row


def fits_alone(workload, caps, threads):
    """The whole fits again, by themselves: the study's own cells stay as its report has them."""
    shape = workload["network"]["tiers"]["w125"]
    fits = {}
    for q in (6, 8, 16):
        package, _ = network_model(shape["hidden"], q, True)
        files = Files(package, *network_data(q, True, workload["network"]["subjects"]))
        fits[str(q)] = fit(files, threads, 4 * caps["route_run_wall_seconds"])
        print(f"  fit q{q}: {fits[str(q)]}", flush=True)
    cells = json.loads((STUDY / "reports/contracted_adjoint_width.json").read_text())
    report = {"schema": "mantra.contracted-adjoint-width-fits/v1", "issue": 502, **provenance(ROOT),
              "build_profile": PROFILE, "threads": threads, "cells_head": cells["head"],
              "why": "The study's 8-effect fit ended in an error: a step was accepted, the derivatives at its "
                     "point could not be computed, and the closing evaluation there failed too, which lost the "
                     "fit. A fit now ends at the point before such a step and says so. The fits were run again "
                     "after that change; the cells were not.",
              "superseded": {q: {k: v for k, v in found.items() if k in ("error", "wall_seconds", "converged",
                                                                           "objective", "iterations")}
                             for q, found in cells["fits"].items()},
              "fits": fits}
    (STUDY / "reports/contracted_adjoint_width_fits.json").write_bytes((json.dumps(report, indent=1) + "\n").encode())


def builds():
    """The two build records and what the caps make of them."""
    out = {}
    for label in ("before", "after"):
        path = BUILDS / label / "build.jsonl"
        if not path.exists():
            return {"missing": str(path.relative_to(ROOT))}
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        named = {row["what"]: row for row in rows}
        if "release_binary_bytes" not in named:
            return {"missing": f"{path.relative_to(ROOT)} did not end"}
        out[label] = {
            "rows": rows,
            "binary_bytes": {p: named[f"{p}_binary_bytes"]["bytes"] for p in ("heavy", "release")},
            "engine_rebuild_seconds": statistics.median(named[f"heavy_engine_{i}"]["seconds"] for i in (1, 2, 3)),
            "binary_rebuild_seconds": {
                "heavy": statistics.median(named[f"heavy_cli_{i}"]["seconds"] for i in (1, 2, 3)),
                "release": named["release_cli_1"]["seconds"]}}
    out["growth"] = {
        "binary": {p: out["after"]["binary_bytes"][p] / out["before"]["binary_bytes"][p] - 1.0
                   for p in ("heavy", "release")},
        "engine_rebuild": out["after"]["engine_rebuild_seconds"] / out["before"]["engine_rebuild_seconds"] - 1.0,
        "binary_rebuild": {p: out["after"]["binary_rebuild_seconds"][p] / out["before"]["binary_rebuild_seconds"][p] - 1.0
                           for p in ("heavy", "release")}}
    return out


def decide(report, widths):
    """The protocol's recommendation rule, each part apart, by width."""
    build = report["build"]
    caps_hold = None if "growth" not in build else (
        max(build["growth"]["binary"].values()) <= 0.05
        and build["growth"]["engine_rebuild"] <= 0.25)
    by_width = {}
    for q in widths:
        if q <= 6:
            continue
        cells = [c for c in report["cells"] if c.get("random_effects") == q or c["label"].endswith(f"q{q}")]
        contracted = [r for c in cells for r in c["routes"] if r["route"].startswith("contracted")]
        gaps = [r["gap_to_same_stepper_forward"] for r in contracted if "gap_to_same_stepper_forward" in r]
        stack = report["stack"].get(str(q), {})
        by_width[q] = {
            "every_contracted_run_ended": bool(contracted) and all("one_pass_seconds" in r for r in contracted),
            "W1_worst_gap": max(gaps, default=None),
            "W1_holds": all(g <= 1e-8 for g in gaps),
            "W1_cells_compared": len(gaps),
            "ends_on_worker_stack": stack.get("ends_on_worker_stack"),
        }
        by_width[q]["measured_parts_hold"] = bool(
            by_width[q]["every_contracted_run_ended"] and by_width[q]["W1_holds"]
            and by_width[q]["ends_on_worker_stack"])
    return {"by_width": by_width, "build_caps_hold": caps_hold,
            "W5_existing_widths_same_bytes": report["existing_widths"].get("same_bytes"),
            "tests": "W2, W3, W4 and W6 are tests of crates/mantra-information/tests/contracted_adjoint_width.rs; "
                     "the README records their run"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--fits", action="store_true",
                        help="run the whole fits alone, into reports/contracted_adjoint_width_fits.json")
    args = parser.parse_args()
    declared = json.loads((STUDY / "protocol.json").read_text())
    caps = declared["resources"]["caps"]
    threads = declared["resources"]["threads"]
    workload = declared["workload"]
    if args.fits:
        return fits_alone(workload, caps, threads)
    widths = workload["widths"]
    subjects = workload["network"]["subjects"]
    tiers = list(workload["network"]["tiers"].items())
    rounds = 5
    if args.preview:
        caps = {**caps, "route_run_wall_seconds": 120}
        widths, tiers, rounds, subjects = [6, 8, 16], tiers[:1], 2, 2
    before = os.getloadavg()
    cells, stack, fits = [], {}, {}
    for tier, shape in tiers:
        for q in widths:
            variants = [True] + ([False] if tier == "w125" and q in (8, 16) else [])
            for correlated in variants:
                package, weights = network_model(shape["hidden"], q, correlated)
                files = Files(package, *network_data(q, correlated, subjects))
                label = f"{tier} {'correlated' if correlated else 'diagonal'} q{q}"
                found = cell(label, files, [*CONTRACTED, *FORWARD], caps, threads, rounds)
                found.update(model="network", tier=tier, weights=weights, omega="correlated" if correlated else "diagonal")
                cells.append(found)
                if tier == tiers[0][0] and correlated:
                    stack[str(q)] = least_stack(files, threads, 64 << 10)
                    print(f"  stack q{q}: {stack[str(q)]}", flush=True)
                if tier == ("w41" if args.preview else "w125") and correlated and q in (6, 8, 16):
                    fits[str(q)] = fit(files, threads, 4 * caps["route_run_wall_seconds"])
                    print(f"  fit q{q}: {fits[str(q)]}", flush=True)
    for q in widths:
        package, omega = conventional_model(q, True)
        files = Files(package, *conventional_data(q, omega, subjects))
        found = cell(f"conventional q{q}", files, [*CONTRACTED, *PLAIN], caps, threads, rounds,
                     options=("--integrator",))
        found.update(model="conventional", omega="correlated")
        cells.append(found)
    # W5: the widths compiled before, against the example built before the extension.
    existing = {"rows": []}
    old = BUILDS / "before/contracted_adjoint_cost"
    if old.exists():
        for tier, shape in tiers[:2]:
            for q in (1, 2, 4, 6):
                package, _ = network_model(shape["hidden"], q, True)
                files = Files(package, *network_data(q, True, subjects))
                pair = [run(files, CONTRACTED, "--rounds", 0, "--single", threads=threads, example=e, limit=600)
                        for e in (old, EXAMPLE)]
                same = all("routes" in p for p in pair) and all(
                    a["gradient"] == b["gradient"] for a, b in zip(pair[0]["routes"], pair[1]["routes"]))
                seconds = [[r["seconds"][0] for r in p.get("routes", [])] for p in pair]
                existing["rows"].append({"tier": tier, "random_effects": q, "same_bytes": same,
                                         "one_pass_seconds_before": seconds[0], "one_pass_seconds_after": seconds[1]})
                print(f"  existing {tier} q{q}: same bytes {same}", flush=True)
        existing["same_bytes"] = all(row["same_bytes"] for row in existing["rows"])
    else:
        existing["missing"] = str(old.relative_to(ROOT))
    gradients = {c["label"]: c.pop("gradients") for c in cells if "gradients" in c}
    report = {"schema": "mantra.contracted-adjoint-width-evidence/v1", "issue": 502,
              **provenance(ROOT), "preview": args.preview, "build_profile": PROFILE,
              "deviations": DEVIATIONS,
              "threads": threads, "rounds": rounds, "caps": caps,
              "machine": {"processor": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                                       capture_output=True, text=True).stdout.strip(),
                          "cores": os.cpu_count()},
              "load_average": {"before": before, "after": os.getloadavg()},
              "cells": cells, "stack": stack, "fits": fits, "existing_widths": existing, "build": builds()}
    report["recommendation"] = decide(report, widths)
    out = (ROOT / "target/contracted_adjoint_width_preview.json" if args.preview
           else STUDY / "reports/contracted_adjoint_width.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    (ROOT / "target/contracted_adjoint_width_gradients.json").write_bytes(json.dumps(gradients).encode())
    print(json.dumps(report["recommendation"], indent=1))


if __name__ == "__main__":
    main()
