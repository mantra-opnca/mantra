#!/usr/bin/env python3
"""Issue #455: the cost and agreement study of the contracted adjoint, as
`validation/contracted_adjoint/protocol.json` declares it.

Builds each cell's hybrid neural ODE from `fixtures/neural_hybrid_ode.model.json`, runs every route
in turn in one process of `crates/mantra-kernel-jit/examples/contracted_adjoint_cost.rs` (compiled
tape programs installed, as in the `mantra` binary), each route again alone for its peak resident
set, and the tolerance ladder, then writes `reports/contracted_adjoint.json` with the declared
rule's verdict. On demand (`just on-demand contracted-adjoint`). `--preview` runs two cells into
`target/contracted_adjoint_preview.json`, never the committed report.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "validation/scripts"))
from evidence_provenance import provenance  # noqa: E402

STUDY = ROOT / "validation/contracted_adjoint"
PROFILE = "heavy"
EXAMPLE = ROOT / f"target/{PROFILE}/examples/contracted_adjoint_cost"
TIMES = (0.5, 2.0, 6.0, 11.0, 13.0, 16.0, 20.0, 24.0)
SD = {"ETA_CL": 0.3, "ETA_KA": 0.4, "ETA_V1": 0.2, "ETA_Q": 0.25}
CARRIER = {"ETA_CL": "CL", "ETA_KA": "Ka", "ETA_V1": "V1", "ETA_Q": "Q"}
CONTRACTED = ("contracted:tsit45_jet", "contracted:vern7_jet")
FORWARD = ("network_forward:tsit45_jet", "network_forward:vern7_jet", "network_forward:rodas4_jet")


def model(hidden, etas, seed):
    """The fixture with its network's hidden layers replaced and `etas` as its random effects."""
    package = json.loads((ROOT / "fixtures/neural_hybrid_ode.model.json").read_text())
    science = package["scientific_model"]
    rng = np.random.default_rng([455, seed])
    parameters = [p for p in science["parameters"] if not p["id"].startswith("FLUX_")]
    network = science["networks"][0]
    network.pop("initialization")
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
    effect_of = {CARRIER[eta]: eta for eta in etas}
    for individual in science["individual_parameters"]:
        name = individual["id"].removesuffix("_i")
        if name in CARRIER.values():
            fixed = {"op": "fixed", "id": name}
            individual["expression"] = fixed if name not in effect_of else {
                "op": "multiply", "args": [fixed, {"op": "exp", "arg": {
                    "op": "random_effect", "id": effect_of[name]}}]}
    science["random_effects"] = [{
        "id": "IIV", "effects": list(etas),
        "covariance": [[SD[a] * SD[b] * (1.0 if a == b else 0.2) for b in etas] for a in etas]}]
    count = sum(p["id"].startswith("FLUX_") for p in parameters)
    return package, count


def data(etas, subjects):
    """The design with placeholder observations, and each subject's drawn effects and residuals."""
    rng = np.random.default_rng([455, 1000 + len(etas)])
    covariance = np.array([[SD[a] * SD[b] * (1.0 if a == b else 0.2) for b in etas] for a in etas])
    factor = np.linalg.cholesky(covariance)
    records, draws = [], {}
    for s in range(subjects):
        subject = f"s{s + 1:02d}"
        renal = 90.0 - 4.0 * s

        def add(time, order, body):
            records.append({"subject": subject, "time": time, "order": order,
                            "source_row": len(records), **body})

        for time, value in ((0.0, renal), (12.0, round(renal / 1.5, 1))):
            add(time, 0, {"kind": "series_event", "series": "RENAL", "value": value})
        for time, route in ((0.0, "iv"), (12.0, "extravascular")):
            add(time, 1, {"kind": "dose", "administration": route, "amount": 100.0})
        for time in TIMES:
            add(time, None, {"kind": "observation", "value": 1.0})
        draws[subject] = {"eta": (factor @ rng.standard_normal(len(etas))).tolist(),
                          "residual": rng.standard_normal(len(TIMES)).tolist()}
    events = json.loads((ROOT / "fixtures/neural_hybrid_ode.events.json").read_text())
    return {**{k: v for k, v in events.items() if k != "records"}, "records": records}, draws


def run(files, routes, *options, threads):
    done = subprocess.run(
        [EXAMPLE, "--model", files[0], "--events", files[1], "--draws", files[2],
         "--routes", ",".join(routes), "--threads", str(threads), *map(str, options)],
        capture_output=True, text=True)
    if done.returncode != 0:
        return {"error": (done.stderr.strip().splitlines() or [f"exit {done.returncode}"])[-1]}
    return json.loads(done.stdout)


def gap(a, b):
    """The largest entrywise difference against `b`'s largest entry."""
    a, b = np.array(a), np.array(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def carrier_entries(route, p, q):
    """Scalars per compartment a route's forward solve carries: the random effects' second-order
    jet and, backward, a state and a cotangent of `q + 2`; or a third-order jet over the fixed and
    random effects (`network_forward` drops every slot with two fixed effects)."""
    if route.startswith("contracted"):
        return {"forward": 1 + q + q * (q + 1) // 2, "backward": 2 * (q + 2)}
    second, third = q * (q + 1) // 2, q * (q + 1) * (q + 2) // 6
    linear = 1 + p + q + p * q + second + p * second + third
    if route.startswith("network_forward"):
        return {"forward": linear, "backward": 0}
    return {"forward": linear + p * (p + 1) // 2, "backward": 0}


def cell(tier, hidden, etas, threads, rounds, subjects, routes):
    package, weights = model(hidden, etas, sum(hidden))
    events, draws = data(etas, subjects)
    with tempfile.TemporaryDirectory() as folder:
        files = []
        for name, value in (("model", package), ("events", events), ("draws", draws)):
            files.append(Path(folder) / f"{name}.json")
            files[-1].write_bytes(json.dumps(value).encode())
        together = run(files, routes, "--rounds", rounds, threads=threads)
        if "error" in together:
            raise SystemExit(f"{tier}, {len(etas)} effects: {together['error']}")
        walked = run(files, routes, "--rounds", 2, "--walked", threads=threads)
        if "error" in walked:
            raise SystemExit(f"{tier}, walked: {walked['error']}")
        alone = {route: run(files, [route], "--rounds", 0, threads=threads) for route in routes}
        lean = {route: run(files, [route], "--rounds", 0, "--walked", threads=threads)
                ["peak_rss_bytes"] for route in routes}
        refusal = run(files, ["factored:tsit45_jet"], "--rounds", 0, threads=threads)
    gradients = {row["route"]: row["gradient"] for row in together["routes"]}
    rows = []
    for row in together["routes"]:
        route = row["route"]
        solo = alone[route]
        if "error" in solo:
            raise SystemExit(f"{tier}, {route} alone: {solo['error']}")
        if solo["routes"][0]["gradient"] != row["gradient"]:
            raise SystemExit(f"{tier}, {route}: alone it gave another gradient")
        entry = {k: row[k] for k in ("route", "seconds", "processor_seconds", "cold_seconds",
                                      "counts")}
        entry["median_seconds"] = statistics.median(row["seconds"])
        entry["peak_rss_bytes"] = solo["peak_rss_bytes"]
        entry["entries_per_compartment"] = carrier_entries(route, together["fixed_effects"],
                                                           len(etas))
        same = route.replace("contracted", "network_forward")
        if route.startswith("contracted"):
            entry["gap_to_network_forward"] = gap(row["gradient"], gradients[same])
        rows.append(entry)
    seconds = {row["route"]: row["seconds"] for row in rows}
    existing = [r for r in routes if not r.startswith("contracted")]
    fastest = min(existing, key=lambda r: statistics.median(seconds[r]))
    if any(row["gradient"] != gradients[row["route"]] for row in walked["routes"]):
        raise SystemExit(f"{tier}: a walked gradient is not the compiled one's bits")
    ratios = {r: [a / b for a, b in zip(seconds[r], seconds[fastest])]
              for r in routes if r.startswith("contracted")}
    processor = {row["route"]: statistics.median(row["processor_seconds"]) for row in rows}
    cold = {row["route"]: row["cold_seconds"] for row in rows}
    best = min(ratios, key=lambda r: statistics.median(ratios[r]))
    # Beside the decision: the same ratio with no compiled tape programs, which only the existing
    # routes have, so that the algorithm's part shows apart from the compiler's.
    plain = {row["route"]: statistics.median(row["seconds"]) for row in walked["routes"]}
    rss = {row["route"]: row["peak_rss_bytes"] for row in rows}
    out = {"tier": tier, "hidden": hidden, "weights": weights, "random_effects": len(etas),
           "subjects": subjects, "routes": rows, "factored": refusal.get("error", "ran"),
           "fastest_existing": fastest, "contracted": best, "ratios": ratios[best],
           "median_ratio": statistics.median(ratios[best]),
           "processor_ratio": (processor[best] / processor[fastest]),
           "cold_ratio": cold[best] / cold[fastest],
           "walked_seconds": plain,
           "walked_ratio": (min(plain[r] for r in ratios) / min(plain[r] for r in existing)),
           "rss_ratio": rss[best] / rss[fastest],
           "walked_rss_bytes": lean, "walked_rss_ratio": lean[best] / lean[fastest]}
    print(f"{tier} q={len(etas)}: {best} / {fastest} = {out['median_ratio']:.3f} "
          f"(memory {out['rss_ratio']:.3f})", flush=True)
    return out


def tolerance_ladder(hidden, etas, threads, subjects):
    """A2: against another discretization, at the default tolerances and three times ten tighter."""
    package, _ = model(hidden, etas, sum(hidden))
    events, draws = data(etas, subjects)
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        files = []
        for name, value in (("model", package), ("events", events), ("draws", draws)):
            files.append(Path(folder) / f"{name}.json")
            files[-1].write_bytes(json.dumps(value).encode())
        default = run(files, CONTRACTED[:1], "--rounds", 0, threads=threads)["tolerances"]
        for power in range(4):
            rtol, atol = default["rtol"] / 10 ** power, default["atol"] / 10 ** power
            result = run(files, [*CONTRACTED, "network_forward:rodas4_jet"], "--rounds", 0,
                         "--rtol", rtol, "--atol", atol, threads=threads)
            if "error" in result:
                raise SystemExit(f"tolerance ladder at {rtol}: {result['error']}")
            by_route = {row["route"]: row["gradient"] for row in result["routes"]}
            rows.append({"rtol": rtol, "atol": atol, "gap_to_rodas4_jet": {
                r: gap(by_route[r], by_route["network_forward:rodas4_jet"]) for r in CONTRACTED}})
    return rows


def decide(cells, ladder):
    """The protocol's rule, each part apart."""
    deciding = [c for c in cells if c["weights"] >= 100 and c["random_effects"] >= 2]
    gaps = [row["gap_to_network_forward"] for c in cells for row in c["routes"]
            if "gap_to_network_forward" in row]
    a2 = {}
    for route in CONTRACTED:
        series = [row["gap_to_rodas4_jet"][route] for row in ladder]
        a2[route] = {"falls": all(b < a for a, b in zip(series, series[1:])),
                     "tightest": series[-1]}
    parts = {
        "time": bool(deciding) and all(c["median_ratio"] <= 0.5 for c in deciding),
        "A1_same_stepper": max(gaps) <= 1e-8,
        "A2_tolerance": all(v["falls"] and v["tightest"] <= 1e-6 for v in a2.values()),
        "memory": bool(deciding) and all(c["rss_ratio"] <= 1.0 for c in deciding),
    }
    return {"parts": parts, "worst_same_stepper_gap": max(gaps), "tolerance": a2,
            "worst_deciding_ratio": max((c["median_ratio"] for c in deciding), default=None),
            "verdict": "go" if all(parts.values()) else "no-go"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    declared = json.loads((STUDY / "protocol.json").read_text())
    workload = declared["workload"]
    threads = declared["measurement"]["threads"]
    tiers = list(workload["tiers"].items())
    rounds, subjects = (2, 2) if args.preview else (5, workload["subjects"])
    before = os.getloadavg()
    cells = []
    for tier, shape in tiers:
        for count, etas in workload["random_effects"].items():
            if args.preview and tier == tiers[-1][0] and count != "2":
                continue
            routes = [*CONTRACTED, *FORWARD]
            if tier == "w41" and int(count) <= 2:
                routes.append("direct:tsit45_jet")
            cells.append(cell(tier, shape["hidden"], etas, threads, rounds, subjects, routes))
    ladder = tolerance_ladder(tiers[0][1]["hidden"], workload["random_effects"]["2"], threads,
                              subjects)
    report = {"schema": "mantra.contracted-adjoint-evidence/v1", "issue": 455,
              "provenance": provenance(ROOT), "preview": args.preview, "build_profile": PROFILE,
              "threads": threads, "rounds": rounds,
              "load_average": {"before": before, "after": os.getloadavg(),
                               "cores": os.cpu_count()},
              "cells": cells, "tolerance_ladder": ladder, "decision": decide(cells, ladder)}
    out = (ROOT / "target/contracted_adjoint_preview.json" if args.preview
           else STUDY / "reports/contracted_adjoint.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(json.dumps(report["decision"], indent=1))


if __name__ == "__main__":
    main()
