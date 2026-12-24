#!/usr/bin/env python3
"""Issue #455: the cost and agreement of the observed Hessian by the contracted adjoint, as
`validation/contracted_curvature/protocol.json` declares it.

The cells are `contracted_adjoint_evidence.py`'s, built by its functions. In each, the new route and
central differences of the contracted gradient run in turn in one process; the two exact existing
routes run once each in a process of their own that ends itself at the declared memory limit, the
matrix-free one on two columns and one mixed direction, its whole matrix scaled from them. Writes
`reports/contracted_curvature.json` with the declared rule's verdict. On demand
(`just on-demand contracted-curvature`). `--preview` runs the smallest network and one large cell,
one round, into `target/contracted_curvature_preview.json`, never the committed report.
`--trust-region` times one outer iteration of `rtr` on the 125-weight, two-effect cell by both
Hessians instead, for the protocol's wiring rule, into `reports/trust_region_iteration.json`.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import contracted_adjoint_evidence as gradient
from evidence_provenance import provenance

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "validation/contracted_curvature"
MEMORY_LIMIT_GIB = 8
TIME_LIMIT_SECONDS = 1200
# The process that alternates the new route with the differences: a limit against a hang alone.
ALTERNATED_LIMIT_SECONDS = 5400
METHOD = "tsit45_jet"
RECORDS = (8, 16, 32)


def run(files, routes, threads, *options, limit=TIME_LIMIT_SECONDS):
    """One process, which ends itself at the memory limit; its report, or its named outcome."""
    try:
        done = subprocess.run(
            [gradient.EXAMPLE, "--model", files[0], "--events", files[1], "--draws", files[2],
             "--routes", ",".join(f"{r}:{METHOD}" for r in routes), "--threads", str(threads),
             "--memory-limit-gib", str(MEMORY_LIMIT_GIB), *map(str, options)],
            capture_output=True, text=True, timeout=limit)
    except subprocess.TimeoutExpired:
        return {"outcome": f"over {limit} s"}
    if done.returncode == 3:
        return {"outcome": f"over {MEMORY_LIMIT_GIB} GiB"}
    if done.returncode != 0:
        return {"outcome": (done.stderr.strip().splitlines() or [f"exit {done.returncode}"])[-1]}
    report = json.loads(done.stdout)
    return {"outcome": "ran", "peak_rss_bytes": report["peak_rss_bytes"],
            "fixed_effects": report["fixed_effects"],
            "routes": {row["route"].split(":")[0]: row for row in report["routes"]}}


def matrix(row):
    """A Hessian route's columns, one a row, and which they are."""
    own = row["counts"]["contracted"]
    return np.array(row["gradient"]).reshape(-1, own["dimension"]), own["columns"]


def gap(a, b):
    """The largest entrywise difference against `b`'s largest entry."""
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def files_of(folder, hidden, etas, subjects, records):
    times = gradient.TIMES
    if records != len(times):
        gradient.TIMES = tuple(float(t) for t in np.linspace(0.5, 24.0, records).round(3)
                               + 0.01 * (np.linspace(0.5, 24.0, records).round(3) == 12.0))
    try:
        package, weights = gradient.model(hidden, etas, sum(hidden))
        events, draws = gradient.data(etas, subjects)
    finally:
        gradient.TIMES = times
    files = []
    for name, value in (("model", package), ("events", events), ("draws", draws)):
        files.append(Path(folder) / f"{name}.json")
        files[-1].write_bytes(json.dumps(value).encode())
    return files, weights


def cell(tier, hidden, etas, threads, rounds, subjects, records, exact):
    with tempfile.TemporaryDirectory() as folder:
        files, weights = files_of(folder, hidden, etas, subjects, records)
        both = run(files, ["hessian_contracted", "hessian_differences"], threads,
                   "--rounds", rounds, limit=ALTERNATED_LIMIT_SECONDS)
        if both["outcome"] != "ran":
            raise SystemExit(f"{tier}, {len(etas)} effects: {both['outcome']}")
        # For the peak memory of a route alone; the differences take minutes a pass, so one pass.
        alone = {r: run(files, [r], threads, "--rounds", 0, *only)
                 for r, only in (("hessian_contracted", ()), ("hessian_differences", ("--single",)))}
        action = run(files, ["action_contracted", "contracted"], threads, "--rounds", rounds)
        free = dense = {"outcome": "not asked for"}
        if exact:
            free = run(files, ["hessian_matrix_free"], threads, "--single", "--rounds", 0,
                       "--columns", 2)
            if free["outcome"] == "ran":
                mixed = run(files, ["action_matrix_free"], threads, "--single", "--rounds", 0)
            dense = run(files, ["hessian_dense"], threads, "--single", "--rounds", 0)
    ours = both["routes"]["hessian_contracted"]
    whole, _ = matrix(ours)
    dimension = len(whole)
    differenced, _ = matrix(both["routes"]["hessian_differences"])
    seconds = {"contracted": ours["seconds"],
               "differences": both["routes"]["hessian_differences"]["seconds"]}
    rows = {
        name: {"outcome": "ran", "seconds": seconds[name],
               "median_seconds": statistics.median(seconds[name]), "scaled": False,
               "peak_rss_bytes": alone[f"hessian_{name}"]["peak_rss_bytes"]}
        for name in seconds}
    rows["differences"]["gap"] = gap(differenced, whole)
    rows["contracted"]["asymmetry"] = gap(whole, whole.T)
    rows["contracted"]["action_seconds"] = statistics.median(
        action["routes"]["action_contracted"]["seconds"])
    rows["contracted"]["gradient_seconds"] = statistics.median(
        action["routes"]["contracted"]["seconds"])
    rows["matrix_free"], rows["dense"] = {"outcome": free["outcome"]}, {"outcome": dense["outcome"]}
    if free["outcome"] == "ran":
        row = free["routes"]["hessian_matrix_free"]
        columns, which = matrix(row)
        setup = row["counts"]["contracted"]["setup_seconds"]
        total = setup + (row["seconds"][0] - setup) / len(which) * dimension
        rows["matrix_free"] |= {
            "median_seconds": total, "scaled": True, "setup_seconds": setup,
            "seconds_a_column": (row["seconds"][0] - setup) / len(which),
            "peak_rss_bytes": free["peak_rss_bytes"], "columns_gap": gap(whole[which], columns),
            "mixed_outcome": mixed["outcome"]}
        if mixed["outcome"] == "ran":
            rows["matrix_free"]["mixed_gap"] = gap(
                np.array(action["routes"]["action_contracted"]["gradient"]),
                np.array(mixed["routes"]["action_matrix_free"]["gradient"]))
    if dense["outcome"] == "ran":
        row = dense["routes"]["hessian_dense"]
        rows["dense"] |= {"median_seconds": row["seconds"][0], "scaled": False,
                          "peak_rss_bytes": dense["peak_rss_bytes"],
                          "gap": gap(whole, matrix(row)[0])}
    existing = [r for r in ("matrix_free", "dense") if rows[r]["outcome"] == "ran"]
    mine = rows["contracted"]
    out = {"tier": tier, "hidden": hidden, "weights": weights, "random_effects": len(etas),
           "records": records, "subjects": subjects, "coordinates": dimension, "routes": rows,
           "ratio_to_differences": statistics.median(
               a / b for a, b in zip(seconds["contracted"], seconds["differences"]))}
    if existing:
        fastest = min(existing, key=lambda r: rows[r]["median_seconds"])
        out |= {"fastest_exact": fastest,
                "ratio_to_exact": mine["median_seconds"] / rows[fastest]["median_seconds"],
                "memory_ratio": mine["peak_rss_bytes"]
                / min(rows[r]["peak_rss_bytes"] for r in existing)}
    print(f"{tier} q={len(etas)} records={records}: {mine['median_seconds']:.3g} s, "
          f"{out['ratio_to_differences']:.3f} of differences; matrix-free {free['outcome']}, "
          f"dense {dense['outcome']}", flush=True)
    return out


def kept(name, measure, head):
    """`measure()`, or what an earlier run of the same clean commit that did not finish measured."""
    path = ROOT / "target/contracted_curvature_cells.json"
    saved = json.loads(path.read_text()) if path.exists() else {}
    if saved.get("head") != head["head"] or head["working_tree_dirty"]:
        saved = {"head": head["head"], "cells": {}}
    if name not in saved["cells"]:
        saved["cells"][name] = measure()
        path.write_bytes(json.dumps(saved).encode())
    return saved["cells"][name]


def decide(cells):
    """The protocol's rule, each part apart. A3 is read before the matrix is symmetrized."""
    deciding = [c for c in cells if c["weights"] >= 100 and c["random_effects"] >= 2]
    gaps = [c["routes"]["matrix_free"][k] for c in cells for k in ("columns_gap", "mixed_gap")
            if k in c["routes"]["matrix_free"]]
    dense = [c["routes"]["dense"]["gap"] for c in cells if "gap" in c["routes"]["dense"]]
    asymmetry = [c["routes"]["contracted"]["asymmetry"] for c in cells]
    exact = [c for c in deciding if "ratio_to_exact" in c]
    peak = max(c["routes"]["contracted"]["peak_rss_bytes"] for c in cells)
    parts = {
        "A1_action": bool(gaps) and max(gaps) <= 1e-8,
        "A2_dense": bool(dense) and max(dense) <= 1e-8,
        "A3_symmetry": max(asymmetry) <= 1e-9,
        "time_exact": bool(deciding) and all(c["ratio_to_exact"] <= 0.5 for c in exact),
        "time_differences": bool(deciding)
        and all(c["ratio_to_differences"] <= 1.0 for c in deciding),
        "memory": peak < 2 << 30 and all(c["memory_ratio"] <= 1.0 for c in cells
                                         if "memory_ratio" in c),
    }
    return {"parts": parts, "worst_action_gap": max(gaps, default=None),
            "worst_dense_gap": max(dense, default=None), "worst_asymmetry": max(asymmetry),
            "worst_ratio_to_exact": max((c["ratio_to_exact"] for c in exact), default=None),
            "deciding_cells": len(deciding), "deciding_cells_with_an_exact_route": len(exact),
            "worst_ratio_to_differences": max((c["ratio_to_differences"] for c in deciding),
                                              default=None),
            "peak_rss_bytes": peak, "verdict": "go" if all(parts.values()) else "no-go"}


def fitted(command, output):
    """One `mantra fit` under this file's limits: its outcome, wall time, peak memory and result."""
    started, peak, outcome = time.monotonic(), 0, "ran"
    with tempfile.TemporaryFile("w+") as errors:
        child = subprocess.Popen([*map(str, command), "--output", str(output)],
                                 stdout=subprocess.DEVNULL, stderr=errors)
        while child.poll() is None:
            seen = subprocess.run(["ps", "-o", "rss=", "-p", str(child.pid)],
                                  capture_output=True, text=True).stdout.strip()
            peak = max(peak, 1024 * int(seen or 0))
            if peak > MEMORY_LIMIT_GIB << 30:
                outcome = f"over {MEMORY_LIMIT_GIB} GiB"
                child.kill()
            elif time.monotonic() - started > TIME_LIMIT_SECONDS:
                outcome = f"over {TIME_LIMIT_SECONDS} s"
                child.kill()
            time.sleep(0.02)
        seconds = time.monotonic() - started
        if outcome == "ran" and child.returncode != 0:
            errors.seek(0)
            raise SystemExit(errors.read()[-800:])
    result = json.loads(Path(output).read_text()) if outcome == "ran" else None
    return {"outcome": outcome, "seconds": seconds, "peak_rss_bytes": peak}, result


def trust_region():
    """One outer iteration of `rtr`: gradient, Hessian, dense metric and trials, by each route."""
    declared = json.loads((ROOT / "validation/contracted_adjoint/protocol.json").read_text())
    workload, cli = declared["workload"], ROOT / "target/heavy/mantra"
    etas, routes, objectives = workload["random_effects"]["2"], {}, {}
    steppers = [x for order in ("value-only", "first-order", "second-order", "higher-order")
                for x in (f"--generic-ode-solver-{order}", METHOD)]
    with tempfile.TemporaryDirectory() as folder:
        files, weights = files_of(folder, workload["tiers"]["w125"]["hidden"], etas,
                                  workload["subjects"], len(gradient.TIMES))
        simulated, events = Path(folder) / "simulated.json", json.loads(files[1].read_text())
        subprocess.run([cli, "simulate", *files[:2], "--seed", "455", "--output", simulated],
                       check=True, capture_output=True)
        drawn = {(r["subject"], r["source_row"]): r["simulated_observation"]
                 for r in json.loads(simulated.read_text())["records"]}
        for record in events["records"]:
            if record["kind"] == "observation":
                record["value"] = drawn[record["subject"], record["source_row"]]
        files[1].write_bytes(json.dumps(events).encode())
        for route, repeats in (("contracted_adjoint", 5), ("forward", 1)):
            runs = []
            for _ in range(repeats):
                run_, result = fitted(
                    [cli, "fit", *files[:2], "--optimizer", "rtr", "--max-iterations", "1",
                     "--no-uncertainty", "--threads", "4", "--ode-gradient", route, *steppers],
                    Path(folder) / "fit.json")
                runs.append(run_)
                if result:
                    step = result["iterations"][0]
                    objectives[route] = {
                        "objective": step["objective"], "gradient_norm": step["gradient_norm"],
                        "evaluations": step["evaluations"],
                        "rejection_reason": step.get("rejection_reason")}
            routes[route] = {"runs": runs, "iteration": objectives.get(route),
                             "median_seconds": statistics.median(r["seconds"] for r in runs)}
    ratio = routes["contracted_adjoint"]["median_seconds"] / routes["forward"]["median_seconds"]
    report = {"schema": "mantra.contracted-curvature-trust-region/v1", "issue": 455,
              "provenance": provenance(ROOT), "weights": weights, "random_effects": len(etas),
              "threads": 4, "routes": routes, "ratio": ratio,
              "forward_finished": routes["forward"]["runs"][0]["outcome"] == "ran",
              "rule": "at most half the forward iteration's time", "wired": ratio <= 0.5}
    out = STUDY / "reports/trust_region_iteration.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(json.dumps({k: report[k] for k in ("ratio", "wired", "forward_finished")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trust-region", action="store_true")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if args.trust_region:
        return trust_region()
    declared = json.loads((ROOT / "validation/contracted_adjoint/protocol.json").read_text())
    workload, threads = declared["workload"], 4
    rounds, subjects = (1 if args.preview else 5), workload["subjects"]
    before, head = os.getloadavg(), provenance(ROOT)
    cells = []
    for tier, shape in workload["tiers"].items():
        for count, etas in workload["random_effects"].items():
            if args.preview and (tier, count) not in (("w41", "1"), ("w41", "2"), ("w125", "2")):
                continue
            cells.append(kept(f"{tier} {count} {rounds}", lambda: cell(
                tier, shape["hidden"], etas, threads, rounds, subjects, len(gradient.TIMES),
                True), head))
    records = [kept(f"records {n} {rounds}", lambda: cell(
                   "w125", workload["tiers"]["w125"]["hidden"], workload["random_effects"]["2"],
                   threads, rounds, subjects, n, False), head)
               for n in (RECORDS[:1] + RECORDS[-1:] if args.preview else RECORDS)]
    report = {"schema": "mantra.contracted-curvature-evidence/v1", "issue": 455,
              "provenance": provenance(ROOT), "preview": args.preview,
              "build_profile": gradient.PROFILE, "threads": threads, "rounds": rounds,
              "memory_limit_gib": MEMORY_LIMIT_GIB, "time_limit_seconds": TIME_LIMIT_SECONDS,
              "load_average": {"before": before, "after": os.getloadavg(),
                               "cores": os.cpu_count()},
              "cells": cells, "records": records, "decision": decide(cells)}
    out = (ROOT / "target/contracted_curvature_preview.json" if args.preview
           else STUDY / "reports/contracted_curvature.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(json.dumps(report["decision"], indent=1))


if __name__ == "__main__":
    main()
