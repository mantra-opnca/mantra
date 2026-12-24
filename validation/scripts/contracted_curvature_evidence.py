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

import contracted_adjoint_evidence as gradient
from evidence_provenance import provenance

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "validation/contracted_curvature"
MEMORY_LIMIT_GIB = 8
TIME_LIMIT_SECONDS = 1200
METHOD = "tsit45_jet"
RECORDS = (8, 16, 32)


def run(files, routes, threads, *options):
    """One process, which ends itself at the memory limit; its report, or its named outcome."""
    try:
        done = subprocess.run(
            [gradient.EXAMPLE, "--model", files[0], "--events", files[1], "--draws", files[2],
             "--routes", ",".join(f"{r}:{METHOD}" for r in routes), "--threads", str(threads),
             "--memory-limit-gib", str(MEMORY_LIMIT_GIB), *map(str, options)],
            capture_output=True, text=True, timeout=TIME_LIMIT_SECONDS)
    except subprocess.TimeoutExpired:
        return {"outcome": f"over {TIME_LIMIT_SECONDS} s"}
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
                   "--rounds", rounds)
        if both["outcome"] != "ran":
            raise SystemExit(f"{tier}, {len(etas)} effects: {both['outcome']}")
        alone = {r: run(files, [r], threads, "--rounds", 0)
                 for r in ("hessian_contracted", "hessian_differences")}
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    declared = json.loads((ROOT / "validation/contracted_adjoint/protocol.json").read_text())
    workload, threads = declared["workload"], 4
    rounds, subjects = (1 if args.preview else 5), workload["subjects"]
    before = os.getloadavg()
    cells = []
    for tier, shape in workload["tiers"].items():
        for count, etas in workload["random_effects"].items():
            if args.preview and (tier, count) not in (("w41", "1"), ("w41", "2"), ("w125", "2")):
                continue
            cells.append(cell(tier, shape["hidden"], etas, threads, rounds, subjects,
                              len(gradient.TIMES), True))
    records = [cell("w125", workload["tiers"]["w125"]["hidden"], workload["random_effects"]["2"],
                    threads, rounds, subjects, n, False)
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
