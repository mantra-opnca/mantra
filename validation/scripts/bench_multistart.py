#!/usr/bin/env python3
"""Shared multi-start grid, MANTRA vs FeRx (issue #23, robustness). Usage:
    bench_multistart.py REPO_ROOT [--starts K] [--cases a,b] [--workers W] [--seed S]

`K` starting points are drawn once per case and handed, identically, to every arm: each fixed effect and residual SD is the
case's declared (init) value times a log-uniform factor in [1/3, 3], each Omega / Omega_iov diagonal a factor in [1/5, 5]
(off-diagonals start at zero). Arms: MANTRA `rtr` and `lbfgs` (the occasion case uses `fit-occasion`, its only fitter) and
FeRx `nlopt_lbfgs`, plus one FeRx run with its own native multi-start (`n_starts = K`, from the file's init). The case's real
data are fitted, so the question is robustness to the start, not recovery.

Every run is a row (nothing dropped). After the fit each terminal point is evaluated by BOTH tools' objectives at the same
natural-scale parameters (MANTRA's exact Laplace via `ferx_fixed_point`; FeRx's exact-anchor n=1 via `ferx-fixed-point` with its
own conditional modes), so an objective disagreement is separated from a path disagreement. The classification of a run uses
MANTRA's objective, against the best terminal objective seen for the case on any arm: `best` (within 0.01 nats), `worse_mode`
(converged, but more than 0.1 nats worse), `boundary`, `not_converged`, `failed`, with the gap in nats kept.
Writes validation/ferx/reports/multistart_runs.jsonl and multistart_summary.json.
"""
import concurrent.futures as cf
import copy
import json
import math
import random
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "validation/scripts"))
import run_ferx_calibration as rc  # noqa: E402  (shares the fitters, re-scoring and dense-Omega construction)

args = sys.argv[2:]


def opt(name, default, cast=str):
    return cast(args[args.index(name) + 1]) if name in args else default


K = opt("--starts", 20, int)
WORKERS = opt("--workers", 12, int)
SEED = opt("--seed", 20261004, int)
CASES = opt("--cases", "warfarin_laplace,warfarin_iov,mm_oral_ode").split(",")
FERX_POINT = rc.ferx / "harness/target/release/ferx-fixed-point"
BEST_NATS, WORSE_NATS = 0.01, 0.1
CASE_CFG = {
    "warfarin_laplace": {"case": "warfarin_laplace", "se": False},
    "warfarin_iov": {"case": "warfarin_iov", "se": False, "mantra_command": "fit-occasion", "ferx_keep_options": True},
    "mm_oral_ode": {"case": "mm_oral_ode", "se": False, "ode_tol": ["1e-8", "1e-10"]},
}
ARMS = {"warfarin_laplace": [("mantra", "rtr"), ("mantra", "lbfgs"), ("ferx", "nlopt_lbfgs")],
        "warfarin_iov": [("mantra", "fit-occasion"), ("ferx", "nlopt_lbfgs")],
        "mm_oral_ode": [("mantra", "rtr"), ("mantra", "lbfgs"), ("ferx", "nlopt_lbfgs")]}


def draw_points(sc, rng):
    """K start points in the same structure as the case's points.json entries."""
    base = sc.truth
    pmap = {p["mantra"]: p for p in sc.mapping["parameters"]}
    out = []
    for s in range(K):
        factor = lambda lo_hi: math.exp(rng.uniform(-math.log(lo_hi), math.log(lo_hi)))
        mp = {n: v * factor(3.0) for n, v in base["mantra"]["parameters"].items()}
        scale_omega = [factor(5.0) for _ in base["mantra"]["covariance"]]
        cov = [[(base["mantra"]["covariance"][i][i] * scale_omega[i]) if i == j else 0.0 for j in range(len(scale_omega))] for i in range(len(scale_omega))]
        point = {"id": f"start_{s}", "mantra": {"parameters": mp, "covariance": cov}, "ferx": {}}
        theta = list(base["ferx"]["theta"])
        sigma = list(base["ferx"]["sigma"])
        for n, v in mp.items():
            f = pmap[n]["ferx"]
            if "theta" in f:
                theta[f["theta"]] = v
            elif "sigma" in f:
                sigma[f["sigma"]] = v
        point["ferx"] = {"theta": theta, "sigma": sigma, "omega": cov}
        if "covariance_iov" in base["mantra"]:
            iov = [[(base["mantra"]["covariance_iov"][i][i] * factor(5.0)) if i == j else 0.0 for j in range(len(base["mantra"]["covariance_iov"]))] for i in range(len(base["mantra"]["covariance_iov"]))]
            point["mantra"]["covariance_iov"] = iov
            point["ferx"]["omega_iov"] = iov
        out.append(point)
    return out


def cross_evaluate_ferx(sc, fragment, tmp, tag):
    """FeRx's exact-anchor n=1 objective at the fit's terminal parameters, with FeRx's own conditional modes."""
    point = {"theta": [0.0] * len(sc.truth["ferx"]["theta"]), "sigma": list(sc.truth["ferx"]["sigma"]), "eta": "mode"}
    for p in sc.mapping["parameters"]:
        f = p["ferx"]
        if "theta" in f:
            point["theta"][f["theta"]] = fragment["_params"][p["mantra"]]
        elif "sigma" in f:
            point["sigma"][f["sigma"]] = fragment["_params"][p["mantra"]]
    point["omega"] = fragment["_omega"]
    if fragment.get("_omega_iov") is not None:
        point["omega_iov"] = fragment["_omega_iov"]
    path = Path(tmp) / f"{tag}.fpoint.json"
    path.write_bytes(json.dumps(point).encode())
    model = Path(tmp) / f"{tag}.fmodel.ferx"
    model.write_bytes(rc.dense_omega((sc.case / "ferx/model.ferx").read_text()).encode())
    res, _, why = rc.run([str(FERX_POINT), str(model), str(sc.case / "ferx/data.csv"), str(path)], rc.ONE_THREAD, timeout=300)
    if why or res.returncode != 0:
        return None
    doc = json.loads(res.stdout[res.stdout.find("{"):])
    return next((o["value"] for o in doc["objectives"] if o["objective_id"] == "laplace_exact_hessian_n1"), None)


def one_run(sc, case, tool, optimizer, point, label, tmp):
    cfg = dict(sc.cfg)
    if tool == "mantra" and optimizer in ("rtr", "lbfgs"):
        cfg["mantra_optimizer"] = optimizer
    if label == "native":
        cfg["ferx_env"] = {"FERX_NSTARTS": str(K), "FERX_SEED": str(SEED)}
    local = copy.copy(sc)
    local.cfg, local.start = cfg, point
    tag = f"ms.{case}.{tool}.{optimizer}.{label}"
    events, data = sc.case / "mantra/events.json", sc.case / "ferx/data.csv"
    fragment = rc.fit_mantra(local, events, tmp, tag) if tool == "mantra" else rc.fit_ferx(local, data, tmp, tag)
    row = {"case": case, "tool": tool, "optimizer": optimizer if label != "native" else f"{optimizer}+native_n_starts_{K}", "start": label}
    if fragment["status"] == "ok":
        fragment["mantra_objective"] = rc.rescore(local, fragment, events, tmp, tag)
        fragment["ferx_objective"] = cross_evaluate_ferx(local, fragment, tmp, tag)
        fragment["boundary"] = rc.boundary_reasons(local, fragment["estimates"])
    for k in [k for k in fragment if k.startswith("_")]:
        fragment.pop(k)
    row.update(fragment)
    return row


def classify(rows):
    best = {}
    for r in rows:
        if r.get("mantra_objective") is not None:
            best[r["case"]] = min(best.get(r["case"], float("inf")), r["mantra_objective"])
    best_ferx = {}
    for r in rows:
        if r.get("ferx_objective") is not None:
            best_ferx[r["case"]] = min(best_ferx.get(r["case"], float("inf")), r["ferx_objective"])
    for r in rows:
        if r["status"] != "ok":
            r["outcome"] = "failed"
            continue
        gap = None if r.get("mantra_objective") is None else r["mantra_objective"] - best[r["case"]]
        r["gap_mantra_objective_nats"] = gap
        r["gap_ferx_objective_nats"] = None if r.get("ferx_objective") is None else r["ferx_objective"] - best_ferx[r["case"]]
        if r["boundary"]:
            r["outcome"] = "boundary"
        elif not r["converged"]:
            r["outcome"] = "not_converged"
        elif gap is None:
            r["outcome"] = "failed"
        elif gap <= BEST_NATS:
            r["outcome"] = "best"
        elif gap > WORSE_NATS:
            r["outcome"] = "worse_mode"
        else:
            r["outcome"] = "near_best"
    return rows


def main():
    rows = []
    rng = random.Random(SEED)
    with tempfile.TemporaryDirectory(prefix="multistart_") as tmp:
        for case in CASES:
            sc = rc.Scenario(case, CASE_CFG[case])
            points = draw_points(sc, rng)
            jobs = [(case, tool, optimizer, point, f"s{k}") for k, point in enumerate(points) for tool, optimizer in ARMS[case]]
            jobs.append((case, "ferx", "nlopt_lbfgs", sc.truth, "native"))  # FeRx's own multi-start from the file's init
            with cf.ThreadPoolExecutor(WORKERS) as pool:
                futures = [pool.submit(one_run, sc, c, t, o, p, lab, tmp) for c, t, o, p, lab in jobs]
                for n, fut in enumerate(futures, 1):
                    rows.append(fut.result())
                    if n % 10 == 0 or n == len(futures):
                        print(f"[{case}] {n}/{len(futures)}", flush=True)
    rows = classify(rows)
    out = rc.ferx / "reports/multistart_runs.jsonl"
    out.write_bytes("".join(json.dumps(r) + "\n" for r in rows).encode())
    summary = {"schema": "mantra.ferx-multistart/v1", "starts": K, "seed": SEED,
               "grid": "fixed effects and residual SDs x log-uniform [1/3, 3]; Omega and Omega_iov diagonals x log-uniform [1/5, 5]; off-diagonals 0",
               "thresholds_nats": {"best": BEST_NATS, "worse_mode": WORSE_NATS}, "cells": []}
    keys = sorted({(r["case"], r["tool"], r["optimizer"]) for r in rows})
    for case, tool, optimizer in keys:
        sub = [r for r in rows if (r["case"], r["tool"], r["optimizer"]) == (case, tool, optimizer)]
        counts = {}
        for r in sub:
            counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
        walls = sorted(r["wall_seconds"] for r in sub)
        summary["cells"].append({"case": case, "tool": tool, "optimizer": optimizer, "n": len(sub), "outcomes": counts,
                                 "best_fraction": counts.get("best", 0) / len(sub), "median_wall_seconds": walls[len(walls) // 2]})
        print(f"{case:18s} {tool:6s} {optimizer:34s} n={len(sub):3d} {counts}")
    (rc.ferx / "reports/multistart_summary.json").write_bytes((json.dumps(summary, indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
