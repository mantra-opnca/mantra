#!/usr/bin/env python3
"""Issue #256, after gate A: how far MANTRA's fit time is from FeRx's now, per arm, on the two generic_ode benchmark cases.

Usage: generic_ode_gap_now_256.py REPO_ROOT [--repeats 3] [--tables-only]

One thread, each arm run alone and alternately, median wall of --repeats. MANTRA arms (`target/release/mantra fit`, 300 iterations, no uncertainty,
the benchmark start point, ODE tolerances as `bench_optimizers.py`): default `rtr` (exact Hessian), `rtr --rtr-curvature adaptive`, and `lbfgs` (the CLI's
`auto` backend picks the adjoint for it). FeRx: the pinned harness `ferx_fit ... nlopt_lbfgs 1e-8 1e-10` on the same case with a dense Omega (as
`bench_optimizers.py`). Wall time is process wall for both (MANTRA's includes its fixed per-fit cost). Solver telemetry counts per order are MANTRA's.
Writes validation/generic_ode_speed/reports/gap_now_256.json and gap_now_256_tables.md.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--tables-only", action="store_true")
args = ap.parse_args()
root = Path(args.root).resolve()
rep = root / "validation/generic_ode_speed/reports"
CASES = ["warfarin_ode_laplace", "mm_oral_ode"]
ARMS = {"rtr (exact, default)": ("rtr", []), "rtr --rtr-curvature adaptive": ("rtr", ["--rtr-curvature", "adaptive"]), "lbfgs (auto = adjoint)": ("lbfgs", [])}
ONE_THREAD = {**os.environ, "RAYON_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}


def dense_omega(text):
    src = (root / "validation/scripts/bench_optimizers.py").read_text()
    ns = {}
    exec(src[src.index("def dense_omega"):src.index("def ferx_arm")], {"re": re}, ns)
    return ns["dense_omega"](text)


def mantra_model(case, tmp):
    case_dir = root / "validation/ferx/cases" / case
    template = json.loads((case_dir / "mantra/model.template.json").read_text())
    point = json.loads((case_dir / "points.json").read_text())[0]
    sm = template["scientific_model"]
    for p in sm["parameters"]:
        if p["id"] in point["mantra"]["parameters"]:
            p["value"] = point["mantra"]["parameters"][p["id"]]
    sm["random_effects"][0]["covariance"] = point["mantra"]["covariance"]
    path = tmp / f"{case}.model.json"
    path.write_bytes(json.dumps(template).encode())
    return path


def run_mantra(model, events, optimizer, extra, tmp):
    out, tel = tmp / "fit.json", tmp / "tel.json"
    t0 = time.perf_counter()
    subprocess.run([str(root / "target/release/mantra"), "fit", "--generic-ode-backend", "integrator", str(model), str(events), "--optimizer", optimizer, "--threads", "1",
                    "--max-iterations", "300", "--no-uncertainty", "--solver-telemetry", str(tel), "--output", str(out), *extra],
                   check=True, capture_output=True, env=ONE_THREAD)
    wall = time.perf_counter() - t0
    fit, tele = json.loads(out.read_text()), json.loads(tel.read_text())
    return wall, {"iterations": len(fit["iterations"]), "converged": bool(fit["converged"]), "objective": fit["objective"],
                  "solves": {o["order"]: o["solves"] for o in tele["by_order"] if o["solves"]}}


def run_ferx(case, tmp):
    case_dir = root / "validation/ferx/cases" / case
    model = tmp / f"{case}.dense.ferx"
    model.write_bytes(dense_omega((case_dir / "ferx/model.ferx").read_text()).encode())
    t0 = time.perf_counter()
    res = subprocess.run([str(root / "validation/ferx/harness/target/release/ferx_fit"), str(model), str(case_dir / "ferx/data.csv"),
                          "nlopt_lbfgs", "1e-8", "1e-10"], check=True, capture_output=True, text=True, env=ONE_THREAD)
    wall = time.perf_counter() - t0
    doc = json.loads(res.stdout[res.stdout.find("{"):])
    return wall, {"iterations": doc["n_iterations"], "converged": bool(doc["converged"]), "objective": doc["ofv"]}


if args.tables_only:
    report = json.loads((rep / "gap_now_256.json").read_text())
else:
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for case in CASES:
            model, events = mantra_model(case, tmp), root / "validation/ferx/cases" / case / "mantra/events.json"
            walls = {name: [] for name in [*ARMS, "FeRx nlopt_lbfgs"]}
            last = {}
            for _ in range(args.repeats):
                for name, (optimizer, extra) in ARMS.items():
                    w, info = run_mantra(model, events, optimizer, extra, tmp)
                    walls[name].append(w)
                    last[name] = info
                w, info = run_ferx(case, tmp)
                walls["FeRx nlopt_lbfgs"].append(w)
                last["FeRx nlopt_lbfgs"] = info
            for name in walls:
                rows.append({"case": case, "arm": name, "wall_s": [round(w, 2) for w in walls[name]],
                             "median_s": round(statistics.median(walls[name]), 2), **last[name]})
                print(case, name, rows[-1]["median_s"], flush=True)
    report = {"issue": 256, "repeats": args.repeats, "rows": rows}
    (rep / "gap_now_256.json").write_bytes((json.dumps(report, indent=1) + "\n").encode())

lines = ["| case | arm | median wall (s) | x FeRx | iterations | converged | solves by order |", "|---|---|---|---|---|---|---|"]
for case in CASES:
    ferx = next(r for r in report["rows"] if r["case"] == case and r["arm"] == "FeRx nlopt_lbfgs")["median_s"]
    for r in (x for x in report["rows"] if x["case"] == case):
        solves = ", ".join(f"{k} {v}" for k, v in r.get("solves", {}).items()) or "-"
        lines.append(f"| {case} | {r['arm']} | {r['median_s']:.2f} | {r['median_s'] / ferx:.2f} | {r['iterations']} | "
                     f"{'yes' if r['converged'] else 'no'} | {solves} |")
(rep / "gap_now_256_tables.md").write_bytes(("\n".join(lines) + "\n").encode())
print("\n".join(lines))
