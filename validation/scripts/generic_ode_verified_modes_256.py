#!/usr/bin/env python3
"""Issue #256, after gate A: handing `rtr` the converged modes of an accepted point to its closure and metric blocks.

Usage: generic_ode_verified_modes_256.py REPO_ROOT BEFORE_BIN AFTER_BIN [--repeats 3] [--tables-only] [--name verified_modes_256]

--extra and --arms select what runs (the `exact` and `adaptive` arms are the only ones defined; `--extra` is appended to each).
--name is the basename of the report and tables it writes and reads (default `verified_modes_256`); other bit-identical changes reuse this harness
under their own name (`jet_rhs_256`, section 5.17), BEFORE_BIN and AFTER_BIN being the builds on either side of the change.

BEFORE_BIN is a `mantra` built from the commit before the change (6b73be2e), AFTER_BIN from the tree with it. For every FeRx-comparison case that
`rtr` can fit, at start points 0 and 2, `mantra fit --optimizer rtr --threads 1 --max-iterations 300 --no-uncertainty` runs with the exact Hessian and with
`--rtr-curvature adaptive` on both binaries. The change is meant to be bit-identical (it removes solves that only re-checked a converged mode and shares
one linearization), so the reported quantity is whether the whole objective trace and the fitted model are equal bit for bit, plus the solver counts
per order and the wall time (median of --repeats alternating runs on the two `generic_ode` cases, one run elsewhere).
Writes validation/generic_ode_speed/reports/verified_modes_256.json and _tables.md.
"""
import argparse
import json
import os
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("before", nargs="?")
ap.add_argument("after", nargs="?")
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--tables-only", action="store_true")
ap.add_argument("--name", default="verified_modes_256")
ap.add_argument("--extra", default="", help="flags appended to every arm, space separated (e.g. `--eta-predictor accepted-step`)")
ap.add_argument("--arms", default="exact,adaptive", help="comma-separated arms to run")
args = ap.parse_args()
root = Path(args.root).resolve()
rep = root / "validation/generic_ode_speed/reports"
ODE_CASES = {"warfarin_ode_laplace", "mm_oral_ode"}
POINTS = [0, 2]
ARMS = {"exact": [], "adaptive": ["--rtr-curvature", "adaptive"]}
ARMS = {k: v + args.extra.split() for k, v in ARMS.items() if k in args.arms.split(",")}
ONE_THREAD = {**os.environ, "RAYON_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}


def prepare(case_dir, point, tmp):
    template = json.loads((case_dir / "mantra/model.template.json").read_text())
    pt = json.loads((case_dir / "points.json").read_text())[point]
    sm = template["scientific_model"]
    for p in sm["parameters"]:
        if p["id"] in pt["mantra"]["parameters"]:
            p["value"] = pt["mantra"]["parameters"][p["id"]]
    sm["random_effects"][0]["covariance"] = pt["mantra"]["covariance"]
    path = tmp / f"{case_dir.name}_{point}.model.json"
    path.write_bytes(json.dumps(template).encode())
    return path


def run(binary, model, events, extra, tmp):
    out, tel = tmp / "fit.json", tmp / "tel.json"
    t0 = time.perf_counter()
    res = subprocess.run([binary, "fit", "--generic-ode-backend", "integrator", str(model), str(events), "--optimizer", "rtr", "--threads", "1", "--max-iterations", "300", "--no-uncertainty",
                          "--solver-telemetry", str(tel), "--output", str(out), *extra], capture_output=True, text=True, env=ONE_THREAD, timeout=300)
    wall = time.perf_counter() - t0
    if res.returncode:
        message = [ln for ln in res.stderr.splitlines() if ln.startswith("Error")]
        return None, {"error": (message[0] if message else res.stderr[-160:])[:160]}
    fit, tele = json.loads(out.read_text()), json.loads(tel.read_text())
    return wall, {"iterations": len(fit["iterations"]), "converged": bool(fit["converged"]), "objective": fit["objective"],
                  "trace": [it["objective"] for it in fit["iterations"]], "model": json.dumps(fit["model"], sort_keys=True),
                  "solves": {o["order"]: o["solves"] for o in tele["by_order"] if o["solves"]}}


if args.tables_only:
    rows = json.loads((rep / f"{args.name}.json").read_text())["rows"]
else:
    assert args.before and args.after
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for case_dir in sorted((root / "validation/ferx/cases").iterdir()):
            if not (case_dir / "mantra/model.template.json").exists():
                continue
            events = case_dir / "mantra/events.json"
            for point in POINTS:
                model = prepare(case_dir, point, tmp)
                repeats = args.repeats if case_dir.name in ODE_CASES else 1
                for arm, extra in ARMS.items():
                    walls = {"before": [], "after": []}
                    results = {}
                    for _ in range(repeats):
                        for label, binary in (("before", args.before), ("after", args.after)):
                            wall, result = run(binary, model, events, extra, tmp)
                            if wall is not None:
                                walls[label].append(wall)
                            results[label] = result
                    row = {"case": case_dir.name, "point": point, "arm": arm}
                    if "error" in results["before"] or "error" in results["after"]:
                        row["error"] = results["before"].get("error") or results["after"].get("error")
                    else:
                        b, a = results["before"], results["after"]
                        row.update({"before_wall_s": round(statistics.median(walls["before"]), 3), "after_wall_s": round(statistics.median(walls["after"]), 3),
                                    "iterations": b["iterations"], "converged": b["converged"],
                                    "trace_bit_equal": b["trace"] == a["trace"], "model_bit_equal": b["model"] == a["model"],
                                    "before_solves": b["solves"], "after_solves": a["solves"]})
                    rows.append(row)
                    print(json.dumps({k: v for k, v in row.items() if "solves" not in k}), flush=True)
    (rep / f"{args.name}.json").write_bytes((json.dumps({"issue": 256, "repeats": args.repeats, "points_run": POINTS, "rows": rows}, indent=1) + "\n").encode())

fitted = [r for r in rows if "error" not in r]
lines = ["| case | point | arm | before s | after s | change | trace bit-equal | model bit-equal | solves before (first / second / higher) | solves after |",
         "|---|---|---|---|---|---|---|---|---|---|"]
trip = lambda s: " / ".join(str(s.get(k, 0)) for k in ("first", "second", "higher"))
for r in fitted:
    lines.append(f"| {r['case']} | {r['point']} | {r['arm']} | {r['before_wall_s']:.2f} | {r['after_wall_s']:.2f} | "
                 f"{100 * (r['after_wall_s'] / r['before_wall_s'] - 1):+.0f}% | {r['trace_bit_equal']} | {r['model_bit_equal']} | "
                 f"{trip(r['before_solves'])} | {trip(r['after_solves'])} |")
skipped = [r for r in rows if "error" in r]
if skipped:
    lines += ["", "Not fitted by `rtr` (same error on both binaries): " + ", ".join(sorted({f"{r['case']}" for r in skipped})) + "."]
ode = [r for r in fitted if r["case"] in ODE_CASES]
lines += ["", f"Bit-identical objective trace and fitted model on {sum(1 for r in fitted if r['trace_bit_equal'] and r['model_bit_equal'])} of {len(fitted)} fitted case / start / arm combinations."]
for arm in ARMS:
    sub = [r for r in ode if r["arm"] == arm]
    if sub:
        b, a = sum(r["before_wall_s"] for r in sub), sum(r["after_wall_s"] for r in sub)
        lines.append(f"`generic_ode` cases, `{arm}` arm: {b:.1f} s to {a:.1f} s ({100 * (a / b - 1):+.0f}%) over {len(sub)} fits.")
(rep / f"{args.name}_tables.md").write_bytes(("\n".join(lines) + "\n").encode())
print("\n".join(lines))
