#!/usr/bin/env python3
"""Issue #256: the IFT mode predictor (issue #138) together with the verified-mode scope, and with `rtr_curvature: adaptive`.

Usage: generic_ode_predictor_256.py REPO_ROOT BIN [--repeats 3] [--tag predictor_256] [--tables-only]

BIN is a `mantra` built from the tree with the change (`--eta-predictor accepted-step` runs inside the verified-mode scope and `--rtr-curvature adaptive`
accepts it). Four arms per case and start point (`rtr`, one thread, 300 iterations, no uncertainty): `exact` (the default), `exact+pred`, `adaptive` and
`adaptive+pred`, on every FeRx-comparison case `rtr` can fit at start points 0 and 2. The predictor only changes where a trial's mode search starts, so it
is *not* bit-identical; the quantities reported are whether the fit still converges, the final objective and parameter deviation against the arm
without it, the iteration count and the solver counts. The two `generic_ode` cases are timed `--repeats` times (median), the rest once.
Writes validation/generic_ode_speed/reports/<tag>.json, <tag>_tables.md and ../<tag>.png.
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

import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("binary", nargs="?")
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--tag", default="predictor_256")
ap.add_argument("--tables-only", action="store_true")
args = ap.parse_args()
root = Path(args.root).resolve()
sys.path.insert(0, str(root / "validation/scripts"))
import dashboard_style as ds  # noqa: E402

rep = root / "validation/generic_ode_speed/reports"
ODE_CASES = ["warfarin_ode_laplace", "mm_oral_ode"]
POINTS = [0, 2]
OBJECTIVE_GATE = 3e-6
ARMS = {"exact": [], "exact+pred": ["--eta-predictor", "accepted-step"], "adaptive": ["--rtr-curvature", "adaptive"],
        "adaptive+pred": ["--rtr-curvature", "adaptive", "--eta-predictor", "accepted-step"]}
PAIRS = [("exact", "exact+pred"), ("adaptive", "adaptive+pred")]


def leaves(node, path=""):
    if isinstance(node, bool):
        return
    if isinstance(node, (int, float)):
        yield path, float(node)
    elif isinstance(node, dict):
        for k, v in node.items():
            yield from leaves(v, f"{path}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from leaves(v, f"{path}[{i}]")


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


def run(extra, model, events, tmp):
    out, tel = tmp / "fit.json", tmp / "tel.json"
    cmd = [args.binary, "fit", "--generic-ode-backend", "integrator", str(model), str(events), "--optimizer", "rtr", "--threads", "1", "--max-iterations", "300", "--no-uncertainty",
           "--solver-telemetry", str(tel), "--output", str(out), *extra]
    t0 = time.perf_counter()
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "RAYON_NUM_THREADS": "1"}, timeout=300)
    except subprocess.TimeoutExpired:
        return None, {"error": "timeout (300 s)"}
    wall = time.perf_counter() - t0
    if res.returncode:
        message = [ln for ln in res.stderr.splitlines() if ln.startswith("Error")]
        return None, {"error": (message[0] if message else res.stderr[-200:])[:160]}
    fit, tele = json.loads(out.read_text()), json.loads(tel.read_text())
    return wall, {"objective": fit["objective"], "iterations": len(fit["iterations"]), "converged": bool(fit.get("converged")),
                  "params": dict(leaves(fit["model"])), "mode_iterations": tele["conditional_mode_iterations"],
                  "solves": {o["order"]: o["solves"] for o in tele["by_order"] if o["solves"]},
                  "predictor_used": tele["predictor_seed_used"], "predictor_attempts": tele["predictor_seed_attempts"]}


def param_dev(a, b):
    dev = 0.0
    for key, x in a["params"].items():
        dev = max(dev, abs(x - b["params"][key]) / (abs(x) if abs(x) >= 1e-6 else 1.0))
    return dev


if args.tables_only:
    rows = json.loads((rep / f"{args.tag}.json").read_text())["rows"]
else:
    assert args.binary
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
                walls = {a: [] for a in ARMS}
                results = {}
                for _ in range(repeats):
                    for arm, extra in ARMS.items():
                        wall, result = run(extra, model, events, tmp)
                        if wall is not None:
                            walls[arm].append(wall)
                        results[arm] = result
                for arm in ARMS:
                    r = results[arm]
                    row = {"case": case_dir.name, "point": point, "arm": arm}
                    row.update(r if "error" in r else {**r, "wall_s": round(statistics.median(walls[arm]), 3)})
                    rows.append(row)
                    print(json.dumps({k: v for k, v in row.items() if k not in ("params", "solves")}), flush=True)
    (rep / f"{args.tag}.json").write_bytes((json.dumps({"issue": 256, "repeats": args.repeats, "points_run": POINTS, "rows": rows}, indent=1) + "\n").encode())

by = {(r["case"], r["point"], r["arm"]): r for r in rows}
keys = sorted({(r["case"], r["point"]) for r in rows})
lines = ["| case | start | arm | wall s | iterations | converged | mode iterations | objective vs arm without predictor | parameter deviation vs arm without predictor |", "|---|---|---|---|---|---|---|---|---|"]
verdicts = {pair: {"same_convergence": 0, "objective_ok": 0, "pairs": 0, "worse_iterations": 0} for pair in PAIRS}
for case, point in keys:
    for arm in ARMS:
        r = by[(case, point, arm)]
        if "error" in r:
            lines.append(f"| {case} | {point} | {arm} | {r['error']} | | | | | |")
            continue
        base = next((b for b, p in PAIRS if p == arm), None)
        cmp_cells = ("", "")
        if base and "error" not in by[(case, point, base)]:
            b = by[(case, point, base)]
            rel = abs(r["objective"] - b["objective"]) / max(abs(b["objective"]), 1.0)
            cmp_cells = (f"{rel:.1e}", f"{param_dev(r, b):.1e}")
            v = verdicts[(base, arm)]
            v["pairs"] += 1
            v["same_convergence"] += r["converged"] == b["converged"]
            v["objective_ok"] += rel <= OBJECTIVE_GATE
            v["worse_iterations"] += r["iterations"] > b["iterations"]
        lines.append(f"| {case} | {point} | {arm} | {r.get('wall_s', 0):.2f} | {r['iterations']} | {r['converged']} | {r['mode_iterations']} | {cmp_cells[0]} | {cmp_cells[1]} |")
lines += [""]
for (base, arm), v in verdicts.items():
    lines.append(f"`{arm}` against `{base}`: same convergence flag on {v['same_convergence']} of {v['pairs']} case / start pairs, objective within {OBJECTIVE_GATE:g} (relative) on {v['objective_ok']}, "
                 f"more iterations on {v['worse_iterations']}.")
ode = [(c, p) for c, p in keys if c in ODE_CASES]
for arm in ARMS:
    sub = [by[(c, p, arm)] for c, p in ode if "error" not in by[(c, p, arm)]]
    lines.append(f"`generic_ode` cases, `{arm}`: {sum(r['wall_s'] for r in sub):.1f} s over {len(sub)} fits, {sum(r['mode_iterations'] for r in sub)} mode iterations.")
(rep / f"{args.tag}_tables.md").write_bytes(("\n".join(lines) + "\n").encode())
print("\n".join(lines[-12:]))

ds.use()
fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
for ci, case in enumerate(ODE_CASES):
    for k, arm in enumerate(ARMS):
        vals = [by[(case, p, arm)].get("wall_s", 0) for p in POINTS]
        axes[0].bar([ci * 5 + k + 0.0 * 0] if False else [ci * 5 + k], [sum(vals) / len(vals)], 0.9, color=ds.SERIES[k % len(ds.SERIES)], label=arm if ci == 0 else None)
axes[0].set_xticks([1.5, 6.5], ODE_CASES)
axes[0].set_ylabel("wall s (mean of start points 0 and 2)")
axes[0].set_title("rtr wall, generic_ode cases", fontsize=10)
axes[0].legend(fontsize=8)
for k, (base, arm) in enumerate(PAIRS):
    xs = [by[(c, p, base)]["mode_iterations"] for c, p in keys if "error" not in by[(c, p, base)] and "error" not in by[(c, p, arm)]]
    ys = [by[(c, p, arm)]["mode_iterations"] for c, p in keys if "error" not in by[(c, p, base)] and "error" not in by[(c, p, arm)]]
    axes[1].scatter(xs, ys, color=ds.SERIES[k], label=f"{arm} vs {base}")
top = max(axes[1].get_xlim()[1], axes[1].get_ylim()[1])
axes[1].plot([0, top], [0, top], "w--", linewidth=1)
axes[1].set_xscale("log")
axes[1].set_yscale("log")
axes[1].set_xlabel("conditional-mode iterations without the predictor")
axes[1].set_ylabel("with the predictor")
axes[1].set_title("mode iterations per fit, every case and start (below the line = fewer)", fontsize=10)
axes[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(root / f"validation/generic_ode_speed/{args.tag}.png", dpi=130)
print("wrote", rep / f"{args.tag}_tables.md")
