#!/usr/bin/env python3
"""Issue #256 close-out: do `rtr_curvature: adaptive` and `eta_predictor: accepted-step` move the reported parameter uncertainty?

Usage: generic_ode_uncertainty_pred_256.py REPO_ROOT BIN [--tables-only]

BIN is a release `mantra`. For each `generic_ode` FeRx case (start point 0, one thread, 300 iterations, uncertainty on) the script fits with the default policy
and with `--rtr-curvature adaptive --eta-predictor accepted-step`. The two optima differ (different search paths), so their reports are shown side by side
but are not the check. The check is on one optimum: `fit` hands its own policy to `estimate_parameter_uncertainty`, whereas `mantra uncertainty` runs it
under the default policy, so a flag leaking into the uncertainty computation shows up as a difference between the block `fit` embedded under the opt-in
policy and the stand-alone report for that same fit result. It must be zero.
Writes validation/generic_ode_speed/reports/uncertainty_pred_256.json and uncertainty_pred_256_tables.md.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("binary", nargs="?")
ap.add_argument("--tables-only", action="store_true")
args = ap.parse_args()
root = Path(args.root).resolve()
rep = root / "validation/generic_ode_speed/reports"
out_json = rep / "uncertainty_pred_256.json"
CASES = ["warfarin_ode_laplace", "mm_oral_ode"]
ENV = {**os.environ, "RAYON_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
FLAGS = ["--rtr-curvature", "adaptive", "--eta-predictor", "accepted-step"]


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


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, env=ENV)
    if r.returncode != 0:
        raise SystemExit(f"{' '.join(map(str, cmd))}\n{r.stderr[-800:]}")


def prepare(case, tmp):
    case_dir = root / "validation/ferx/cases" / case
    template = json.loads((case_dir / "mantra/model.template.json").read_text())
    pt = json.loads((case_dir / "points.json").read_text())[0]
    mapping = json.loads((case_dir / "mapping.json").read_text())
    sm = template["scientific_model"]
    for p in sm["parameters"]:
        if p["id"] in pt["mantra"]["parameters"]:
            p["value"] = pt["mantra"]["parameters"][p["id"]]
    sm["random_effects"][0]["covariance"] = pt["mantra"]["covariance"]
    path = tmp / f"{case}.model.json"
    path.write_bytes(json.dumps(template).encode())
    extra = ["--generic-ode-solver-value-only", mapping["mantra_ode_solver"]] if mapping.get("mantra_ode_solver") else []
    return path, case_dir / "mantra/events.json", extra


def fit(binary, model, events, extra, flags, out):
    run([binary, "fit", "--generic-ode-backend", "integrator", str(model), str(events), "--optimizer", "rtr", "--threads", "1", "--max-iterations", "300", "--output", str(out), *extra, *flags])
    return json.loads(out.read_text())


def max_rel(a, b):
    worst = 0.0
    for (pa, x), (pb, y) in zip(leaves(a), leaves(b)):
        assert pa == pb, (pa, pb)
        worst = max(worst, abs(x - y) / max(abs(x), abs(y), 1e-300) if x != y else 0.0)
    return worst


if args.binary and not args.tables_only:
    results = {}
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        for case in CASES:
            model, events, extra = prepare(case, tmp)
            base = fit(args.binary, model, events, extra, [], tmp / "base.json")
            pred = fit(args.binary, model, events, extra, FLAGS, tmp / "pred.json")
            run([args.binary, "uncertainty", str(model), str(events), "--fit-result", str(tmp / "pred.json"), "--threads", "1",
                 "--output", str(tmp / "pred.standalone.json")])
            standalone = json.loads((tmp / "pred.standalone.json").read_text())
            results[case] = {
                "base_converged": base["converged"], "pred_converged": pred["converged"],
                "base_objective": base["objective"], "pred_objective": pred["objective"],
                "base_uncertainty": base.get("uncertainty"), "pred_uncertainty": pred.get("uncertainty"),
                "embedded_vs_standalone_max_rel_diff_on_pred_optimum": max_rel(pred["uncertainty"], standalone) if pred.get("uncertainty") else None,
            }
    out_json.write_bytes(json.dumps(results, indent=1).encode())

res = json.loads(out_json.read_text())
lines = ["| case | converged (default / opt-in) | objective default | objective opt-in | embedded vs stand-alone uncertainty, same optimum: max relative difference |", "|---|---|---|---|---|"]
for c, r in res.items():
    d = r["embedded_vs_standalone_max_rel_diff_on_pred_optimum"]
    lines.append(f"| {c} | {r['base_converged']} / {r['pred_converged']} | {r['base_objective']:.8f} | {r['pred_objective']:.8f} | {d if d is None else format(d, '.2e')} |")
(rep / "uncertainty_pred_256_tables.md").write_bytes(("\n".join(lines) + "\n").encode())
print("\n".join(lines))
