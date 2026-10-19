#!/usr/bin/env python3
"""Issue #256 gate C: the #250 per-subject mode cells and the FeRx fixed-point gates at the default derivative-slot factor.

Usage: generic_ode_deriv_atol_250_cells.py REPO_ROOT [--from-dir DIR]

Runs run_ferx_fixed_point.py on the two generic_ode FeRx cases (warfarin_ode_laplace, mm_oral_ode) with
MANTRA_ODE_DERIV_ATOL_FACTOR=100 (the default) and =1 (the identity point), restores the committed rows, and compares the MANTRA
rows of the factor-100 run against factor 1 and against the committed rows (taken at the pre-gate-C build). Then puts the
factor-100 rows in place, runs summarize_ferx.py and verify_ferx_report.py against FeRx, and restores the committed reports.
--from-dir reuses <case>_f100.jsonl / <case>_f1.jsonl instead of running them.
Needs the FeRx harness (on-demand, like `just ferx-fixed-point`). Writes validation/generic_ode_speed/reports/deriv_atol_250_cells.json
and _tables.md.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--from-dir")
args = ap.parse_args()
root = Path(args.root).resolve()
CASES = ["warfarin_ode_laplace", "mm_oral_ode"]
reports = root / "validation/ferx/reports"
out_dir = root / "validation/generic_ode_speed/reports"


def load(text):
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def key(r):
    return (r["point"], r["eta_at"], r["objective_id"], r["quantity"], str(r.get("subject")), str(r.get("index")))


def mantra(rows):
    return {key(r): r["value"] for r in rows if r["tool"] == "mantra"}


def git_show(case):
    return subprocess.run(["git", "show", f"HEAD:validation/ferx/reports/{case}.rows.jsonl"], capture_output=True, text=True,
                          cwd=root, check=True).stdout


def run_runner(factor, dest):
    env = {**os.environ, "MANTRA_ODE_DERIV_ATOL_FACTOR": str(factor)}
    subprocess.run([sys.executable, str(root / "validation/scripts/run_ferx_fixed_point.py"), str(root), *CASES], env=env, check=True)
    for case in CASES:
        shutil.copy(reports / f"{case}.rows.jsonl", Path(dest) / f"{case}_f{factor}.jsonl")


def restore():
    subprocess.run(["git", "checkout", "--", "validation/ferx/reports"], cwd=root, check=True)


src = Path(args.from_dir) if args.from_dir else Path(tempfile.mkdtemp())
if not args.from_dir:
    for f in (100, 1):
        run_runner(f, src)
    restore()

result = {"issue": 256, "stage": "gate C #250 cells", "cases": {}}
for case in CASES:
    new = mantra(load((src / f"{case}_f100.jsonl").read_text()))
    refs = {"factor_1": mantra(load((src / f"{case}_f1.jsonl").read_text())), "committed": mantra(load(git_show(case)))}
    entry = {"rows": len(new), "mode_cells": 0, "not_converged_at_factor_100": 0, "comparisons": {}}
    for k, v in new.items():
        if k[3] == "mode_converged":
            entry["mode_cells"] += 1
            entry["not_converged_at_factor_100"] += v is not True
    for name, ref in refs.items():
        worst, changed = {}, 0
        for k, v in new.items():
            r = ref.get(k)
            if k[3] == "mode_converged":
                changed += r != v
            elif isinstance(v, (int, float)) and isinstance(r, (int, float)) and not isinstance(v, bool):
                d = abs(v - r) / max(1.0, abs(r))
                if d > worst.get(k[3], {"diff": -1})["diff"]:
                    worst[k[3]] = {"diff": d, "point": k[0], "subject": k[4], "index": k[5]}
        entry["comparisons"][name] = {"missing_rows": len(set(new) - set(ref)), "mode_converged_changed": changed, "worst": worst}
    result["cases"][case] = entry

# FeRx gates with the factor-100 rows in place.
for case in CASES:
    shutil.copy(src / f"{case}_f100.jsonl", reports / f"{case}.rows.jsonl")
try:
    subprocess.run([sys.executable, str(root / "validation/scripts/summarize_ferx.py"), str(root)], check=True, capture_output=True)
    v = subprocess.run([sys.executable, str(root / "validation/scripts/verify_ferx_report.py"), str(root)], capture_output=True, text=True)
    result["verify_ferx_report"] = {"exit_code": v.returncode, "last_line": v.stdout.strip().splitlines()[-1] if v.stdout.strip() else v.stderr[-300:]}
finally:
    restore()

out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "deriv_atol_250_cells.json").write_bytes((json.dumps(result, indent=1, sort_keys=True) + "\n").encode())
lines = ["# Gate C (issue #256): #250 mode cells and FeRx fixed-point gates at deriv_atol_factor 100", "",
         f"verify_ferx_report.py with the factor-100 rows in place: `{result['verify_ferx_report']['last_line']}` (exit {result['verify_ferx_report']['exit_code']})", ""]
for case, e in result["cases"].items():
    lines += [f"## {case}", "", f"{e['rows']} MANTRA rows, {e['mode_cells']} mode_converged cells, {e['not_converged_at_factor_100']} not converged at factor 100.", "",
              "| quantity | max diff vs factor 1 | max diff vs committed (pre-gate-C) |", "|---|---|---|"]
    qs = sorted(set(e["comparisons"]["factor_1"]["worst"]) | set(e["comparisons"]["committed"]["worst"]))
    for q in qs:
        a = e["comparisons"]["factor_1"]["worst"].get(q, {"diff": float("nan")})["diff"]
        b = e["comparisons"]["committed"]["worst"].get(q, {"diff": float("nan")})["diff"]
        lines.append(f"| {q} | {a:.2e} | {b:.2e} |")
    lines += ["", f"mode_converged changed vs factor 1: {e['comparisons']['factor_1']['mode_converged_changed']}, vs committed: {e['comparisons']['committed']['mode_converged_changed']}; missing rows: {e['comparisons']['factor_1']['missing_rows']} / {e['comparisons']['committed']['missing_rows']}", ""]
(out_dir / "deriv_atol_250_cells_tables.md").write_bytes("\n".join(lines).encode())
print("\n".join(lines))
