#!/usr/bin/env python3
"""Issue #256, gate C: does any default fit or uncertainty run reach the `generic_ode` directional solves?

Usage: generic_ode_directional_solves.py REPO_ROOT [--timeout 1800]

The derivative-slot tolerance factor applies to the second- and higher-order solves. The first-order
directional solves (`SolveOrder::Directional`, `ConditionalModeDirectional`; the matrix-free
Hessian-vector paths of issues #128 and #130) take their own uniform `atol`, which is harmless only while
no default run makes them. This runs `mantra fit` (one thread, the integrator backend, 300 iterations) on
the two FeRx-comparison `generic_ode` cases under `rtr` and `lbfgs`, with and without the fit's
uncertainty step (eight runs), with `--solver-telemetry`, and records the solves each solve order made.

Needs `target/release/mantra` (`cargo build --release -p mantra-cli`). Writes
validation/generic_ode_speed/reports/directional_solves.json, stamped with the revision it ran at
(`evidence_provenance.py`); rendered into the README by `render_generic_ode_directional_solves.py`.
"""
import argparse
import copy
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

CASES = ["warfarin_ode_laplace", "mm_oral_ode"]
OPTIMIZERS = ["rtr", "lbfgs"]
ONE_THREAD = {"RAYON_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
ORDERS = ["value", "first", "second", "higher", "directional", "adjoint", "conditional_mode_directional", "hessian_vector"]


def prepare(root, case, tmp):
    ferx = root / "validation/ferx/cases" / case
    point = json.loads((ferx / "points.json").read_text())[0]
    model = copy.deepcopy(json.loads((ferx / "mantra/model.template.json").read_text()))
    for p in model["scientific_model"]["parameters"]:
        if p["id"] in point["mantra"]["parameters"]:
            p["value"] = point["mantra"]["parameters"][p["id"]]
    model["scientific_model"]["random_effects"][0]["covariance"] = point["mantra"]["covariance"]
    path = Path(tmp) / f"{case}.model.json"
    path.write_bytes(json.dumps(model).encode())
    return path, ferx / "mantra/events.json"


def run(root, model, events, optimizer, uncertainty, timeout, tmp):
    out, tel = Path(tmp) / "fit.json", Path(tmp) / "telemetry.json"
    for path in (out, tel):
        path.unlink(missing_ok=True)
    cmd = [str(root / "target/release/mantra"), "fit", "--generic-ode-backend", "integrator", str(model), str(events), "--optimizer", optimizer,
           "--threads", "1", "--max-iterations", "300", "--solver-telemetry", str(tel), "--output", str(out)]
    if not uncertainty:
        cmd.append("--no-uncertainty")
    started = time.perf_counter()
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env={**os.environ, **ONE_THREAD})
    wall = time.perf_counter() - started
    if done.returncode != 0 or not tel.exists():
        sys.exit(f"mantra fit failed ({optimizer}, uncertainty={uncertainty}): {(done.stderr.strip().splitlines() or ['no output'])[-1][:240]}")
    telemetry = json.loads(tel.read_text())
    solves = {entry["order"]: entry["solves"] for entry in telemetry["by_order"]}
    missing = [order for order in ORDERS if order not in solves]
    if missing:
        sys.exit(f"telemetry has no entry for {missing}")
    fit = json.loads(out.read_text())
    return {"solves": {order: solves[order] for order in ORDERS}, "wall_seconds": round(wall, 2),
            "iterations": len(fit["iterations"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root")
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for case in CASES:
            model, events = prepare(root, case, tmp)
            for optimizer in OPTIMIZERS:
                for uncertainty in (False, True):
                    row = {"case": case, "optimizer": optimizer, "uncertainty": uncertainty}
                    row.update(run(root, model, events, optimizer, uncertainty, args.timeout, tmp))
                    rows.append(row)
                    print(case, optimizer, "uncertainty" if uncertainty else "fit only", row["solves"])
    report = evidence_provenance.stamp(
        {"issue": 256, "backend": "integrator", "threads": 1, "max_iterations": 300, "orders": ORDERS, "rows": rows}, root)
    out = root / "validation/generic_ode_speed/reports/directional_solves.json"
    out.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print("wrote", out)


if __name__ == "__main__":
    main()
