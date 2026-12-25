#!/usr/bin/env python3
"""Issue #165: what a short fit of a 1D field costs by cell count under three routes of a shipped binary.

The model is `validation/differential_classes`' tissue model with its cells changed. Each fit is three
`lbfgs` iterations on one thread with no uncertainty step. A route that passes the limit at one size is
not run at the larger ones, and both are rows with their reason.

    python3 validation/scripts/field_fit_cost.py [ROOT] [--mantra BIN]
"""

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

CELLS = (16, 32, 64, 128, 256, 512)
LIMIT_SECONDS = 60
REPEATS = 2
INTEGRATOR = ["--generic-ode-backend", "integrator"]
ROUTES = {
    "matrix_exponential": [],
    "integrator_default": INTEGRATOR,
    "integrator_rodas4_jet": INTEGRATOR + ["--generic-ode-solver-second-order", "rodas4_jet",
                                           "--generic-ode-solver-higher-order", "rodas4_jet"],
}


def with_cells(value, cells):
    if isinstance(value, dict):
        value = {k: with_cells(v, cells) for k, v in value.items()}
        return {**value, "cells": cells} if value.get("kind") == "uniform_cell_centred" else value
    if isinstance(value, list):
        return [with_cells(v, cells) for v in value]
    return value


def fit(binary, model, events, flags, output):
    command = [str(binary), "fit", str(model), str(events), "--optimizer", "lbfgs", "--max-iterations",
               "3", "--no-uncertainty", "--threads", "1", *flags, "--output", str(output)]
    start = time.perf_counter()
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=LIMIT_SECONDS)
    except subprocess.TimeoutExpired:
        return {"status": "over_limit"}
    seconds = time.perf_counter() - start
    if done.returncode:
        return {"status": "failed", "reason": done.stderr.strip()[-400:]}
    result = json.loads(output.read_text())
    result = result.get("fit", result)
    return {"status": "ended", "seconds": seconds, "objective": result["objective"],
            "iterations": len(result["iterations"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--mantra", type=Path)
    args = parser.parse_args()
    binary = args.mantra or args.root / "target/release/mantra"
    source = args.root / "validation/differential_classes/slices/pde"
    tissue = json.loads((source / "tissue.model.json").read_text())
    rows, ended = [], set()
    with tempfile.TemporaryDirectory() as scratch:
        model, output = Path(scratch) / "model.json", Path(scratch) / "fit.json"
        for cells in CELLS:
            model.write_bytes(json.dumps(with_cells(tissue, cells)).encode())
            for route, flags in ROUTES.items():
                row = {"cells": cells, "route": route}
                if route in ended:
                    row["status"] = "not_run_after_limit"
                else:
                    runs = [fit(binary, model, source / "tissue.events.json", flags, output)]
                    while runs[-1]["status"] == "ended" and len(runs) < REPEATS:
                        runs.append(fit(binary, model, source / "tissue.events.json", flags, output))
                    row.update(min(runs, key=lambda r: (r["status"] != "ended", r.get("seconds", 0))))
                    row["all_seconds"] = [r["seconds"] for r in runs if "seconds" in r]
                    if row["status"] != "ended":
                        ended.add(route)
                rows.append(row)
                print(cells, route, row["status"], row.get("seconds"), flush=True)
    report = {"study": "field_fit_cost", "limit_seconds": LIMIT_SECONDS, "repeats": REPEATS,
              "threads": 1, "routes": ROUTES, "rows": rows}
    path = args.root / "validation/field_fit_cost/reports/field_fit_cost.json"
    path.write_bytes((json.dumps(report, indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
