#!/usr/bin/env python3
"""Issue #455: whole `rtr` fits of two ordinary ODE models by the contracted Hessian and by the
forward routes, under the Riemannian and the conventional trust-region step.

The cases, starts and timing are `ode_solver_cost.py`'s: one thread, the median of five runs (three
past two seconds), and repeats must give the same bytes. It decides nothing.

    python3 validation/scripts/contracted_curvature_conventional.py [ROOT] [--mantra BINARY]
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import contracted_adjoint_conventional as gradient  # noqa: E402
import evidence_provenance  # noqa: E402
import ode_solver_cost as cost  # noqa: E402

REPORT = "validation/contracted_curvature/reports/conventional_models.json"
ROUTES = ("default", "forward vern7_jet", "factored vern7_jet", "contracted vern7_jet")
STEPS = {"riemannian": "rtr", "conventional": "rtr conventional"}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--mantra", default="target/heavy/mantra")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    load, rows = os.getloadavg(), []
    with tempfile.TemporaryDirectory(prefix="contracted_curvature_") as folder:
        out = Path(folder)
        for case in cost.CASES:
            model = cost.start_model(root, case, out)
            for step, optimizer in STEPS.items():
                for route in ROUTES:
                    row = cost.timed(root / args.mantra, root, case, model, optimizer, out,
                                     gradient.REALIZATIONS[route])
                    if "failed" in row:
                        raise SystemExit(f"{case} {step} {route}: {row['failed']}")
                    rows.append({"case": case, "step": step, "route": route, **row})
                    cost.report_row(f"{case} {step} {route}", row)
    report = {"schema": "mantra.contracted-curvature-conventional/v1", "issue": 455, "threads": 1,
              "build_profile": "heavy", "load_average_at_start": load,
              "cases": {case: gradient.shape(root, case) for case in cost.CASES}, "rows": rows}
    evidence_provenance.stamp(report, root)
    (root / REPORT).write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(REPORT)


if __name__ == "__main__":
    main()
