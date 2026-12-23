#!/usr/bin/env python3
"""The contracted adjoint on conventional models: whole fits beside FeRx's (issue #455).

    python3 validation/scripts/contracted_adjoint_conventional.py [ROOT] [--mantra BINARY] [--output FILE]

The recorded #455 study times one gradient call of a neural ODE. This one times whole
`LaplaceContinuous` fits of the two FeRx cases whose ODE the integrator steps, by the instrument of
`ode_solver_cost.py` (issue #437): the same inputs, first point, one thread and repeats, at MANTRA's
default ODE tolerances and at those of the FeRx case files, with FeRx timed in the same sitting. It
has no rule: it was asked for after the go decision, and describes. FeRx does not integrate
`warfarin_ode_laplace` (that script's docstring says why), so its rows there are not set against
MANTRA's.
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402
import ode_solver_cost as cost  # noqa: E402

REPORT = "validation/contracted_adjoint/reports/conventional.json"
ADJOINT = ["--ode-gradient", "contracted_adjoint"]
REALIZATIONS = {
    "default": [],
    "forward vern7_jet": cost.stepper("vern7_jet"),
    "factored vern7_jet": [*cost.FACTORED, *cost.stepper("vern7_jet")],
    "contracted tsit45_jet": [*ADJOINT, *cost.stepper("tsit45_jet")],
    "contracted vern7_jet": [*ADJOINT, *cost.stepper("vern7_jet")],
}


def shape(root, case):
    """What decides the adjoint's gain: how many coordinates the forward routes carry."""
    model = json.loads((root / "validation/ferx/cases" / case / "mantra/model.template.json").read_text())
    scientific = model["scientific_model"]
    structural = [p for p in scientific["parameters"] if p["role"] == "structural"]
    return {"structural_parameters": len(structural),
            "random_effects": sum(len(b["effects"]) for b in scientific["random_effects"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--mantra", default="target/release/mantra")
    parser.add_argument("--output", default=REPORT)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    binary, load, rows = root / args.mantra, os.getloadavg(), []
    with tempfile.TemporaryDirectory(prefix="contracted_conventional_") as folder:
        out = Path(folder)
        for case in cost.CASES:
            model = cost.start_model(root, case, out)
            for tolerance, flags in cost.TOLERANCES.items():
                for optimizer in cost.FERX_PAIRS:
                    for name, realization in REALIZATIONS.items():
                        row = cost.timed(binary, root, case, model, optimizer, out, [*realization, *flags])
                        rows.append({"realization": name, "tolerance": tolerance, "case": case,
                                     "optimizer": optimizer, **row})
                        cost.report_row(f"{name} {tolerance} {case} {optimizer}", row)
        ferx = cost.ferx_measured(root, out)
    report = {"schema": "mantra.contracted-adjoint-conventional/v1", "issue": 455, "threads": 1,
              "host": f"{os.uname().machine} {os.uname().sysname}", "load_average_at_start": load,
              "cases": {case: shape(root, case) for case in cost.CASES}, "rows": rows, "ferx": ferx}
    evidence_provenance.stamp(report, root)
    path = root / args.output
    path.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(path)


if __name__ == "__main__":
    main()
