#!/usr/bin/env python3
"""Issue #46 / #249: how robust is each fit to the starting point on the parent/metabolite cohort?

The Stage 2 fit starts every parameter at a fixed multiple of its generating value
(`START_FACTORS` in `generate_multi_endpoint_population.py`). This model has a null direction and a
nearly empty pathway (`CL_RENAL` beside `CL_HEPATIC`; `V_TISSUE` against `Q_TISSUE`), so a fit can
run a nonidentified parameter, and its random-effect variance, to an extreme before the objective
turns back. This script refits from the same offsets raised to a power (`1` is the full offsets,
`-1` the mirror image, `0.25`..`0.75` closer in; the shipped start is `START_EXPONENT`) with the default `rtr` and with `joint-simultaneous`,
and records every outcome. Nothing is filtered: a fit that stalls stays a row.

Usage: multi_endpoint_start_sweep.py REPO_ROOT
Writes `validation/multi_endpoint/reports/start_sweep.json`.
"""

import json
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
BASE = ROOT / "validation" / "multi_endpoint"
MANTRA = ROOT / "target" / "release" / "mantra"
EVENTS = BASE / "fixtures" / "parent_metabolite_two_endpoint.population.events.json"
EXPONENTS = [0.25, 0.5, 0.75, 1.0, -1.0]
ARMS = [("rtr", 100), ("joint-simultaneous", 300)]

generator = (ROOT / "validation" / "scripts" / "generate_multi_endpoint_population.py").read_text()
factors = eval(re.search(r"START_FACTORS = (\{.*?\})", generator, re.S).group(1))
shipped_exponent = float(re.search(r"START_EXPONENT = ([0-9.]+)", generator).group(1))
truth = json.loads((BASE / "fixtures" / "parent_metabolite_two_endpoint.model.json").read_text())

truth_values = {p["id"]: p["value"] for p in truth["scientific_model"]["parameters"]}


def rates(values):
    # The same identifiable combinations `verify_multi_endpoint_stage2.py` reports.
    return {
        "k_dist_p": values["Q_TISSUE"] / values["V_PARENT"],
        "k_redist_p": values["Q_TISSUE"] / values["V_TISSUE"],
        "k_el_p": values["CL_RENAL"] / values["V_PARENT"],
        "k_hep": values["CL_HEPATIC"] / values["V_PARENT"],
    }


truth_rates = rates(truth_values)
rows = []
with tempfile.TemporaryDirectory() as tmp:
    tmp = pathlib.Path(tmp)
    for exponent in EXPONENTS:
        document = json.loads(json.dumps(truth))
        for parameter in document["scientific_model"]["parameters"]:
            parameter["value"] *= factors[parameter["id"]] ** exponent
        model = tmp / f"start_{exponent}.json"
        model.write_bytes(json.dumps(document).encode())
        for optimizer, max_iterations in ARMS:
            out = tmp / f"fit_{exponent}_{optimizer}.json"
            run = subprocess.run(
                [str(MANTRA), "fit", str(model), str(EVENTS), "--optimizer", optimizer,
                 "--max-iterations", str(max_iterations), "--no-uncertainty", "--output", str(out)],
                capture_output=True, text=True,
            )
            row = {"start_exponent": exponent, "shipped_start": exponent == shipped_exponent,
                   "optimizer": optimizer, "max_iterations": max_iterations}
            if run.returncode == 0:
                fit = json.loads(out.read_text())
                iterations = fit["iterations"]
                estimate = rates({p["id"]: p["value"] for p in fit["model"]["parameters"]})
                row.update(
                    status="ok", converged=fit["converged"], objective=fit["objective"], iterations=len(iterations),
                    rejected_steps=sum(1 for it in iterations if it.get("rejection_reason")),
                    rate_over_truth={name: estimate[name] / truth_rates[name] for name in estimate},
                    omega=fit["model"]["random_effects"][0]["covariance"][0][0],
                )
            else:
                row.update(status="error", converged=False, objective=None, iterations=None,
                           error=run.stderr.strip().splitlines()[-1][:300] if run.stderr.strip() else "")
            rows.append(row)
            print(f"start^{exponent:+.2f} {optimizer:20s} {row['status']} converged={row['converged']} "
                  f"objective={row['objective']}")

report = {
    "schema": "mantra.multi-endpoint-start-sweep/v1",
    "description": "default rtr and joint-simultaneous refits of the parent/metabolite cohort from START_FACTORS ** exponent",
    "rows": rows,
}
(BASE / "reports" / "start_sweep.json").write_bytes((json.dumps(report, indent=2) + "\n").encode())
print("wrote validation/multi_endpoint/reports/start_sweep.json")
