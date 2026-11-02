#!/usr/bin/env python3
"""FeRx comparison of the endpoint terms (issue #225), on demand.

On FeRx's two-endpoint PK/PD case (`validation/ferx/cases/pkpd_two_endpoint`, issue #23's
mathematically matched model), at each declared parameter point:

1. `mantra evaluate-population` gives each subject's joint conditional mode and its endpoint
   terms at that mode;
2. FeRx's own `individual_nll` scores each subject's records of one observation compartment at
   MANTRA's mode (`ferx_endpoint_decomposition`, the harness binary), less the same subject with no
   records, plus the `n/2 ln 2 pi` FeRx drops.

The two are the same quantity, the endpoint's conditional data negative log-likelihood at the
joint mode, each tool computing its own predictions. FeRx is a different engine; no FOCE or
NONMEM compatibility is claimed. Writes
`validation/multi_endpoint_likelihood_contributions/reports/ferx_comparison.json`, stamped with
the revision it ran at. Needs the FeRx harness (`cd validation/ferx/harness && cargo build
--release`, nightly with native nlopt) and `target/release/mantra`.

Usage: ferx_objective_decomposition.py [ROOT]
"""

import copy
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
sys.path.insert(0, str(ROOT / "validation" / "scripts"))
import evidence_provenance  # noqa: E402

CASE = ROOT / "validation/ferx/cases/pkpd_two_endpoint"
FERX = ROOT / "validation/ferx/harness/target/release/ferx_endpoint_decomposition"
MANTRA = ROOT / "target/release/mantra"
OUT = ROOT / "validation/multi_endpoint_likelihood_contributions/reports/ferx_comparison.json"
# Both tools integrate the same ODE at their own tolerances (the case's `tolerance_class`).
RELATIVE_TOLERANCE = 1e-6


def run(command):
    done = subprocess.run([str(c) for c in command], capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"{command[0]} failed: {done.stderr[-2000:]}")
    return done.stdout


def mantra_model(template, point):
    model = copy.deepcopy(template)
    scientific = model["scientific_model"]
    for parameter in scientific["parameters"]:
        if parameter["id"] in point["mantra"]["parameters"]:
            parameter["value"] = point["mantra"]["parameters"][parameter["id"]]
    scientific["random_effects"][0]["covariance"] = point["mantra"]["covariance"]
    return model


def main():
    template = json.loads((CASE / "mantra/model.template.json").read_text())
    endpoints = [e["id"] for e in template["scientific_model"]["endpoints"]]
    points = json.loads((CASE / "points.json").read_text())
    rows, worst = [], 0.0
    with tempfile.TemporaryDirectory() as tmp:
        for point in points:
            model_path = Path(tmp) / f"{point['id']}.model.json"
            model_path.write_bytes((json.dumps(mantra_model(template, point))).encode())
            evaluation_path = Path(tmp) / f"{point['id']}.evaluation.json"
            run([MANTRA, "evaluate-population", model_path, CASE / "mantra/events.json",
                 "--output", evaluation_path])
            evaluation = json.loads(evaluation_path.read_text())
            etas = {s["subject"]: s["eta"] for s in evaluation["subjects"]}
            ferx_point = {k: v for k, v in point["ferx"].items() if k in ("theta", "omega", "sigma")}
            ferx_point["eta"] = etas
            ferx_point_path = Path(tmp) / f"{point['id']}.ferx.json"
            ferx_point_path.write_bytes((json.dumps(ferx_point)).encode())
            ferx = json.loads(run([FERX, CASE / "ferx/model.ferx", CASE / "ferx/data.csv", ferx_point_path]))
            by_subject = {s["subject"]: s for s in ferx["subjects"]}
            for subject in evaluation["subjects"]:
                theirs = sorted(by_subject[subject["subject"]]["endpoints"], key=lambda e: e["cmt"])
                ours = subject["objective_decomposition"]["endpoints"]
                if [e["endpoint"] for e in ours] != endpoints or len(theirs) != len(ours):
                    raise SystemExit(f"{subject['subject']}: endpoints {ours} against compartments {theirs}")
                for mine, other in zip(ours, theirs):
                    if mine["records"]["scored"] != other["records"]:
                        raise SystemExit(f"{subject['subject']} {mine['endpoint']}: {mine['records']['scored']} records against FeRx's {other['records']}")
                    ferx_value = other["data_nll_without_constant"] + 0.5 * other["records"] * math.log(2.0 * math.pi)
                    relative = abs(mine["data_nll"] - ferx_value) / (1.0 + abs(ferx_value))
                    worst = max(worst, relative)
                    rows.append({
                        "point": point["id"], "subject": subject["subject"], "endpoint": mine["endpoint"],
                        "cmt": other["cmt"], "records": other["records"], "mantra": mine["data_nll"],
                        "ferx": ferx_value, "relative_difference": relative,
                    })
    report = {
        "schema": "mantra.validation.objective-decomposition-ferx/v1",
        "case": "pkpd_two_endpoint",
        "quantity": "each endpoint's conditional data NLL at MANTRA's joint mode, fully normalized",
        "ferx_commit": json.loads((CASE / "mapping.json").read_text())["upstream"]["commit"],
        "points": [p["id"] for p in points],
        "rows": rows,
        "worst_relative_difference": worst,
        "tolerance": RELATIVE_TOLERANCE,
        "within_tolerance": worst <= RELATIVE_TOLERANCE,
    }
    evidence_provenance.stamp(report, ROOT)
    OUT.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(f"wrote {OUT.relative_to(ROOT)}: {len(rows)} rows, worst relative difference {worst:.2e}")
    if not report["within_tolerance"]:
        raise SystemExit("MANTRA's and FeRx's endpoint terms disagree beyond the tolerance")


if __name__ == "__main__":
    main()
