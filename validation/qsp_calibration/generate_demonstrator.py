"""Generates the QSP demonstrator's measurements from the oracle (issue #329).

The data come from scipy (oracle.py), never from MANTRA, at true values that differ from the
package's starting values. Every calibration experiment has two independent replicates; the
validation experiment has one. One record is missing and one is excluded, so both states travel
through the compile path. Run from the repository root:

    uv run python3 validation/qsp_calibration/generate_demonstrator.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from oracle import trajectory

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples/models/qsp-ligand-receptor-signal"
SEED = 329
TRUTH = {
    "V": 1.0, "KON": 0.8, "KOFF": 0.4, "KINT": 0.15, "KSYN": 0.2, "KDEG": 0.1,
    "KACT": 1.5, "KS": 0.25, "FI": 0.7,
}
SIGMA = {"COMPLEX": 0.1, "SIGNAL": 0.1}
CALIBRATION_REPLICATES = ("a", "b")


def experiment_doses(experiment):
    doses = []
    for intervention in experiment.get("interventions", []):
        action = intervention["action"]
        if action["kind"] == "dose":
            doses.append((intervention["time"], action["amount"]))
    return doses


def main():
    protocol = json.loads((EXAMPLE / "protocol.json").read_text())
    conditions = {c["id"]: c["values"] for c in protocol["conditions"]}
    rng = np.random.default_rng(SEED)
    rows = []
    trough = {}
    for experiment in protocol["experiments"]:
        p = dict(TRUTH, **conditions[experiment["condition"]])
        replicates = CALIBRATION_REPLICATES if experiment["split"] == "calibration" else ("a",)
        times = sorted({t for o in experiment["outputs"] for t in o["times"]})
        doses = experiment_doses(experiment)
        dose_times = {float(t) for t, _ in doses}
        truth = trajectory(p, times, doses)
        for replicate in replicates:
            for output in experiment["outputs"]:
                k = 0 if output["endpoint"] == "COMPLEX" else 1
                for t in output["times"]:
                    h = truth[float(t)][k]
                    y = h * (1.0 + SIGMA[output["endpoint"]] * rng.standard_normal())
                    row = {
                        "experiment": experiment["id"], "replicate": replicate,
                        "endpoint": output["endpoint"], "time": t,
                        "record": {"kind": "observation", "value": round(float(y), 8)},
                    }
                    if float(t) in dose_times:
                        # A trough, before the dose (order 10); explicit orders at one time are
                        # distinct, so each sample there takes its own.
                        key = (experiment["id"], replicate, float(t))
                        trough[key] = trough.get(key, 0) + 1
                        row["order"] = trough[key]
                    rows.append(row)
    # One scheduled sample not taken, and one taken and set aside.
    rows[3]["record"] = {"kind": "missing_observation"}
    rows[30]["record"] = {
        "kind": "excluded_observation", "value": rows[30]["record"]["value"],
        "reason": "haemolysed sample",
    }
    document = {
        "schema_version": "mantra.qsp-measurements/v1alpha1",
        "protocol": protocol["id"],
        "rows": rows,
    }
    (EXAMPLE / "measurements.json").write_bytes((json.dumps(document, indent=2) + "\n").encode())
    print(f"wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
