"""Write the Part 2 dosing inputs: a virtual population and the weight-band decision request.

The population is 120 adults, weight evenly spread over 45-110 kg, alternating sex, one oral dose at
time zero whose amount the decision sets. The request chooses one dose per weight band from a
grid (80-180 mg by 20) so that the AUC over 0-24 h comes closest (log-ratio RMSE) to 25 mg*h/L.

    uv run python3 talks/mantra-walkthrough/tools/make_dosing_inputs.py
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "inputs" / "p2"
N = 120
records, row = [], 0
for i in range(N):
    sid = f"v{i + 1:03d}"
    weight = round(45.0 + 65.0 * (i + 0.5) / N, 2)
    records.append({"subject": sid, "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
                    "administration": "extravascular", "amount": 100.0})
    records.append({"subject": sid, "time": 0.0, "order": None, "source_row": row + 1,
                    "kind": "covariate_value", "covariate": "WT", "value": weight})
    records.append({"subject": sid, "time": 0.0, "order": None, "source_row": row + 2,
                    "kind": "covariate_value", "covariate": "SEX", "value": "M" if i % 2 else "F"})
    row += 3
events = {
    "schema_version": "mantra.events/v1alpha5",
    "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
    "covariates": [
        {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 20.0, "upper": 200.0},
         "missingness": {"policy": "forbidden"}},
        {"id": "SEX", "value": {"type": "categorical", "levels": ["F", "M"]},
         "missingness": {"policy": "forbidden"}},
    ],
    "records": records,
}
(OUT / "virtual-population.events.json").write_text(json.dumps(events, indent=1) + "\n")


def request(treatment=None):
    body = {
        "schema_version": "mantra.decision-request/v1alpha1",
        "decisions": [{
            "id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"},
            "domain": {"kind": "discrete", "values": [float(v) for v in range(80, 200, 20)]},
            "unit": "mg",
            "bands": {"covariate": "WT", "cutpoints": [55.0, 70.0, 85.0]},
        }],
        "criteria": [{
            "id": "auc_on_target", "role": "objective",
            "statistic": {
                "kind": "target_loss",
                "metric": {
                    "target": {"endpoint": "DV"},
                    "trajectory": {"kind": "continuous_prediction",
                                   "window": {"start": 0.0, "end": 24.0}, "event_side": "after"},
                    "metric": {"kind": "integral"},
                },
                "error": "log_ratio", "target": 25.0, "reduction": "rmse",
            },
        }],
        "population": {"kind": "population", "draws": 1, "seed": 20261208},
        "strategy": {"kind": "enumerate"},
    }
    if treatment:
        body.update(treatment)
    return body


(OUT / "dosing.request.json").write_text(json.dumps(request(), indent=1) + "\n")
uncertain = request({"parameter_treatment": "expected_over_parameter_draws",
                     "robustness": {"reoptimize_per_world": True}})
(OUT / "dosing-uncertain.request.json").write_text(json.dumps(uncertain, indent=1) + "\n")
print(f"{N} virtual subjects")
