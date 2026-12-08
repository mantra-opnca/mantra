"""Write the Part 1 study as a NONMEM-style CSV and its binding profile.

The source is the 45-subject oral study of validation/vpc (`observed.events.json`): 50, 100 and
200 mg single doses, body weight, and 22 records below a limit of quantification of 0.05 mg/L.

    uv run python3 talks/mantra-walkthrough/tools/make_inputs.py
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "validation/vpc/fixtures/observed.events.json"
OUT = Path(__file__).resolve().parents[1] / "inputs"

events = json.loads(SOURCE.read_text())
weight = {r["subject"]: r["value"] for r in events["records"] if r["kind"] == "covariate_value"}
rows = []
for r in events["records"]:
    sid = int(r["subject"].lstrip("s"))
    base = {"ID": sid, "TIME": r["time"], "AMT": "", "DV": "", "EVID": 0, "MDV": 0, "BLQ": 0,
            "LLOQ": "", "WT": weight[r["subject"]]}
    if r["kind"] == "dose":
        rows.append({**base, "AMT": r["amount"], "EVID": 1, "MDV": 1})
    elif r["kind"] == "observation":
        rows.append({**base, "DV": round(r["value"], 4)})
    elif r["kind"] == "censored_observation":
        rows.append({**base, "BLQ": 1, "LLOQ": r["lloq"]})
OUT.mkdir(exist_ok=True)
with open(OUT / "study.csv", "w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

binding = {
    "schema_version": "mantra.data-binding/v1alpha2",
    "id": "walkthrough-oral-study",
    "columns": {"id": "ID", "time": "TIME", "evid": "EVID", "amt": "AMT", "dv": "DV",
                "mdv": "MDV", "cens": "BLQ", "lloq": "LLOQ"},
    "event_codes": {"0": "observation", "1": "dose"},
    "mdv_mapping": {"true_values": ["1"], "false_values": ["0"], "blank_is_false": False},
    "cens_mapping": {"true_values": ["1"], "false_values": ["0"], "blank_is_false": False},
    "default_route": "extravascular",
    "units": {
        "time": {"source_unit": "h", "canonical_unit": "h", "factor": 1.0},
        "amount": {"source_unit": "mg", "canonical_unit": "mg", "factor": 1.0},
        "concentration": {"source_unit": "mg/L", "canonical_unit": "mg/L", "factor": 1.0},
        "rate": {"source_unit": "mg/h", "canonical_unit": "mg/h", "factor": 1.0},
    },
    "covariate_columns": [{
        "column": "WT",
        "declaration": {"id": "WT", "value": {"type": "numeric", "unit": "kg"},
                        "missingness": {"policy": "forbidden"}},
        "unit_conversion": {"source_unit": "kg", "canonical_unit": "kg", "factor": 1.0},
    }],
}
(OUT / "study.binding.json").write_text(json.dumps(binding, indent=1) + "\n")
print(f"{len(rows)} rows, {len(weight)} subjects")
