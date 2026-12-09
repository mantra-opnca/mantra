"""Derives naive-baseline.events.json from events.json: the same records, but CRCL declared as a
time-invariant covariate holding each subject's first (baseline) value, the daily series dropped.
It is the data a naive analysis would build by keeping the baseline renal function.

    .venv/bin/python3 examples/models/time-varying-renal-function/naive_events.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from examples import dump_events  # noqa: E402

here = Path(__file__).resolve().parent
events = json.loads((here / "events.json").read_text())
declaration = events.pop("series")[0]
events["covariates"] = [declaration]
records, seen = [], set()
for record in events["records"]:
    if record["kind"] == "series_event":
        if record["subject"] in seen:
            continue
        seen.add(record["subject"])
        record = {"subject": record["subject"], "time": 0.0, "order": None, "source_row": record["source_row"],
                  "kind": "covariate_value", "covariate": "CRCL", "value": record["value"]}
    records.append(record)
events["records"] = records
(here / "naive-baseline.events.json").write_text(dump_events(events))
