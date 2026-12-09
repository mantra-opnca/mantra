"""Writes events.json as a design (placeholder values). Run from the repository root:
    .venv/bin/python3 examples/models/claret-tumor-size/design.py
then `python3 examples/tools/examples.py generate-data claret-tumor-size`."""
import sys; sys.path.insert(0, "examples/tools")
from design import Subject, events_document, write_events
visits = [0, 6, 12, 18, 24, 30, 36]
subjects = []
for arm, intensity in (("full", 1.0), ("reduced", 0.6)):
    for i in range(1, 13):
        s = Subject(f"{arm}-{i:02d}")
        for cycle in range(8):  # two weeks on, one week off, eight cycles (24 weeks)
            s.record(3.0 * cycle, {"kind": "series_event", "series": "EXPO", "value": intensity}, rank=0)
            s.record(3.0 * cycle + 2.0, {"kind": "series_event", "series": "EXPO", "value": 0.0}, rank=0)
        s.samples(visits, endpoint="TUMOR_SIZE")
        subjects.append(s)
series = [{"id": "EXPO", "value": {"type": "numeric", "unit": "1", "lower": 0.0, "upper": 1.0},
           "missingness": {"policy": "forbidden"}}]
doc = events_document(subjects, units={"time": "wk", "amount": "mm", "concentration": "mm"}, series=series)
# A visit on a cycle's first day reads the exposure that starts that day: the series value first.
seen = {}
for r in doc["records"]:
    seen.setdefault((r["subject"], r["time"]), []).append(r)
for group in seen.values():
    if len(group) > 1:
        for order, r in enumerate(sorted(group, key=lambda r: r["kind"] != "series_event")):
            r["order"] = order
write_events("examples/models/claret-tumor-size/events.json", doc)
