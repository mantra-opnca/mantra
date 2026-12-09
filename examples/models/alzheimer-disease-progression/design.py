"""Writes events.json as a design (placeholder values). Run from the repository root:
    .venv/bin/python3 examples/models/alzheimer-disease-progression/design.py
then `python3 examples/tools/examples.py generate-data alzheimer-disease-progression`."""
import sys; sys.path.insert(0, "examples/tools")
from design import Subject, events_document, write_events
# Visits in days: baseline, 2, 4, 8, 13, 26, 39, 52 weeks on treatment, then 60, 68, 78 weeks after a
# washout at week 52 (a withdrawal design that separates a symptomatic offset from a protective slope).
visits = [0, 14, 28, 56, 91, 182, 273, 364, 420, 476, 546]
subjects = []
for arm, rate in (("pbo", 0.0), ("t40", 40.0), ("t80", 80.0)):
    for i in range(1, 11):
        s = Subject(f"{arm}-{i:02d}")
        if rate > 0:  # a constant-rate input of `rate` mg/d for 52 weeks
            s.dose(0.0, rate * 364.0, "iv", duration=364.0)
        for t in visits:  # the baseline visit precedes the first dose
            s.sample(t, endpoint="ADAS_COG", before_dose=(t == 0 and rate > 0))
        subjects.append(s)
write_events("examples/models/alzheimer-disease-progression/events.json",
             events_document(subjects, units={"time": "d", "amount": "mg", "concentration": "1"}))
