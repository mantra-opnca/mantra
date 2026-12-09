"""Writes events.json as a design (placeholder values). Run from the repository root:
    .venv/bin/python3 examples/models/simeoni-tumor-growth/design.py
then `python3 examples/tools/examples.py generate-data simeoni-tumor-growth`."""
import sys; sys.path.insert(0, "examples/tools")
from design import Subject, events_document, write_events
times = [4, 6, 8, 10, 12, 14, 16, 18, 20, 22]
subjects = []
for arm, dose in (("ctl", 0.0), ("p15", 15.0), ("p30", 30.0)):
    for i in range(1, 9):
        s = Subject(f"{arm}-{i}")
        if dose > 0:
            s.doses([8.0, 12.0, 16.0], dose, "iv")
        for t in times:  # measured before the day's dose
            s.sample(t, endpoint="TUMOR_WEIGHT", before_dose=t in (8, 12, 16))
        subjects.append(s)
write_events("examples/models/simeoni-tumor-growth/events.json",
             events_document(subjects, units={"time": "d", "amount": "mg/kg", "concentration": "g"}))
