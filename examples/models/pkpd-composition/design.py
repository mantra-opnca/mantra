"""Writes events.json as a design (placeholder values). Run from the repository root:
    .venv/bin/python3 examples/models/pkpd-composition/design.py
then `python3 examples/tools/examples.py generate-data pkpd-composition`."""
import sys; sys.path.insert(0, "examples/tools")
from design import Subject, events_document, write_events
pk_times = [0.5, 1, 2, 4, 8, 12, 24]
pd_times = [2, 4, 8, 12, 24, 36, 48]
subjects = []
for dose in (10.0, 30.0, 100.0):
    for i in range(1, 7):
        s = Subject(f"d{int(dose):03d}-{i}")
        s.sample(0.0, endpoint="pd.RESP", before_dose=True)  # the response's baseline
        s.dose(0.0, dose, "extravascular")
        s.samples(pk_times, endpoint="pk.CONC")
        s.samples(pd_times, endpoint="pd.RESP")
        subjects.append(s)
write_events("examples/models/pkpd-composition/events.json",
             events_document(subjects, units={"time": "h", "amount": "mg", "concentration": "mg/L"}))
