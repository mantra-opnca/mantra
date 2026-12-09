"""Writes events.json as a design (placeholder values). Run from the repository root:
    .venv/bin/python3 examples/models/oral-lag-repeated-dosing/design.py
then `python3 examples/tools/examples.py generate-data oral-lag-repeated-dosing`."""
import sys
sys.path.insert(0, "examples/tools")
from design import Subject, events_document, write_events

DOSES = [12.0 * k for k in range(7)]          # 200 mg every 12 h, seven doses
FIRST = [1, 2, 4, 8]                           # after the first dose, none inside the lag
TROUGHS = DOSES[1:]                            # before each later dose (the dose follows the sample)
LAST = [DOSES[-1] + t for t in (0.75, 1.5, 2, 3, 4, 6, 8, 12, 24)]
subjects = []
for i in range(1, 17):
    s = Subject(f"s{i:02d}").doses(DOSES, 200.0, "extravascular").samples(FIRST)
    for t in TROUGHS:
        s.sample(t, before_dose=True)
    subjects.append(s.samples(LAST))
write_events("examples/models/oral-lag-repeated-dosing/events.json",
             events_document(subjects, units={"time": "h", "amount": "mg", "concentration": "mg/L"}))
