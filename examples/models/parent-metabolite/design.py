"""Writes events.json as a design (placeholder values). Run from the repository root:
    .venv/bin/python3 examples/models/parent-metabolite/design.py
then `python3 examples/tools/examples.py generate-data parent-metabolite`."""
import sys
sys.path.insert(0, "examples/tools")
from design import Subject, events_document, write_events

# 200 mg orally; parent and metabolite measured in the same samples (two records per time, one per endpoint).
TIMES = [0.5, 1, 2, 3, 4, 6, 8, 12, 24]
subjects = []
for i in range(1, 17):
    s = Subject(f"s{i:02d}").dose(0.0, 200.0, "extravascular")
    for t in TIMES:
        s.sample(t, "PARENT").sample(t, "METABOLITE")
    subjects.append(s)
write_events("examples/models/parent-metabolite/events.json",
             events_document(subjects, units={"time": "h", "amount": "mg", "concentration": "mg/L"}))
