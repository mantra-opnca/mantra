"""Writes events.json as a design (placeholder values). Run from the repository root:
    .venv/bin/python3 examples/models/one-compartment-iv-infusion/design.py
then `python3 examples/tools/examples.py generate-data one-compartment-iv-infusion`."""
import sys
sys.path.insert(0, "examples/tools")
from design import Subject, events_document, write_events

subjects = []
# Two arms of eight subjects: 600 mg infused over 1 h or over 4 h, sampled during and after the infusion.
for arm, duration, times in (("short", 1.0, [0.25, 0.5, 1, 1.5, 2, 4, 6, 8, 12, 24]),
                             ("long", 4.0, [0.5, 1, 2, 3, 4, 4.5, 6, 8, 12, 24])):
    for i in range(1, 9):
        subjects.append(Subject(f"{arm}{i:02d}").dose(0.0, 600.0, "iv", duration=duration).samples(times))
write_events("examples/models/one-compartment-iv-infusion/events.json",
             events_document(subjects, units={"time": "h", "amount": "mg", "concentration": "mg/L"}))
