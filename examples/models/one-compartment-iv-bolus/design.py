"""Writes events.json as a design (placeholder values). Run from the repository root:
    .venv/bin/python3 examples/models/one-compartment-iv-bolus/design.py
then `python3 examples/tools/examples.py generate-data one-compartment-iv-bolus`."""
import sys
sys.path.insert(0, "examples/tools")
from design import Subject, events_document, write_events

TIMES = [0.25, 0.5, 1, 2, 4, 6, 8, 12, 24]
subjects = [Subject(f"s{i:02d}").dose(0.0, 500.0, "iv").samples(TIMES) for i in range(1, 17)]
write_events("examples/models/one-compartment-iv-bolus/events.json",
             events_document(subjects, units={"time": "h", "amount": "mg", "concentration": "mg/L"}))
