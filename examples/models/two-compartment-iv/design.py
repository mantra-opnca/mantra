"""Writes events.json as a design (placeholder values). Run from the repository root:
    .venv/bin/python3 examples/models/two-compartment-iv/design.py
then `python3 examples/tools/examples.py generate-data two-compartment-iv`."""
import sys
sys.path.insert(0, "examples/tools")
from design import Subject, events_document, write_events

TIMES = [0.1, 0.25, 0.5, 1, 1.5, 2, 4, 6, 8, 12, 24, 36]
subjects = [Subject(f"s{i:02d}").dose(0.0, 100.0, "iv").samples(TIMES) for i in range(1, 17)]
write_events("examples/models/two-compartment-iv/events.json",
             events_document(subjects, units={"time": "h", "amount": "mg", "concentration": "mg/L"}))
