"""Writes events.json as a design (placeholder values). Run from the repository root:
    .venv/bin/python3 examples/models/two-compartment-oral/design.py
then `python3 examples/tools/examples.py generate-data two-compartment-oral`."""
import sys
sys.path.insert(0, "examples/tools")
from design import Subject, events_document, write_events

TIMES = [0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 24, 48, 72]
subjects = [Subject(f"s{i:02d}").dose(0.0, 100.0, "extravascular").samples(TIMES) for i in range(1, 21)]
write_events("examples/models/two-compartment-oral/events.json",
             events_document(subjects, units={"time": "h", "amount": "mg", "concentration": "mg/L"}))
