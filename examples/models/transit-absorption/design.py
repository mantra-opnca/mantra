"""Writes events.json as a design (placeholder values). Run from the repository root:
    .venv/bin/python3 examples/models/transit-absorption/design.py
then `python3 examples/tools/examples.py generate-data transit-absorption`."""
import sys
sys.path.insert(0, "examples/tools")
from design import Subject, events_document, write_events

# Dense sampling over the absorption delay, where the transit shape is informed.
TIMES = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 6, 8, 12, 24]
subjects = [Subject(f"s{i:02d}").dose(0.0, 100.0, "extravascular").samples(TIMES) for i in range(1, 21)]
write_events("examples/models/transit-absorption/events.json",
             events_document(subjects, units={"time": "h", "amount": "mg", "concentration": "mg/L"}))
