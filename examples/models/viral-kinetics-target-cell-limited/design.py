"""Writes events.json as a design (placeholder values). Run from the repository root:
    .venv/bin/python3 examples/models/viral-kinetics-target-cell-limited/design.py
then `python3 examples/tools/examples.py generate-data viral-kinetics-target-cell-limited`."""
import sys; sys.path.insert(0, "examples/tools")
from design import Subject, events_document, write_events
times = [0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10]
subjects = [Subject(f"s{i:02d}").samples(times, endpoint="LOG10_VIRAL_LOAD") for i in range(1, 21)]
write_events("examples/models/viral-kinetics-target-cell-limited/events.json",
             events_document(subjects, units={"time": "d", "amount": "1", "concentration": "1"}))
