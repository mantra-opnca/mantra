"""Writes events.json's design (placeholder values); `examples.py generate-data iov-occasions` fills it.

    .venv/bin/python3 examples/models/iov-occasions/design.py
"""
import sys
from pathlib import Path

sys.path.insert(0, "examples/tools")
from design import Subject, events_document, write_events  # noqa: E402

OCCASIONS = [0.0, 168.0, 336.0]  # one 300 mg oral dose a week, each dose a new occasion
TIMES = [0.5, 1, 2, 4, 8, 12, 24]  # hours after each dose
subjects = []
for i in range(1, 17):
    s = Subject(f"s{i:02d}")
    for start in OCCASIONS:
        s.dose(start, 300.0, "extravascular").samples([start + t for t in TIMES])
    subjects.append(s)
write_events(Path(__file__).with_name("events.json"),
             events_document(subjects, units={"time": "h", "amount": "mg", "concentration": "mg/L"}))
