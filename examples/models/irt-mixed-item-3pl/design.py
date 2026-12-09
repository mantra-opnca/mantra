"""Writes the study design of irt-mixed-item-3pl (placeholder values; `examples.py generate-data`
replaces them by a simulation of the model). Run from the repository root:
    .venv/bin/python3 examples/models/irt-mixed-item-3pl/design.py
"""
import sys

sys.path.insert(0, "examples/tools")
from design import Subject, events_document, write_events  # noqa: E402

VISITS = [0.0, 1.0, 2.0, 3.0]  # years
ITEMS = ["REC", "CMD", "NAM", "LNG", "WFD"]
subjects = []
for i in range(1, 31):
    s = Subject(f"s{i:02d}")
    for t in VISITS:
        for item in ITEMS:
            # placeholder 1: a valid value for both a binary (0/1) and an ordered (1..4) item
            s.sample(t, item, value=1.0)
    subjects.append(s)
write_events("examples/models/irt-mixed-item-3pl/events.json",
             events_document(subjects, units={"time": "a", "amount": "1", "concentration": "1"}))
