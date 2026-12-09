"""Writes events.json's design (placeholder values); `examples.py generate-data population-mixture` fills it.

    .venv/bin/python3 examples/models/population-mixture/design.py
"""
import sys
from pathlib import Path

sys.path.insert(0, "examples/tools")
from design import Subject, events_document, write_events  # noqa: E402

TIMES = [0.5, 1, 2, 4, 8, 12, 24, 48]  # hours after the single dose
subjects = [Subject(f"s{i:02d}").dose(0.0, 100.0, "extravascular").samples(TIMES) for i in range(1, 31)]
write_events(Path(__file__).with_name("events.json"),
             events_document(subjects, units={"time": "h", "amount": "mg", "concentration": "mg/L"}))
