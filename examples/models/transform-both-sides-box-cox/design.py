"""Writes this example's design (events.json with placeholder concentrations). Run from the repository root:
    .venv/bin/python3 examples/models/transform-both-sides-box-cox/design.py
then `examples/tools/examples.py generate-data transform-both-sides-box-cox` fills in the concentrations.

24 subjects, 100 mg by mouth at time 0, sampled at 0.5, 1, 2, 3, 4, 6, 8 and 12 h (no later sample: see the README on the Box-Cox lower bound).
"""
import sys
from pathlib import Path

sys.path.insert(0, "examples/tools")
from design import Subject, events_document, write_events  # noqa: E402

subjects = [Subject(f"s{i:02d}").dose(0.0, 100.0, "extravascular").samples([0.5, 1, 2, 3, 4, 6, 8, 12], "DV")
            for i in range(1, 25)]
write_events(Path(__file__).resolve().parent / "events.json",
             events_document(subjects, units={"time": "h", "amount": "mg", "concentration": "mg/L"}))
