"""Writes events.json as a design (placeholder values). Run from the repository root:
    .venv/bin/python3 examples/models/three-compartment-iv-infusion/design.py
then `python3 examples/tools/examples.py generate-data three-compartment-iv-infusion`."""
import sys
sys.path.insert(0, "examples/tools")
from design import Subject, events_document, write_events

# 700 mg infused over 60 min (10 mg/kg/h for a 70 kg adult), sampled during and for 12 h after the infusion.
TIMES = [2, 5, 10, 20, 40, 60, 62, 65, 70, 80, 90, 120, 180, 240, 360, 480, 720]
subjects = [Subject(f"s{i:02d}").dose(0.0, 700.0, "iv", duration=60.0).samples(TIMES) for i in range(1, 17)]
write_events("examples/models/three-compartment-iv-infusion/events.json",
             events_document(subjects, units={"time": "min", "amount": "mg", "concentration": "mg/L"}))
