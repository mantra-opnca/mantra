"""Writes events.json as a design (placeholder values). Run from the repository root:
    .venv/bin/python3 examples/models/enterohepatic-recirculation/design.py
then `python3 examples/tools/examples.py generate-data enterohepatic-recirculation`."""
import sys
sys.path.insert(0, "examples/tools")
from design import Subject, events_document, write_events

# 600 mg orally at time 0. No sample between 6 and 9 h: the release time TREC (7.9 h) and the fit's start lie in
# that gap, so no sample time is crossed by the moving switch instant while the population search moves.
TIMES = [0.5, 1, 1.5, 2, 3, 4, 6, 9, 10, 11, 12, 16, 24, 36, 48]
subjects = [Subject(f"s{i:02d}").dose(0.0, 600.0, "extravascular").samples(TIMES) for i in range(1, 13)]
write_events("examples/models/enterohepatic-recirculation/events.json",
             events_document(subjects, units={"time": "h", "amount": "mg", "concentration": "mg/L"}))
