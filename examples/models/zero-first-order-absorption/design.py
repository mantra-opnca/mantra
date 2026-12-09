"""Writes events.json as a design (placeholder values). Run from the repository root:
    .venv/bin/python3 examples/models/zero-first-order-absorption/design.py
then `python3 examples/tools/examples.py generate-data zero-first-order-absorption`."""
import sys
sys.path.insert(0, "examples/tools")
from design import Subject, events_document, write_events

# 1000 mg orally; samples every half hour through the zero-order period and the switch to first order.
TIMES = [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8, 10, 12, 16]
subjects = [Subject(f"s{i:02d}").dose(0.0, 1000.0, "extravascular").samples(TIMES) for i in range(1, 21)]
write_events("examples/models/zero-first-order-absorption/events.json",
             events_document(subjects, units={"time": "h", "amount": "mg", "concentration": "mg/L"}))
