"""Writes events.json as a design (placeholder values). Run from the repository root:
    .venv/bin/python3 examples/models/michaelis-menten-elimination/design.py
then `python3 examples/tools/examples.py generate-data michaelis-menten-elimination`."""
import sys
sys.path.insert(0, "examples/tools")
from design import Subject, events_document, write_events

# Three dose levels of six subjects each, IV bolus at time 0: initial concentrations of about 0.6, 2.5 and
# 10 times KM, so elimination runs from nearly first order to nearly zero order.
TIMES = [0.25, 0.5, 1, 2, 4, 6, 8, 12, 16, 24]
subjects = []
for level, dose in (("lo", 25.0), ("mid", 100.0), ("hi", 400.0)):
    subjects += [Subject(f"{level}{i:02d}").dose(0.0, dose, "iv").samples(TIMES) for i in range(1, 7)]
write_events("examples/models/michaelis-menten-elimination/events.json",
             events_document(subjects, units={"time": "h", "amount": "mg", "concentration": "mg/L"}))

# A one-subject infusion design for the declared refusal: the Lambert-W kernel accepts IV boluses only.
write_events("examples/models/michaelis-menten-elimination/infusion.events.json",
             events_document([Subject("inf01").dose(0.0, 100.0, "iv", duration=2.0).samples([1, 2, 4, 8])],
                             units={"time": "h", "amount": "mg", "concentration": "mg/L"}))
