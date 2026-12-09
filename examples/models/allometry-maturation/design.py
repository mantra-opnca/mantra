"""Writes events.json's design (placeholder values); `examples.py generate-data allometry-maturation` fills it.

    .venv/bin/python3 examples/models/allometry-maturation/design.py

30 subjects from a preterm neonate to an adult. Each (postmenstrual age, weight) pair is a rounded,
plausible growth value chosen for illustration, not a growth-chart reference. Each subject receives
15 mg/kg of IV paracetamol over 15 minutes.
"""
import sys
from pathlib import Path

sys.path.insert(0, "examples/tools")
from design import Subject, events_document, numeric_covariate, write_events  # noqa: E402

# (postmenstrual age in weeks, weight in kg)
PMA_WT = [(28, 1.0), (30, 1.3), (32, 1.6), (34, 2.1), (36, 2.6), (38, 3.0), (40, 3.4), (42, 3.9), (44, 4.4),
          (48, 5.3), (52, 6.0), (56, 6.6), (64, 7.5), (72, 8.3), (80, 9.0), (92, 9.8), (118, 11.4), (144, 12.6),
          (196, 14.5), (248, 16.4), (300, 18.5), (352, 20.8), (456, 25.8), (560, 32.0), (664, 40.0), (768, 50.0),
          (872, 58.0), (1080, 66.0), (1600, 72.0), (2640, 80.0)]
TIMES = [0.25, 0.5, 1, 2, 4, 6, 8, 12]  # hours after the start of the infusion
subjects = []
for i, (pma, wt) in enumerate(PMA_WT, start=1):
    dose = round(15.0 * wt, 1)
    subjects.append(Subject(f"s{i:02d}", covariates={"PMA": float(pma), "WT": wt})
                    .dose(0.0, dose, "iv", duration=0.25).samples(TIMES))
write_events(Path(__file__).with_name("events.json"),
             events_document(subjects, units={"time": "h", "amount": "mg", "concentration": "mg/L"},
                             covariates=[numeric_covariate("PMA", "wk", 22, 5000),
                                         numeric_covariate("WT", "kg", 0.4, 200)]))
