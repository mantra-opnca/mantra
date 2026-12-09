"""Writes this example's design (events.json with placeholder counts). Run from the repository root:
    .venv/bin/python3 examples/models/seizure-counts/design.py
then `examples/tools/examples.py generate-data seizure-counts` fills in the counts.

24 subjects, 8 per arm: placebo, 100 and 300 mg by mouth once daily (at 06:00, day + 0.25) from day 14
to day 34. Seizures are totalled per week of diary: five weekly counts at days 7 to 35, two in the
baseline period. After each count is read, a reset returns the integrated expected count to zero, so
the next record counts the next week only. Each subject's CL, V and KA are covariates (individual
estimates of an earlier PK analysis), drawn here once from a fixed seed.
"""
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, "examples/tools")
from design import Subject, events_document, numeric_covariate, write_events  # noqa: E402

rng = random.Random(23603)
ARMS = [0.0, 100.0, 300.0]
DOSE_TIMES = [day + 0.25 for day in range(14, 35)]
WEEK_ENDS = [7.0, 14.0, 21.0, 28.0, 35.0]

subjects = []
for arm_index, amount in enumerate(ARMS):
    for k in range(8):
        cov = {"CLI": round(48.0 * math.exp(rng.gauss(0.0, 0.3)), 2),
               "VI": round(50.0 * math.exp(rng.gauss(0.0, 0.2)), 2),
               "KAI": round(24.0 * math.exp(rng.gauss(0.0, 0.3)), 2)}
        s = Subject(f"s{arm_index * 8 + k + 1:02d}", covariates=cov)
        if amount > 0:
            s.doses(DOSE_TIMES, amount, "extravascular")
        for t in WEEK_ENDS:
            s.sample(t, "SEIZURES", before_dose=True, value=0.0)
            # read the week's count first, then start the next week's integral from zero
            s.record(t, {"kind": "reset", "compartments": ["EXPECTED"]}, rank=2)
        subjects.append(s)

write_events(
    Path(__file__).resolve().parent / "events.json",
    events_document(subjects, units={"time": "d", "amount": "mg", "concentration": "mg/L"},
                    covariates=[numeric_covariate("CLI", "L/d", 5.0, 500.0),
                                numeric_covariate("VI", "L", 5.0, 500.0),
                                numeric_covariate("KAI", "1/d", 1.0, 240.0)]))
