"""Writes this example's design (events.json with placeholder counts). Run from the repository root:
    .venv/bin/python3 examples/models/zero-inflated-counts/design.py
then `examples/tools/examples.py generate-data zero-inflated-counts` fills in the counts.

18 subjects, 6 per arm: placebo, 100 and 300 mg by mouth once daily (at 06:00, day + 0.25) from day 7
to day 13. Seizures are counted per diary day: fourteen daily counts at days 1 to 14, seven in the
baseline week. After each count is read, a reset returns the integrated expected count to zero, so
the next record counts the next day only. Each subject's CL, V and KA are covariates (individual
estimates of an earlier PK analysis), drawn here once from a fixed seed.
"""
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, "examples/tools")
from design import Subject, events_document, numeric_covariate, write_events  # noqa: E402

rng = random.Random(23604)
ARMS = [0.0, 100.0, 300.0]
PER_ARM = 6
DOSE_TIMES = [day + 0.25 for day in range(7, 14)]
DAY_ENDS = [float(day) for day in range(1, 15)]

subjects = []
for arm_index, amount in enumerate(ARMS):
    for k in range(PER_ARM):
        cov = {"CLI": round(48.0 * math.exp(rng.gauss(0.0, 0.3)), 2),
               "VI": round(50.0 * math.exp(rng.gauss(0.0, 0.2)), 2),
               "KAI": round(24.0 * math.exp(rng.gauss(0.0, 0.3)), 2)}
        s = Subject(f"s{arm_index * PER_ARM + k + 1:02d}", covariates=cov)
        if amount > 0:
            s.doses(DOSE_TIMES, amount, "extravascular")
        for t in DAY_ENDS:
            # read the day's count first (order 0), then restart the integral from zero (order 1)
            s.sample(t, "SEIZURES", before_dose=True, value=0.0)
            s.record(t, {"kind": "reset", "compartments": ["EXPECTED"]}, rank=2)
        subjects.append(s)

write_events(
    Path(__file__).resolve().parent / "events.json",
    events_document(subjects, units={"time": "d", "amount": "mg", "concentration": "mg/L"},
                    covariates=[numeric_covariate("CLI", "L/d", 5.0, 500.0),
                                numeric_covariate("VI", "L", 5.0, 500.0),
                                numeric_covariate("KAI", "1/d", 1.0, 240.0)]))
