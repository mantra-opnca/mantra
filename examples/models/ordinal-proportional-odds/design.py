"""Writes this example's design (events.json with placeholder scores). Run from the repository root:
    .venv/bin/python3 examples/models/ordinal-proportional-odds/design.py
then `examples/tools/examples.py generate-data ordinal-proportional-odds` fills in the scores.

40 subjects, 10 per arm: placebo, 25, 100 and 400 mg as one oral dose at time 0. Each subject's CL, V
and KA are covariates (individual estimates of an earlier PK analysis), drawn here once from a fixed
seed. The pain-relief score is assessed at 0.5, 1, 2, 3, 4, 6 and 8 h, coded 1..4 for scores 0..3.
"""
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, "examples/tools")
from design import Subject, events_document, numeric_covariate, write_events  # noqa: E402

rng = random.Random(23602)
ARMS = [0.0, 25.0, 100.0, 400.0]
ASSESSMENTS = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]

subjects = []
for arm_index, amount in enumerate(ARMS):
    for k in range(10):
        cov = {"CLI": round(4.0 * math.exp(rng.gauss(0.0, 0.3)), 3),
               "VI": round(20.0 * math.exp(rng.gauss(0.0, 0.2)), 2),
               "KAI": round(1.5 * math.exp(rng.gauss(0.0, 0.3)), 3)}
        s = Subject(f"s{arm_index * 10 + k + 1:02d}", covariates=cov)
        if amount > 0:
            s.dose(0.0, amount, "extravascular")
        for t in ASSESSMENTS:
            s.sample(t, "RELIEF", value=1.0)
        subjects.append(s)

write_events(
    Path(__file__).resolve().parent / "events.json",
    events_document(subjects, units={"time": "h", "amount": "mg", "concentration": "mg/L"},
                    covariates=[numeric_covariate("CLI", "L/h", 0.5, 50.0),
                                numeric_covariate("VI", "L", 2.0, 200.0),
                                numeric_covariate("KAI", "1/h", 0.05, 10.0)]))
