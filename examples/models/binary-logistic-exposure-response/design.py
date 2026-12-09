"""Writes this example's design (events.json with placeholder responses). Run from the repository root:
    .venv/bin/python3 examples/models/binary-logistic-exposure-response/design.py
then `examples/tools/examples.py generate-data binary-logistic-exposure-response` fills in the responses.

32 subjects, 8 per arm: placebo, 100, 200 and 400 mg once daily by mouth for 5 days. Each subject's
CL, V and KA are covariates (individual estimates of an earlier PK analysis), drawn here once from a
fixed seed. The binary response is assessed 8 times: 1, 4 and 12 h after the first dose, before and
4 h after the fourth dose, and 1, 4 and 24 h after the fifth.
"""
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, "examples/tools")
from design import Subject, events_document, numeric_covariate, write_events  # noqa: E402

rng = random.Random(23601)
ARMS = [0.0, 100.0, 200.0, 400.0]
DOSE_TIMES = [0.0, 24.0, 48.0, 72.0, 96.0]
ASSESSMENTS = [1.0, 4.0, 12.0, 76.0, 97.0, 100.0, 120.0]
TROUGH = 72.0  # assessed before the fourth dose

subjects = []
for arm_index, amount in enumerate(ARMS):
    for k in range(8):
        sid = f"s{arm_index * 8 + k + 1:02d}"
        cov = {"CLI": round(5.0 * math.exp(rng.gauss(0.0, 0.3)), 3),
               "VI": round(50.0 * math.exp(rng.gauss(0.0, 0.2)), 2),
               "KAI": round(1.0 * math.exp(rng.gauss(0.0, 0.3)), 3)}
        s = Subject(sid, covariates=cov)
        if amount > 0:
            s.doses(DOSE_TIMES, amount, "extravascular")
        s.sample(TROUGH, "AE", before_dose=amount > 0, value=0.0)
        for t in ASSESSMENTS:
            s.sample(t, "AE", value=0.0)
        subjects.append(s)

write_events(
    Path(__file__).resolve().parent / "events.json",
    events_document(subjects, units={"time": "h", "amount": "mg", "concentration": "mg/L"},
                    covariates=[numeric_covariate("CLI", "L/h", 0.5, 50.0),
                                numeric_covariate("VI", "L", 5.0, 500.0),
                                numeric_covariate("KAI", "1/h", 0.05, 10.0)]))
