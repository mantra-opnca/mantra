"""Generates events.json: covariates and concentrations from a conventional covariate model.

    .venv/bin/python3 examples/models/frem-covariates/generate.py --output examples/models/frem-covariates/events.json

`mantra simulate` refuses a FREM package (it would ignore the covariates' density), so the data come
from this script, which is independent of MANTRA: Python's own `random` (Mersenne Twister, seeded)
and the closed-form one-compartment oral solution. The generating model is the conventional one a
FREM fit should recover:

    ln(WT/70) ~ N(0, 0.35^2),  AGE - 40 ~ N(0, 12^2),  corr = 0.3
    CL_i = 4.0 L/h * (WT/70)^0.75 * exp(-0.008 (AGE - 40)) * exp(e_CL),  e_CL ~ N(0, 0.04)
    V_i  = 20.0 L  * (WT/70)                                 * exp(e_V),   e_V  ~ N(0, 0.02)
    Ka_i = 1.2 1/h * exp(e_KA),                                             e_KA ~ N(0, 0.16)
    DV   = C * (1 + 0.1 e1) + 0.05 e2  (mg/L), e1, e2 ~ N(0, 1)

AGE is drawn for every subject but recorded as `not_recorded` in every sixth one (missing completely
at random by construction); the draws do not depend on which values are recorded.
"""
import argparse
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from design import Subject, events_document, numeric_covariate  # noqa: E402
from examples import dump_events  # noqa: E402

SEED = 2361104
N = 30
DOSE = 100.0  # mg, oral, at time 0
TIMES = [0.5, 1, 2, 4, 8, 12, 24]
AGE_DECLARATION = {"id": "AGE", "value": {"type": "numeric", "unit": "a", "lower": 18.0, "upper": 90.0},
                   "missingness": {"policy": "explicit_states", "states": ["not_recorded"]}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    output = parser.parse_args().output
    rng = random.Random(SEED)
    subjects = []
    for i in range(1, N + 1):
        u1, u2 = rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)
        z_wt = 0.35 * u1
        z_age = 12.0 * (0.3 * u1 + math.sqrt(1 - 0.3 ** 2) * u2)
        wt = round(70.0 * math.exp(z_wt), 1)
        age = round(40.0 + z_age)
        cl = 4.0 * (wt / 70.0) ** 0.75 * math.exp(-0.008 * (age - 40.0)) * math.exp(rng.gauss(0.0, math.sqrt(0.04)))
        v = 20.0 * (wt / 70.0) * math.exp(rng.gauss(0.0, math.sqrt(0.02)))
        ka = 1.2 * math.exp(rng.gauss(0.0, 0.4))
        k = cl / v
        if i % 6 == 0:  # AGE not recorded in every sixth subject (missing completely at random, by design)
            subject = Subject(f"s{i:02d}", covariates={"WT": wt})
            subject.record(0.0, {"kind": "covariate_value", "covariate": "AGE", "missing": "not_recorded"}, rank=0)
        else:
            subject = Subject(f"s{i:02d}", covariates={"WT": wt, "AGE": float(age)})
        subject.dose(0.0, DOSE, "extravascular")
        for t in TIMES:
            c = DOSE * ka / (v * (ka - k)) * (math.exp(-k * t) - math.exp(-ka * t))
            y = c * (1.0 + 0.1 * rng.gauss(0.0, 1.0)) + 0.05 * rng.gauss(0.0, 1.0)
            subject.sample(t, value=float(f"{y:.6g}"))
        subjects.append(subject)
    document = events_document(subjects, units={"time": "h", "amount": "mg", "concentration": "mg/L"},
                               covariates=[numeric_covariate("WT", "kg", 20, 200), AGE_DECLARATION])
    Path(output).write_text(dump_events(document))


if __name__ == "__main__":
    main()
