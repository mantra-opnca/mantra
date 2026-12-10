"""Writes the study design of hmm-fev1-pro-bivariate (placeholder values; `examples.py generate-data`
replaces them by a simulation of the model). Run from the repository root:
    .venv/bin/python3 examples/models/hmm-fev1-pro-bivariate/design.py
"""
import sys

sys.path.insert(0, "examples/tools")
from design import Subject, events_document, numeric_covariate, write_events  # noqa: E402

WEEKS = [float(w) for w in range(1, 31)]  # a visit every week, weeks 1..30
subjects = []
for i in range(1, 41):
    trt = 0.0 if i <= 20 else 1.0  # 20 placebo, then 20 on drug
    subject = Subject(f"s{i:02d}", covariates={"TRT": trt})
    for week in WEEKS:  # one visit: FEV1 and the PRO at the same time
        subject.sample(week, "FEV1").sample(week, "PRO")
    subjects.append(subject)
write_events("examples/models/hmm-fev1-pro-bivariate/events.json",
             events_document(subjects, units={"time": "wk", "amount": "1", "concentration": "L"},
                             covariates=[numeric_covariate("TRT", "1", 0, 1)]))
