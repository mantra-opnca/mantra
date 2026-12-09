"""Writes the study design of hmm-fev1 (placeholder values; `examples.py generate-data` replaces them by a
simulation of the model). Run from the repository root:
    .venv/bin/python3 examples/models/hmm-fev1/design.py
"""
import sys

sys.path.insert(0, "examples/tools")
from design import Subject, events_document, numeric_covariate, write_events  # noqa: E402

WEEKS = [float(w) for w in range(1, 31)]  # weekly FEV1, weeks 1..30
subjects = []
for i in range(1, 21):
    trt = 0.0 if i <= 10 else 1.0  # 10 placebo, then 10 on drug
    subjects.append(Subject(f"s{i:02d}", covariates={"TRT": trt}).samples(WEEKS, "FEV1"))
write_events("examples/models/hmm-fev1/events.json",
             events_document(subjects, units={"time": "wk", "amount": "1", "concentration": "L"},
                             covariates=[numeric_covariate("TRT", "1", 0, 1)]))
