"""Writes the study design of hmm-fev1-arm-split (placeholder values; `examples.py generate-data` replaces
them by a simulation of the model). Each arm's records name their arm's endpoint. Run from the
repository root:
    .venv/bin/python3 examples/models/hmm-fev1-arm-split/design.py
"""
import sys

sys.path.insert(0, "examples/tools")
from design import Subject, events_document, write_events  # noqa: E402

WEEKS = [float(w) for w in range(1, 33)]  # weekly FEV1, weeks 1..32
subjects = []
for i in range(1, 21):
    endpoint = "FEV1_PBO" if i <= 10 else "FEV1_TRT"  # 10 placebo, then 10 on drug
    subjects.append(Subject(f"s{i:02d}").samples(WEEKS, endpoint))
write_events("examples/models/hmm-fev1-arm-split/events.json",
             events_document(subjects, units={"time": "wk", "amount": "1", "concentration": "L"}))
