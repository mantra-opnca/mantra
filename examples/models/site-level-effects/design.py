"""Writes events.json's design (placeholder values); `examples.py generate-data site-level-effects` fills it.

    .venv/bin/python3 examples/models/site-level-effects/design.py
"""
import sys
from pathlib import Path

sys.path.insert(0, "examples/tools")
from design import Subject, categorical_covariate, events_document, write_events  # noqa: E402

SITES = [f"SITE{k:02d}" for k in range(1, 11)]  # 10 sites, 3 subjects each
TIMES = [0.25, 1, 2, 4, 8, 12]  # hours after the IV bolus
subjects = []
for k, site in enumerate(SITES):
    for j in range(1, 4):
        subjects.append(Subject(f"{site.lower()}-{j}", covariates={"SITE": site})
                        .dose(0.0, 100.0, "iv").samples(TIMES))
write_events(Path(__file__).with_name("events.json"),
             events_document(subjects, units={"time": "h", "amount": "mg", "concentration": "mg/L"},
                             covariates=[categorical_covariate("SITE", SITES)]))
