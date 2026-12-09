"""Writes events.json's design (placeholder values); `examples.py generate-data time-varying-renal-function` fills it.

    .venv/bin/python3 examples/models/time-varying-renal-function/design.py

20 hospitalized adults on IV vancomycin, 1000 mg over 1 h every 12 h for four days. Creatinine
clearance (CRCL, mL/min) is measured each morning (0, 24, 48, 72 h) and changes from day to day:
some subjects' renal function recovers, some declines, some is stable. The trajectories are
written here, deterministically, for illustration.
"""
import sys
from pathlib import Path

sys.path.insert(0, "examples/tools")
from design import Subject, events_document, write_events  # noqa: E402

DOSE_TIMES = [12.0 * k for k in range(8)]  # 0 to 84 h
CRCL_TIMES = [0.0, 24.0, 48.0, 72.0]
# (CRCL on day 1, change per day), mL/min
TRAJECTORIES = [(30, 20), (35, 15), (25, 25), (40, 20), (45, 10), (30, 30), (55, 12),  # recovering
                (110, -20), (95, -15), (120, -25), (100, -22), (85, -12), (105, -28),  # declining
                (60, 0), (75, 2), (90, -2), (50, 3), (70, -4), (115, 0), (80, 5)]       # roughly stable
SAMPLES = []
for day in range(4):
    SAMPLES += [24.0 * day + 2.0, 24.0 * day + 11.5]  # 1 h after the end of an infusion, and a trough
SAMPLES += [86.0, 90.0, 96.0]
subjects = []
for i, (start, change) in enumerate(TRAJECTORIES, start=1):
    s = Subject(f"s{i:02d}")
    for day, t in enumerate(CRCL_TIMES):
        # each morning's value is in force from that morning's dose on: explicit orders at the shared time
        s.record(t, {"kind": "series_event", "series": "CRCL", "value": float(start + change * day), "order": 0},
                 rank=0)
    for t in DOSE_TIMES:
        s.dose(t, 1000.0, "iv", duration=1.0, **({"order": 1} if t in CRCL_TIMES else {}))
    s.samples(SAMPLES)
    subjects.append(s)
write_events(Path(__file__).with_name("events.json"),
             events_document(subjects, units={"time": "h", "amount": "mg", "concentration": "mg/L"},
                             series=[{"id": "CRCL", "value": {"type": "numeric", "unit": "mL/min", "lower": 5.0,
                                                               "upper": 250.0},
                                      "missingness": {"policy": "forbidden"}}]))
