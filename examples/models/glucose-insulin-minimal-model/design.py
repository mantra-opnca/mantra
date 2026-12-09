"""Writes events.json as a design (placeholder values). Run from the repository root:
    .venv/bin/python3 examples/models/glucose-insulin-minimal-model/design.py
then `python3 examples/tools/examples.py generate-data glucose-insulin-minimal-model`."""
import math, random, sys; sys.path.insert(0, "examples/tools")
from design import Subject, events_document, write_events, numeric_covariate
# Insulin-modified IVGTT: 300 mg/kg glucose at t = 0, an insulin infusion at 20 min (seen here only through
# the measured insulin), glucose and insulin sampled to 240 min. The insulin profiles are synthetic inputs
# of the design (basal, first-phase secretion, the infusion's peak, a small second phase), not model output.
rng = random.Random(2361204)
glucose_times = [2, 3, 4, 5, 6, 8, 10, 14, 19, 22, 25, 30, 40, 60, 90, 120, 180, 240]
insulin_times = [0, 2, 3, 4, 5, 6, 8, 10, 14, 19, 20, 22, 25, 30, 40, 60, 90, 120, 180, 240]
def bump(t, tau_out, tau_in):
    return max(0.0, math.exp(-t / tau_out) - math.exp(-t / tau_in))
subjects = []
for i in range(1, 17):
    fpg = round(rng.uniform(82.0, 100.0), 1)
    ib = round(rng.uniform(18.0, 40.0), 1)
    a1, a2, a3 = rng.uniform(300, 700), rng.uniform(1500, 2500), rng.uniform(40, 120)
    s = Subject(f"s{i:02d}", covariates={"FPG": fpg, "INS_BL": ib})
    for t in insulin_times:
        ins = ib + a1 * bump(t, 8.0, 1.0) + (a2 * bump(t - 20.0, 6.0, 1.5) if t > 20 else 0.0) \
            + a3 * (t / 60.0) * math.exp(1.0 - t / 60.0)
        s.record(float(t), {"kind": "series_event", "series": "INS", "value": round(ins, 1)}, rank=0)
    s.sample(0.0, endpoint="PLASMA_GLUCOSE", before_dose=True)
    s.dose(0.0, 300.0, "iv")
    s.samples(glucose_times, endpoint="PLASMA_GLUCOSE")
    subjects.append(s)
doc = events_document(
    subjects, units={"time": "min", "amount": "mg/kg", "concentration": "mg/dL"},
    covariates=[numeric_covariate("FPG", "mg/dL", 50, 200), numeric_covariate("INS_BL", "pmol/L", 1, 300)],
    series=[{"id": "INS", "value": {"type": "numeric", "unit": "pmol/L", "lower": 0.0, "upper": 10000.0},
             "missingness": {"policy": "forbidden"}}])
# Records at one time: covariate values, the insulin sample, basal glucose, the bolus, then the glucose sample.
groups = {}
for r in doc["records"]:
    groups.setdefault((r["subject"], r["time"]), []).append(r)
for group in groups.values():
    if len(group) > 1 and any(r["kind"] == "series_event" for r in group):
        rank = {"covariate_value": 0, "series_event": 1}
        for order, r in enumerate(sorted(group, key=lambda r: rank.get(r["kind"], 2))):
            r["order"] = order
write_events("examples/models/glucose-insulin-minimal-model/events.json", doc)
