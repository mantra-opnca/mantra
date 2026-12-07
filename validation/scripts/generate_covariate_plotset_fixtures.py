"""The population of `validation/covariate_plotset` (issue #380): 80 subjects, one oral dose, weight
and sex acting on clearance and weight on volume.

    python3 validation/scripts/generate_covariate_plotset_fixtures.py OUTPUT
"""
import json, sys
import numpy as np
out = sys.argv[1]
SUBJECTS, DOSE = 80, 100.0
TIMES = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]
rng = np.random.default_rng(380)
wt = 70.0 * np.exp(rng.normal(0.0, 0.22, SUBJECTS))
sex = rng.choice(["F", "M"], size=SUBJECTS)
eta = rng.normal(0.0, [0.25, 0.2, 0.3], (SUBJECTS, 3))
records, row = [], 0
for i in range(SUBJECTS):
    sid = f"s{i + 1:03d}"
    cl = 4.0 * (wt[i] / 70.0) ** 0.75 * (1.3 if sex[i] == "M" else 1.0) * np.exp(eta[i, 0])
    v = 20.0 * (wt[i] / 70.0) * np.exp(eta[i, 1])
    ka = 1.2 * np.exp(eta[i, 2])
    for name, value in (("WT", round(float(wt[i]), 2)), ("SEX", str(sex[i]))):
        records.append({"subject": sid, "time": 0.0, "order": None, "source_row": row,
                        "kind": "covariate_value", "covariate": name, "value": value}); row += 1
    records.append({"subject": sid, "time": 0.0, "order": None, "source_row": row, "kind": "dose",
                    "administration": "extravascular", "amount": DOSE}); row += 1
    k = cl / v
    for t in TIMES:
        mean = DOSE / v * ka / (ka - k) * (np.exp(-k * t) - np.exp(-ka * t))
        sd = np.sqrt(0.05 ** 2 + (0.1 * mean) ** 2)
        records.append({"subject": sid, "time": t, "order": None, "source_row": row,
                        "kind": "observation", "value": round(float(mean + rng.normal(0.0, sd)), 5)}); row += 1
doc = {"schema_version": "mantra.events/v1alpha5",
       "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
       "covariates": [
           {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 20.0, "upper": 200.0},
            "missingness": {"policy": "forbidden"}},
           {"id": "SEX", "value": {"type": "categorical", "levels": ["F", "M"]},
            "missingness": {"policy": "forbidden"}}],
       "records": records}
open(out, "wb").write((json.dumps(doc, indent=1) + "\n").encode())
