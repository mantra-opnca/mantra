#!/usr/bin/env python3
"""Issue #108: simulating from SIR-based parameter uncertainty is as direct as from the geometry
provider. Both reports go through the *same* `mantra simulate ... --parameter-uncertainty-report`
command shape (no SIR-specific flag, no unqualified opt-in), consume one draw per replicate with the
same output schema, and produce ensembles of the same shape whose spread reflects each provider's
draws. Reads the two simulation outputs and the two uncertainty reports."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
R = ROOT / "validation"
geo_sim = json.load(open(R / "simulation/reports/oral_simulation_parameter_uncertainty.json"))
geo_unc = json.load(open(R / "simulation/reports/parameter_uncertainty_source.json"))
sir_sim = json.load(open(R / "sir/reports/sir_simulation_parity.json"))
sir_unc = json.load(open(R / "sir/reports/sir_uncertainty_parity.json"))
failures = []


def check(ok, message):
    if not ok:
        failures.append(message)


rows = {}
for label, sim, unc in (("geometry", geo_sim, geo_unc), ("sir", sir_sim, sir_unc)):
    consumed = sim["consumed_draws"]
    n = len(consumed)
    check(sim["schema_version"] == "mantra.simulation-report-with-parameter-uncertainty/v1alpha2", f"{label}: schema")
    check(n == 20 and all(c["replicate"] == i == c["source_draw"] for i, c in enumerate(consumed)), f"{label}: one draw per replicate, in order")
    check(all(np.array_equal(c["natural_values"], d["natural_values"]) for c, d in zip(consumed, unc["draws"])), f"{label}: consumed vectors are the report's draws unmodified")
    check(sim["source"]["qualified"] and not sim["source"]["accepted_unqualified"], f"{label}: consumed without an unqualified opt-in")
    records = sim["simulation"]["records"]
    reps = sorted({r["replicate"] for r in records})
    check(reps == list(range(n)), f"{label}: every replicate simulated")
    by_time = {}
    for r in records:
        by_time.setdefault((r["subject"], r["time"]), []).append(r["prediction"])
    check(all(len(v) == n for v in by_time.values()), f"{label}: each record simulated once per replicate")
    spread = np.array([np.std(v, ddof=1) / np.mean(v) for v in by_time.values() if np.mean(v) > 0])
    rows[label] = {
        "provider": sim["source"]["provider"],
        "draw_construction": sim["source"]["draw_construction"],
        "replicates": n,
        "records": len(records),
        "median_prediction_cv_across_replicates": float(np.median(spread)),
        "record_keys": sorted(records[0].keys()),
        "source_keys": sorted(sim["source"].keys()),
    }
check(rows["geometry"]["record_keys"] == rows["sir"]["record_keys"], "record schema differs between providers")
check(rows["geometry"]["source_keys"] == rows["sir"]["source_keys"], "source provenance schema differs between providers")
check(rows["geometry"]["records"] == rows["sir"]["records"], "record counts differ")
ratio = rows["sir"]["median_prediction_cv_across_replicates"] / rows["geometry"]["median_prediction_cv_across_replicates"]
check(0.3 < ratio < 3.0, f"SIR and geometry prediction spreads are not comparable (ratio {ratio:.2f})")
out = {"providers": rows, "spread_ratio_sir_over_geometry": ratio, "failures": failures, "passed": not failures}
json.dump(out, open(R / "sir/reports/sir_simulation_parity_check.json", "w", newline="\n"), indent=2)
if failures:
    print("SIR simulation parity FAILED:", *failures, sep="\n  - ", file=sys.stderr)
    sys.exit(1)
print(f"SIR simulation parity passed (prediction CV ratio SIR/geometry {ratio:.2f})")
