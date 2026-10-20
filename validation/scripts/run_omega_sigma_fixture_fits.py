#!/usr/bin/env python3
"""Runs the omega/sigma fixtures through the real `mantra` CLI and records the results (issue #97).

`python3 validation/scripts/run_omega_sigma_fixture_fits.py .` writes
validation/omega_sigma_leaves/reports/fixture_fits.json, which `plot_omega_sigma_leaves.py` renders
into the README, so the numbers shown there are the ones the fixtures actually produce.
"""
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
FIX = ROOT / "validation" / "omega_sigma_leaves" / "fixtures"
BIN = ROOT / "target" / "release" / "mantra"


def run(*args):
    out = subprocess.run([str(BIN), *map(str, args)], capture_output=True, text=True, check=True, cwd=ROOT)
    return json.loads(out.stdout)


def objective(model, events):
    return run("evaluate-population", FIX / model, FIX / events)["objective"]


def fit(model, events, held=None):
    extra = ["--held-request", FIX / held] if held else []
    result = run("fit", FIX / model, FIX / events, *extra)
    parameters = {p["id"]: p["value"] for p in result["model"]["parameters"]}
    omega = result["model"]["random_effects"][0]["covariance"]
    return {"parameters": parameters, "omega": omega, "objective": result["objective"],
            "converged": result["converged"]}


rows = {}
rows["evaluate"] = {
    "omega_variance_form": objective("omega_mean_scale_variance_form.model.json", "omega_mean_scale.events.json"),
    "omega_sd_form": objective("omega_mean_scale_sd_form.model.json", "omega_mean_scale.events.json"),
    "omega_naive": objective("omega_median_scale_naive.model.json", "omega_mean_scale.events.json"),
}
rows["omega"] = {
    "leaf": fit("omega_mean_scale_variance_form.model.json", "omega_mean_scale.events.json"),
    "sd_form": fit("omega_mean_scale_sd_form.model.json", "omega_mean_scale.events.json"),
    "naive": fit("omega_median_scale_naive.model.json", "omega_mean_scale.events.json"),
}
rows["sigma"] = {
    "leaf": fit("sigma_mean_scale_variance_form.model.json", "sigma_mean_scale.events.json"),
    "naive": fit("sigma_median_scale_naive.model.json", "sigma_mean_scale.events.json"),
}
rows["covariate"] = {
    "leaf": fit("omega_standardized_covariate_effect.model.json", "omega_covariate_effect.events.json"),
    "naive": fit("omega_covariate_effect_naive.model.json", "omega_covariate_effect.events.json"),
    "held": fit("omega_standardized_covariate_effect.B_at_0.6.model.json", "omega_covariate_effect.events.json",
                held="omega_standardized_covariate_effect.held-request.json"),
}
out = ROOT / "validation" / "omega_sigma_leaves" / "reports" / "fixture_fits.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_bytes((json.dumps(rows, indent=2) + "\n").encode())
print(f"wrote {out}")
