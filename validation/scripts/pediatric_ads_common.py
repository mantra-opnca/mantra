"""Shared definitions for the pediatric accurate-dose-selection (ADS) workflow (issue #66, stage 2).

The published method (Zou, Nedelman, Karlsson & Svensson 2025, Clin Pharmacokinet 64:1357) is
reproduced on an openly authored analogue: a one-compartment oral model with weight-allometric
CL and V, six fixed weight groups, a 5 mg tablet grid to 200 mg, a per-group log-AUC RMSE against
a target exposure (50.9 ug h/mL, the paper's pretomanid value), simulated-trial re-estimation,
re-selection from the same grid and the 60-140 % dose-ratio accuracy rule. The drug-specific
numerical results of the paper are not reproduced.
"""
import json
import math
import random
from pathlib import Path

TARGET_AUC = 50.9
AUC_HORIZON = 24.0
BAND_EDGES = [4.0, 6.0, 8.0, 12.0, 20.0, 40.0]  # kg; the last band is >= 40
BAND_LEVELS = ["4-6", "6-8", "8-12", "12-20", "20-40", "40+"]
CUTPOINTS = BAND_EDGES[1:]
GRID_5 = [float(d) for d in range(5, 201, 5)]
TRUTH = {"CL": 4.0, "V": 20.0, "Ka": 1.2}
OMEGA = {"CL": 0.09, "V": 0.09}
SIGMA = {"prop": 0.15, "add": 0.1}  # combined additive (mg/L) + proportional residual error
ALLOMETRIC = {"CL": 0.75, "V": 1.0}
SAMPLING = [0.5, 1.0, 2.0, 4.0, 8.0, 24.0]  # six samples per child; issue #233: three do not identify combined error


def tier_paths(root, tier):
    """(fixtures, reports, assets). Smoke keeps the historical flat layout; full is isolated under `full/`
    so the on-demand run never overwrites the smoke evidence that `just validation` regenerates."""
    out = Path(root) / "validation/pediatric_ads"
    if tier == "smoke":
        return out / "fixtures", out / "reports", out / "assets"
    return out / "fixtures" / tier, out / "reports" / tier, out / "assets" / tier


def band_of(weight):
    return sum(1 for c in CUTPOINTS if c <= weight)


def sample_weights(n, seed):
    """Children from 4 kg up: a log-uniform-ish spread so every band is populated."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        w = math.exp(rng.uniform(math.log(4.0), math.log(85.0)))
        out.append(round(w, 3))
    return sorted(out)


def model_document(values=None, model_id="pediatric-ads-oral"):
    values = {**TRUTH, **(values or {})}
    sigma_prop = values.get("SIGMA_PROP", SIGMA["prop"])
    sigma_add = values.get("SIGMA_ADD", SIGMA["add"])
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": model_id,
            "parameters": [
                {"id": "CL", "value": values["CL"], "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": values["V"], "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "Ka", "value": values["Ka"], "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_PROP", "value": sigma_prop, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
                {"id": "SIGMA_ADD", "value": sigma_add, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_V"],
                                "covariance": [[OMEGA["CL"], 0.0], [0.0, OMEGA["V"]]]}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "pow", "base": {"op": "divide", "numerator": {"op": "covariate", "id": "WT"},
                                           "denominator": {"op": "constant", "value": 70.0}},
                     "exponent": {"op": "constant", "value": ALLOMETRIC["CL"]}},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "V"},
                    {"op": "divide", "numerator": {"op": "covariate", "id": "WT"},
                     "denominator": {"op": "constant", "value": 70.0}},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}},
                {"id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": {"op": "fixed", "id": "Ka"}},
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "extravascular_first_order",
                            "clearance": "CL_i", "volume": "V_i", "absorption_rate": "Ka_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                           "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}],
        },
        "data_bindings": [],
        "capability_requirements": ["pk.one_compartment", "route.extravascular_first_order", "iiv.lognormal",
                                    "covariate.time_invariant"],
        "extensions": {},
    }


def events_document(weights, doses=None, observations=None):
    """One dose per child. `doses` maps band -> mg (default 100); `observations` maps child index ->
    list of (time, value) when the document is a simulated trial."""
    records, row = [], 0
    for i, wt in enumerate(weights):
        subject = f"child-{i + 1:05d}"
        band = band_of(wt)
        amount = 100.0 if doses is None else doses[band]
        records.append({"subject": subject, "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
                        "administration": "extravascular", "amount": float(amount), "tags": {"BAND": BAND_LEVELS[band]}})
        row += 1
        records.append({"subject": subject, "time": 0.0, "order": None, "source_row": row,
                        "kind": "covariate_value", "covariate": "WT", "value": wt})
        row += 1
        for t, y in (observations or {}).get(i, []):
            records.append({"subject": subject, "time": t, "order": None, "source_row": row,
                            "kind": "observation", "value": y})
            row += 1
    return {"schema_version": "mantra.events/v1alpha5", "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "dose_tags": [{"id": "BAND", "levels": BAND_LEVELS, "missingness": {"policy": "forbidden"}}],
            "covariates": [{"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 1.0, "upper": 400.0},
                            "missingness": {"policy": "forbidden"}}],
            "records": records}


def design_request(grid, population, target=TARGET_AUC):
    metric = {"target": {"endpoint": "DV"},
              "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": AUC_HORIZON},
                             "event_side": "after"},
              "metric": {"kind": "integral"}}
    return {"schema_version": "mantra.decision-request/v1alpha1",
            "decisions": [{"id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"},
                           "domain": {"kind": "discrete", "values": grid}, "unit": "mg",
                           "bands": {"covariate": "WT", "cutpoints": CUTPOINTS}}],
            "criteria": [{"id": "log_auc_rmse", "role": "objective",
                          "statistic": {"kind": "target_loss", "metric": metric, "error": "log_ratio",
                                        "target": target, "reduction": "rmse"}}],
            "population": population,
            "strategy": {"kind": "enumerate", "separable": True}}


def write_json(path, doc):
    Path(path).write_bytes((json.dumps(doc, indent=1) + "\n").encode())


def read_json(path):
    return json.loads(Path(path).read_text())
