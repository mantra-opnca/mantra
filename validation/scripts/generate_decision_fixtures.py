#!/usr/bin/env python3
"""Author the issue #66 decision-analysis fixtures (stage 1).

A one-compartment oral model with weight-allometric CL/V (WT covariate), a small virtual
population with two dose groups and two doses per subject, and one decision request per case.
Writes validation/decision/fixtures/*.json. Deterministic; needs no third-party packages.
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
fx = root / "validation/decision/fixtures"
fx.mkdir(parents=True, exist_ok=True)

CL, V, KA = 4.0, 20.0, 1.2
WTS = [6.0, 9.0, 12.0, 16.0, 22.0, 28.0, 35.0, 42.0, 50.0, 58.0, 64.0, 70.0]


def w(name, doc):
    (fx / name).write_bytes((json.dumps(doc, indent=2) + "\n").encode())


model = {
    "schema_version": "mantra.model-package/v1alpha5",
    "scientific_model": {
        "id": "decision-oral-allometric",
        "parameters": [
            {"id": "CL", "value": CL, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
            {"id": "V", "value": V, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
            {"id": "Ka", "value": KA, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
            {"id": "SIGMA_ADD", "value": 0.05, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
        ],
        "random_effects": [
            {"id": "IIV", "effects": ["ETA_CL", "ETA_V"], "covariance": [[0.09, 0.0], [0.0, 0.09]]}
        ],
        "individual_parameters": [
            {
                "id": "CL_i",
                "unit": {"symbol": "L/h"},
                "expression": {
                    "op": "multiply",
                    "args": [
                        {"op": "fixed", "id": "CL"},
                        {
                            "op": "pow",
                            "base": {"op": "divide", "numerator": {"op": "covariate", "id": "WT"}, "denominator": {"op": "constant", "value": 70.0}},
                            "exponent": {"op": "constant", "value": 0.75},
                        },
                        {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}},
                    ],
                },
            },
            {
                "id": "V_i",
                "unit": {"symbol": "L"},
                "expression": {
                    "op": "multiply",
                    "args": [
                        {"op": "fixed", "id": "V"},
                        {"op": "divide", "numerator": {"op": "covariate", "id": "WT"}, "denominator": {"op": "constant", "value": 70.0}},
                        {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}},
                    ],
                },
            },
            {"id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": {"op": "fixed", "id": "Ka"}},
        ],
        "components": [
            {"kind": "one_compartment_linear", "id": "PK", "administration": "extravascular_first_order",
             "clearance": "CL_i", "volume": "V_i", "absorption_rate": "Ka_i"}
        ],
        "endpoints": [
            {"id": "DV", "component": "PK", "prediction": "central_concentration",
             "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}
        ],
    },
    "data_bindings": [],
    "capability_requirements": ["pk.one_compartment", "route.extravascular_first_order", "iiv.lognormal", "covariate.time_invariant"],
    "extensions": {},
}
w("decision_oral.model.json", model)

records = []
row = 0
for i, wt in enumerate(WTS):
    subject = f"child-{i + 1:02d}"
    group = "LIGHT" if wt < 30 else "HEAVY"
    for time, order in ((0.0, 0), (12.0, 0)):
        records.append({"subject": subject, "time": time, "order": order, "source_row": row, "kind": "dose",
                        "administration": "extravascular", "amount": 100.0, "tags": {"GROUP": group}})
        row += 1
    records.append({"subject": subject, "time": 0.0, "order": None, "source_row": row, "kind": "covariate_value",
                    "covariate": "WT", "value": wt})
    row += 1
events = {
    "schema_version": "mantra.events/v1alpha5",
    "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
    "dose_tags": [{"id": "GROUP", "levels": ["LIGHT", "HEAVY"], "missingness": {"policy": "forbidden"}}],
    "covariates": [{"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 1.0, "upper": 400.0},
                    "missingness": {"policy": "forbidden"}}],
    "records": records,
}
w("decision_oral.events.json", events)

SCHEMA = "mantra.decision-request/v1alpha1"
AUC = {"target": {"endpoint": "DV"},
       "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 12.0}, "event_side": "after"},
       "metric": {"kind": "integral"}}
CMAX = {"target": {"endpoint": "DV"},
        "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 12.0}, "event_side": "after"},
        "metric": {"kind": "maximum"}}
CTROUGH = {"target": {"endpoint": "DV"},
           "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 12.0}, "event_side": "before"},
           "metric": {"kind": "value_at_time", "time": 12.0, "event_side": "before"}}
FIRST_DOSE_ONLY = {"kind": "dose_tag", "tag": "GROUP", "level": "LIGHT"}
GRID = [5, 10, 20, 40, 80, 160]


def amount_decision(id_, selector=None, values=None, bands=None):
    d = {"id": id_, "kind": "event_amount", "selector": selector or {"kind": "all_doses"},
         "domain": {"kind": "discrete", "values": [float(v) for v in (values or GRID)]}, "unit": "mg"}
    if bands:
        d["bands"] = bands
    return d


def request(decisions, criteria, combination=None, strategy=None, population=None):
    r = {"schema_version": SCHEMA, "decisions": decisions, "criteria": criteria,
         "strategy": strategy or {"kind": "enumerate"}}
    if combination:
        r["combination"] = combination
    if population:
        r["population"] = population
    return r


# 1. Shared dose to a target AUC (0-12h, first dose only window) on the log scale, typical subjects.
w("shared_auc_target.decision-request.json", request(
    [amount_decision("dose")],
    [{"id": "auc_target", "role": "objective",
      "statistic": {"kind": "target_loss", "metric": AUC, "error": "log_ratio", "target": 12.0, "reduction": "rmse"}}]))

# 2. Multi-target: maximize mean Cmax subject to AUC lower bound (min over subjects) and trough upper bound.
w("multi_target.decision-request.json", request(
    [amount_decision("dose", values=[5, 10, 20, 30, 40, 60, 80, 120, 160])],
    [{"id": "maximize_cmax", "role": "objective", "direction": "maximize",
      "statistic": {"kind": "metric_summary", "metric": CMAX, "summary": "mean"}},
     {"id": "minimum_auc", "role": "hard_constraint", "relation": ">=", "bound": 8.0,
      "statistic": {"kind": "metric_summary", "metric": AUC, "summary": "minimum"}},
     {"id": "maximum_trough", "role": "hard_constraint", "relation": "<=", "bound": 1.0,
      "statistic": {"kind": "metric_summary", "metric": CTROUGH, "summary": "maximum"}}]))

# 3. Same, with bounds that cannot both hold: structured infeasibility.
w("infeasible.decision-request.json", request(
    [amount_decision("dose", values=[5, 10, 20, 40, 80, 120])],
    [{"id": "maximize_cmax", "role": "objective", "direction": "maximize",
      "statistic": {"kind": "metric_summary", "metric": CMAX, "summary": "mean"}},
     {"id": "minimum_auc", "role": "hard_constraint", "relation": ">=", "bound": 20.0,
      "statistic": {"kind": "metric_summary", "metric": AUC, "summary": "minimum"}},
     {"id": "maximum_trough", "role": "hard_constraint", "relation": "<=", "bound": 0.5,
      "statistic": {"kind": "metric_summary", "metric": CTROUGH, "summary": "maximum"}}]))

# 4. Group decision: two dose groups (dose-tag selectors), criteria scoped to each group.
w("group_dose.decision-request.json", request(
    [amount_decision("dose_light", selector={"kind": "dose_tag", "tag": "GROUP", "level": "LIGHT"}, values=[5, 10, 20, 40]),
     amount_decision("dose_heavy", selector={"kind": "dose_tag", "tag": "GROUP", "level": "HEAVY"}, values=[20, 40, 80, 160])],
    [{"id": "auc_light", "role": "objective", "scope": {"kind": "dose_tag", "tag": "GROUP", "level": "LIGHT"},
      "statistic": {"kind": "target_loss", "metric": AUC, "error": "log_ratio", "target": 12.0, "reduction": "rmse"}},
     {"id": "auc_heavy", "role": "objective", "scope": {"kind": "dose_tag", "tag": "GROUP", "level": "HEAVY"},
      "statistic": {"kind": "target_loss", "metric": AUC, "error": "log_ratio", "target": 12.0, "reduction": "rmse"}}],
    combination={"kind": "weighted"}))
# weighted needs weight/scale on objectives
r = json.loads((fx / "group_dose.decision-request.json").read_text())
for c in r["criteria"]:
    c["weight"] = 1.0
    c["scale"] = 1.0
w("group_dose.decision-request.json", r)

# 5. Population attainment: joint vs marginal, 300 variability draws.
POP = {"kind": "population", "draws": 300, "seed": 20260928}
cond_auc = {"metric": AUC, "relation": ">=", "value": 12.0}
cond_cmax = {"metric": CMAX, "relation": "<=", "value": 3.0}
w("attainment_joint.decision-request.json", request(
    [amount_decision("dose", values=[20, 30, 40, 60, 80, 120])],
    [{"id": "joint_attainment", "role": "objective", "direction": "maximize",
      "statistic": {"kind": "attainment", "conditions": [cond_auc, cond_cmax]}},
     {"id": "auc_marginal", "role": "report",
      "statistic": {"kind": "attainment", "conditions": [cond_auc]}},
     {"id": "cmax_marginal", "role": "report",
      "statistic": {"kind": "attainment", "conditions": [cond_cmax]}}],
    population=POP))

# 6. Interval decision: second dose placed at k * interval.
w("interval.decision-request.json", request(
    [{"id": "interval", "kind": "dose_interval", "selector": {"kind": "all_doses"},
      "domain": {"kind": "discrete", "values": [6.0, 8.0, 12.0, 24.0]}, "unit": "h"}],
    [{"id": "cmax_target", "role": "objective",
      "statistic": {"kind": "target_loss", "metric": {**CMAX, "trajectory": {"kind": "continuous_prediction",
       "window": {"start": 0.0, "end": 24.0}, "event_side": "after"}}, "error": "relative", "target": 8.0, "reduction": "rmse"}}]))

# 7. Ordered bands (weight bands) with one shared dose per band: separable selection.
BANDS = {"covariate": "WT", "cutpoints": [10.0, 30.0, 55.0]}
w("banded_separable.decision-request.json", request(
    [amount_decision("dose", values=[5, 10, 15, 20, 30, 40, 60, 80, 120, 160], bands=BANDS)],
    [{"id": "auc_target", "role": "objective",
      "statistic": {"kind": "target_loss", "metric": AUC, "error": "log_ratio", "target": 12.0, "reduction": "rmse"}}],
    strategy={"kind": "enumerate", "separable": True}))

# 8. Band cutpoint dynamic programming.
w("band_dp.decision-request.json", request(
    [amount_decision("dose", values=[5, 10, 15, 20, 30, 40, 60, 80, 120, 160], bands=BANDS)],
    [{"id": "auc_target", "role": "objective",
      "statistic": {"kind": "target_loss", "metric": AUC, "error": "log_ratio", "target": 12.0, "reduction": "rmse"}}],
    strategy={"kind": "ordered_band_dp", "decision": "dose", "min_group_size": 2}))

# 9. Near-collision: an EventTime decision that lands the second dose on the first.
w("collision.decision-request.json", request(
    [{"id": "second_dose_time", "kind": "event_time", "selector": {"kind": "all_doses"},
      "domain": {"kind": "discrete", "values": [0.0, 6.0]}, "unit": "h"}],
    [{"id": "auc_target", "role": "objective",
      "statistic": {"kind": "target_loss", "metric": AUC, "error": "log_ratio", "target": 12.0, "reduction": "rmse"}}]))
print("wrote decision fixtures to", fx)
