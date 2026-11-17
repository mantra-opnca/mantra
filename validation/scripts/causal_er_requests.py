"""The `mantra.causal-er-request/v1alpha1` documents of the causal exposure-response study (#281).

The g-formula declared here is the paper's (SI C): the biomarker transition is the nonlinear
indirect-response form `(1 - exp(-kB)) B0 / (1 + E_{i-1} / IE50) + exp(-kB) B_{i-1}` with a
proportional error and draws floored at 0.001, and the hazard a pooled logistic regression on the
current exposure and biomarker, `R ~ E + B`. The paper fits the transition by `gnls`
(`varPower(fixed = 1)`); MANTRA fits it by maximum likelihood of the same law.
"""

N_INTERVALS = 10


def fixed(pid):
    return {"op": "fixed", "id": pid}


def feature(fid):
    return {"op": "covariate", "id": fid}


def const(v):
    return {"op": "constant", "value": v}


def add(*args):
    return {"op": "add", "args": list(args)}


def mul(*args):
    return {"op": "multiply", "args": list(args)}


def sub(a, b):
    return {"op": "subtract", "left": a, "right": b}


def div(a, b):
    return {"op": "divide", "numerator": a, "denominator": b}


def exp(a):
    return {"op": "exp", "arg": a}


def biomarker_transition(kb=0.25, ie50=1.5, sigma=0.25):
    decay = exp({"op": "negate", "arg": fixed("KB")})
    setpoint = div(feature("B0"), add(const(1.0), div(feature("exposure_lag1"), fixed("IE50"))))
    return {
        "parameters": [
            {"id": "KB", "chart": "log_positive", "start": kb},
            {"id": "IE50", "chart": "log_positive", "start": ie50},
            {"id": "SIGMA_B", "chart": "log_positive", "start": sigma},
        ],
        "family": {"kind": "normal", "error": {"kind": "proportional_normal", "sigma_prop": "SIGMA_B"}},
        "predictor": add(mul(sub(const(1.0), decay), setpoint), mul(decay, feature("B_lag1"))),
        "simulation_floor": 0.001,
    }


def hazard(a0=-2.0, ae=0.0, ab=0.0):
    return {
        "parameters": [
            {"id": "A0", "chart": "real", "start": a0},
            {"id": "AE", "chart": "real", "start": ae},
            {"id": "AB", "chart": "real", "start": ab},
        ],
        "family": {"kind": "bernoulli_logit"},
        "predictor": add(fixed("A0"), mul(fixed("AE"), feature("exposure")), mul(fixed("AB"), feature("B"))),
    }


def request(scenario, *, seed=1, draws=10, levels=(0.5, 1.0, 1.5, 2.0, 2.5), grids=None,
            uncertainty=None, run_id=None):
    starts = {"dose": (0.25, 1.5, 0.25), "pk": (0.15, 5.0, 0.2)}[scenario]
    if grids is None:
        grids = [{"id": "unit", "boundaries": [float(i) for i in range(N_INTERVALS + 1)]}]
    out = {
        "schema_version": "mantra.causal-er-request/v1alpha1",
        "estimand": {
            "target_population": "empirical_baseline",
            "grids": grids,
            "outcome": {"series": "R", "event_value": 1.0},
            "interventions": {"kind": "constant_static", "levels": list(levels)},
            "contrasts": [{"from": 1.0, "to": 2.0}],
        },
        "exposure": {
            "endpoint": "CP",
            "functional": "time_weighted_average",
            "imputation": {"method": "conditional_mode"},
        },
        "factorization": {
            "baseline": ["B0"],
            "mediators": [{"id": "B", "series": "B", "read": "exact_at_start",
                           "transition": biomarker_transition(*starts)}],
            "hazard": hazard(),
            "markov_order": 1,
        },
        "identification": {
            "exchangeability": {
                "claim": "No unmeasured common cause of interval exposure and the event given the "
                         "baseline biomarker and the biomarker history (the simulated DAG has none).",
                "adjustment_set": ["B", "B0"],
            },
            "positivity": "Exposures 0.5 to 2.5 are observed at every biomarker level after the "
                          "first intervals (checked by the diagnostics, not assumed verified).",
            "consistency": "The observed event equals the potential event under the observed "
                           "interval-exposure history.",
            "no_multiple_versions_of_treatment": "Only the interval-average concentration drives the "
                                                 "biomarker and the event (true by construction of "
                                                 "the data-generating process).",
            "measurement_error": "Exposure is imputed at each subject's conditional mode of the "
                                 "fitted popPK model; residual imputation error is ignored.",
            "censoring": {"treatment": "administrative_non_informative",
                          "note": "No censoring other than at the event in the simulated data."},
            "competing_events": {"treatment": "none_defined"},
            "model_correctness": "The transition and hazard are the data-generating process's own "
                                 "functional forms.",
        },
        "numerics": {"seed": seed, "draws_per_subject": draws},
        "uncertainty": uncertainty or {"method": "none"},
        "positivity": {"bandwidth": 0.25, "min_rows": 5, "mediator_strata": 3},
    }
    if run_id is not None:
        out["numerics"]["run_id"] = run_id
    return out
