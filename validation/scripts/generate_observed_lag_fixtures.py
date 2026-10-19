#!/usr/bin/env python3
"""Small model and event fixtures for the observed-lag likelihoods (issue #82, stage 6).

Writes validation/observed_lag_likelihoods/fixtures/: a binary Markov model package (a persistence
coefficient BETA on the previous outcome), a copy with BETA = 0 (the same model with no persistence),
a cohort of chains drawn with numpy from the true model (deterministic seed) in which every subject
also has one missing record, so the chain restarts there under the strict lag rule, and a copy with one
left-censored record, which the kind must reject by name. The cohorts are inputs to the CLI test and to
`just validation`; the parameter-recovery study simulates its own.
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
OUT = ROOT / "validation/observed_lag_likelihoods/fixtures"
OUT.mkdir(parents=True, exist_ok=True)

CL, V, BETA, DOSE = 4.0, 20.0, 1.2, 30.0
TIMES = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
MISSING_AT = 3.0


def bernoulli(theta):
    return {"kind": "distribution", "family": "bernoulli", "parameters": {"theta": theta}}


def model(beta):
    plain = {"prediction": {"link": "logit"}}
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "binary-markov-fixture",
            "parameters": [
                {"id": "CL", "value": CL, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": V, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "BETA", "value": beta, "unit": {"symbol": "1"}, "domain": "real", "role": "residual"},
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK",
                            "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [{"id": "Y", "component": "PK", "prediction": "central_concentration",
                           "likelihood": {
                               "kind": "observed_lag_likelihood",
                               "initial": bernoulli(plain),
                               "transitions": [
                                   {"from": 0.0, "to": bernoulli(plain)},
                                   {"from": 1.0, "to": bernoulli({"lagged": {"link": "logit", "terms": [
                                       {"source": "lag", "coefficient": {"residual": {"id": "BETA"}}}]}})},
                               ]}}],
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {},
    }


(OUT / "binary_markov.model.json").write_bytes((json.dumps(model(BETA), indent=2) + "\n").encode())
(OUT / "binary_markov_no_persistence.model.json").write_bytes((json.dumps(model(0.0), indent=2) + "\n").encode())


def events(subjects=24, seed=7, censor=None):
    rng = np.random.default_rng(seed)
    records = []
    for s in range(subjects):
        cl = CL * np.exp(rng.normal(0, 0.3))
        row = 0
        records.append({"subject": f"S{s:02d}", "time": 0.0, "order": 0, "source_row": row,
                        "kind": "dose", "administration": "iv", "amount": DOSE})
        previous = None  # the strict lag rule: only an immediately preceding observation is a lag
        for t in TIMES:
            row += 1
            record = {"subject": f"S{s:02d}", "time": t, "order": row, "source_row": row}
            if t == MISSING_AT:
                record["kind"] = "missing_observation"
                previous = None
            elif censor == (s, t):
                record.update({"kind": "censored_observation", "direction": "left", "lloq": 0.5})
                previous = None
            else:
                conc = DOSE / V * np.exp(-cl / V * t)
                eta = conc + (BETA if previous == 1 else 0.0)
                value = int(rng.random() < 1.0 / (1.0 + np.exp(-eta)))
                record.update({"kind": "observation", "value": float(value)})
                previous = value
            records.append(record)
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "1"}, "records": records}


(OUT / "binary_markov.events.json").write_bytes((json.dumps(events(), indent=2) + "\n").encode())
(OUT / "binary_markov_censored.events.json").write_bytes((json.dumps(events(censor=(3, 2.0)), indent=2) + "\n").encode())
print(f"wrote {OUT.relative_to(ROOT)}")


# ---- A worked example with no PK in it: weekly seizure counts with clustering -------------------------------
#
# The structural model is a disease-progression trend, not a drug concentration: the baseline weekly
# seizure rate R(t) relaxes from an individual starting rate R0 * exp(eta) to a plateau RINF at rate K
# (a treatment-onset / placebo-response curve), a `generic_ode` with an `initial_state`. Counts are Poisson
# with mean R(t) in a week with no usable previous count, and R(t) + RHO * (previous week's count) after
# one: seizures cluster, so a bad week raises the expected count of the next. A skipped week (missing)
# restarts the chain, by the strict lag rule.
R0, K, RINF, RHO, OMEGA = 6.0, 0.15, 2.5, 0.35, 0.09
WEEKS = list(range(1, 27))
MISSING_WEEKS = {7, 8}


def seizure_model(rho):
    plain = {"prediction": {}}
    poisson = lambda lam: {"kind": "distribution", "family": "poisson", "parameters": {"lambda": lam}}
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "weekly-seizure-clustering-fixture",
            "parameters": [
                {"id": "R0", "value": R0, "unit": {"symbol": "1/wk"}, "domain": "positive", "role": "structural"},
                {"id": "K", "value": K, "unit": {"symbol": "1/wk"}, "domain": "positive", "role": "structural"},
                {"id": "RINF", "value": RINF, "unit": {"symbol": "1/wk"}, "domain": "positive", "role": "structural"},
                {"id": "RHO", "value": rho, "unit": {"symbol": "1"}, "domain": "real", "role": "residual"},
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_R0"], "covariance": [[OMEGA]]}],
            "individual_parameters": [
                {"id": "R0_i", "unit": {"symbol": "1/wk"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "R0"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_R0"}}]}},
                {"id": "K_i", "unit": {"symbol": "1/wk"}, "expression": {"op": "fixed", "id": "K"}},
                {"id": "RINF_i", "unit": {"symbol": "1/wk"}, "expression": {"op": "fixed", "id": "RINF"}},
            ],
            "components": [{
                "kind": "generic_ode", "id": "TREND", "compartments": ["Rate"],
                "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                    {"op": "individual", "id": "K_i"},
                    {"op": "subtract", "left": {"op": "state", "id": "Rate"},
                     "right": {"op": "individual", "id": "RINF_i"}}]}}],
                "dosing": {"mode": "direct", "dose_compartment": "Rate"},
                "initial_state": {"Rate": {"source": "individual", "id": "R0_i"}},
            }],
            "endpoints": [{"id": "SEIZURES", "component": "TREND", "prediction": {"compartment": {"id": "Rate"}},
                           "likelihood": {
                               "kind": "observed_lag_likelihood",
                               "initial": poisson({"prediction": {}}),
                               "otherwise": poisson({"lagged": {"link": "identity", "terms": [
                                   {"source": "lag", "coefficient": {"residual": {"id": "RHO"}}}]}}),
                           }}],
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {},
    }


(OUT / "seizure_clustering.model.json").write_bytes((json.dumps(seizure_model(RHO), indent=2) + "\n").encode())
(OUT / "seizure_clustering_no_clustering.model.json").write_bytes((json.dumps(seizure_model(0.0), indent=2) + "\n").encode())


def seizure_events(subjects=60, seed=11):
    rng = np.random.default_rng(seed)
    records = []
    for s in range(subjects):
        r0 = R0 * np.exp(rng.normal(0, np.sqrt(OMEGA)))
        previous = None
        row = -1
        for week in WEEKS:
            row += 1
            record = {"subject": f"P{s:02d}", "time": float(week), "order": None, "source_row": row}
            if week in MISSING_WEEKS and s % 2 == 0:
                record["kind"] = "missing_observation"
                previous = None
            else:
                rate = RINF + (r0 - RINF) * np.exp(-K * week)
                if previous is not None:
                    rate += RHO * previous
                count = int(rng.poisson(rate))
                record.update({"kind": "observation", "value": float(count)})
                previous = count
            records.append(record)
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "wk", "amount": "1", "concentration": "1"}, "records": records}


(OUT / "seizure_clustering.events.json").write_bytes((json.dumps(seizure_events(), indent=2) + "\n").encode())
print(f"wrote the seizure-clustering example to {OUT.relative_to(ROOT)}")
