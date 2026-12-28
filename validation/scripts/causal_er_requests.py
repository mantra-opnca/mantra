"""The `mantra.causal-er-request/v1alpha1` documents of the causal exposure-response study (#281).

The g-formula declared here is the paper's (SI C): the biomarker transition is the nonlinear
indirect-response form `(1 - exp(-kB)) B0 / (1 + E_{i-1} / IE50) + exp(-kB) B_{i-1}` with a
proportional error and draws floored at 0.001, and the hazard a pooled logistic regression on the
current exposure and biomarker, `R ~ E + B`. The paper fits the transition by `gnls`
(`varPower(fixed = 1)`); MANTRA fits it by maximum likelihood of the same law.

Issue #338 adds the follow-up requests: dynamic regimes (`dynamic_request`), a competing event
(`competing_request`), informative censoring with the dropout tipping point (`censoring_request`),
the doubly robust estimators (`doubly_robust_request`) and the joint-model route
(`joint_request`). Each is the base request with the declared addition, so the two differ only
in what the follow-up declares.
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


def dynamic_request(scenario, regimes, *, contrasts=(), **kwargs):
    """The base request with dynamic regimes in place of constant levels. `regimes` are the DGP's
    regime dictionaries (`causal_er_dgp.simulate`), translated to the request's rules on `B`."""
    out = request(scenario, **kwargs)
    kinds = {r["kind"] for r in regimes}
    assert len(kinds) == 1, "one kind of rule per request"
    kind = kinds.pop()
    comparison = {"lt": "less_than", "gt": "greater_than"}
    declared = []
    for r in regimes:
        if kind == "exposure_rule":
            declared.append({
                "kind": "exposure_rule", "id": r["id"], "baseline_level": r["baseline"],
                "mediator": "B", "comparison": comparison[r["comparison"]],
                "threshold": r["threshold"],
                "then": {"action": "hold_zero"} if r["then"] == 0.0 else {"action": "set_level", "level": r["then"]},
            })
        else:
            declared.append({
                "kind": "dose_rule", "id": r["id"], "dose": {"source": "covariate", "id": "ARM"},
                "mediator": "B", "comparison": comparison[r["comparison"]],
                "threshold": r["threshold"],
                "then": {"action": "hold"} if r["then"] == "hold" else {"action": "reduce", "fraction": float(r["then"])},
            })
    out["estimand"]["interventions"] = {
        "kind": "dynamic_exposure_rule" if kind == "exposure_rule" else "dynamic_dose_rule",
        "regimes": declared,
    }
    out["estimand"]["contrasts"] = [{"from": a, "to": b} for a, b in contrasts]
    out["factorization"]["baseline"] = ["ARM", "B0"]
    out["identification"]["exchangeability"]["adjustment_set"] = ["ARM", "B", "B0"]
    return out


def competing_hazard(d0=-2.0, db=0.0):
    return {
        "parameters": [
            {"id": "D0", "chart": "real", "start": d0},
            {"id": "DB", "chart": "real", "start": db},
        ],
        "family": {"kind": "bernoulli_logit"},
        "predictor": add(fixed("D0"), mul(fixed("DB"), feature("B"))),
    }


def competing_request(scenario, *, estimand="total_effect", order="competing_first", **kwargs):
    """The base request with the competing event `D` declared by its own cause-specific hazard."""
    out = request(scenario, **kwargs)
    out["identification"]["competing_events"] = {
        "treatment": "cause_specific", "series": "D", "event_value": 1.0,
        "order": order, "estimand": estimand, "hazard": competing_hazard(),
    }
    return out


def censoring_model(c0=-2.0, cb=0.0):
    return {
        "parameters": [
            {"id": "C0", "chart": "real", "start": c0},
            {"id": "CB", "chart": "real", "start": cb},
        ],
        "family": {"kind": "bernoulli_logit"},
        "predictor": add(fixed("C0"), mul(fixed("CB"), feature("B"))),
    }


def censoring_request(scenario, *, log_odds_shifts=(-2.0, -1.0, 0.0, 1.0, 2.0), **kwargs):
    """The base request with informative censoring modelled on the biomarker, and the dropout
    tipping point over `log_odds_shifts`."""
    out = request(scenario, **kwargs)
    out["identification"]["censoring"] = {
        "treatment": "informative_modelled",
        "note": "Dropout depends on the observed biomarker (modelled) and possibly on the next "
                "interval's event (the declared tipping-point range).",
        "model": censoring_model(),
        "dropout_sensitivity": {"log_odds_shifts": list(log_odds_shifts)},
    }
    return out


def exposure_density(sigma=0.3):
    """`E ~ N(G0 + GA ARM + GB B + GI 1{interval > 1}, SIGMA_E^2)`: the exposure's conditional law
    given the history, for the doubly robust estimators. It reads features every at-risk row has
    (the first interval has no lagged exposure); the first interval, with no carryover, gets its own
    shift."""
    return {
        "parameters": [
            {"id": "G0", "chart": "real", "start": 0.0},
            {"id": "GA", "chart": "real", "start": 0.1},
            {"id": "GB", "chart": "real", "start": 0.0},
            {"id": "GI", "chart": "real", "start": 0.0},
            {"id": "SIGMA_E", "chart": "log_positive", "start": sigma},
        ],
        "family": {"kind": "normal", "error": {"kind": "additive_normal", "sigma_add": "SIGMA_E"}},
        "predictor": add(fixed("G0"), mul(fixed("GA"), feature("ARM")), mul(fixed("GB"), feature("B")),
                         mul(fixed("GI"), {"op": "min",
                                           "left": {"op": "subtract", "left": feature("interval"), "right": {"op": "constant", "value": 1.0}},
                                           "right": {"op": "constant", "value": 1.0}})),
    }


def outcome_regression(with_exposure, with_biomarker=True):
    """The iterated outcome regression: logit-linear in the interval, the biomarker and (for a
    shift regime) the exposure."""
    parameters = [{"id": "Q0", "chart": "real", "start": -1.0}, {"id": "QI", "chart": "real", "start": 0.0}]
    terms = [fixed("Q0"), mul(fixed("QI"), feature("interval"))]
    if with_biomarker:
        parameters.append({"id": "QB", "chart": "real", "start": 0.0})
        terms.append(mul(fixed("QB"), feature("B")))
    if with_exposure:
        parameters.append({"id": "QE", "chart": "real", "start": 0.0})
        terms.append(mul(fixed("QE"), feature("exposure")))
    return {"parameters": parameters, "family": {"kind": "quasi_binomial_logit"}, "predictor": add(*terms)}


def doubly_robust_request(scenario, estimator, regime, *, levels=(), shifts=(), contrasts=(),
                          propensity_floor=0.01, cross_fitting=None, with_biomarker=True, **kwargs):
    """`LongitudinalAipw` or `LongitudinalTmle` over a binned regime (`regime = half_width`, with
    `levels`) or a shift regime (`regime = "shift"`, with `shifts` as `(id, delta)`)."""
    out = request(scenario, levels=levels, **kwargs)
    shift = regime == "shift"
    dr = {
        "regime": {"kind": "shift", "shifts": [{"id": i, "delta": d} for i, d in shifts]} if shift
        else {"kind": "binned", "half_width": regime},
        "exposure_model": exposure_density(),
        "outcome_model": outcome_regression(with_exposure=shift, with_biomarker=with_biomarker),
        "propensity_floor": propensity_floor,
    }
    if cross_fitting is not None:
        dr["cross_fitting"] = {"folds": cross_fitting}
    out["estimator"] = {"kind": "longitudinal_aipw" if estimator == "aipw" else "longitudinal_tmle", **dr}
    out["estimand"]["interventions"] = {"kind": "constant_static", "levels": [] if shift else list(levels)}
    out["estimand"]["contrasts"] = [{"from": a, "to": b} for a, b in contrasts]
    out["factorization"]["baseline"] = ["ARM", "B0"]
    out["factorization"]["mediators"] = [{"id": "B", "series": "B", "read": "exact_at_start"}]
    del out["factorization"]["hazard"]
    out["identification"]["exchangeability"]["adjustment_set"] = ["ARM", "B", "B0"]
    out["identification"]["model_correctness"] = (
        "The exposure density is a normal law on the history; the outcome regressions are "
        "logit-linear. Neither is the process's own form: the estimators are doubly robust, "
        "consistent when either is right.")
    return out


def joint_request(intervention_model, *, levels=(0.5, 1.0, 1.5, 2.0, 2.5), contrasts=((1.0, 2.0),),
                  grids=None, exposure_covariate="E", event_endpoint="EVT", seed=1, draws=10,
                  uncertainty=None, run_id=None):
    """The joint-model route (issue #338): the fitted joint PK-biomarker-event package's estimates
    written into `intervention_model`, simulated under each constant exposure with the random
    effects drawn from the fitted covariance; the hazard integrated along the solve."""
    if grids is None:
        grids = [{"id": "unit", "boundaries": [float(i) for i in range(N_INTERVALS + 1)]}]
    out = {
        "schema_version": "mantra.causal-er-request/v1alpha1",
        "estimand": {
            "target_population": "empirical_baseline",
            "grids": grids,
            "outcome": {"series": "R", "event_value": 1.0},
            "interventions": {"kind": "constant_static", "levels": list(levels)},
            "contrasts": [{"from": a, "to": b} for a, b in contrasts],
        },
        "exposure": {
            "endpoint": "CONC",
            "functional": "time_weighted_average",
            "imputation": {"method": "conditional_mode"},
        },
        "factorization": {"baseline": ["B0"], "mediators": [], "markov_order": 1},
        "identification": {
            "exchangeability": {
                "claim": "Given the baseline biomarker and the subject's latent random effects, the "
                         "exposure process is independent of the potential event times.",
                "adjustment_set": ["B0"],
            },
            "positivity": "Exposures 0.5 to 2.5 lie within the natural course's range (checked by "
                          "the diagnostics, not assumed verified).",
            "consistency": "The observed event time equals the potential one under the observed "
                           "exposure trajectory.",
            "no_multiple_versions_of_treatment": "Only the concentration drives the biomarker and the "
                                                 "hazard.",
            "measurement_error": "Exposure enters through the fitted joint model's own random "
                                 "effects, drawn per subject; no conditional mode is plugged in.",
            "censoring": {"treatment": "administrative_non_informative",
                          "note": "Follow-up ends at the horizon or at the event."},
            "competing_events": {"treatment": "none_defined"},
            "model_correctness": "The joint model is the data-generating process's own form.",
        },
        "joint_model": {
            "intervention_model": intervention_model,
            "exposure_covariate": exposure_covariate,
            "event_endpoint": event_endpoint,
            "assumptions": {
                "exchangeability_given_latent_process_and_history": (
                    "The event hazard depends on exposure only through the modelled biomarker and "
                    "concentration; the random effects capture every shared cause."),
                "positivity": "Every exposure level has support under the natural dose process.",
                "consistency": "Setting the exposure covariate to e is the intervention the hazard "
                               "responds to.",
                "non_informative_visit_process": "Observations are taken on a fixed schedule "
                                                 "independent of the latent process (declared; an "
                                                 "irregular informative visit process is refused).",
            },
        },
        "numerics": {"seed": seed, "draws_per_subject": draws},
        "uncertainty": uncertainty or {"method": "none"},
        "positivity": {"bandwidth": 0.25, "min_rows": 5, "mediator_strata": 1},
    }
    if run_id is not None:
        out["numerics"]["run_id"] = run_id
    return out
