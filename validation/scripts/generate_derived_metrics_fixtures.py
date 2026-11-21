#!/usr/bin/env python3
"""Writes the derived-metrics validation fixtures, requests and the case manifest (issue #64).

`python3 validation/scripts/generate_derived_metrics_fixtures.py .`

Nothing here is a result: it only authors the inputs. The requests are run by
`run_derived_metrics_cases.py` through the real `mantra metrics` CLI and checked by
`derived_metrics_oracle.py` against an independent numpy/scipy reference.
"""
import json
import sys
from pathlib import Path

SCHEMA = "mantra.derived-metric-request/v1alpha1"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, indent=2) + "\n").encode())


def pd_model():
    """Indirect response (turnover) with inhibited production: a non-PK endpoint with a nadir."""

    def fixed(name):
        return {"op": "fixed", "id": name}

    def individual(name):
        return {"op": "individual", "id": name}

    def passthrough(name, unit):
        return {"id": f"{name}_i", "unit": {"symbol": unit}, "expression": fixed(name)}

    conc = {
        "op": "divide",
        "numerator": {"op": "state", "id": "Central"},
        "denominator": individual("V_i"),
    }
    inhibition = {
        "op": "divide",
        "numerator": {"op": "multiply", "args": [individual("IMAX_i"), conc]},
        "denominator": {"op": "add", "args": [individual("IC50_i"), conc]},
    }
    d_central = {
        "op": "negate",
        "arg": {
            "op": "multiply",
            "args": [
                {"op": "divide", "numerator": individual("CL_i"), "denominator": individual("V_i")},
                {"op": "state", "id": "Central"},
            ],
        },
    }
    d_response = {
        "op": "subtract",
        "left": {
            "op": "multiply",
            "args": [
                individual("KIN_i"),
                {"op": "subtract", "left": {"op": "constant", "value": 1.0}, "right": inhibition},
            ],
        },
        "right": {
            "op": "multiply",
            "args": [individual("KOUT_i"), {"op": "state", "id": "Response"}],
        },
    }
    params = [
        ("CL", 4.0, "L/h", "positive", "structural"),
        ("V", 20.0, "L", "positive", "structural"),
        ("KIN", 10.0, "U/h", "positive", "structural"),
        ("KOUT", 0.5, "1/h", "positive", "structural"),
        ("IMAX", 0.9, "1", "positive", "structural"),
        ("IC50", 1.0, "mg/L", "positive", "structural"),
        ("SIGMA_CONC", 0.05, "mg", "nonnegative", "residual"),
        ("SIGMA_RESP", 0.5, "U", "nonnegative", "residual"),
    ]
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "indirect-response-inhibited-production",
            "parameters": [
                {
                    "id": name,
                    "value": value,
                    "unit": {"symbol": unit},
                    "domain": domain,
                    "role": role,
                }
                for name, value, unit, domain, role in params
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]}
            ],
            "individual_parameters": [
                {
                    "id": "CL_i",
                    "unit": {"symbol": "L/h"},
                    "expression": {
                        "op": "multiply",
                        "args": [
                            fixed("CL"),
                            {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}},
                        ],
                    },
                },
                passthrough("V", "L"),
                passthrough("KIN", "U/h"),
                passthrough("KOUT", "1/h"),
                passthrough("IMAX", "1"),
                passthrough("IC50", "mg/L"),
                {
                    "id": "R0_i",
                    "unit": {"symbol": "U"},
                    "expression": {
                        "op": "divide",
                        "numerator": individual("KIN_i"),
                        "denominator": individual("KOUT_i"),
                    },
                },
            ],
            "components": [
                {
                    "kind": "generic_ode",
                    "id": "PKPD",
                    "compartments": ["Central", "Response"],
                    "derivatives": [d_central, d_response],
                    "dosing": {"mode": "direct", "dose_compartment": "Central"},
                    "initial_state": {"Response": {"source": "individual", "id": "R0_i"}},
                }
            ],
            "endpoints": [
                {
                    "id": "CONC",
                    "component": "PKPD",
                    "prediction": {"compartment": {"id": "Central"}},
                    "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_CONC"},
                },
                {
                    "id": "RESP",
                    "component": "PKPD",
                    "prediction": {"compartment": {"id": "Response"}},
                    "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_RESP"},
                },
            ],
        },
        "data_bindings": [],
        "capability_requirements": ["pk.generic_ode", "route.iv_bolus", "iiv.lognormal"],
        "extensions": {},
    }


def pd_events():
    records = [
        {
            "subject": "subject-1",
            "time": 0.0,
            "order": 0,
            "source_row": 0,
            "kind": "dose",
            "administration": "iv",
            "amount": 100.0,
        }
    ]
    for row, time in enumerate([2.0, 8.0, 24.0], start=1):
        records.append(
            {
                "subject": "subject-1",
                "time": time,
                "order": None,
                "source_row": row,
                "kind": "missing_observation",
                "endpoint": "RESP",
            }
        )
    return {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records,
    }


def metric(kind, id, **fields):
    return {"id": id, "kind": kind, **fields}


def request(endpoint, trajectory, metrics, population=None, scale=None, numerics=None):
    target = {"endpoint": endpoint}
    if scale:
        target["scale"] = scale
    body = {
        "schema_version": SCHEMA,
        "target": target,
        "trajectory": trajectory,
        "metrics": metrics,
        "population": population or {"kind": "typical"},
    }
    if numerics:
        body["numerics"] = numerics
    return body


OUTPUT_INTEGRAL = {"integration_method": "ode_output_integral"}


def continuous(start, end, side="after"):
    return {
        "kind": "continuous_prediction",
        "window": {"start": start, "end": end},
        "event_side": side,
    }


def main(root):
    root = Path(root)
    base = root / "validation" / "derived_metrics" / "fixtures"
    write(base / "indirect_response.model.json", pd_model())
    write(base / "indirect_response.events.json", pd_events())
    # A regimen replaces the scenario's dosing, so its event document carries no dose records; the
    # single observation is ignored by a metrics request.
    write(base / "regimen_scenario.events.json", {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": [{"subject": "subject-1", "time": 1.0, "order": None, "source_row": 0,
                     "kind": "observation", "value": 1.0}],
    })

    oral = ("fixtures/one_compartment_oral.model.json", "fixtures/one_compartment_oral.events.json")
    zero = (
        "fixtures/one_compartment_zero_order_elimination_multi_dose.model.json",
        "fixtures/one_compartment_zero_order_elimination_multi_dose.events.json",
    )
    step = (
        "validation/covariates_time_varying/fixtures/oracle_one_compartment_linear.model.json",
        "validation/covariates_time_varying/fixtures/oracle_series.events.json",
    )
    pd = (
        "validation/derived_metrics/fixtures/indirect_response.model.json",
        "validation/derived_metrics/fixtures/indirect_response.events.json",
    )

    standard = [
        metric("integral", "auc_0_24"),
        metric("maximum", "cmax"),
        metric("time_of_maximum", "tmax", tie="first"),
        metric("time_weighted_average", "twa_0_24"),
        metric("value_at_time", "c_at_6", time=6.0, event_side="after"),
        metric("first_crossing", "rise_through_2", threshold=2.0, direction="rising"),
        metric("first_crossing", "fall_through_2", threshold=2.0, direction="falling"),
        metric("duration_above", "time_above_2", threshold=2.0, boundary="strict"),
        metric("duration_below", "time_below_2", threshold=2.0, boundary="strict"),
        metric("first_crossing", "never_reaches_50", threshold=50.0, direction="either"),
    ]
    cases = [
        {
            "id": "oral_continuous",
            "title": "One-compartment oral, continuous trajectory",
            "model": oral[0],
            "events": oral[1],
            "trajectory": "oral",
            "request": request("DV", continuous(0.0, 24.0), standard),
            "tolerance": 1e-6,
        },
        {
            # Issue #237: the integral to infinity, cut at two window ends; the tail is the
            # kernel's generator, the oracle's a quadrature to infinity.
            "id": "oral_integral_to_infinity",
            "title": "One-compartment oral, integral to infinity (certified tail)",
            "model": oral[0],
            "events": oral[1],
            "trajectory": "oral",
            "request": {
                **request(
                    "DV",
                    continuous(0.0, 6.0),
                    [
                        metric("integral_to_infinity", "auc_0_inf"),
                        metric("integral", "auc_0_6"),
                    ],
                ),
                "schema_version": "mantra.derived-metric-request/v1alpha2",
            },
            "tolerance": 1e-6,
        },
        {
            "id": "oral_sampled",
            "title": "Same scenario, sparse sampling schedule",
            "model": oral[0],
            "events": oral[1],
            "trajectory": "oral",
            "request": request(
                "DV",
                {
                    "kind": "sampled_prediction",
                    "times": [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0],
                    "interpolation": "linear_trapezoid",
                    "event_side": "after",
                },
                [
                    metric("integral", "auc_sampled"),
                    metric("maximum", "cmax_sampled"),
                    metric("time_of_maximum", "tmax_sampled", tie="first"),
                    metric("first_crossing", "rise_through_2", threshold=2.0, direction="rising"),
                    metric("duration_above", "time_above_2", threshold=2.0, boundary="strict"),
                ],
            ),
            "tolerance": 1e-9,
        },
        {
            "id": "oral_scaled",
            "title": "Explicit scale factor 1000 (mg/L to ug/L)",
            "model": oral[0],
            "events": oral[1],
            "trajectory": "oral",
            "request": request(
                "DV",
                continuous(0.0, 24.0),
                [
                    metric("integral", "auc_ug_h_per_L"),
                    metric("maximum", "cmax_ug_per_L"),
                    metric("duration_above", "time_above_2000", threshold=2000.0, boundary="strict"),
                ],
                scale={"factor": 1000.0, "output_unit": "ug/L"},
            ),
            "tolerance": 1e-3,
        },
        {
            "id": "oral_individual",
            "title": "Explicit individual eta (ETA_CL = ln 2)",
            "model": oral[0],
            "events": oral[1],
            "trajectory": "oral",
            "request": request(
                "DV",
                continuous(0.0, 24.0),
                [metric("integral", "auc_0_24"), metric("maximum", "cmax"),
                 metric("time_of_maximum", "tmax", tie="first")],
                population={
                    "kind": "individual",
                    "source": {"kind": "explicit", "eta": [0.6931471805599453, 0.0, 0.0]},
                },
            ),
            "eta": [0.6931471805599453, 0.0, 0.0],
            "tolerance": 1e-6,
        },
        {
            "id": "zero_order_revival",
            "title": "Zero-order elimination: depletion, a second dose revives it",
            "model": zero[0],
            "events": zero[1],
            "trajectory": "zero_order",
            "request": request(
                "DV",
                continuous(0.0, 20.0),
                [
                    metric("integral", "auc_0_20"),
                    metric("maximum", "cmax"),
                    metric("time_of_maximum", "tmax_first", tie="first"),
                    metric("first_crossing", "fall_through_0_5", threshold=0.5, direction="falling"),
                    metric("first_crossing", "rise_through_0_5", threshold=0.5, direction="rising"),
                    metric("duration_above", "time_above_0_5", threshold=0.5, boundary="strict"),
                    metric("duration_below", "time_at_or_below_0", threshold=0.0, boundary="non_strict"),
                ],
            ),
            "tolerance": 1e-8,
        },
        {
            "id": "peak_at_dose_boundary",
            "title": "Adversarial: the maximum sits on a dose boundary",
            "model": zero[0],
            "events": zero[1],
            "trajectory": "zero_order",
            "request": request(
                "DV",
                continuous(4.0, 12.0),
                [
                    metric("maximum", "cmax_4_12"),
                    metric("time_of_maximum", "tmax_4_12", tie="first"),
                    metric("value_at_time", "c_just_before_dose", time=10.0, event_side="before"),
                    metric("value_at_time", "c_just_after_dose", time=10.0, event_side="after"),
                ],
            ),
            "tolerance": 1e-9,
        },
        {
            "id": "plateau",
            "title": "Adversarial: an exactly flat (depleted) window has no time of maximum",
            "model": zero[0],
            "events": zero[1],
            "trajectory": "zero_order",
            "request": request(
                "DV",
                continuous(5.0, 10.0, side="before"),
                [
                    metric("maximum", "cmax_depleted"),
                    metric("time_of_maximum", "tmax_depleted", tie="first"),
                    metric("duration_below", "time_at_or_below_0", threshold=0.0, boundary="non_strict"),
                    metric("duration_below", "time_strictly_below_0", threshold=0.0, boundary="strict"),
                ],
            ),
            "tolerance": 1e-9,
        },
        {
            "id": "step_covariate",
            "title": "Series covariate changes clearance inside the window",
            "model": step[0],
            "events": step[1],
            "trajectory": "step_covariate",
            "request": request(
                "DV",
                continuous(0.0, 24.0),
                [
                    metric("integral", "auc_0_24"),
                    metric("maximum", "cmax"),
                    metric("first_crossing", "fall_through_2", threshold=2.0, direction="falling"),
                    metric("value_at_time", "c_at_6_1_after", time=6.1, event_side="after"),
                    metric("duration_above", "time_above_1", threshold=1.0, boundary="strict"),
                ],
            ),
            "tolerance": 1e-7,
        },
        {
            "id": "pd_response",
            "title": "PD endpoint: response nadir and recovery (indirect response)",
            "model": pd[0],
            "events": pd[1],
            "trajectory": "indirect_response",
            "request": request(
                "RESP",
                continuous(0.0, 48.0),
                [
                    metric("minimum", "nadir"),
                    metric("time_of_minimum", "time_of_nadir", tie="first"),
                    metric("maximum", "baseline_max"),
                    metric("first_crossing", "fall_through_15", threshold=15.0, direction="falling"),
                    metric("first_crossing", "recover_through_15", threshold=15.0, direction="rising"),
                    metric("duration_below", "time_below_15", threshold=15.0, boundary="strict"),
                    metric("integral", "auc_response"),
                ],
            ),
            "tolerance": 1e-4,
        },
        {
            "id": "pd_concentration",
            "title": "Same model, PK endpoint selected instead (multi-endpoint)",
            "model": pd[0],
            "events": pd[1],
            "trajectory": "indirect_response",
            "request": request(
                "CONC",
                continuous(0.0, 48.0),
                [metric("integral", "auc_amount"), metric("maximum", "peak_amount"),
                 metric("first_crossing", "fall_through_10", threshold=10.0, direction="falling")],
            ),
            "tolerance": 1e-4,
        },
        *[
            {
                "id": f"{group}_{name}",
                "title": f"Stage 4 comparison: {title}, `{name}`",
                "method_group": group, "method": name,
                "model": pd[0], "events": pd[1], "trajectory": "indirect_response",
                "request": request(
                    endpoint, continuous(0.0, 48.0),
                    [metric("integral", "auc"), metric("time_weighted_average", "twa")],
                    numerics=numerics),
                "tolerance": 1e-5,
            }
            for group, title, endpoint in (
                ("pd_response_auc", "PD response AUC and TWA (`generic_ode`)", "RESP"),
                ("pd_concentration_auc", "PK endpoint AUC and TWA (`generic_ode`)", "CONC"),
            )
            for name, numerics in (("adaptive_probe", None), ("ode_output_integral", OUTPUT_INTEGRAL))
        ],
        *[
            {
                "id": f"pd_population_{name}",
                "title": f"Stage 4 comparison: 500 keyed draws of the PD response AUC, `{name}`",
                "layer": "method_comparison", "method_group": "pd_population_auc", "method": name,
                "model": pd[0], "events": pd[1], "trajectory": "indirect_response",
                "request": request(
                    "RESP",
                    continuous(0.0, 48.0),
                    [metric("integral", "auc_response"),
                     metric("time_weighted_average", "twa_response")],
                    population={"kind": "population", "draws": 500,
                                "quantiles": [0.05, 0.5, 0.95], "seed": 20260930},
                    numerics=numerics,
                ),
                "tolerance": 1e-5,
            }
            for name, numerics in (("adaptive_probe", None), ("ode_output_integral", OUTPUT_INTEGRAL))
        ],
        {
            "id": "oral_population",
            "title": "Population layer: per-draw metric distributions (2000 keyed draws)",
            "layer": "population",
            "model": oral[0],
            "events": oral[1],
            "trajectory": "oral",
            "request": request(
                "DV",
                continuous(0.0, 24.0),
                [
                    metric("integral", "auc_0_24"),
                    metric("maximum", "cmax"),
                    metric("time_of_maximum", "tmax", tie="first"),
                    metric("duration_above", "time_above_2", threshold=2.0, boundary="strict"),
                ],
                population={"kind": "population", "draws": 2000,
                            "quantiles": [0.05, 0.25, 0.5, 0.75, 0.95], "seed": 20260928},
            ),
            "tolerance": 4.5,
        },
        {
            "id": "oral_parameter_uncertainty",
            "title": "Parameter-uncertainty layer: 20 parameter draws x 100 variability draws",
            "layer": "parameter_uncertainty",
            "model": "validation/geometric_uncertainty/fixtures/positive_initial.model.json",
            "events": oral[1],
            "trajectory": "oral",
            "cli_args": ["--parameter-uncertainty-report",
                         "validation/simulation/reports/parameter_uncertainty_source.json"],
            "uncertainty_report": "validation/simulation/reports/parameter_uncertainty_source.json",
            "request": request(
                "DV",
                continuous(0.0, 24.0),
                [
                    metric("integral", "auc_0_24"),
                    metric("maximum", "cmax"),
                    metric("time_of_maximum", "tmax", tie="first"),
                    metric("duration_above", "time_above_2", threshold=2.0, boundary="strict"),
                ],
                population={"kind": "parameter_uncertainty", "variability_draws": 100,
                            "quantiles": [0.05, 0.25, 0.5, 0.75, 0.95], "seed": 20260929},
            ),
            "tolerance": 4.5,
        },
    ]
    bare = "validation/derived_metrics/fixtures/regimen_scenario.events.json"

    def dose(offset, amount, route="iv"):
        return {"kind": "dose", "offset": offset, "administration": route, "amount": amount}

    def steady(tau, endpoint, metrics, cycle, burn_in, side_end="before", numerics=None):
        traj = {"kind": "continuous_prediction", "window": {"start": 0.0, "end": tau},
                "event_side": "after", "end_event_side": side_end}
        r = request(endpoint, traj, metrics, numerics=numerics)
        r["regimen"] = {"cycle": cycle, "period": tau, "burn_in": burn_in}
        return r

    converge = lambda a, r, c, m: {"kind": "periodic_convergence", "absolute_tolerance": a,  # noqa: E731
                                   "relative_tolerance": r, "consecutive_cycles": c,
                                   "maximum_cycles": m}
    ss_metrics = lambda tau: [  # noqa: E731
        metric("integral", "auc_tau"),
        metric("maximum", "cmax_ss"),
        metric("minimum", "cmin_ss"),
        metric("time_of_maximum", "tmax_ss", tie="first"),
        metric("value_at_time", "trough", time=tau, event_side="before"),
    ]
    iv_model = "fixtures/one_compartment_iv_initial_state.model.json"
    cases += [
        {
            "id": "steady_state_iv_bolus",
            "title": "Steady state: repeated IV bolus, AUC_tau = dose / CL",
            "layer": "regimen", "regimen_kind": "iv",
            "model": iv_model, "events": bare, "trajectory": "regimen",
            "request": steady(12.0, "DV", ss_metrics(12.0), [dose(0.0, 100.0)],
                              converge(1e-10, 1e-10, 2, 400)),
            "tolerance": 1e-7,
        },
        {
            "id": "steady_state_oral_bid",
            "title": "Steady state: oral twice-daily dosing (a two-dose cycle, absorption depot)",
            "layer": "regimen", "regimen_kind": "oral",
            "model": oral[0], "events": bare, "trajectory": "regimen",
            "request": steady(24.0, "DV", ss_metrics(24.0) + [
                metric("duration_above", "time_above_2", threshold=2.0, boundary="strict")],
                [dose(0.0, 50.0, "extravascular"), dose(12.0, 50.0, "extravascular")],
                converge(1e-9, 1e-9, 2, 300)),
            "tolerance": 1e-6,
        },
        {
            "id": "steady_state_two_compartment",
            "title": "Steady state with a hidden peripheral compartment (endpoint = central amount)",
            "layer": "regimen", "regimen_kind": "two_comp",
            "model": "fixtures/two_compartment_matrix_exponential.model.json", "events": bare,
            "trajectory": "regimen",
            "request": steady(8.0, "DV", ss_metrics(8.0), [dose(0.0, 100.0)],
                              converge(1e-9, 1e-9, 2, 500)),
            "tolerance": 1e-6,
        },
        {
            "id": "steady_state_pd",
            "title": "Steady state of a PD endpoint: indirect-response nadir every cycle",
            "layer": "regimen", "regimen_kind": "pd",
            "model": pd[0], "events": bare, "trajectory": "regimen",
            "request": steady(24.0, "RESP", [
                metric("minimum", "nadir"),
                metric("time_of_minimum", "time_of_nadir", tie="first"),
                metric("integral", "auc_response"),
                metric("first_crossing", "fall_through_15", threshold=15.0, direction="falling"),
                metric("duration_below", "time_below_15", threshold=15.0, boundary="strict"),
            ], [dose(0.0, 100.0)], converge(1e-7, 1e-7, 2, 400)),
            "tolerance": 1e-4,
        },
        *[
            {
                "id": f"steady_state_pd_auc_{name}",
                "title": f"Stage 4 comparison: steady-state PD response AUC and TWA, `{name}`",
                "layer": "regimen", "regimen_kind": "pd",
                "method_group": "steady_state_pd_auc", "method": name,
                "model": pd[0], "events": bare, "trajectory": "regimen",
                "request": steady(24.0, "RESP", [
                    metric("integral", "auc"),
                    metric("time_weighted_average", "twa"),
                ], [dose(0.0, 100.0)], converge(1e-7, 1e-7, 2, 400), numerics=numerics),
                "tolerance": 1e-5,
            }
            for name, numerics in (("adaptive_probe", None), ("ode_output_integral", OUTPUT_INTEGRAL))
        ],
        {
            "id": "fixed_cycles_iv",
            "title": "Fixed cycles: a finite repeated-dose simulation, never called converged",
            "layer": "regimen", "regimen_kind": "iv",
            "model": iv_model, "events": bare, "trajectory": "regimen",
            "request": steady(6.0, "DV", ss_metrics(6.0), [dose(0.0, 100.0)],
                              {"kind": "fixed_cycles", "count": 5}),
            "tolerance": 1e-7,
        },
        {
            "id": "not_converged_iv",
            "title": "Non-convergence: the cycle cap is hit and every metric says so",
            "layer": "regimen", "regimen_kind": "iv", "expect_not_converged": True,
            "model": iv_model, "events": bare, "trajectory": "regimen",
            "request": steady(1.0, "DV", ss_metrics(1.0), [dose(0.0, 100.0)],
                              converge(1e-12, 1e-12, 2, 3)),
            "tolerance": 1e-7,
        },
    ]
    schedule = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]

    def observed(noise_draws, seed, censoring=None, interpolation="linear_trapezoid"):
        t = {"kind": "observed_outcome", "times": schedule, "interpolation": interpolation,
             "event_side": "after", "noise_draws": noise_draws, "seed": seed}
        if censoring:
            t["censoring"] = censoring
        return t

    observed_metrics = [metric("integral", "auc_obs"), metric("maximum", "cmax_obs"),
                        metric("time_of_maximum", "tmax_obs", tie="first"),
                        metric("time_weighted_average", "twa_obs")]
    cases += [
        {
            "id": "oral_observed",
            "title": "Observed outcome: sampling schedule with combined residual error (4000 noise draws)",
            "layer": "observed_outcome", "noise": "combined",
            "model": oral[0], "events": oral[1], "trajectory": "oral",
            "request": request("DV", observed(4000, 20260930), observed_metrics),
            "tolerance": 4.5,
        },
        {
            "id": "oral_observed_population",
            "title": "Observed outcome under population variability (200 latent draws x 20 noise draws)",
            "layer": "observed_outcome", "noise": "combined", "population_seed": 20260931,
            "model": oral[0], "events": oral[1], "trajectory": "oral",
            "request": request("DV", observed(20, 20260930), observed_metrics[:2],
                               population={"kind": "population", "draws": 200,
                                           "quantiles": [0.05, 0.5, 0.95], "seed": 20260931}),
            "tolerance": 4.5,
        },
    ]
    for policy in ("keep_value", "fail_realisation", "drop_flagged"):
        cases.append({
            "id": f"oral_observed_{policy}",
            "title": f"Observed outcome, LLOQ 0.06 with censoring policy `{policy}`",
            "layer": "observed_outcome", "noise": "combined", "policy": policy, "lloq": 0.06,
            "model": oral[0], "events": oral[1], "trajectory": "oral",
            "request": request("DV", observed(4000, 20260930,
                                              {"lloq": 0.06, "policy": policy}),
                               observed_metrics[:2] + observed_metrics[3:]),
            "tolerance": 4.5,
        })
    cases.append({
        "id": "oral_sampled_log_down",
        "title": "Sampled schedule, linear-up/log-down AUC against the trapezoid rule",
        "layer": "log_down",
        "model": oral[0], "events": oral[1], "trajectory": "oral",
        "request": request(
            "DV",
            {"kind": "sampled_prediction", "times": schedule,
             "interpolation": "linear_up_log_down", "event_side": "after"},
            [metric("integral", "auc_log_down"), metric("time_weighted_average", "twa_log_down"),
             metric("maximum", "cmax_sampled")]),
        "tolerance": 1e-9,
    })
    manifest = {"schema_version": "mantra.derived-metric-validation-cases/v1", "cases": []}
    for case in cases:
        request_path = f"validation/derived_metrics/fixtures/{case['id']}.derived-metric-request.json"
        write(root / request_path, case.pop("request"))
        case["request_path"] = request_path
        case["report_path"] = f"validation/derived_metrics/reports/{case['id']}.json"
        manifest["cases"].append(case)
    write(base / "cases.json", manifest)
    print(f"wrote {len(cases)} derived-metric validation cases")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
