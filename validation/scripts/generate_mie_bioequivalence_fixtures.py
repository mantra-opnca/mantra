#!/usr/bin/env python3
"""Fixtures of the MIE bioequivalence evidence (issue #237).

An independently authored analogue of the single-model scenario of Chen et al. (2024, CPT:PSP
13:1734), built from the settings their main text publishes (the supplementary code was not used
and is not reproduced). One compartment, first-order absorption and elimination, a 4 mg oral dose
in a two-treatment, two-period, two-sequence crossover:

* between-subject variability on CL, ka and V, between-occasion variability on F (one occasion
  per dosing period), proportional residual error;
* the analysis model carries treatment (``TRT``), period (``PER``) and sequence (``SEQ``)
  effects on both absorption parameters, ``ka`` and the relative bioavailability ``F``, each a
  log-scale coefficient, reference coding 0 for the reference formulation, the first period and
  the first sequence;
* a data-generating truth is the same package with ``LF_TRT = ln(GMR)`` and every other effect
  zero, at the low or the high variability of the paper.

The rate constants keep the paper's ratios (``k = CL / V = 0.0841 /h``, ``ka = 1.48 /h``) in litre
units (``CL = 4.036 L/h``, ``V = 48 L``).

The observed study is simulated here by NumPy, independently of MANTRA's simulator: each
subject's concentrations by the exact piecewise solution of the two-compartment (depot, central)
linear system, a fresh between-occasion effect per period, then the proportional error.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

DOSE = 4.0
WASHOUT = 168.0
RICH = [0.25, 0.5, 1.0, 2.0, 3.5, 5.0, 7.0, 9.0, 12.0, 24.0]
SPARSE = [0.25, 1.5, 3.35, 12.0, 24.0]
VERY_SPARSE = [0.25, 3.35, 24.0]
TYPICAL = {"CL": 4.036, "V": 48.0, "KA": 1.48}
VARIABILITY = {
    "low": {"ETA_CL": 0.04, "ETA_V": 0.01, "ETA_KA": 0.04, "KAPPA_F": 0.01},
    "high": {"ETA_CL": 0.25, "ETA_V": 0.25, "ETA_KA": 0.25, "KAPPA_F": 0.0225},
}
SIGMA_PROP = 0.1
EFFECTS = ["LF_TRT", "LF_PER", "LF_SEQ", "LKA_TRT", "LKA_PER", "LKA_SEQ"]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, indent=2) + "\n").encode())


def fixed(name):
    return {"op": "fixed", "id": name}


def covariate(name):
    return {"op": "covariate", "id": name}


def effect_sum(prefix, random_effect):
    terms = [
        {"op": "multiply", "args": [fixed(f"{prefix}_{role}"), covariate(role)]}
        for role in ("TRT", "PER", "SEQ")
    ]
    terms.append({"op": "random_effect", "id": random_effect})
    return {"op": "add", "args": terms}


def model(variability, effects):
    """The package: the analysis model at `effects` (log-scale coefficients by name)."""
    omega = VARIABILITY[variability]

    def parameter(id, value, unit, domain="positive", role="structural"):
        return {"id": id, "value": value, "unit": {"symbol": unit}, "domain": domain,
                "role": role}

    parameters = [
        parameter("CL", TYPICAL["CL"], "L/h"),
        parameter("V", TYPICAL["V"], "L"),
        parameter("KA", TYPICAL["KA"], "1/h"),
    ]
    parameters += [parameter(name, effects.get(name, 0.0), "1", domain="real")
                   for name in EFFECTS]
    parameters.append(parameter("SIGMA_PROP", SIGMA_PROP, "1", role="residual"))
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "mie-be-crossover",
            "parameters": parameters,
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL", "ETA_V", "ETA_KA"],
                 "covariance": [[omega["ETA_CL"], 0.0, 0.0], [0.0, omega["ETA_V"], 0.0],
                                [0.0, 0.0, omega["ETA_KA"]]]},
                {"id": "IOV", "effects": ["KAPPA_F"], "covariance": [[omega["KAPPA_F"]]],
                 "level": {"occasion": {"trigger": {"kind": "dose"},
                                        "sharing": {"mode": "independent"},
                                        "before_first_boundary": "own_occasion"}}},
            ],
            "covariates": [{"id": "TRT", "imputation": "step_forward"},
                           {"id": "PER", "imputation": "step_forward"}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    fixed("CL"), {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [
                    fixed("V"), {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}},
                {"id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [
                    fixed("KA"), {"op": "exp", "arg": effect_sum("LKA", "ETA_KA")}]}},
                {"id": "F_i", "unit": {"symbol": "1"},
                 "expression": {"op": "exp", "arg": effect_sum("LF", "KAPPA_F")}},
            ],
            "components": [{
                "kind": "one_compartment_linear", "id": "PK",
                "clearance": "CL_i", "volume": "V_i",
                "routes": {"extravascular": {
                    "absorption_rate": "Ka_i",
                    "dose_values": {"bioavailability": {"source": "individual", "id": "F_i"}}}},
            }],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                           "likelihood": {"kind": "proportional_normal",
                                          "sigma_prop": "SIGMA_PROP"}}],
        },
        "data_bindings": [],
        "capability_requirements": [],
    }


def declarations():
    return {
        "covariates": [{"id": "SEQ", "value": {"type": "numeric", "unit": "1", "lower": 0.0,
                                                "upper": 1.0},
                        "missingness": {"policy": "forbidden"}}],
        "series": [
            {"id": "TRT", "value": {"type": "numeric", "unit": "1", "lower": 0.0, "upper": 1.0},
             "missingness": {"policy": "forbidden"}},
            {"id": "PER", "value": {"type": "numeric", "unit": "1", "lower": 0.0, "upper": 1.0},
             "missingness": {"policy": "forbidden"}},
        ],
    }


def study_records(subjects_per_sequence, schedule, observations=None):
    """A balanced 2x2 crossover: sequence 0 is reference then test, sequence 1 test then
    reference. `observations[(subject, period, k)]` fills the observed values (0.0 otherwise)."""
    records = []
    row = 0

    def push(subject, time, order, rest):
        nonlocal row
        record = {"subject": subject, "time": time, "order": order, "source_row": row}
        record.update(rest)
        records.append(record)
        row += 1

    for sequence in (0, 1):
        for index in range(subjects_per_sequence):
            subject = f"seq{sequence}/{index:03d}"
            push(subject, 0.0, 0, {"kind": "covariate_value", "covariate": "SEQ",
                                   "value": float(sequence)})
            for period in (0, 1):
                start = period * WASHOUT
                trt = float(period if sequence == 0 else 1 - period)
                # Distinct orders at one time (canonical order): the period's covariates, then its
                # dose.
                push(subject, start, 1, {"kind": "series_event", "series": "TRT", "value": trt})
                push(subject, start, 2, {"kind": "series_event", "series": "PER",
                                         "value": float(period)})
                push(subject, start, 3, {"kind": "dose", "administration": "extravascular",
                                         "amount": DOSE})
                for k, time in enumerate(schedule):
                    value = 0.0 if observations is None else observations[(subject, period, k)]
                    push(subject, start + time, 0, {"kind": "observation", "value": value})
    return records


def events(records):
    document = {"schema_version": "mantra.events/v1alpha5",
                "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}}
    document.update(declarations())
    document["records"] = records
    return document


def scenario():
    """The counterfactual template: one virtual subject, one dose of the formulation the analysis
    sets, period and sequence at their reference levels."""
    records = [
        {"subject": "virtual", "time": 0.0, "order": 0, "source_row": 0,
         "kind": "covariate_value", "covariate": "SEQ", "value": 0.0},
        {"subject": "virtual", "time": 0.0, "order": 1, "source_row": 1,
         "kind": "series_event", "series": "TRT", "value": 0.0},
        {"subject": "virtual", "time": 0.0, "order": 2, "source_row": 2,
         "kind": "series_event", "series": "PER", "value": 0.0},
        {"subject": "virtual", "time": 0.0, "order": 3, "source_row": 3,
         "kind": "dose", "administration": "extravascular", "amount": DOSE},
    ]
    return events(records)


def simulate(subjects_per_sequence, schedule, variability, gmr, seed):
    """Observed values of one study by the exact solution, independent of MANTRA."""
    rng = np.random.default_rng(seed)
    omega = VARIABILITY[variability]
    observations = {}
    for sequence in (0, 1):
        for index in range(subjects_per_sequence):
            subject = f"seq{sequence}/{index:03d}"
            eta = {name: rng.normal(0.0, math.sqrt(omega[name]))
                   for name in ("ETA_CL", "ETA_V", "ETA_KA")}
            cl = TYPICAL["CL"] * math.exp(eta["ETA_CL"])
            v = TYPICAL["V"] * math.exp(eta["ETA_V"])
            ka = TYPICAL["KA"] * math.exp(eta["ETA_KA"])
            k = cl / v
            depot = central = now = 0.0
            for period in (0, 1):
                start = period * WASHOUT
                trt = period if sequence == 0 else 1 - period
                kappa = rng.normal(0.0, math.sqrt(omega["KAPPA_F"]))
                f = math.exp(math.log(gmr) * trt + kappa)
                # Move to the dose (ka has no effect in the truth, so one rate throughout).
                h = start - now
                central = central * math.exp(-k * h) + depot * ka / (ka - k) * (
                    math.exp(-k * h) - math.exp(-ka * h))
                depot *= math.exp(-ka * h)
                now = start
                depot += f * DOSE
                for j, time in enumerate(schedule):
                    h = start + time - now
                    central = central * math.exp(-k * h) + depot * ka / (ka - k) * (
                        math.exp(-k * h) - math.exp(-ka * h))
                    depot *= math.exp(-ka * h)
                    now = start + time
                    concentration = central / v
                    observations[(subject, period, j)] = concentration * (
                        1.0 + SIGMA_PROP * rng.normal())
    return observations


def held_request():
    """Holds the between-subject covariances at their declared zero: the paper's independent
    effects. An occasion-level plan takes one dense subject block, so independence is a held
    analysis request (issues #209, #325), never a model structure."""
    return {
        "schema_version": "mantra.held-parameter-request/v1alpha1",
        "held": [
            {"kind": "covariance_cell", "block": "IIV", "effects": list(pair)}
            for pair in (("ETA_CL", "ETA_V"), ("ETA_CL", "ETA_KA"), ("ETA_V", "ETA_KA"))
        ],
    }


def mie_request(target, iov_pairing=None, seed=237):
    """An MIE request over the crossover's roles: model Cmax over the first 24 h, AUC over the
    same window and the certified AUC to infinity, all primary; 90% interval, 0.80-1.25 limits."""

    def metric(id, kind):
        return {
            "primary": True,
            "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 24.0},
                           "event_side": "after", "end_event_side": "before"},
            "metric": {"id": id, "kind": kind},
        }

    request = {
        "schema_version": "mantra.mie-bioequivalence-request/v1alpha1",
        "design": {
            "kind": "two_by_two_crossover",
            "formulation": {"covariate": "TRT", "test": 1.0, "reference": 0.0},
            "period": {"covariate": "PER", "levels": [0.0, 1.0], "reference": 0.0},
            "sequence": {"covariate": "SEQ", "reference": 0.0, "levels": [
                {"value": 0.0, "order": ["reference", "test"]},
                {"value": 1.0, "order": ["test", "reference"]}]},
        },
        "effects": {"treatment": ["LF_TRT", "LKA_TRT"], "period": ["LF_PER", "LKA_PER"],
                    "sequence": ["LF_SEQ", "LKA_SEQ"], "absorption_parameters": ["F_i", "Ka_i"]},
        "endpoint": "DV",
        "metrics": [metric("cmax", "maximum"), metric("auc_0_24", "integral"),
                    metric("auc_0_inf", "integral_to_infinity")],
        "target": target,
        "interval": {"confidence_level": 0.9, "quantile_type": "type7"},
        "limits": {"lower": 0.8, "upper": 1.25, "boundary": "exclusive"},
        "combination": "all_primary",
        "monte_carlo": {"resolution": "required", "level": 0.95},
        "failures": {"max_failed_draw_fraction": 0.0},
        "numerics": {"absolute_tolerance": 1e-10, "relative_tolerance": 1e-9,
                     "maximum_refinements": 30},
        "seed": seed,
        "prespecification": {"declared": True, "statement":
                             "the analysis model, effects, metrics, limits and rule were fixed "
                             "before the simulated study was generated"},
    }
    if iov_pairing:
        request["iov_pairing"] = iov_pairing
    return request


def design_request(candidates, truths, replicates, arms, seed=2370):
    """A design request over this directory's fixtures (paths beside the request)."""
    return {
        "schema_version": "mantra.mie-bioequivalence-design-request/v1alpha1",
        "analysis": {
            "held": held_request(),
            "optimizer": "rtr",
            "max_iterations": 100,
            "mie": mie_request({"kind": "typical"}),
            "scenario": "scenario.events.json",
        },
        "arms": arms,
        "truths": truths,
        "design_template": "template_rich.events.json",
        "candidates": candidates,
        "replicates": replicates,
        "seed": seed,
        # The analysis plan is occasion-level: the fixed-effect information at zero latent
        # effects is the pre-fit operator defined for it.
        "identifiability": {"operator": "latent_zero_expected_fim", "virtual_subjects": 200,
                            "seed": 2371, "prune_null": True},
        "gates": {"nominal_type_one_error": 0.05, "type_one_error_region_level": 0.95,
                  "power_target": 0.8, "interval_level": 0.95,
                  "max_fit_failure_rate": 0.05, "max_uncertainty_failure_rate": 0.05},
        "selection": "minimum_total_subjects",
    }


def main(root, simulated_study=True):
    """Write every fixture. `simulated_study=False` leaves the one simulated study alone: it is the one
    fixture computed with the platform's libm (`math.exp`), so a run that does not read it (the
    calibration) must not rewrite it, or on another platform its tree reads dirty (issue #354)."""
    base = Path(root) / "validation/mie_bioequivalence/fixtures"
    write(base / "analysis.model.json", model("low", {}))
    write(base / "independent_iiv.held-request.json", held_request())
    for variability in VARIABILITY:
        for label, gmr in (("080", 0.8), ("090", 0.9), ("125", 1.25)):
            write(base / f"truth_{variability}_{label}.model.json",
                  model(variability, {"LF_TRT": math.log(gmr)}))
    write(base / "scenario.events.json", scenario())
    write(base / "design_smoke.request.json", design_request(
        candidates=[
            {"id": "n12_rich", "subjects_per_sequence": [6, 6], "schedule": RICH},
            {"id": "n24_sparse", "subjects_per_sequence": [12, 12], "schedule": SPARSE},
        ],
        truths=[
            {"id": "low_080", "model": "truth_low_080.model.json", "role": "null_lower",
             "true_gmr": 0.8},
            {"id": "low_090", "model": "truth_low_090.model.json", "role": "alternative",
             "true_gmr": 0.9},
        ],
        replicates=3,
        arms=[{"id": "geometric", "provider": {"kind": "geometric", "draws": 100}}],
    ))
    # One study of one candidate and truth: the R/CLI parity case of `design-mie-be`.
    parity = design_request(
        candidates=[{"id": "n12_rich", "subjects_per_sequence": [6, 6], "schedule": RICH}],
        truths=[{"id": "low_090", "model": "truth_low_090.model.json", "role": "alternative",
                 "true_gmr": 0.9}],
        replicates=1,
        arms=[{"id": "geometric", "provider": {"kind": "geometric", "draws": 50}}],
    )
    del parity["identifiability"]
    write(base / "design_parity.request.json", parity)
    write(base / "typical.mie-request.json", mie_request({"kind": "typical"}))
    for pairing in ("zero", "shared", "independent"):
        write(base / f"population_{pairing}.mie-request.json",
              mie_request({"kind": "population", "virtual_subjects": 50}, pairing))
    if simulated_study:
        observed = simulate(12, RICH, "low", 0.9, seed=20261120)
        write(base / "study_n24_rich.events.json", events(study_records(12, RICH, observed)))
    for label, schedule in (("rich", RICH), ("sparse", SPARSE), ("very_sparse", VERY_SPARSE)):
        write(base / f"template_{label}.events.json", events(study_records(1, schedule)))
    print(f"wrote MIE bioequivalence fixtures under {base}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
