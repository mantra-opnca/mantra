#!/usr/bin/env python3
"""Generate the simulate-and-fit worked examples for categorical covariate legality (issue #187,
Stage 3, issue #219) and for the marker/`has_covariate_occurred` leaf (issue #187, Stage 3's
marker item, issue #221), including the specific capability closed out by issue #187's remaining
item: `categorical_select`/`categorical_condition` (and `has_covariate_occurred`) reachable from a
`generic_ode` component's `derivatives`, not only a closed-form kernel.

Two worked stories, each with parameter recovery as the primary evidence and an independently
reduced naive model as the control (`validation/parameter_holding/README.md`'s "dropping a
structural term and never having declared it are the same operation" logic, already used by
`validation/covariates/README.md`):

1. `sex_*`: a 60-subject population whose true clearance is scaled by a declared **categorical**
   covariate SEX ("F"/"M") via `categorical_condition`:
   `CL_i = CL_pop * categorical_condition(SEX == "F", 1.0, SEX_MALE_FACTOR) * exp(eta_CL)`.
   Simulated once from a `one_compartment_linear` truth model, then fit four ways against the
   *same* simulated population: categorical-conditioned vs. naive-pooled, crossed with
   `one_compartment_linear` (the already-shipped Stage 3 capability, issue #219) vs. `generic_ode`
   (issue #187's remaining item — previously an explicit compile-time rejection, now a `select` +
   `categorical_covariate_equals` desugaring). The `generic_ode` pair recovering the same
   `SEX_MALE_FACTOR` and reaching effectively the same objective as the `one_compartment_linear`
   pair is the evidence that the new leaf is a correct, not merely compiling, extension.

2. `marker_*`: a 60-subject population whose true clearance rises by a *fitted* factor from the
   first declared occurrence of a marker series "ADA" (anti-drug antibody seroconversion) onward
   (`CL_i = CL_pop * (1 + ADA_CL_FACTOR * has_covariate_occurred("ADA")) * exp(eta_CL)`, truth
   `ADA_CL_FACTOR = 0.4`, i.e. +40%), roughly half the subjects seroconverting partway through ten
   once-daily bolus doses, half never. Fit two ways: marker-aware vs. naive (drops the
   `has_covariate_occurred` term and the `ADA_CL_FACTOR` mechanism entirely) — the marker-aware
   model should recover `ADA_CL_FACTOR` (a magnitude, not just an on/off switch) and converge
   cleanly, since the naive model has nowhere to put each seroconverting subject's mid-record
   clearance shift except into inflated residual noise.

3. `form_*`: issue #220's own remaining recovery gap -- a **series-backed** (time-varying)
   categorical covariate, "FORM" ("A"/"B"), read by `categorical_condition` exactly like Story 1's
   SEX, but now a subject can *switch* levels mid-record (roughly half do, at a per-subject day),
   the way an actual formulation change or a dosing-route switch gets logged. The population is
   simulated once, with the switch record's own declared time being exactly when the switch takes
   effect -- i.e. `SeriesImputation::StepForward` (LOCF), the shipped default and the ordinary
   real-world convention for a timestamped event log. It is then fit twice against the *same*
   population, changing only the fitted model's own declared `covariates: [{"id": "FORM",
   "imputation": ...}]`: once correctly declaring `step_forward`, and once declaring
   `step_backward` (NOCB) instead. Because every subject's very first declared FORM record is at
   t=0, `step_backward`'s own "a value governs from the *previous* record onward" convention makes
   the switch record govern from t=0 onward too -- silently collapsing every switcher's genuinely
   time-varying record into a *static* label for their whole record, discarding the within-subject
   switch dynamic entirely. Recovering `FORM_B_FACTOR` well under `step_forward` and poorly under
   `step_backward`, on the exact same data, is the fit-recovery evidence this leaf's declared
   imputation was previously missing (Story 1/2 above only exercise a *time-invariant* categorical
   covariate and a marker series, neither of which has an imputation choice to get wrong).
"""

import json
import math
import pathlib
import random
import subprocess
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
FIXTURES = ROOT / "validation" / "categorical_covariates" / "fixtures"
FIXTURES.mkdir(parents=True, exist_ok=True)

SEED = 20260924
SUBJECTS = 60

# ---------------------------------------------------------------------------------------------
# Story 1: categorical covariate (SEX) scaling clearance, one_compartment_linear vs. generic_ode.
# ---------------------------------------------------------------------------------------------

SEX_TIMES = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]
SEX_TRUTH = {"CL": 4.0, "V": 20.0, "SEX_MALE_FACTOR": 1.6, "SIGMA_ADD": 0.05, "SIGMA_PROP": 0.1}
SEX_INITIAL = {"CL": 3.4, "V": 17.5, "SEX_MALE_FACTOR": 1.2, "SIGMA_ADD": 0.045, "SIGMA_PROP": 0.09}
# `generic_ode`'s `{"compartment": {"id": "Central"}}` prediction is the compartment's raw *amount*
# state, never concentration -- "no implicit unit conversion (e.g. no automatic division by a
# volume)" (`PredictionSource::Compartment`'s own doc comment). Fitting that against the
# `one_compartment_linear` truth's *concentration*-scale observations above would be a
# ~V-times unit mismatch the residual-error model was never tuned for -- not a capability gap, a
# fixture bug an earlier draft of this script had. The `generic_ode` comparison below is instead
# fully self-consistent: its own truth is simulated *from* `generic_ode` too, predicting and
# observing raw amount throughout, so SIGMA_ADD is rescaled by the truth `V` to keep additive noise
# a sane fraction of the (now ~V-times larger) signal.
SEX_TRUTH_ODE = {**SEX_TRUTH, "SIGMA_ADD": SEX_TRUTH["SIGMA_ADD"] * SEX_TRUTH["V"]}
SEX_INITIAL_ODE = {**SEX_INITIAL, "SIGMA_ADD": SEX_INITIAL["SIGMA_ADD"] * SEX_TRUTH["V"]}
SEX_OMEGA_TRUTH = [[0.09]]
SEX_OMEGA_INITIAL = [[0.06]]

SEX_DECLARATION = {
    "id": "SEX",
    "value": {"type": "categorical", "levels": ["F", "M"]},
    "missingness": {"policy": "forbidden"},
}


def categorical_factor():
    """`categorical_condition` on SEX -- 1.0 for "F", `SEX_MALE_FACTOR` for "M". Used two
    structurally different ways depending on kernel (see `sex_package`'s own comment): a
    `one_compartment_linear` model folds it into `CL_i`'s own individual-parameter expression (the
    already-shipped Stage 3 path, resolved by substitution); a `generic_ode` model instead applies
    it directly inside `derivatives`, since `generic_ode`'s tape inlines every `Individual{id}`
    reference at compile time -- a `categorical_select`/`categorical_condition` surviving inside an
    individual parameter's own definition can never be tape-lowered (it has no evaluator support
    outside substitution), regardless of series-backed-ness, so it must appear directly in the
    derivative to exercise issue #187's remaining item's actual new capability
    (`categorical_covariate_equals` reached from a `generic_ode` derivative)."""
    return {
        "op": "categorical_condition",
        "covariate": "SEX",
        "equal_to": "F",
        "then": {"op": "constant", "value": 1.0},
        "otherwise": {"op": "fixed", "id": "SEX_MALE_FACTOR"},
    }


def clearance_expression(categorical, kernel):
    # For `generic_ode`, the categorical factor is applied at the derivative level instead (see
    # `categorical_factor`'s own comment) -- mathematically identical (CL_i enters the derivative
    # only as a single linear multiplier), so `CL_i` itself never carries the categorical term.
    factor = categorical_factor() if (categorical and kernel == "one_compartment_linear") else {"op": "constant", "value": 1.0}
    return {
        "op": "multiply",
        "args": [
            {"op": "fixed", "id": "CL"},
            factor,
            {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}},
        ],
    }


def sex_package(identifier, values, omega, categorical, kernel):
    parameters = [
        {"id": "CL", "value": values["CL"], "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
        {"id": "V", "value": values["V"], "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
        {"id": "SIGMA_ADD", "value": values["SIGMA_ADD"], "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
        {"id": "SIGMA_PROP", "value": values["SIGMA_PROP"], "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
    ]
    if categorical:
        parameters.insert(2, {"id": "SEX_MALE_FACTOR", "value": values["SEX_MALE_FACTOR"], "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"})
    individual_parameters = [
        {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": clearance_expression(categorical, kernel)},
        {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
    ]
    if kernel == "one_compartment_linear":
        components = [{"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}]
        prediction = "central_concentration"
    else:
        rate = {
            "op": "multiply",
            "args": [
                {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"}, "denominator": {"op": "individual", "id": "V_i"}},
                {"op": "state", "id": "Central"},
            ],
        }
        if categorical:
            rate = {"op": "multiply", "args": [rate, categorical_factor()]}
        components = [
            {
                "kind": "generic_ode",
                "id": "PK",
                "compartments": ["Central"],
                "derivatives": [{"op": "negate", "arg": rate}],
                "dosing": {"mode": "direct", "dose_compartment": "Central"},
            }
        ]
        prediction = {"compartment": {"id": "Central"}}
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": identifier,
            "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": omega}],
            "individual_parameters": individual_parameters,
            "components": components,
            "endpoints": [{"id": "DV", "component": "PK", "prediction": prediction, "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}],
        },
        "data_bindings": [],
        "capability_requirements": ["pk.one_compartment", "route.iv_bolus", "iiv.lognormal", "covariate.categorical"],
        "extensions": {} if categorical else {"validation_role": "categorical_covariates_naive_reduced_control"},
    }


def sex_events_template(sexes):
    records = []
    source_row = 0
    for index, sex in enumerate(sexes, start=1):
        subject = f"sex-{index:03d}"
        records.append({"subject": subject, "time": 0.0, "order": 0, "source_row": source_row, "kind": "dose", "administration": "iv", "amount": 100.0})
        source_row += 1
        for time in SEX_TIMES:
            records.append({"subject": subject, "time": time, "order": None, "source_row": source_row, "kind": "observation", "value": 1.0})
            source_row += 1
        records.append({"subject": subject, "time": 0.0, "order": None, "source_row": source_row, "kind": "covariate_value", "covariate": "SEX", "value": sex})
        source_row += 1
    return {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [SEX_DECLARATION],
        "records": records,
    }


# ---------------------------------------------------------------------------------------------
# Story 2: marker covariate (ADA seroconversion) raising clearance by a fitted factor.
# ---------------------------------------------------------------------------------------------

MARKER_DOSE_DAYS = 10
MARKER_SEROCONVERSION_DAY = 5  # ADA occurs between day 5's and day 6's dose for converters.
MARKER_TRUTH = {"CL": 4.0, "V": 20.0, "ADA_CL_FACTOR": 0.4, "SIGMA_ADD": 0.05, "SIGMA_PROP": 0.1}
MARKER_INITIAL = {"CL": 3.4, "V": 17.0, "ADA_CL_FACTOR": 0.15, "SIGMA_ADD": 0.045, "SIGMA_PROP": 0.09}
MARKER_OMEGA_TRUTH = [[0.05]]
MARKER_OMEGA_INITIAL = [[0.03]]

ADA_DECLARATION = {"id": "ADA", "value": {"type": "marker"}, "missingness": {"policy": "forbidden"}}


def marker_clearance_expression(aware):
    # ADA (anti-drug antibody) seroconversion realistically increases clearance via immune-complex
    # formation, at a modest, *fitted* magnitude -- never a fixed literal like "doubles" -- so the
    # comparison actually exercises parameter recovery (a wrong magnitude is wrong evidence, not
    # just a wrong on/off switch).
    if not aware:
        return {"op": "multiply", "args": [{"op": "fixed", "id": "CL"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}
    return {
        "op": "multiply",
        "args": [
            {"op": "fixed", "id": "CL"},
            {
                "op": "add",
                "args": [
                    {"op": "constant", "value": 1.0},
                    {"op": "multiply", "args": [{"op": "fixed", "id": "ADA_CL_FACTOR"}, {"op": "has_covariate_occurred", "id": "ADA"}]},
                ],
            },
            {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}},
        ],
    }


def marker_package(identifier, values, omega, aware):
    parameters = [
        {"id": "CL", "value": values["CL"], "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
        {"id": "V", "value": values["V"], "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
        {"id": "SIGMA_ADD", "value": values["SIGMA_ADD"], "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
        {"id": "SIGMA_PROP", "value": values["SIGMA_PROP"], "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
    ]
    if aware:
        parameters.insert(2, {"id": "ADA_CL_FACTOR", "value": values["ADA_CL_FACTOR"], "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"})
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": identifier,
            "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": omega}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": marker_clearance_expression(aware)},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}],
        },
        "data_bindings": [],
        "capability_requirements": ["pk.one_compartment", "route.iv_bolus", "iiv.lognormal", "covariate.marker"],
        "extensions": {} if aware else {"validation_role": "categorical_covariates_naive_reduced_control"},
    }


def marker_events_template(converts):
    records = []
    source_row = 0
    for index, converts_flag in enumerate(converts, start=1):
        subject = f"marker-{index:03d}"
        for day in range(MARKER_DOSE_DAYS):
            dose_time = 24.0 * day
            records.append({"subject": subject, "time": dose_time, "order": 0, "source_row": source_row, "kind": "dose", "administration": "iv", "amount": 100.0})
            source_row += 1
            records.append({"subject": subject, "time": dose_time + 1.0, "order": None, "source_row": source_row, "kind": "observation", "value": 1.0})
            source_row += 1
        if converts_flag:
            sero_time = 24.0 * MARKER_SEROCONVERSION_DAY - 12.0
            records.append({"subject": subject, "time": sero_time, "order": None, "source_row": source_row, "kind": "series_event", "series": "ADA"})
            source_row += 1
    return {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [ADA_DECLARATION],
        "records": records,
    }


# ---------------------------------------------------------------------------------------------
# Story 3: series-backed (time-varying) categorical covariate FORM, step_forward vs step_backward.
# ---------------------------------------------------------------------------------------------

FORM_SWITCH_DOSE_DAYS = 10
FORM_SWITCH_WINDOW = [3, 4, 5, 6, 7]  # mid-study candidate switch days, mirrors MARKER's own window
FORM_TRUTH = {"CL": 4.0, "V": 20.0, "FORM_B_FACTOR": 1.35, "SIGMA_ADD": 0.05, "SIGMA_PROP": 0.1}
FORM_INITIAL = {"CL": 3.4, "V": 17.0, "FORM_B_FACTOR": 1.1, "SIGMA_ADD": 0.045, "SIGMA_PROP": 0.09}
FORM_OMEGA_TRUTH = [[0.09]]
FORM_OMEGA_INITIAL = [[0.06]]

FORM_DECLARATION = {
    "id": "FORM",
    "value": {"type": "categorical", "levels": ["A", "B"]},
    "missingness": {"policy": "forbidden"},
}


def form_clearance_expression():
    """`CL_i = CL * categorical_condition(FORM == "A", 1.0, FORM_B_FACTOR) * exp(eta_CL)` -- the
    exact same shape as Story 1's `clearance_expression`, except FORM is declared as a **series**
    (issue #220) rather than a time-invariant covariate (issue #219), so which value is "current"
    at a given record depends on the model's own declared `SeriesImputation` -- this is the leaf
    Story 1 never exercises."""
    return {
        "op": "multiply",
        "args": [
            {"op": "fixed", "id": "CL"},
            {
                "op": "categorical_condition",
                "covariate": "FORM",
                "equal_to": "A",
                "then": {"op": "constant", "value": 1.0},
                "otherwise": {"op": "fixed", "id": "FORM_B_FACTOR"},
            },
            {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}},
        ],
    }


def form_covariate_imputation(imputation):
    """`ScientificModel.covariates`'s wire shape for a series-backed categorical id -- the bare
    strings `"step_forward"`/`"step_backward"` (unit variants; no `smooth` exists for a label, see
    `SeriesImputation`'s own doc comment). Declared explicitly on *both* fit variants below
    (including `step_forward`, which is also the shipped default and could be omitted) so this
    fixture is itself a concrete, checked-in wire-format example of each string, not just of the
    one override case a terser model would need to state."""
    return {"covariates": [{"id": "FORM", "imputation": imputation}]}


def form_package(identifier, values, omega, imputation):
    parameters = [
        {"id": "CL", "value": values["CL"], "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
        {"id": "V", "value": values["V"], "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
        {"id": "FORM_B_FACTOR", "value": values["FORM_B_FACTOR"], "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"},
        {"id": "SIGMA_ADD", "value": values["SIGMA_ADD"], "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
        {"id": "SIGMA_PROP", "value": values["SIGMA_PROP"], "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
    ]
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": identifier,
            "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": omega}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": form_clearance_expression()},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}],
            **form_covariate_imputation(imputation),
        },
        "data_bindings": [],
        "capability_requirements": ["pk.one_compartment", "route.iv_bolus", "iiv.lognormal", "covariate.categorical", "covariate.time_varying"],
        "extensions": {},
    }


def form_events_template(switches):
    """Every subject declares FORM="A" at t=0; a switcher additionally declares FORM="B" at a
    per-subject mid-study day (`sero_time`-style placement, between that day's dose and the next),
    mirroring `marker_events_template`'s own seroconversion-day construction."""
    records = []
    source_row = 0
    for index, switch_day in enumerate(switches, start=1):
        subject = f"form-{index:03d}"
        for day in range(FORM_SWITCH_DOSE_DAYS):
            dose_time = 24.0 * day
            records.append({"subject": subject, "time": dose_time, "order": 0, "source_row": source_row, "kind": "dose", "administration": "iv", "amount": 100.0})
            source_row += 1
            # Two samples per dose interval (near-Cmax and post-distribution) rather than
            # marker_events_template's single point -- CL/omega(ETA_CL) are otherwise only weakly
            # identified from a single fixed-offset sample per dose (an early draft of this fixture
            # left CL and omega essentially frozen at their initial values on both imputations).
            for offset in (1.0, 8.0):
                records.append({"subject": subject, "time": dose_time + offset, "order": None, "source_row": source_row, "kind": "observation", "value": 1.0})
                source_row += 1
        records.append({"subject": subject, "time": 0.0, "order": 1, "source_row": source_row, "kind": "series_event", "series": "FORM", "value": "A"})
        source_row += 1
        if switch_day is not None:
            switch_time = 24.0 * switch_day - 12.0
            records.append({"subject": subject, "time": switch_time, "order": None, "source_row": source_row, "kind": "series_event", "series": "FORM", "value": "B"})
            source_row += 1
    return {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [FORM_DECLARATION],
        "records": records,
    }


def simulate_and_fill(truth_model_path, template, template_events_path, simulation_path, population_path):
    template_events_path.write_bytes((json.dumps(template, indent=2) + "\n").encode())
    subprocess.run(
        [
            "cargo", "run", "-q", "--release", "-p", "mantra-cli", "--", "simulate",
            str(truth_model_path), str(template_events_path), "--replicates", "1",
            "--seed", str(SEED), "--with-variability", "--output", str(simulation_path),
        ],
        cwd=ROOT, check=True,
    )
    simulation = json.loads(simulation_path.read_text())
    observed = {(record["subject"], record["time"]): record["simulated_observation"] for record in simulation["records"]}
    records = template["records"]
    for record in records:
        if record["kind"] == "observation":
            record["value"] = max(1e-6, observed[(record["subject"], record["time"])])
    population_path.write_bytes((json.dumps({**template, "records": records}, indent=2) + "\n").encode())
    template_events_path.unlink()
    simulation_path.unlink()


def main():
    rng = random.Random(SEED)

    # --- Story 1: SEX, one_compartment_linear (issue #219) ---
    sexes = [rng.choice(["F", "M"]) for _ in range(SUBJECTS)]
    sex_truth = sex_package("catcov-sex-truth", SEX_TRUTH, SEX_OMEGA_TRUTH, categorical=True, kernel="one_compartment_linear")
    variants = {
        "initial_sex_categorical_ocl.model.json": sex_package("catcov-sex-cat-ocl", SEX_INITIAL, SEX_OMEGA_INITIAL, categorical=True, kernel="one_compartment_linear"),
        "initial_sex_naive_ocl.model.json": sex_package("catcov-sex-naive-ocl", SEX_INITIAL, SEX_OMEGA_INITIAL, categorical=False, kernel="one_compartment_linear"),
    }
    (FIXTURES / "truth_sex.model.json").write_bytes((json.dumps(sex_truth, indent=2) + "\n").encode())
    for name, value in variants.items():
        (FIXTURES / name).write_bytes((json.dumps(value, indent=2) + "\n").encode())
    simulate_and_fill(
        FIXTURES / "truth_sex.model.json",
        sex_events_template(sexes),
        FIXTURES / "template_sex.events.json",
        FIXTURES / "simulation_sex.json",
        FIXTURES / "population_sex.events.json",
    )

    # --- Story 1b: SEX, generic_ode (issue #187's remaining item) -- a separate, self-consistent
    # amount-scale truth/population, never the concentration-scale one above (see SEX_TRUTH_ODE's
    # own comment for why reusing it would be a unit mismatch, not a fair comparison).
    sex_truth_ode = sex_package("catcov-sex-truth-ode", SEX_TRUTH_ODE, SEX_OMEGA_TRUTH, categorical=True, kernel="generic_ode")
    ode_variants = {
        "initial_sex_categorical_generic_ode.model.json": sex_package("catcov-sex-cat-ode", SEX_INITIAL_ODE, SEX_OMEGA_INITIAL, categorical=True, kernel="generic_ode"),
        "initial_sex_naive_generic_ode.model.json": sex_package("catcov-sex-naive-ode", SEX_INITIAL_ODE, SEX_OMEGA_INITIAL, categorical=False, kernel="generic_ode"),
    }
    (FIXTURES / "truth_sex_generic_ode.model.json").write_bytes((json.dumps(sex_truth_ode, indent=2) + "\n").encode())
    for name, value in ode_variants.items():
        (FIXTURES / name).write_bytes((json.dumps(value, indent=2) + "\n").encode())
    simulate_and_fill(
        FIXTURES / "truth_sex_generic_ode.model.json",
        sex_events_template(sexes),
        FIXTURES / "template_sex_generic_ode.events.json",
        FIXTURES / "simulation_sex_generic_ode.json",
        FIXTURES / "population_sex_generic_ode.events.json",
    )

    # --- Story 2: ADA marker ---
    converts = [rng.random() < 0.5 for _ in range(SUBJECTS)]
    marker_truth = marker_package("catcov-marker-truth", MARKER_TRUTH, MARKER_OMEGA_TRUTH, aware=True)
    marker_variants = {
        "initial_marker_aware.model.json": marker_package("catcov-marker-aware", MARKER_INITIAL, MARKER_OMEGA_INITIAL, aware=True),
        "initial_marker_naive.model.json": marker_package("catcov-marker-naive", MARKER_INITIAL, MARKER_OMEGA_INITIAL, aware=False),
    }
    (FIXTURES / "truth_marker.model.json").write_bytes((json.dumps(marker_truth, indent=2) + "\n").encode())
    for name, value in marker_variants.items():
        (FIXTURES / name).write_bytes((json.dumps(value, indent=2) + "\n").encode())
    simulate_and_fill(
        FIXTURES / "truth_marker.model.json",
        marker_events_template(converts),
        FIXTURES / "template_marker.events.json",
        FIXTURES / "simulation_marker.json",
        FIXTURES / "population_marker.events.json",
    )

    # --- Story 3: series-backed categorical FORM, step_forward vs step_backward (issue #220) ---
    switches = [rng.choice(FORM_SWITCH_WINDOW) if rng.random() < 0.5 else None for _ in range(SUBJECTS)]
    form_truth = form_package("catcov-form-truth", FORM_TRUTH, FORM_OMEGA_TRUTH, imputation="step_forward")
    form_variants = {
        "initial_form_step_forward.model.json": form_package("catcov-form-fwd", FORM_INITIAL, FORM_OMEGA_INITIAL, imputation="step_forward"),
        "initial_form_step_backward.model.json": form_package("catcov-form-bwd", FORM_INITIAL, FORM_OMEGA_INITIAL, imputation="step_backward"),
    }
    (FIXTURES / "truth_form.model.json").write_bytes((json.dumps(form_truth, indent=2) + "\n").encode())
    for name, value in form_variants.items():
        (FIXTURES / name).write_bytes((json.dumps(value, indent=2) + "\n").encode())
    simulate_and_fill(
        FIXTURES / "truth_form.model.json",
        form_events_template(switches),
        FIXTURES / "template_form.events.json",
        FIXTURES / "simulation_form.json",
        FIXTURES / "population_form.events.json",
    )

    print(f"wrote {SUBJECTS}-subject sex fixture ({sum(1 for s in sexes if s == 'M')} male), "
          f"{SUBJECTS}-subject marker fixture ({sum(converts)} seroconverting), and "
          f"{SUBJECTS}-subject form fixture ({sum(1 for s in switches if s is not None)} switching)")


if __name__ == "__main__":
    main()
