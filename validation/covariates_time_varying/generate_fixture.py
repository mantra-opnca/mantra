#!/usr/bin/env python3
"""Generate the time-varying (series-backed) declared covariate worked example, issue #60 Stage 2.

Two independent pieces of evidence, both driven through the real `mantra` CLI (never a
hand-rolled evaluator):

1. **Oracle + cross-kernel check.** A single subject whose weight changes once, from `WT1` to
   `WT2`, at `t_break` strictly inside the observation window. The *same* `covariate("WT")` -
   scaled clearance model is expressed three ways -- `one_compartment_linear`, `mammillary_linear`
   (with a negligible-but-nonzero peripheral, since that kernel rejects zero peripherals/depots),
   and `generic_ode` -- and simulated deterministically (`mantra simulate`, eta=0, no CLI
   noise) against the identical event document. All three must reproduce the same hand-derived
   piecewise closed form (`value_at` below); a fourth "naive" run, whose event document declares
   `WT` as a time-invariant covariate holding only the baseline value, must instead reproduce the
   *wrong*, never-updated curve -- the same negative-control shape as
   `validation/covariate_series_breakpoint_spike/`, now exercised end-to-end through production
   code (compile -> bind -> simulate), not a hand-rolled example binary.

2. **Recovery.** A 60-subject population simulated from `truth.model.json` (`one_compartment_linear`,
   `CL_i = CL_pop * (WT/70)^theta_allo * exp(eta_CL)`), each subject's weight drawn once at
   baseline and again after a systematic ~12% shift at `t_break` (a real, not cosmetic, change).
   The *same* fit model (`initial_covariate.model.json`) is fit twice from the same perturbed
   start against the same simulated observations: once against an event document that correctly
   declares `WT` as a numeric event series (`population_series.events.json`), and once against an
   event document that only ever declares the baseline value as a time-invariant covariate
   (`population_naive.events.json`) -- exactly the common real-world mistake of "the weight
   column, read once at baseline" the AGENTS.md per-subject-value invariant calls out. The model
   file does not change between the two fits; only what the data declares does.
"""

import json
import math
import pathlib
import random
import subprocess
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
BASE = ROOT / "validation" / "covariates_time_varying"
FIXTURES = BASE / "fixtures"
REPORTS = BASE / "reports"
FIXTURES.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

SEED = 20260923
SUBJECTS = 60
TIMES = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]
REFERENCE_WEIGHT = 70.0
T_BREAK = 6.1  # strictly off the dense oracle grid (0.25 * i) and the coarse TIMES grid alike
DOSE = 100.0

TRUTH = {"CL": 4.0, "V": 20.0, "THETA_ALLO": 0.75, "SIGMA_ADD": 0.05, "SIGMA_PROP": 0.1}
# Perturbed starting point shared by both recovery fits, so any difference in the fitted result is
# attributable only to whether the covariate's time-variation is correctly declared -- never a
# different start.
INITIAL = {"CL": 3.4, "V": 17.5, "THETA_ALLO": 0.5, "SIGMA_ADD": 0.045, "SIGMA_PROP": 0.09}
OMEGA_TRUTH = [[0.09]]
OMEGA_INITIAL = [[0.06]]

WT_NUMERIC_TYPE = {"type": "numeric", "unit": "kg", "lower": 1.0, "upper": 400.0}


def covariate_expr():
    """`(WT/70)^theta_allo`, reading `WT` through the `covariate` leaf -- resolved as
    time-invariant or series-backed purely by what the event document declares (issue #60,
    Stages 1-2), never by anything in the model itself."""
    return {
        "op": "pow",
        "base": {
            "op": "divide",
            "numerator": {"op": "covariate", "id": "WT"},
            "denominator": {"op": "constant", "value": REFERENCE_WEIGHT},
        },
        "exponent": {"op": "fixed", "id": "THETA_ALLO"},
    }


def base_parameters(values, residual=True):
    params = [
        {"id": "CL", "value": values["CL"], "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
        {"id": "V", "value": values["V"], "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
        {"id": "THETA_ALLO", "value": values["THETA_ALLO"], "unit": {"symbol": "1"}, "domain": "real", "role": "structural"},
    ]
    if residual:
        params += [
            {"id": "SIGMA_ADD", "value": values["SIGMA_ADD"], "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
            {"id": "SIGMA_PROP", "value": values["SIGMA_PROP"], "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
        ]
    return params


def cl_i_expression():
    return {
        "op": "multiply",
        "args": [
            {"op": "fixed", "id": "CL"},
            covariate_expr(),
            {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}},
        ],
    }


def covariate_imputation_declaration(imputation):
    """`ScientificModel.covariates` (issue #60, Stage 2/3, corrected placement): *how* to
    interpolate a series-backed covariate between its declared occurrences is a modeling
    assumption, not a fact about what was measured -- so it is declared once per covariate id on
    the model itself, never on the event document's own series declaration (see
    `docs/model-ir.md`'s covariate section). `None` omits the declaration entirely, which is
    exactly the shipped `step_forward` default -- every model in this folder that doesn't need to
    override it (`truth.model.json`, `oracle_one_compartment_linear.model.json`, etc.) stays
    silent about `covariates`, the same zero-cost-when-unused precedent as every other optional
    `ScientificModel` field.

    `imputation` is `None`, the plain strings `"step_forward"`/`"step_backward"`, the plain
    string `"smooth"` (linear curve, the `SmoothCurve` default), or the pair `("smooth", curve)`
    for an explicit `"linear"`/`"log"` curve -- `SeriesImputation::Smooth`'s own wire shape is
    `{"smooth": {"curve": ...}}`, not a bare string, precisely because the curve toggle needs
    somewhere to live (`crates/mantra-model/src/lib.rs`'s `SeriesImputation`/`SmoothCurve` doc
    comments)."""
    if imputation is None:
        return {}
    if imputation == "smooth":
        wire = {"smooth": {"curve": "linear"}}
    elif isinstance(imputation, tuple) and imputation[0] == "smooth":
        wire = {"smooth": {"curve": imputation[1]}}
    else:
        wire = imputation
    return {"covariates": [{"id": "WT", "imputation": wire}]}


def one_compartment_package(identifier, values, omega, imputation=None):
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": identifier,
            "parameters": base_parameters(values),
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": omega}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": cl_i_expression()},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}],
            **covariate_imputation_declaration(imputation),
        },
        "data_bindings": [],
        "capability_requirements": ["pk.one_compartment", "route.iv_bolus", "iiv.lognormal", "covariate.time_varying"],
        "extensions": {},
    }


def mammillary_package(identifier, values, imputation=None):
    """Cross-kernel oracle check only: a negligible-but-nonzero peripheral (`mammillary_linear`
    rejects zero peripherals/depots), so the central compartment is numerically indistinguishable
    from the one-compartment case while exercising the genuinely different kernel code path."""
    params = base_parameters(values) + [
        {"id": "CL2", "value": 1e-9, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
        {"id": "V2", "value": 10.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
    ]
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": identifier,
            "parameters": params,
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": OMEGA_TRUTH}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": cl_i_expression()},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
                {"id": "CL2_i", "unit": {"symbol": "L/h"}, "expression": {"op": "fixed", "id": "CL2"}},
                {"id": "V2_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V2"}},
            ],
            "components": [{
                "kind": "mammillary_linear", "id": "PK",
                "dosing": {"mode": "direct", "route": "iv_bolus"},
                "central_clearance": "CL_i", "central_volume": "V_i",
                "peripherals": [{"clearance": "CL2_i", "volume": "V2_i"}],
            }],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}],
            **covariate_imputation_declaration(imputation),
        },
        "data_bindings": [],
        "capability_requirements": ["pk.mammillary", "route.iv_bolus", "iiv.lognormal", "covariate.time_varying"],
        "extensions": {"validation_role": "covariates_time_varying_cross_kernel_oracle"},
    }


def generic_ode_package(identifier, values, imputation=None, omega=None):
    """Cross-kernel oracle check only: `dCentral/dt = -(CL_i/V_i) * Central`, the same right-hand
    side `one_compartment_package` solves in closed form. Prediction is the raw compartment
    amount (`generic_ode` applies no implicit unit conversion) -- divided by `V` in Python when
    comparing to the concentration oracle, since `V` carries no random effect here.

    `omega` defaults to `OMEGA_TRUTH` (every pre-issue-#215 call site's implicit choice, a
    single-subject oracle check that never fits); issue #215's `DampedNewton`-recovery check is
    the first caller to pass a perturbed starting `OMEGA_INITIAL` instead."""
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": identifier,
            "parameters": base_parameters(values),
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": omega if omega is not None else OMEGA_TRUTH}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": cl_i_expression()},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
            ],
            "components": [{
                "kind": "generic_ode", "id": "PK",
                "compartments": ["Central"],
                "derivatives": [{
                    "op": "negate",
                    "arg": {
                        "op": "multiply",
                        "args": [
                            {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"}, "denominator": {"op": "individual", "id": "V_i"}},
                            {"op": "state", "id": "Central"},
                        ],
                    },
                }],
                "dosing": {"mode": "direct", "dose_compartment": "Central"},
            }],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "Central"}}, "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}],
            **covariate_imputation_declaration(imputation),
        },
        "data_bindings": [],
        "capability_requirements": ["pk.generic_ode", "route.iv_bolus", "iiv.lognormal", "covariate.time_varying"],
        "extensions": {"validation_role": "covariates_time_varying_cross_kernel_oracle"},
    }


def naive_events_declarations():
    return {"covariates": [{"id": "WT", "value": WT_NUMERIC_TYPE, "missingness": {"policy": "forbidden"}}]}


def series_events_declarations():
    """A declared numeric series carries no imputation of its own (issue #60, Stage 2/3, corrected
    placement) -- only the model declares that (`covariate_imputation_declaration` above). The
    identical event document below is reused unchanged across every imputation method a model
    might declare for the same covariate id."""
    return {"series": [{"id": "WT", "value": WT_NUMERIC_TYPE, "missingness": {"policy": "forbidden"}}]}


def oracle_subject_records(wt1, wt2, times, naive):
    records = []
    row = 0
    records.append({"subject": "oracle-1", "time": 0.0, "order": 0, "source_row": row, "kind": "dose", "administration": "iv", "amount": DOSE})
    row += 1
    for t in times:
        records.append({"subject": "oracle-1", "time": t, "order": None, "source_row": row, "kind": "observation", "value": 1.0})
        row += 1
    if naive:
        records.append({"subject": "oracle-1", "time": 0.0, "order": None, "source_row": row, "kind": "covariate_value", "covariate": "WT", "value": wt1})
        row += 1
    else:
        # A series event needs explicit `order` when it shares a timestamp with a dose (dose is
        # `order: 0`), unlike a covariate value, which carries no "in force" semantics.
        records.append({"subject": "oracle-1", "time": 0.0, "order": 1, "source_row": row, "kind": "series_event", "series": "WT", "value": wt1})
        row += 1
        records.append({"subject": "oracle-1", "time": T_BREAK, "order": None, "source_row": row, "kind": "series_event", "series": "WT", "value": wt2})
        row += 1
    declarations = naive_events_declarations() if naive else series_events_declarations()
    return {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        **declarations,
        "records": records,
    }


def value_at(t, cl_pop, v, theta, wt1, wt2, t_break):
    """Hand closed-form oracle: piecewise IV-bolus decay, clearance recomputed at `t_break`."""
    def cl_of(wt):
        return cl_pop * (wt / REFERENCE_WEIGHT) ** theta

    if t <= t_break:
        return (DOSE / v) * math.exp(-(cl_of(wt1) / v) * t)
    y_break = (DOSE / v) * math.exp(-(cl_of(wt1) / v) * t_break)
    return y_break * math.exp(-(cl_of(wt2) / v) * (t - t_break))


def run_cli(*args):
    subprocess.run(["cargo", "run", "-q", "--release", "-p", "mantra-cli", "--", *args], cwd=ROOT, check=True)


def run_cli_allow_failure(*args):
    return subprocess.run(
        ["cargo", "run", "-q", "--release", "-p", "mantra-cli", "--", *args],
        cwd=ROOT, capture_output=True, text=True,
    )


def build_oracle_evidence():
    wt1, wt2 = REFERENCE_WEIGHT, REFERENCE_WEIGHT * math.exp(0.12)
    dense_times = [round(0.25 * i, 4) for i in range(1, 97)]  # 0.25 .. 24.0

    kernels = {
        "one_compartment_linear": one_compartment_package("oracle-ocl", TRUTH, OMEGA_TRUTH),
        "mammillary_linear": mammillary_package("oracle-mam", TRUTH),
        "generic_ode": generic_ode_package("oracle-ode", TRUTH),
    }
    for name, package in kernels.items():
        (FIXTURES / f"oracle_{name}.model.json").write_bytes((json.dumps(package, indent=2) + "\n").encode())

    series_events = oracle_subject_records(wt1, wt2, dense_times, naive=False)
    naive_events = oracle_subject_records(wt1, wt2, dense_times, naive=True)
    (FIXTURES / "oracle_series.events.json").write_bytes((json.dumps(series_events, indent=2) + "\n").encode())
    (FIXTURES / "oracle_naive.events.json").write_bytes((json.dumps(naive_events, indent=2) + "\n").encode())

    predictions = {}
    for name in kernels:
        out = REPORTS / f"_oracle_{name}_series.json"
        run_cli("simulate", str(FIXTURES / f"oracle_{name}.model.json"), str(FIXTURES / "oracle_series.events.json"), "--output", str(out))
        predictions[name] = json.loads(out.read_text())
        out.unlink()
    naive_out = REPORTS / "_oracle_ocl_naive.json"
    run_cli("simulate", str(FIXTURES / "oracle_one_compartment_linear.model.json"), str(FIXTURES / "oracle_naive.events.json"), "--output", str(naive_out))
    naive_predictions = json.loads(naive_out.read_text())
    naive_out.unlink()

    def series(rows, divide_by_v=False):
        out = []
        for row in sorted(rows, key=lambda r: r["time"]):
            value = row["prediction"] / TRUTH["V"] if divide_by_v else row["prediction"]
            out.append({"time": row["time"], "value": value})
        return out

    oracle_curve = [{"time": t, "value": value_at(t, TRUTH["CL"], TRUTH["V"], TRUTH["THETA_ALLO"], wt1, wt2, T_BREAK)} for t in dense_times]

    cases = {}
    max_rel_error = {}
    for name, rows in predictions.items():
        divide = name == "generic_ode"
        curve = series(rows, divide_by_v=divide)
        errs = [
            abs(c["value"] - o["value"]) / max(abs(o["value"]), 1e-12)
            for c, o in zip(curve, oracle_curve)
        ]
        cases[name] = curve
        max_rel_error[name] = max(errs)

    naive_curve = series(naive_predictions)

    report = {
        "wt1": wt1, "wt2": wt2, "t_break": T_BREAK, "v": TRUTH["V"], "dose": DOSE,
        "oracle_curve": oracle_curve,
        "kernel_curves": cases,
        "naive_curve": naive_curve,
        "max_relative_error": max_rel_error,
        "naive_min_relative_error_vs_oracle": min(
            abs(n["value"] - o["value"]) / max(abs(o["value"]), 1e-12)
            for n, o in zip(naive_curve, oracle_curve)
        ),
    }
    (REPORTS / "oracle_check.json").write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print("oracle/cross-kernel max relative error vs. closed form:", max_rel_error)
    return wt1, wt2


def population_events_template(weights, naive):
    records = []
    row = 0
    for index, (wt1, wt2) in enumerate(weights, start=1):
        subject = f"tv-{index:03d}"
        records.append({"subject": subject, "time": 0.0, "order": 0, "source_row": row, "kind": "dose", "administration": "iv", "amount": DOSE})
        row += 1
        for t in TIMES:
            records.append({"subject": subject, "time": t, "order": None, "source_row": row, "kind": "observation", "value": 1.0})
            row += 1
        if naive:
            records.append({"subject": subject, "time": 0.0, "order": None, "source_row": row, "kind": "covariate_value", "covariate": "WT", "value": round(wt1, 3)})
            row += 1
        else:
            records.append({"subject": subject, "time": 0.0, "order": 1, "source_row": row, "kind": "series_event", "series": "WT", "value": round(wt1, 3)})
            row += 1
            records.append({"subject": subject, "time": T_BREAK, "order": None, "source_row": row, "kind": "series_event", "series": "WT", "value": round(wt2, 3)})
            row += 1
    declarations = naive_events_declarations() if naive else series_events_declarations()
    return {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        **declarations,
        "records": records,
    }


def build_recovery_evidence():
    rng = random.Random(SEED)
    weights = []
    for _ in range(SUBJECTS):
        wt1 = REFERENCE_WEIGHT * math.exp(rng.gauss(0.0, 0.28))
        wt2 = wt1 * math.exp(rng.gauss(0.12, 0.05))
        weights.append((wt1, wt2))

    truth = one_compartment_package("tv-truth", TRUTH, OMEGA_TRUTH)
    initial_covariate = one_compartment_package("tv-initial-covariate", INITIAL, OMEGA_INITIAL)
    (FIXTURES / "truth.model.json").write_bytes((json.dumps(truth, indent=2) + "\n").encode())
    (FIXTURES / "initial_covariate.model.json").write_bytes((json.dumps(initial_covariate, indent=2) + "\n").encode())

    series_template = population_events_template(weights, naive=False)
    template_path = FIXTURES / "_template.events.json"
    simulation_path = REPORTS / "_simulation.json"
    template_path.write_bytes((json.dumps(series_template, indent=2) + "\n").encode())
    run_cli(
        "simulate", str(FIXTURES / "truth.model.json"), str(template_path),
        "--replicates", "1", "--seed", str(SEED), "--with-variability", "--output", str(simulation_path),
    )
    simulation = json.loads(simulation_path.read_text())
    observed = {(record["subject"], record["time"]): record["simulated_observation"] for record in simulation["records"]}

    def fill_observations(template):
        records = [dict(r) for r in template["records"]]
        for record in records:
            if record["kind"] == "observation":
                record["value"] = max(1e-6, observed[(record["subject"], record["time"])])
        return {**template, "records": records}

    series_events = fill_observations(series_template)
    naive_template = population_events_template(weights, naive=True)
    naive_events = fill_observations(naive_template)
    (FIXTURES / "population_series.events.json").write_bytes((json.dumps(series_events, indent=2) + "\n").encode())
    (FIXTURES / "population_naive.events.json").write_bytes((json.dumps(naive_events, indent=2) + "\n").encode())
    template_path.unlink()
    simulation_path.unlink()

    run_cli(
        "fit", str(FIXTURES / "initial_covariate.model.json"), str(FIXTURES / "population_series.events.json"),
        "--max-iterations", "200", "--uncertainty-draws", "200",
        "--output", str(REPORTS / "fit_series_aware.json"),
    )
    run_cli(
        "fit", str(FIXTURES / "initial_covariate.model.json"), str(FIXTURES / "population_naive.events.json"),
        "--max-iterations", "200", "--no-uncertainty",
        "--output", str(REPORTS / "fit_naive_baseline.json"),
    )
    print(f"wrote {SUBJECTS}-subject recovery fixture (mean WT1 {sum(w[0] for w in weights) / len(weights):.1f} kg, "
          f"mean WT2 {sum(w[1] for w in weights) / len(weights):.1f} kg)")


# ---------------------------------------------------------------------------------------------
# Stage 3: declared imputation (`step_backward`/`smooth`). Corrected placement: the *model*
# declares `imputation` (`covariate_imputation_declaration` above), never the event document --
# the same event document below is reused unmodified across every model that declares a different
# method for the same covariate id, since the data itself hasn't changed, only how a model reads
# between its declared occurrences.
# ---------------------------------------------------------------------------------------------
# `T1`/`T2` below are strictly off the dense oracle grid (`0.25 * i`) and each other, the same
# deliberate-offset precedent `T_BREAK` above sets, to avoid an ambiguous-ordering collision
# between a declared occurrence and an observation.
T1 = 2.1
T2 = T_BREAK  # 6.1h: reuse Stage 2's own break time as the series' *second* declared point
T3 = 16.3


def value_at_step_backward(t, cl_pop, v, theta, wt1, wt2, wt3, t1, t2):
    """Hand closed-form oracle for `step_backward` (NOCB) with three declared points (`t1 < t2`,
    `t1 > 0`): `wt1` governs `[0, t1)` (the leading gap `step_forward` cannot resolve at all --
    NOCB's whole point), `wt2` governs `[t1, t2)` (the *next* value, not the previous one -- the
    opposite of `step_forward`'s own choice on the same interior gap), and `wt3` governs
    `[t2, inf)` (flat continuation, same as `step_forward`'s own tail behavior)."""
    def cl_of(wt):
        return cl_pop * (wt / REFERENCE_WEIGHT) ** theta

    y1 = (DOSE / v) * math.exp(-(cl_of(wt1) / v) * min(t, t1))
    if t <= t1:
        return y1
    y2 = y1 * math.exp(-(cl_of(wt2) / v) * (min(t, t2) - t1))
    if t <= t2:
        return y2
    return y2 * math.exp(-(cl_of(wt3) / v) * (t - t2))


def value_at_smooth(t, cl_pop, v, theta, wt1, wt2, t_break):
    """Exact hand closed-form oracle for `smooth` (piecewise-linear) imputation between the same
    two declared points Stage 2's own `value_at` uses: `WT(s) = wt1 + (wt2-wt1)*s/t_break` for
    `s` in `[0, t_break]`, flat `wt2` after. `k(s) = (CL/V)*(WT(s)/70)^theta` is then a power of a
    *linear* function of `s`, whose integral has the closed form
    `(a+bs)^(theta+1) / (b*(theta+1))` -- an exact oracle, not a numerically-integrated one, the
    same standard this validation folder's other closed forms hold to."""
    a, b = wt1, (wt2 - wt1) / t_break

    def integral_k(upto):
        if upto <= 0.0:
            return 0.0
        if upto >= t_break:
            at_break = ((a + b * t_break) ** (theta + 1) - a ** (theta + 1)) / (b * (theta + 1))
            tail = (wt2 / REFERENCE_WEIGHT) ** theta * (upto - t_break)
            return (cl_pop / (v * REFERENCE_WEIGHT ** theta)) * at_break + (cl_pop / v) * tail
        return (cl_pop / (v * REFERENCE_WEIGHT ** theta)) * (
            (a + b * upto) ** (theta + 1) - a ** (theta + 1)
        ) / (b * (theta + 1))

    return (DOSE / v) * math.exp(-integral_k(t))


def value_at_smooth_log(t, cl_pop, v, theta, wt1, wt2, t_break):
    """Exact hand closed-form oracle for `smooth`'s `log` curve (issue #60, Stage 3 curve
    toggle): `WT(s) = wt1 * (wt2/wt1)^(s/t_break)` for `s` in `[0, t_break]`, flat `wt2` after --
    geometric, not arithmetic, interpolation between the same two declared points
    `value_at_smooth` uses for `linear`. Because `WT(s)` is itself already an exponential of `s`,
    `k(s) = (CL/V)*(WT(s)/70)^theta` is a *pure* exponential of `s` too (`(wt1/70)^theta *
    exp(theta*c*s)` with `c = ln(wt2/wt1)/t_break`), whose integral is the ordinary
    `(exp(rate*s) - 1)/rate` closed form -- no power-of-a-linear-function special case the
    `linear` curve's oracle above needs."""
    c = math.log(wt2 / wt1) / t_break

    def integral_k(upto):
        if upto <= 0.0:
            return 0.0
        capped = min(upto, t_break)
        rate = theta * c
        base = (cl_pop / v) * (wt1 / REFERENCE_WEIGHT) ** theta
        at_break = base * capped if abs(rate) < 1e-12 else base * (math.exp(rate * capped) - 1.0) / rate
        if upto <= t_break:
            return at_break
        tail = (cl_pop / v) * (wt2 / REFERENCE_WEIGHT) ** theta * (upto - t_break)
        return at_break + tail

    return (DOSE / v) * math.exp(-integral_k(t))


def plain_series_events(records):
    """The event document for every Stage 3 scenario: a plain numeric series declaration (no
    imputation -- that's the model's job now) plus `records`."""
    return {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        **series_events_declarations(),
        "records": records,
    }


def step_backward_oracle_records(wt1, wt2, wt3, times):
    records = [{"subject": "oracle-1", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose", "administration": "iv", "amount": DOSE}]
    row = 1
    for t in times:
        records.append({"subject": "oracle-1", "time": t, "order": None, "source_row": row, "kind": "observation", "value": 1.0})
        row += 1
    for t, wt in [(T1, wt1), (T2, wt2), (T3, wt3)]:
        records.append({"subject": "oracle-1", "time": t, "order": None, "source_row": row, "kind": "series_event", "series": "WT", "value": wt})
        row += 1
    return records


def leading_gap_records(wt, t_declared, query_time):
    """A single early observation strictly before the series' only declared occurrence -- the
    case `step_forward` cannot resolve (nothing to carry forward from yet) and `step_backward`
    resolves by filling the leading gap with the first (here, only) known value."""
    return [
        {"subject": "oracle-1", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose", "administration": "iv", "amount": DOSE},
        {"subject": "oracle-1", "time": query_time, "order": None, "source_row": 1, "kind": "observation", "value": 1.0},
        {"subject": "oracle-1", "time": t_declared, "order": None, "source_row": 2, "kind": "series_event", "series": "WT", "value": wt},
    ]


def build_stage3_oracle_evidence():
    dense_times = [round(0.25 * i, 4) for i in range(1, 97)]  # 0.25 .. 24.0
    wt1, wt2, wt3 = 55.0, REFERENCE_WEIGHT, REFERENCE_WEIGHT * math.exp(0.12)
    theta = TRUTH["THETA_ALLO"]

    # --- step_backward: one dedicated model (imputation declared once), reused below for BOTH
    # the three-point interior-gap scenario and the leading-gap scenario -- the same model reads
    # `covariate("WT")` with `step_backward` semantics regardless of which dataset it's bound
    # against.
    step_backward_model = one_compartment_package(
        "oracle-step-backward", TRUTH, OMEGA_TRUTH, imputation="step_backward"
    )
    (FIXTURES / "oracle_step_backward.model.json").write_bytes((json.dumps(step_backward_model, indent=2) + "\n").encode())

    sb_events = plain_series_events(step_backward_oracle_records(wt1, wt2, wt3, dense_times))
    (FIXTURES / "oracle_step_backward.events.json").write_bytes((json.dumps(sb_events, indent=2) + "\n").encode())
    out = REPORTS / "_oracle_step_backward.json"
    run_cli(
        "simulate", str(FIXTURES / "oracle_step_backward.model.json"),
        str(FIXTURES / "oracle_step_backward.events.json"), "--output", str(out),
    )
    sb_predictions = json.loads(out.read_text())
    out.unlink()
    sb_curve = [{"time": r["time"], "value": r["prediction"]} for r in sorted(sb_predictions, key=lambda r: r["time"])]
    sb_oracle = [{"time": t, "value": value_at_step_backward(t, TRUTH["CL"], TRUTH["V"], theta, wt1, wt2, wt3, T1, T2)} for t in dense_times]
    sb_max_rel_error = max(
        abs(c["value"] - o["value"]) / max(abs(o["value"]), 1e-12) for c, o in zip(sb_curve, sb_oracle)
    )

    # Leading-gap demonstration: the SAME event document run against two different models --
    # `oracle_one_compartment_linear.model.json` (default, `step_forward`) must fail outright;
    # `oracle_step_backward.model.json` (declared above) must succeed and match the trivial
    # single-value oracle exactly. The event document itself carries no imputation choice, so this
    # is entirely a property of which model it's bound to.
    leading_wt = 62.0
    leading_events = plain_series_events(leading_gap_records(leading_wt, T1, 1.0))
    (FIXTURES / "oracle_leading_gap.events.json").write_bytes((json.dumps(leading_events, indent=2) + "\n").encode())
    fwd_result = run_cli_allow_failure(
        "simulate", str(FIXTURES / "oracle_one_compartment_linear.model.json"),
        str(FIXTURES / "oracle_leading_gap.events.json"),
    )
    bwd_out = REPORTS / "_oracle_leading_gap.json"
    run_cli(
        "simulate", str(FIXTURES / "oracle_step_backward.model.json"),
        str(FIXTURES / "oracle_leading_gap.events.json"), "--output", str(bwd_out),
    )
    bwd_prediction = json.loads(bwd_out.read_text())[0]["prediction"]
    bwd_out.unlink()
    bwd_expected = value_at_step_backward(1.0, TRUTH["CL"], TRUTH["V"], theta, leading_wt, leading_wt, leading_wt, T1, T1)
    leading_gap = {
        "declared_at": T1,
        "query_time": 1.0,
        "step_forward_failed": fwd_result.returncode != 0,
        "step_forward_stderr_excerpt": fwd_result.stderr.strip().splitlines()[-1] if fwd_result.stderr.strip() else "",
        "step_backward_prediction": bwd_prediction,
        "step_backward_expected": bwd_expected,
        "step_backward_relative_error": abs(bwd_prediction - bwd_expected) / abs(bwd_expected),
    }

    # --- smooth: exact power-linear closed form, one_compartment_linear (approximation, resampled
    # at every event time) vs generic_ode (continuous). Reuses Stage 2's own `oracle_series.events.json`
    # verbatim -- unmodified -- since the two declared points (WT at t=0, t=T_BREAK) are identical
    # and imputation is no longer an events-side property to vary.
    smooth_ocl_model = one_compartment_package("oracle-smooth-ocl", TRUTH, OMEGA_TRUTH, imputation="smooth")
    smooth_ode_model = generic_ode_package("oracle-smooth-ode", TRUTH, imputation="smooth")
    (FIXTURES / "oracle_smooth_one_compartment_linear.model.json").write_bytes((json.dumps(smooth_ocl_model, indent=2) + "\n").encode())
    (FIXTURES / "oracle_smooth_generic_ode.model.json").write_bytes((json.dumps(smooth_ode_model, indent=2) + "\n").encode())
    smooth_wt1, smooth_wt2 = REFERENCE_WEIGHT, REFERENCE_WEIGHT * math.exp(0.12)
    smooth_oracle = [
        {"time": t, "value": value_at_smooth(t, TRUTH["CL"], TRUTH["V"], theta, smooth_wt1, smooth_wt2, T_BREAK)}
        for t in dense_times
    ]

    ocl_out = REPORTS / "_oracle_smooth_ocl.json"
    run_cli(
        "simulate", str(FIXTURES / "oracle_smooth_one_compartment_linear.model.json"),
        str(FIXTURES / "oracle_series.events.json"), "--output", str(ocl_out),
    )
    ocl_predictions = json.loads(ocl_out.read_text())
    ocl_out.unlink()
    ocl_curve = [{"time": r["time"], "value": r["prediction"]} for r in sorted(ocl_predictions, key=lambda r: r["time"])]
    ocl_max_rel_error = max(
        abs(c["value"] - o["value"]) / max(abs(o["value"]), 1e-12) for c, o in zip(ocl_curve, smooth_oracle)
    )

    ode_out = REPORTS / "_oracle_smooth_ode.json"
    run_cli(
        "simulate", str(FIXTURES / "oracle_smooth_generic_ode.model.json"),
        str(FIXTURES / "oracle_series.events.json"), "--output", str(ode_out),
    )
    ode_predictions = json.loads(ode_out.read_text())
    ode_out.unlink()
    ode_curve = [{"time": r["time"], "value": r["prediction"] / TRUTH["V"]} for r in sorted(ode_predictions, key=lambda r: r["time"])]
    ode_max_rel_error = max(
        abs(c["value"] - o["value"]) / max(abs(o["value"]), 1e-12) for c, o in zip(ode_curve, smooth_oracle)
    )

    # --- smooth's `log` curve toggle (issue #60, Stage 3 curve toggle): the SAME two declared
    # points as the `linear` curve above (`oracle_series.events.json`, unmodified again), but
    # interpolated geometrically instead of arithmetically. Checked against its own independent
    # closed-form oracle (`value_at_smooth_log`, not a reuse of `value_at_smooth`'s formula) and,
    # separately, against the `linear`-curve oracle -- the two curves must *disagree* away from
    # the shared endpoints (t=0, t=T_BREAK), or the `curve` toggle would be dead grammar.
    smooth_log_ocl_model = one_compartment_package(
        "oracle-smooth-log-ocl", TRUTH, OMEGA_TRUTH, imputation=("smooth", "log")
    )
    smooth_log_ode_model = generic_ode_package("oracle-smooth-log-ode", TRUTH, imputation=("smooth", "log"))
    (FIXTURES / "oracle_smooth_log_one_compartment_linear.model.json").write_bytes(
        (json.dumps(smooth_log_ocl_model, indent=2) + "\n").encode()
    )
    (FIXTURES / "oracle_smooth_log_generic_ode.model.json").write_bytes(
        (json.dumps(smooth_log_ode_model, indent=2) + "\n").encode()
    )
    smooth_log_oracle = [
        {"time": t, "value": value_at_smooth_log(t, TRUTH["CL"], TRUTH["V"], theta, smooth_wt1, smooth_wt2, T_BREAK)}
        for t in dense_times
    ]
    log_vs_linear_max_rel_diff = max(
        abs(a["value"] - b["value"]) / max(abs(b["value"]), 1e-12)
        for a, b in zip(smooth_log_oracle, smooth_oracle)
    )

    log_ocl_out = REPORTS / "_oracle_smooth_log_ocl.json"
    run_cli(
        "simulate", str(FIXTURES / "oracle_smooth_log_one_compartment_linear.model.json"),
        str(FIXTURES / "oracle_series.events.json"), "--output", str(log_ocl_out),
    )
    log_ocl_predictions = json.loads(log_ocl_out.read_text())
    log_ocl_out.unlink()
    log_ocl_curve = [{"time": r["time"], "value": r["prediction"]} for r in sorted(log_ocl_predictions, key=lambda r: r["time"])]
    log_ocl_max_rel_error = max(
        abs(c["value"] - o["value"]) / max(abs(o["value"]), 1e-12) for c, o in zip(log_ocl_curve, smooth_log_oracle)
    )

    log_ode_out = REPORTS / "_oracle_smooth_log_ode.json"
    run_cli(
        "simulate", str(FIXTURES / "oracle_smooth_log_generic_ode.model.json"),
        str(FIXTURES / "oracle_series.events.json"), "--output", str(log_ode_out),
    )
    log_ode_predictions = json.loads(log_ode_out.read_text())
    log_ode_out.unlink()
    log_ode_curve = [{"time": r["time"], "value": r["prediction"] / TRUTH["V"]} for r in sorted(log_ode_predictions, key=lambda r: r["time"])]
    log_ode_max_rel_error = max(
        abs(c["value"] - o["value"]) / max(abs(o["value"]), 1e-12) for c, o in zip(log_ode_curve, smooth_log_oracle)
    )

    # Negative control: `log` curve requires every declared point strictly positive
    # (`crates/mantra-model/src/lib.rs`'s `SmoothCurve::Log` doc comment) -- a declared
    # non-positive value is an explicit rejection naming the covariate, never a silent NaN
    # reaching a solver. Needs its own event document with a *widened* declared-bounds lower
    # limit (the standard `WT_NUMERIC_TYPE` declares `lower: 1.0`, which would itself reject
    # -5.0 first -- exercising the wrong validation layer, not `SmoothCurve::Log`'s own check).
    wide_bounds_wt_type = {"type": "numeric", "unit": "kg", "lower": -100.0, "upper": 400.0}
    negative_wt_events = {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [{"id": "WT", "value": wide_bounds_wt_type, "missingness": {"policy": "forbidden"}}],
        "records": [
            {"subject": "oracle-1", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose", "administration": "iv", "amount": DOSE},
            {"subject": "oracle-1", "time": 0.5, "order": None, "source_row": 1, "kind": "series_event", "series": "WT", "value": -5.0},
            {"subject": "oracle-1", "time": 1.0, "order": None, "source_row": 2, "kind": "observation", "value": 1.0},
        ],
    }
    (FIXTURES / "oracle_smooth_log_rejects_non_positive.events.json").write_bytes(
        (json.dumps(negative_wt_events, indent=2) + "\n").encode()
    )
    negative_result = run_cli_allow_failure(
        "simulate", str(FIXTURES / "oracle_smooth_log_one_compartment_linear.model.json"),
        str(FIXTURES / "oracle_smooth_log_rejects_non_positive.events.json"),
    )
    negative_control = {
        "declared_value": -5.0,
        "rejected": negative_result.returncode != 0,
        "stderr_excerpt": negative_result.stderr.strip().splitlines()[-1] if negative_result.stderr.strip() else "",
    }

    report = {
        "step_backward": {
            "wt1": wt1, "wt2": wt2, "wt3": wt3, "t1": T1, "t2": T2,
            "curve": sb_curve, "oracle_curve": sb_oracle, "max_relative_error": sb_max_rel_error,
            "leading_gap": leading_gap,
        },
        "smooth": {
            "wt1": smooth_wt1, "wt2": smooth_wt2, "t_break": T_BREAK,
            "oracle_curve": smooth_oracle,
            "one_compartment_linear_curve": ocl_curve, "one_compartment_linear_max_relative_error": ocl_max_rel_error,
            "generic_ode_curve": ode_curve, "generic_ode_max_relative_error": ode_max_rel_error,
        },
        "smooth_log": {
            "wt1": smooth_wt1, "wt2": smooth_wt2, "t_break": T_BREAK,
            "oracle_curve": smooth_log_oracle,
            "one_compartment_linear_curve": log_ocl_curve, "one_compartment_linear_max_relative_error": log_ocl_max_rel_error,
            "generic_ode_curve": log_ode_curve, "generic_ode_max_relative_error": log_ode_max_rel_error,
            "max_relative_difference_from_linear_curve": log_vs_linear_max_rel_diff,
            "negative_control_rejects_non_positive_declared_value": negative_control,
        },
    }
    (REPORTS / "stage3_oracle_check.json").write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(
        "Stage 3 oracle: step_backward max rel error", sb_max_rel_error,
        "| leading-gap step_forward failed:", leading_gap["step_forward_failed"],
        "| smooth (linear) ocl max rel error", ocl_max_rel_error, "| smooth (linear) generic_ode max rel error", ode_max_rel_error,
        "| smooth (log) ocl max rel error", log_ocl_max_rel_error, "| smooth (log) generic_ode max rel error", log_ode_max_rel_error,
        "| log vs linear curve max rel diff", log_vs_linear_max_rel_diff,
        "| log curve rejects non-positive:", negative_control["rejected"],
    )


def build_stage3_recovery_evidence():
    """A 60-subject population whose *true* weight trajectory is genuinely continuous between two
    measured points (simulated from a truth model that declares `imputation: smooth`) -- then the
    *same* perturbed-start fit model shape is fit three times against the identical simulated
    observations, varying only the fitted model's own declared `imputation`
    (`step_forward`/`step_backward`/`smooth`), showing which declaration choice best recovers
    `THETA_ALLO` and achieves the lowest objective when the underlying process really is smooth.
    The event document itself never changes across the three fits -- one file, reused verbatim,
    since only the model's declared imputation varies."""
    rng = random.Random(SEED + 1)
    weights = []
    for _ in range(SUBJECTS):
        wt1 = REFERENCE_WEIGHT * math.exp(rng.gauss(0.0, 0.28))
        wt2 = wt1 * math.exp(rng.gauss(0.12, 0.05))
        weights.append((wt1, wt2))

    records = []
    row = 0
    for index, (wt1, wt2) in enumerate(weights, start=1):
        subject = f"sm-{index:03d}"
        records.append({"subject": subject, "time": 0.0, "order": 0, "source_row": row, "kind": "dose", "administration": "iv", "amount": DOSE})
        row += 1
        for t in TIMES:
            records.append({"subject": subject, "time": t, "order": None, "source_row": row, "kind": "observation", "value": 1.0})
            row += 1
        records.append({"subject": subject, "time": 0.0, "order": 1, "source_row": row, "kind": "series_event", "series": "WT", "value": round(wt1, 3)})
        row += 1
        records.append({"subject": subject, "time": T_BREAK, "order": None, "source_row": row, "kind": "series_event", "series": "WT", "value": round(wt2, 3)})
        row += 1
    template = plain_series_events(records)

    truth_smooth = one_compartment_package("tv-truth-smooth", TRUTH, OMEGA_TRUTH, imputation="smooth")
    (FIXTURES / "truth_smooth.model.json").write_bytes((json.dumps(truth_smooth, indent=2) + "\n").encode())

    template_path = FIXTURES / "_stage3_template.events.json"
    simulation_path = REPORTS / "_stage3_simulation.json"
    template_path.write_bytes((json.dumps(template, indent=2) + "\n").encode())
    run_cli(
        "simulate", str(FIXTURES / "truth_smooth.model.json"), str(template_path),
        "--replicates", "1", "--seed", str(SEED + 1), "--with-variability", "--output", str(simulation_path),
    )
    simulation = json.loads(simulation_path.read_text())
    observed = {(record["subject"], record["time"]): record["simulated_observation"] for record in simulation["records"]}
    template_path.unlink()
    simulation_path.unlink()

    events_records = [dict(r) for r in template["records"]]
    for record in events_records:
        if record["kind"] == "observation":
            record["value"] = max(1e-6, observed[(record["subject"], record["time"])])
    events = plain_series_events(events_records)
    events_path = FIXTURES / "population_stage3.events.json"
    events_path.write_bytes((json.dumps(events, indent=2) + "\n").encode())

    reports = {}
    for imputation in ("step_forward", "step_backward", "smooth"):
        # `step_forward` is the shipped default -- omit `covariates` entirely for it, exactly as
        # every pre-Stage-3 model does, rather than redundantly spelling out the default.
        fit_imputation = None if imputation == "step_forward" else imputation
        fit_model = one_compartment_package(
            f"tv-initial-{imputation}", INITIAL, OMEGA_INITIAL, imputation=fit_imputation
        )
        model_path = FIXTURES / f"initial_covariate_{imputation}.model.json"
        model_path.write_bytes((json.dumps(fit_model, indent=2) + "\n").encode())
        report_path = REPORTS / f"fit_{imputation}.json"
        run_cli(
            "fit", str(model_path), str(events_path),
            "--max-iterations", "200", "--no-uncertainty", "--output", str(report_path),
        )
        reports[imputation] = json.loads(report_path.read_text())
    print(
        "Stage 3 recovery objectives:",
        {k: v.get("objective") for k, v in reports.items()},
    )

    # Issue #215: an end-to-end oracle check that `generic_ode`'s `smooth` continuous evaluation
    # now works through `RuntimePolicy::default()`'s `DampedNewton` eta-optimizer -- the same
    # second-order driver `mantra fit`'s own default uses -- via `mantra evaluate-population`
    # (per-subject conditional-mode search plus the Laplace log-determinant's Hessian, exactly what
    # `DampedNewton`/`--eta-optimizer damped-newton` need). Before issue #215 this failed outright
    # (`DampedNewton`'s second-order generic_ode driver explicitly rejected a `smooth`-imputed
    # covariate); every subject converging is itself the primary evidence. `generic_ode` predicts a
    # raw compartment amount, not concentration (`generic_ode_package`'s own docstring) -- unlike
    # the `one_compartment_linear` fits above, so this needs its own truth simulation in
    # `generic_ode`'s own amount-scale units, reusing the identical `template` (same weights, same
    # series-covariate breakpoints) rather than the `one_compartment_linear`-scaled `events_path`.
    #
    # Issue #217 (now fixed): a full population-level *fit* through `mantra fit`'s default
    # `--eta-optimizer damped-newton` and through `--eta-optimizer fisher-scoring` both used to
    # diverge with `ConditionalModeSearch`/`MinimumStepSizeReached`, even at the exact `eta` a
    # direct, fixed-eta call into the same second-order/higher-order drivers evaluated correctly
    # (`generic_ode_second_order_smooth_series_covariate_matches_independent_rk4_reference` and its
    # higher-order sibling in `crates/mantra-engine/src/ode.rs`). Root cause was two bugs in the
    # first-order-only `simulate_subject_with_sensitivities` driver (`solve_ode_segment`'s
    # diffsol-native sensitivity closure) that #215's own SecondOrderDual/HigherOrderDual fix never
    # touched: (1) a `Smooth`-imputed covariate was never seeded into the closure's cached
    # parameter-value template at all (only *existing* keys were ever updated, and a covariate is
    # never a declared model parameter to begin with), so the ODE right-hand side's sensitivity
    # evaluation failed on every call; and (2) once fixed, a `Smooth`-imputed covariate disables
    # this driver's run-batching optimization entirely, routing every record through a
    # single-record fallback branch that never pushed a prediction at all, so the returned
    # sensitivities list came back silently empty rather than erroring -- this is what `mantra
    # fit`'s Rtr default (via `mantra-information`'s own expected-information closures) and
    # `--eta-optimizer fisher-scoring` both depend on. Both are covered by
    # `generic_ode_first_order_smooth_series_covariate_matches_independent_rk4_reference` in
    # `ode.rs`. `mantra diagnostics` on this same fixture still fails, but on an unrelated,
    # pre-existing bug (`evaluate_all_individual_parameters` never resolves *any* series-backed
    # covariate, step or smooth, generic_ode or not) filed separately as issue #218.
    generic_ode_truth = generic_ode_package(
        "tv-truth-generic-ode-smooth", TRUTH, imputation="smooth", omega=OMEGA_TRUTH
    )
    (FIXTURES / "truth_generic_ode_smooth.model.json").write_bytes((json.dumps(generic_ode_truth, indent=2) + "\n").encode())
    generic_ode_template_path = FIXTURES / "_stage3_generic_ode_template.events.json"
    generic_ode_simulation_path = REPORTS / "_stage3_generic_ode_simulation.json"
    generic_ode_template_path.write_bytes((json.dumps(template, indent=2) + "\n").encode())
    run_cli(
        "simulate", str(FIXTURES / "truth_generic_ode_smooth.model.json"), str(generic_ode_template_path),
        "--replicates", "1", "--seed", str(SEED + 1), "--with-variability", "--output", str(generic_ode_simulation_path),
    )
    generic_ode_simulation = json.loads(generic_ode_simulation_path.read_text())
    generic_ode_observed = {
        (record["subject"], record["time"]): record["simulated_observation"]
        for record in generic_ode_simulation["records"]
    }
    generic_ode_template_path.unlink()
    generic_ode_simulation_path.unlink()

    generic_ode_events_records = [dict(r) for r in template["records"]]
    for record in generic_ode_events_records:
        if record["kind"] == "observation":
            record["value"] = max(1e-6, generic_ode_observed[(record["subject"], record["time"])])
    generic_ode_events = plain_series_events(generic_ode_events_records)
    generic_ode_events_path = FIXTURES / "population_stage3_generic_ode.events.json"
    generic_ode_events_path.write_bytes((json.dumps(generic_ode_events, indent=2) + "\n").encode())

    generic_ode_evalpop_path = REPORTS / "evaluate_population_generic_ode_damped_newton.json"
    run_cli(
        "evaluate-population", str(FIXTURES / "truth_generic_ode_smooth.model.json"), str(generic_ode_events_path),
        "--output", str(generic_ode_evalpop_path),
    )
    generic_ode_evalpop = json.loads(generic_ode_evalpop_path.read_text())
    converged = sum(1 for s in generic_ode_evalpop["subjects"] if s["converged"])
    print(
        "Stage 3 generic_ode/DampedNewton evaluate-population oracle check:",
        f"{converged}/{generic_ode_evalpop['total_subjects']} subjects converged,",
        "objective", generic_ode_evalpop.get("objective"),
    )

    # Issue #217 recovery check: the same perturbed-start-vs-truth shape as the
    # `one_compartment_linear` `reports[imputation]` fits above, but for `generic_ode`'s own
    # `smooth`-imputed `DampedNewton`/`FisherScoring` drivers -- the two eta-optimizers #217's
    # bugs broke. A perturbed `INITIAL`/`OMEGA_INITIAL` start (never the truth values themselves,
    # unlike the oracle check above) fit against the identical simulated observations, through
    # `mantra fit`'s real Rtr population optimizer end to end (not just a per-subject conditional
    # mode at fixed, already-correct fixed effects).
    generic_ode_initial = generic_ode_package(
        "tv-initial-generic-ode-smooth", INITIAL, imputation="smooth", omega=OMEGA_INITIAL
    )
    generic_ode_initial_path = FIXTURES / "initial_covariate_generic_ode_smooth.model.json"
    generic_ode_initial_path.write_bytes((json.dumps(generic_ode_initial, indent=2) + "\n").encode())

    generic_ode_fit_reports = {}
    for eta_optimizer in ("damped-newton", "fisher-scoring"):
        report_path = REPORTS / f"fit_generic_ode_smooth_{eta_optimizer.replace('-', '_')}.json"
        run_cli(
            "fit", str(generic_ode_initial_path), str(generic_ode_events_path),
            "--eta-optimizer", eta_optimizer, "--max-iterations", "200", "--no-uncertainty",
            "--output", str(report_path),
        )
        generic_ode_fit_reports[eta_optimizer] = json.loads(report_path.read_text())

    for eta_optimizer, report in generic_ode_fit_reports.items():
        fitted = {p["id"]: p["value"] for p in report["model"]["parameters"]}
        theta_error_pct = 100.0 * (fitted["THETA_ALLO"] - TRUTH["THETA_ALLO"]) / TRUTH["THETA_ALLO"]
        print(
            f"Stage 3 generic_ode/{eta_optimizer} fit recovery:",
            f"converged={report['converged']}", f"objective={report['objective']:.4f}",
            f"THETA_ALLO={fitted['THETA_ALLO']:.4f} (truth {TRUTH['THETA_ALLO']}, {theta_error_pct:+.1f}%)",
            f"CL={fitted['CL']:.4f} (truth {TRUTH['CL']})", f"V={fitted['V']:.4f} (truth {TRUTH['V']})",
        )


def main():
    build_oracle_evidence()
    build_recovery_evidence()
    build_stage3_oracle_evidence()
    build_stage3_recovery_evidence()


if __name__ == "__main__":
    main()
