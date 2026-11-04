#!/usr/bin/env python3
"""Curve trajectories (issue #216): the fixtures and the independent data of
`validation/covariate_trajectories/`.

A neonate-like body weight grows along a sigmoid Emax curve in the event time,

    W_i(t) = W0 e^{b0_i} + WMAX e^{b1_i} x^H / (1 + x^H),   x = t / T50,

measured with additive error, and drives a one-compartment PK: clearance
`CL_i(t) = CL0 (W_i(t) / WREF)^BWCL e^{eta_CL}`, volume `V_i = V0 e^{eta_V}`, IV boluses, proportional
error. The amount after a dose at `t_d` is `D exp(-(1/V) int_{t_d}^t CL(s) ds)`, the integral by
`scipy.integrate.quad`; nothing of the engine generates data.

    python3 validation/scripts/covariate_trajectories_data.py [ROOT] [--check]

writes (or with `--check` compares) the fixtures: the PK model reading weight as data
(`pk.model.json`), and the models `mantra model add-trajectory` writes from it, which the study
fits (`joint.model.json`, `joint_associated.model.json`, `joint_population.model.json`,
`weight.model.json`). Building them through the command is part of the evidence: the curve is
what a user gets from the macro.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad

HERE = Path(__file__).resolve().parent

# The truth, in the models' units (kg, h, mg, L).
TRUTH = {
    "W0": 3.2, "WMAX": 1.5, "T50": 120.0, "HILL": 2.0, "SIGMA_W": 0.06,
    "CL0": 0.3, "V0": 3.0, "BWCL": 0.75, "WREF": 3.2, "SIGMA_PROP": 0.15,
}
OMEGA = {"ETA_CL": 0.09, "ETA_V": 0.04, "ETA_W0": 0.01, "ETA_WMAX": 0.09}
# The associated scenario's covariance between clearance and birth weight (correlation 0.6).
ASSOCIATION = 0.6 * np.sqrt(OMEGA["ETA_CL"] * OMEGA["ETA_W0"])
DOSE_MG = 10.0
DOSES = [0.0, 48.0, 96.0, 144.0]
PK_AFTER_DOSE = [1.0, 4.0, 12.0]
WINDOW = (0.0, 168.0)
# Weight measurement times per design: the number of measurements per subject.
DESIGNS = {
    "m1": [0.0],
    "m2": [0.0, 144.0],
    "m3": [0.0, 72.0, 144.0],
    "m5": [0.0, 36.0, 72.0, 108.0, 144.0],
}
UNITS = {"time": "h", "amount": "mg", "concentration": "mg/L"}
# Held in every fit: the reference weight (a convention) and the Hill coefficient (a shape the
# designs do not inform apart from T50 at these sample sizes).
HELD_JOINT = ["WREF", "HILL"]
HELD_PK = ["WREF"]
HELD_WEIGHT = ["HILL"]


def curve(t, b0=0.0, b1=0.0, truth=TRUTH):
    x = np.asarray(t, dtype=float) / truth["T50"]
    xh = x ** truth["HILL"]
    return truth["W0"] * np.exp(b0) + truth["WMAX"] * np.exp(b1) * xh / (1.0 + xh)


def clearance(t, b0, b1, eta_cl, truth=TRUTH):
    return truth["CL0"] * (curve(t, b0, b1, truth) / truth["WREF"]) ** truth["BWCL"] * np.exp(eta_cl)


def concentration(t, b0, b1, eta_cl, eta_v, truth=TRUTH):
    v = truth["V0"] * np.exp(eta_v)
    amount = 0.0
    for dose in DOSES:
        if dose <= t:
            integral, _ = quad(lambda s: clearance(s, b0, b1, eta_cl, truth), dose, t,
                               epsabs=1e-13, epsrel=1e-12, limit=200)
            amount += DOSE_MG * np.exp(-integral / v)
    return amount / v


def pk_times():
    return [d + a for d in DOSES for a in PK_AFTER_DOSE]


def simulate(seed, subjects, design, scenario="structural"):
    """One population: each subject's effects, weights at the design's times and concentrations."""
    rng = np.random.default_rng(seed)
    times = DESIGNS[design]
    population = []
    for i in range(subjects):
        eta_cl, eta_v = rng.normal(0.0, np.sqrt([OMEGA["ETA_CL"], OMEGA["ETA_V"]]))
        if scenario == "population":
            b0 = b1 = 0.0
        elif scenario == "associated":
            cov = np.array([[OMEGA["ETA_CL"], ASSOCIATION], [ASSOCIATION, OMEGA["ETA_W0"]]])
            eta_cl, b0 = rng.multivariate_normal([0.0, 0.0], cov)
            b1 = rng.normal(0.0, np.sqrt(OMEGA["ETA_WMAX"]))
        else:
            b0, b1 = rng.normal(0.0, np.sqrt([OMEGA["ETA_W0"], OMEGA["ETA_WMAX"]]))
        weights = [float(curve(t, b0, b1) + TRUTH["SIGMA_W"] * rng.standard_normal())
                   for t in times]
        conc = [float(concentration(t, b0, b1, eta_cl, eta_v)
                      * (1.0 + TRUTH["SIGMA_PROP"] * rng.standard_normal())) for t in pk_times()]
        population.append({"id": f"S{i:03d}", "eta": [eta_cl, eta_v], "b": [b0, b1],
                           "wt_times": times, "wt": weights, "pk_times": pk_times(), "conc": conc})
    return population


def _record(subject, time, kind, order=None, **fields):
    return {"subject": subject, "time": time, "order": order, "source_row": 0, "kind": kind,
            **fields}


def _document(records, **declarations):
    # A weight at a dose's time is in force (or measured) before the dose.
    rank = {"covariate_measurement": 0, "series_event": 0, "observation": 1, "dose": 2}
    from collections import Counter
    shared = Counter((r["subject"], r["time"]) for r in records)
    for r in records:
        if shared[(r["subject"], r["time"])] > 1:
            r["order"] = rank[r["kind"]]
    records.sort(key=lambda r: (r["subject"], r["time"], rank[r["kind"]]))
    for row, r in enumerate(records):
        r["source_row"] = row
    return {"schema_version": "mantra.events/v1alpha5", "units": UNITS, **declarations,
            "records": records}


def _weight_declaration():
    return {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 0.0},
            "missingness": {"policy": "forbidden"}}


def _pk_records(s):
    out = [_record(s["id"], t, "dose", amount=DOSE_MG, administration="iv") for t in DOSES]
    out += [_record(s["id"], t, "observation", endpoint="CONC", value=v)
            for t, v in zip(s["pk_times"], s["conc"])]
    return out


def joint_events(population):
    """The curve models' document: every weight a `covariate_measurement` of `WT`."""
    records = []
    for s in population:
        records += _pk_records(s)
        records += [_record(s["id"], t, "covariate_measurement", covariate="WT", value=v)
                    for t, v in zip(s["wt_times"], s["wt"])]
    return _document(records, measured_covariates=[_weight_declaration()])


def weight_events(population):
    """The measurement-only model's document: the weights alone."""
    records = []
    for s in population:
        records += [_record(s["id"], t, "covariate_measurement", covariate="WT", value=v)
                    for t, v in zip(s["wt_times"], s["wt"])]
    return _document(records, measured_covariates=[_weight_declaration()])


def series_events(population, series):
    """The PK model's document with weight a series read as known values: `series[id]` is the
    subject's `(time, value)` list, linearly interpolated by the model between them."""
    records = []
    for s in population:
        records += _pk_records(s)
        records += [_record(s["id"], t, "series_event", series="WT", value=v)
                    for t, v in series[s["id"]]]
    return _document(records, series=[_weight_declaration()])


# --- Fixtures -------------------------------------------------------------------------------

def _fixed(i):
    return {"op": "fixed", "id": i}


def pk_model():
    """The one-compartment PK reading weight as a smooth (linear) series covariate."""
    def parameter(i, unit, domain="positive", role="structural"):
        return {"id": i, "value": TRUTH[i], "unit": {"symbol": unit}, "domain": domain, "role": role}
    cl = {"op": "multiply", "args": [
        _fixed("CL0"),
        {"op": "pow", "base": {"op": "divide", "numerator": {"op": "covariate", "id": "WT"},
                               "denominator": _fixed("WREF")}, "exponent": _fixed("BWCL")},
        {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}
    v = {"op": "multiply", "args": [_fixed("V0"),
                                     {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "weight-pk",
            "parameters": [parameter("CL0", "L/h"), parameter("V0", "L"),
                           parameter("BWCL", "1", domain="real"), parameter("WREF", "kg"),
                           parameter("SIGMA_PROP", "1", role="residual")],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_V"],
                                "structure": {"kind": "block_diagonal",
                                              "blocks": [["ETA_CL"], ["ETA_V"]]},
                                "covariance": [[OMEGA["ETA_CL"], 0.0], [0.0, OMEGA["ETA_V"]]]}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": cl},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": v}],
            "covariates": [{"id": "WT", "imputation": {"smooth": {"curve": "linear"}}}],
            "components": [{
                "kind": "generic_ode", "id": "PK", "compartments": ["A"],
                "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                    {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"},
                     "denominator": {"op": "individual", "id": "V_i"}},
                    {"op": "state", "id": "A"}]}}],
                "dosing": {"mode": "routes", "iv": {"compartment": "A"}}}],
            "endpoints": [{"id": "CONC", "component": "PK", "prediction": {"output": {"id": "CP"}},
                           "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"},
                           "unit": {"symbol": "mg/L"}}],
            "interface": {"outputs": [{"id": "CP", "unit": {"symbol": "mg/L"}, "expression": {
                "op": "divide", "numerator": {"op": "state", "id": "A"},
                "denominator": {"op": "individual", "id": "V_i"}}}]},
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {},
    }


def measurement_base():
    """A model with nothing but a placeholder state, for the measurement-only trajectory."""
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "weight-curve",
            "parameters": [], "random_effects": [], "individual_parameters": [],
            "components": [{"kind": "generic_ode", "id": "W", "compartments": ["Z"],
                            "derivatives": [{"op": "constant", "value": 0.0}],
                            "dosing": {"mode": "routes", "iv": {"compartment": "Z"}}}],
            "endpoints": [],
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {},
    }


def trajectory_flags(effects=True, associated=False, structural=True):
    flags = ["WT", "WT_i", "--unit", "kg", "--form", "emax", "--clock", "time(h)",
             "--parameter", f"W0={TRUTH['W0']}:kg", "--parameter", f"WMAX={TRUTH['WMAX']}:kg",
             "--parameter", f"T50={TRUTH['T50']}:h", "--parameter", f"HILL={TRUTH['HILL']}:1",
             "--error", f"SIGMA_W={TRUTH['SIGMA_W']}:kg", "--output-port", "WT_OUT",
             "--endpoint", "WT_OBS", "--window", f"{WINDOW[0]},{WINDOW[1]}"]
    if effects:
        flags += ["--random-effect", f"W0=ETA_W0:{OMEGA['ETA_W0']}",
                  "--random-effect", f"WMAX=ETA_WMAX:{OMEGA['ETA_WMAX']}"]
    if associated:
        flags += ["--associated", "ETA_CL"]
    if structural:
        flags += ["--structural", "BWCL", "--replace-covariate-reads"]
    return flags


def build_fixtures(root, out):
    """Every fixture into `out`: the PK model, and the models `mantra model add-trajectory` writes."""
    mantra = root / "target/release/mantra"
    out.mkdir(parents=True, exist_ok=True)
    (out / "pk.model.json").write_bytes((json.dumps(pk_model(), indent=1) + "\n").encode())
    (out / "weight_base.model.json").write_bytes(
        (json.dumps(measurement_base(), indent=1) + "\n").encode())
    for name, base, flags in [
        ("joint", "pk", trajectory_flags()),
        ("joint_associated", "pk", trajectory_flags(associated=True)),
        ("joint_population", "pk", trajectory_flags(effects=False)),
        ("weight", "weight_base", trajectory_flags(structural=False)),
    ]:
        result = subprocess.run(
            [str(mantra), "model", "add-trajectory", str(out / f"{base}.model.json"), *flags,
             "--output", str(out / f"{name}.model.json")],
            capture_output=True, text=True)
        if result.returncode != 0:
            raise SystemExit(f"add-trajectory {name}: {result.stderr.strip()}")
        report = json.loads(result.stdout)
        if not report["compiles"]:
            raise SystemExit(f"{name} does not compile: {report['compile_error']}")
        # The committed file is the command's output, re-serialized in the fixtures' form.
        package = json.loads((out / f"{name}.model.json").read_text())
        (out / f"{name}.model.json").write_bytes((json.dumps(package, indent=1) + "\n").encode())
    (out / "weight_base.model.json").unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    fixtures = root / "validation/covariate_trajectories/fixtures/recovery"
    if not args.check:
        build_fixtures(root, fixtures)
        return
    scratch = root / "target/covariate-trajectories/fixtures-check"
    build_fixtures(root, scratch)
    stale = [p.name for p in sorted(scratch.glob("*.json"))
             if not (fixtures / p.name).exists() or (fixtures / p.name).read_text() != p.read_text()]
    if stale:
        raise SystemExit(f"fixtures out of date with covariate_trajectories_data.py: {stale}; "
                         "run it without --check")


if __name__ == "__main__":
    main()
