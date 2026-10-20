#!/usr/bin/env python3
"""Executable-units evidence (issue #71), run through the real `mantra` CLI.

`python3 validation/scripts/run_units_cases.py .` (binary: $MANTRA_BIN or ./target/release/mantra).
Writes machine-readable reports under validation/units/reports/, which
`plot_units.py` turns into the figures and tables of validation/units/README.md:

1. `conversion_table.json` — `mantra units` against an independent exact-rational oracle written
   here (its own atom table and a tiny product/quotient parser; it is not a UCUM implementation and
   shares no code or data with the engine).
2. `rejection_cases.json` — adversarial models and event documents. Every case states the substring
   the rejection must contain; a case that was accepted, or rejected for another reason, is
   recorded as a failure, never dropped.
3. `equivalence.json` — one model authored in h/mg/L and again in min/ng/mL (hand-written
   conversion constants below): identical physical predictions after conversion, each model
   rejected against the other's events, and the unconverted-numbers control.
4. `fit_invariance.json` — the default `rtr` fit of both authorings of one population model,
   compared coordinate by coordinate after conversion (an input to the optimizer-level
   invariance study, issue #42).
"""
import copy
import json
import math
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
BIN = os.environ.get("MANTRA_BIN", str(ROOT / "target" / "release" / "mantra"))
OUT = ROOT / "validation" / "units"

# ---------------------------------------------------------------- independent conversion oracle
# Atom -> (dimension exponents over (length, time, mass, amount-of-substance), exact SI scale).
# Volume is length^3 in metres^3, mass in grams (UCUM's base), so `L = 1e-3 m^3`, `mg = 1e-3 g`.
ATOMS = {
    "s": ((0, 1, 0, 0), Fraction(1)),
    "min": ((0, 1, 0, 0), Fraction(60)),
    "h": ((0, 1, 0, 0), Fraction(3600)),
    "d": ((0, 1, 0, 0), Fraction(86400)),
    "wk": ((0, 1, 0, 0), Fraction(7 * 86400)),
    "L": ((3, 0, 0, 0), Fraction(1, 1000)),
    "dL": ((3, 0, 0, 0), Fraction(1, 10000)),
    "mL": ((3, 0, 0, 0), Fraction(1, 1000000)),
    "g": ((0, 0, 1, 0), Fraction(1)),
    "kg": ((0, 0, 1, 0), Fraction(1000)),
    "mg": ((0, 0, 1, 0), Fraction(1, 1000)),
    "ug": ((0, 0, 1, 0), Fraction(1, 1000000)),
    "ng": ((0, 0, 1, 0), Fraction(1, 1000000000)),
    "mol": ((0, 0, 0, 1), Fraction(1)),
    "mmol": ((0, 0, 0, 1), Fraction(1, 1000)),
    "umol": ((0, 0, 0, 1), Fraction(1, 1000000)),
}


def oracle_signature(symbol):
    """Parse `a.b/c.d`-style symbols over ATOMS (and the literal 1) into (dimension, scale)."""
    dimension, scale = (0, 0, 0, 0), Fraction(1)
    sign, token = 1, ""
    tokens = []
    for ch in symbol + "/":
        if ch in "./":
            tokens.append((sign, token))
            token, sign = "", (1 if ch == "." else -1)
        else:
            token += ch
    # `/` binds to the single following factor here; the vocabulary tested has no parentheses.
    for sgn, tok in tokens:
        if tok == "1":
            continue
        atom_dim, atom_scale = ATOMS[tok]
        dimension = tuple(d + sgn * a for d, a in zip(dimension, atom_dim))
        scale *= atom_scale**sgn
    return dimension, scale


CONVERSION_PAIRS = [
    ("h", "min"), ("min", "h"), ("d", "h"), ("wk", "d"), ("h", "s"),
    ("L", "mL"), ("mL", "L"), ("L", "dL"),
    ("mg", "ug"), ("ug", "ng"), ("mg", "ng"), ("kg", "mg"),
    ("mg/L", "ug/mL"), ("mg/L", "ng/mL"), ("ng/mL", "mg/L"), ("ug/mL", "ng/mL"),
    ("L/h", "mL/min"), ("mL/min", "L/h"), ("1/h", "1/min"), ("mg/h", "ug/min"),
    ("mg.h/L", "ng.min/mL"), ("mmol/L", "umol/mL"), ("mol/L", "mmol/L"),
    # Different dimensions: the oracle and the engine must both call these incommensurable.
    ("mg", "mmol"), ("L", "h"), ("L/h", "L"), ("mg/L", "mg"), ("1/h", "h"),
]


def run(args, check=False):
    return subprocess.run([BIN, *args], capture_output=True, text=True, cwd=ROOT, check=check)


def conversion_table():
    rows = []
    for source, target in CONVERSION_PAIRS:
        engine = json.loads(run(["units", source, "--to", target], check=True).stdout)
        (dim_a, scale_a), (dim_b, scale_b) = oracle_signature(source), oracle_signature(target)
        oracle_commensurable = dim_a == dim_b
        oracle_factor = float(scale_a / scale_b) if oracle_commensurable else None
        row = {
            "from": source, "to": target,
            "engine_commensurable": engine["commensurable"], "oracle_commensurable": oracle_commensurable,
            "engine_factor": engine["factor"], "oracle_factor": oracle_factor,
        }
        if oracle_commensurable and engine["commensurable"]:
            row["relative_error"] = abs(engine["factor"] / oracle_factor - 1.0)
            row["agree"] = row["relative_error"] < 1e-12
        else:
            row["relative_error"] = None
            row["agree"] = engine["commensurable"] == oracle_commensurable
        rows.append(row)
    return rows


# ------------------------------------------------------------------------------- authored inputs
def load(path):
    return json.loads((ROOT / path).read_text())


ORAL = load("fixtures/one_compartment_oral.model.json")
ORAL_EVENTS = load("fixtures/one_compartment_oral.events.json")
ODE = load("fixtures/generic_ode_transit_fixed_n.model.json")
ODE_EVENTS = load("fixtures/generic_ode_transit_nonlinear.events.json")


def with_endpoint_unit(model, unit):
    model = copy.deepcopy(model)
    model["scientific_model"]["endpoints"][0]["unit"] = {"symbol": unit}
    return model


def with_event_units(events, time, amount, concentration):
    events = copy.deepcopy(events)
    events["units"] = {"time": time, "amount": amount, "concentration": concentration}
    return events


def set_param_unit(model, section, ident, symbol):
    model = copy.deepcopy(model)
    for item in model["scientific_model"][section]:
        if item["id"] == ident:
            item["unit"] = {"symbol": symbol}
    return model


def set_expression(model, ident, expression):
    model = copy.deepcopy(model)
    for item in model["scientific_model"]["individual_parameters"]:
        if item["id"] == ident:
            item["expression"] = expression
    return model


def fixed(i): return {"op": "fixed", "id": i}


def custom_likelihood(observed):
    model = with_endpoint_unit(ORAL, "mg/L")
    model["scientific_model"]["endpoints"][0]["likelihood"] = {
        "kind": "custom", "parameters": ["SIGMA_ADD"], "observed_nll": observed}
    return model


RESIDUAL = {"op": "divide",
            "numerator": {"op": "subtract", "left": {"op": "observation"}, "right": {"op": "prediction"}},
            "denominator": fixed("SIGMA_ADD")}


def ode_state_unit(model, unit, derivative=None):
    model = copy.deepcopy(model)
    component = model["scientific_model"]["components"][0]
    component["state_units"] = {"Central": {"symbol": unit}}
    if derivative is not None:
        component["derivatives"][0] = derivative
    return model


CASES = [
    # id, category, description, model, events, expected substring (None = must be accepted)
    ("control_baseline", "control", "the shipped one-compartment model against its own events",
     ORAL, ORAL_EVENTS, None),
    ("control_endpoint_unit", "control", "endpoint declared mg/L against mg/L events",
     with_endpoint_unit(ORAL, "mg/L"), ORAL_EVENTS, None),
    ("control_equivalent_time_spelling", "control", "events in `3600.s` are hours, spelled differently",
     with_endpoint_unit(ORAL, "mg/L"), with_event_units(ORAL_EVENTS, "3600.s", "mg", "mg/L"), None),
    ("empty_individual_unit", "model", "an individual parameter with an empty unit",
     set_param_unit(ORAL, "individual_parameters", "V_i", ""), ORAL_EVENTS, "individual parameter V_i"),
    ("nonsense_symbol", "model", "a unit that is not UCUM",
     set_param_unit(ORAL, "individual_parameters", "V_i", "flurble"), ORAL_EVENTS, "not valid UCUM"),
    ("volume_plus_rate", "model", "V + Ka: a volume added to a rate",
     set_expression(ORAL, "V_i", {"op": "add", "args": [fixed("V"), fixed("Ka")]}), ORAL_EVENTS, "sum mixes"),
    ("exp_of_clearance", "model", "exp(CL): a transcendental of a dimensioned quantity",
     set_expression(ORAL, "CL_i", {"op": "exp", "arg": fixed("CL")}), ORAL_EVENTS, "exp needs a dimensionless argument"),
    ("volume_declared_in_ml", "model", "V_i declared mL but built from litres, no conversion",
     set_param_unit(ORAL, "individual_parameters", "V_i", "mL"), ORAL_EVENTS, "different scale"),
    ("clearance_declared_in_ml_per_min", "model", "CL declared mL/min, expression still in L/h",
     set_param_unit(ORAL, "parameters", "CL", "mL/min"), ORAL_EVENTS, "different scale"),
    ("clearance_role_holds_a_volume", "model", "the component's clearance slot names a volume",
     json.loads(json.dumps(ORAL).replace('"clearance": "CL_i"', '"clearance": "V_i"')), ORAL_EVENTS, "clearance `V_i`"),
    ("residual_sd_in_wrong_scale", "model", "endpoint in ng/mL but the additive SD is mg/L",
     with_endpoint_unit(ORAL, "ng/mL"), ORAL_EVENTS, "additive residual SD"),
    ("proportional_sd_with_a_unit", "model", "a proportional SD declared in mg/L",
     set_param_unit(ORAL, "parameters", "SIGMA_PROP", "mg/L"), ORAL_EVENTS, "proportional residual SD"),
    ("custom_nll_is_a_concentration", "model", "a custom NLL that is y - pred (mg/L), not a number",
     custom_likelihood({"op": "subtract", "left": {"op": "observation"}, "right": {"op": "prediction"}}),
     ORAL_EVENTS, "negative log density"),
    ("custom_nll_unstandardised", "model", "a custom NLL whose residual is divided by an SD in another scale",
     set_param_unit(custom_likelihood({"op": "multiply", "args": [{"op": "constant", "value": 0.5}, RESIDUAL, RESIDUAL]}),
                    "parameters", "SIGMA_ADD", "ng/mL"), ORAL_EVENTS, "plain dimensionless"),
    ("ode_derivative_not_state_per_time", "model", "generic_ode dA/dt = CL*A: clearance where a rate belongs",
     ode_state_unit(ODE, "mg", {"op": "individual", "id": "CL_i"}), ODE_EVENTS, "derivative must have that per time"),
    ("ode_rate_slot_holds_a_volume", "model", "generic_ode transit rate slot names a volume",
     json.loads(json.dumps(ODE).replace('"rate": "KTR_i"', '"rate": "V_i"')), ODE_EVENTS, "transit rate"),
    ("time_unit_mismatch", "boundary", "an hourly model against events recorded in minutes",
     with_endpoint_unit(ORAL, "mg/L"), with_event_units(ORAL_EVENTS, "min", "mg", "mg/L"), "time unit"),
    ("amount_scale_mismatch", "boundary", "a mg/L model against events dosed in ug",
     with_endpoint_unit(ORAL, "mg/L"), with_event_units(ORAL_EVENTS, "h", "ug", "mg/L"), "amount"),
    ("mass_against_molar", "boundary", "a mg/L model against molar events",
     with_endpoint_unit(ORAL, "mg/L"), with_event_units(ORAL_EVENTS, "h", "mmol", "mmol/L"), "concentration"),
    ("ode_state_unit_against_events", "boundary", "a generic_ode dosed state in mg against events dosed in ug",
     ode_state_unit(ODE, "mg"), with_event_units(ODE_EVENTS, "h", "ug", "ug/L"), "dosed compartment"),
    ("ode_derivative_time_against_events", "boundary", "an hourly generic_ode against events in minutes",
     ode_state_unit(ODE, "mg"), with_event_units(ODE_EVENTS, "min", "mg", "mg/L"), "time unit"),
]


def rejection_cases():
    directory = OUT / "fixtures" / "cases"
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for ident, category, description, model, events, expected in CASES:
        model_path, events_path = directory / f"{ident}.model.json", directory / f"{ident}.events.json"
        model_path.write_bytes(json.dumps(model, indent=1).encode())
        events_path.write_bytes(json.dumps(events, indent=1).encode())
        result = run(["simulate", str(model_path), str(events_path)])
        message = (result.stderr.strip().splitlines() or [""])[-1] if result.returncode else ""
        accepted = result.returncode == 0
        if expected is None:
            passed = accepted
        else:
            passed = (not accepted) and expected in message
        rows.append({
            "id": ident, "category": category, "description": description,
            "expected": "accepted" if expected is None else f"rejected: {expected}",
            "outcome": "accepted" if accepted else "rejected", "message": message, "passed": passed,
        })
    return rows


# ------------------------------------------------------------------------------- equivalence
H_TO_MIN, L_TO_ML, MG_TO_NG = 60.0, 1000.0, 1.0e6
CONC = MG_TO_NG / L_TO_ML  # mg/L -> ng/mL


# symbol in hours system -> (symbol in minutes system, numeric factor), all hand-written.
SCALES = {
    "L/h": ("mL/min", L_TO_ML / H_TO_MIN), "L": ("mL", L_TO_ML), "1/h": ("1/min", 1.0 / H_TO_MIN),
    "mg/L": ("ng/mL", CONC), "1": ("1", 1.0),
}


def to_minutes_system(model):
    model = copy.deepcopy(model)
    sm = model["scientific_model"]
    for section in ("parameters", "individual_parameters"):
        for item in sm[section]:
            symbol, factor = SCALES[item["unit"]["symbol"]]
            item["unit"] = {"symbol": symbol}
            if section == "parameters":
                item["value"] *= factor
    sm["endpoints"][0]["unit"] = {"symbol": "ng/mL"}
    return model


def events_to_minutes(events):
    events = copy.deepcopy(events)
    events["units"] = {"time": "min", "amount": "ng", "concentration": "ng/mL"}
    for record in events["records"]:
        record["time"] *= H_TO_MIN
        if record.get("amount") is not None:
            record["amount"] *= MG_TO_NG
        if record.get("value") is not None:
            record["value"] *= CONC
        if record.get("rate") is not None:
            record["rate"] *= MG_TO_NG / H_TO_MIN
        if record.get("duration") is not None:
            record["duration"] *= H_TO_MIN
    return events


def simulate(model, events, name):
    directory = OUT / "fixtures" / "equivalence"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.model.json").write_bytes(json.dumps(model, indent=1).encode())
    (directory / f"{name}.events.json").write_bytes(json.dumps(events, indent=1).encode())
    result = run(["simulate", str(directory / f"{name}.model.json"), str(directory / f"{name}.events.json"),
                  "--no-random-effects", "--no-residual-noise"])
    return result


def observed(result):
    rows = [r for r in json.loads(result.stdout) if r["record_state"] == "observed"]
    return [(r["subject"], r["time"], r["prediction"]) for r in rows]


def equivalence():
    hours_model = with_endpoint_unit(ORAL, "mg/L")
    minutes_model = to_minutes_system(hours_model)
    minutes_events = events_to_minutes(ORAL_EVENTS)
    hours = simulate(hours_model, ORAL_EVENTS, "hours")
    minutes = simulate(minutes_model, minutes_events, "minutes")
    assert hours.returncode == 0 and minutes.returncode == 0, (hours.stderr, minutes.stderr)
    h_rows, m_rows = observed(hours), observed(minutes)
    points = []
    for (subject, t_h, c_h), (_, t_m, c_m) in zip(h_rows, m_rows):
        points.append({"subject": subject, "time_h": t_h, "time_min": t_m,
                       "concentration_mg_per_L": c_h, "concentration_ng_per_mL": c_m,
                       "relative_difference": abs(c_m / CONC / c_h - 1.0)})
    cross_a = simulate(hours_model, minutes_events, "hours_model_minutes_events")
    cross_b = simulate(minutes_model, ORAL_EVENTS, "minutes_model_hours_events")
    # The control: relabel minute-recorded times as hours without converting the numbers. The
    # units then agree, so nothing rejects it — and the physics is wrong.
    relabelled = copy.deepcopy(ORAL_EVENTS)
    for record in relabelled["records"]:
        record["time"] *= H_TO_MIN
    relabelled_run = simulate(hours_model, relabelled, "hours_model_relabelled_events")
    wrong = observed(relabelled_run)
    unconverted = [abs(c_w / c_h - 1.0) for (_, _, c_w), (_, _, c_h) in zip(wrong, h_rows)]
    return {
        "points": points,
        "max_relative_difference_after_conversion": max(p["relative_difference"] for p in points),
        "cross_pairing": {
            "hours_model_minutes_events": {"rejected": cross_a.returncode != 0,
                                            "message": (cross_a.stderr.strip().splitlines() or [""])[-1]},
            "minutes_model_hours_events": {"rejected": cross_b.returncode != 0,
                                            "message": (cross_b.stderr.strip().splitlines() or [""])[-1]},
        },
        "unconverted_control": {
            "accepted": relabelled_run.returncode == 0,
            "max_relative_error": max(unconverted), "mean_relative_error": sum(unconverted) / len(unconverted),
        },
    }


# ---------------------------------------------------------------------------------- fit invariance
def fit_invariance():
    base = with_endpoint_unit(load("validation/basic/fixtures/simple_initial.model.json"), "mg/L")
    events = load("validation/basic/fixtures/simple_population.events.json")
    directory = OUT / "fixtures" / "fit"
    directory.mkdir(parents=True, exist_ok=True)
    systems = {"h_mg_per_L": (base, events),
               "min_ng_per_mL": (to_minutes_system(base), events_to_minutes(events))}
    fits = {}
    for name, (model, ev) in systems.items():
        (directory / f"{name}.model.json").write_bytes(json.dumps(model, indent=1).encode())
        (directory / f"{name}.events.json").write_bytes(json.dumps(ev, indent=1).encode())
        result = run(["fit", str(directory / f"{name}.model.json"), str(directory / f"{name}.events.json"),
                      "--no-uncertainty", "--max-iterations", "60"], check=True)
        fits[name] = json.loads(result.stdout)
    h, m = fits["h_mg_per_L"], fits["min_ng_per_mL"]
    n_obs = sum(1 for r in events["records"] if r["kind"] == "observation")
    rows = []
    for ph, pm in zip(h["model"]["parameters"], m["model"]["parameters"]):
        factor = SCALES[ph["unit"]["symbol"]][1]
        rows.append({"id": ph["id"], "unit_h": ph["unit"]["symbol"], "unit_min": pm["unit"]["symbol"],
                     "value_h": ph["value"], "value_min": pm["value"], "expected_factor": factor,
                     "relative_difference": abs(pm["value"] / (ph["value"] * factor) - 1.0)})
    omega_h = h["model"]["random_effects"][0]["covariance"]
    omega_m = m["model"]["random_effects"][0]["covariance"]
    omega_diff = max(abs(a - b) for ra, rb in zip(omega_h, omega_m) for a, b in zip(ra, rb))
    delta = m["objective"] - h["objective"]
    return {
        "optimizer": h["optimizer"], "converged": {"h_mg_per_L": h["converged"], "min_ng_per_mL": m["converged"]},
        "iterations": {"h_mg_per_L": len(h["iterations"]), "min_ng_per_mL": len(m["iterations"])},
        "parameters": rows, "max_omega_absolute_difference": omega_diff,
        "objective": {"h_mg_per_L": h["objective"], "min_ng_per_mL": m["objective"], "difference": delta,
                      "n_observations": n_obs, "jacobian_ln_scale": math.log(CONC),
                      "difference_over_n_ln_scale": delta / (n_obs * math.log(CONC))},
    }


def main():
    OUT.joinpath("reports").mkdir(parents=True, exist_ok=True)
    reports = {
        "conversion_table": conversion_table(),
        "rejection_cases": rejection_cases(),
        "equivalence": equivalence(),
        "fit_invariance": fit_invariance(),
    }
    for name, value in reports.items():
        (OUT / "reports" / f"{name}.json").write_bytes((json.dumps(value, indent=1) + "\n").encode())
    bad = [c["id"] for c in reports["rejection_cases"] if not c["passed"]]
    disagree = [r for r in reports["conversion_table"] if not r["agree"]]
    print(f"conversion pairs: {len(reports['conversion_table']) - len(disagree)}/{len(reports['conversion_table'])} agree; "
          f"cases: {len(reports['rejection_cases']) - len(bad)}/{len(reports['rejection_cases'])} as expected"
          + (f"; FAILED: {bad}" if bad else ""))
    if bad or disagree:
        sys.exit(1)


if __name__ == "__main__":
    main()
