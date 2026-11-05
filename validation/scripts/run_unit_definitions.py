#!/usr/bin/env python3
"""Declared unit definitions evidence (issue #240), run through the real `mantra` CLI.

`python3 validation/scripts/run_unit_definitions.py .` (binary: $MANTRA_BIN or
./target/release/mantra). Writes reports under validation/units/reports/, which `plot_units.py`
turns into the "Declared definitions" figures and tables of validation/units/README.md:

1. `definitions_conversions.json`: `mantra units --unit-definitions` against an independent
   exact-rational oracle. The oracle has its own atom table, molar masses and equivalences, and its
   own path rule; it shares no code or data with the engine.
2. `definitions_cases.json`: adversarial models, bindings, definitions and model/data pairs. Each
   states the substring its refusal must contain, or that it is accepted (a control). A case
   accepted when it should be refused, or refused for another reason, is recorded as a failure.
3. `definitions_mass_molar.json`: one CSV bound by a mass profile and by a molar profile through
   the declared molar mass, each fitted by the default `rtr` with its own authoring of one model.
   The optimum is invariant: `SIGMA_ADD` scales by `1e6/M`, and the objective moves by exactly
   `n_obs * ln(1e6/M)`.
4. `definitions_parent_metabolite.json`: a `generic_ode` with the parent in mg of morphine and the
   metabolite in nmol of M6G, linked by `conversion_factor`, against an all-molar authoring.
5. `definitions_potency.json`: an effect driven by morphine and hydromorphone concentrations summed
   in morphine equivalents. The data are simulated with the declared factor of 4. The fits are
   the declared-factor model, an estimated potency started at 2 (which should recover 4), and a
   naive control that counts hydromorphone as morphine (potency held at 1).
"""
import copy
import csv
import io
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
FIXTURES = OUT / "fixtures" / "definitions"
OPIOIDS = ROOT / "fixtures" / "opioids.unit-definitions.json"


def run(args, check=False):
    result = subprocess.run([BIN, *args], capture_output=True, text=True, cwd=ROOT)
    if check and result.returncode != 0:
        raise RuntimeError(f"mantra {' '.join(args)} failed:\n{result.stderr}")
    return result


def last_line(result):
    return (result.stderr.strip().splitlines() or [""])[-1]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, (dict, list)):
        path.write_bytes((json.dumps(value, indent=1) + "\n").encode())
    else:
        path.write_bytes(value.encode())
    return path


def rel(path):
    return str(path.relative_to(ROOT))


def load(path):
    return json.loads((ROOT / path).read_text())


# ------------------------------------------------------------------- 1. the independent oracle
# Atom -> (kind, exact scale): masses in grams, amounts in moles, volumes in litres, times in hours.
ATOMS = {
    "g": ("mass", Fraction(1)), "mg": ("mass", Fraction(1, 10**3)),
    "ug": ("mass", Fraction(1, 10**6)), "ng": ("mass", Fraction(1, 10**9)),
    "mol": ("amount", Fraction(1)), "mmol": ("amount", Fraction(1, 10**3)),
    "umol": ("amount", Fraction(1, 10**6)), "nmol": ("amount", Fraction(1, 10**9)),
    "L": ("volume", Fraction(1)), "dL": ("volume", Fraction(1, 10)),
    "mL": ("volume", Fraction(1, 10**3)),
    "h": ("time", Fraction(1)), "min": ("time", Fraction(1, 60)),
}
# The oracle's own table, typed in from the same published values, not read from the fixture.
MOLAR_MASS = {"morphine": Fraction("285.34"), "hydromorphone": Fraction("285.34"),
              "oxycodone": Fraction("315.36"), "creatinine": Fraction("113.12")}
EQUIVALENCE = {("hydromorphone", "morphine"): (Fraction(4), "mass"),
               ("oxycodone", "morphine"): (Fraction(3, 2), "mass")}


def oracle_parse(symbol):
    """`a{s}.b/c` over ATOMS: (substance or None, its atom kind, its scale, the rest's kinds and
    scale). At most one annotated atom, in the numerator; `/` binds to the next factor only."""
    substance, kind, scale, rest, rest_scale = None, None, Fraction(1), [], Fraction(1)
    sign, token, tokens = 1, "", []
    for ch in symbol + "/":
        if ch in "./":
            tokens.append((sign, token))
            token, sign = "", (1 if ch == "." else -1)
        else:
            token += ch
    for sgn, tok in tokens:
        name, _, annotation = tok.partition("{")
        atom_kind, atom_scale = ATOMS[name]
        if annotation:
            assert sgn == 1 and substance is None, symbol
            substance, kind, scale = annotation.rstrip("}"), atom_kind, atom_scale
        else:
            rest.append((atom_kind, sgn))
            rest_scale *= atom_scale**sgn
    return substance, kind, scale, sorted(rest), rest_scale


def oracle_factor(source, target):
    """The exact factor, or None where no declared path exists."""
    x, kx, sx, rest_x, rx = oracle_parse(source)
    y, ky, sy, rest_y, ry = oracle_parse(target)
    if rest_x != rest_y or (x is None) != (y is None):
        return None
    if x is None:
        return None if kx != ky else sx / sy * rx / ry
    value, state = sx, kx  # one unit of `source`'s substance atom, in grams or moles of x

    def to_state(v, substance, frm, to):
        if frm == to:
            return v
        return v / MOLAR_MASS[substance] if to == "amount" else v * MOLAR_MASS[substance]

    if x != y:
        if (x, y) in EQUIVALENCE:
            factor, basis = EQUIVALENCE[(x, y)]
        elif (y, x) in EQUIVALENCE:
            factor, basis = EQUIVALENCE[(y, x)]
            factor = 1 / factor
        else:
            return None
        value = to_state(value, x, state, basis) * factor
        state = basis
    value = to_state(value, y, state, ky)
    return value / sy * rx / ry


CONVERSION_PAIRS = [
    ("mg{morphine}", "nmol{morphine}"), ("nmol{morphine}", "mg{morphine}"),
    ("ng{morphine}/mL", "nmol{morphine}/L"), ("mg{morphine}", "ug{morphine}"),
    ("mg{hydromorphone}", "mg{morphine}"), ("mg{morphine}", "mg{hydromorphone}"),
    ("mg{hydromorphone}/h", "ug{morphine}/min"), ("mg{oxycodone}", "umol{morphine}"),
    ("umol{morphine}", "mg{oxycodone}"), ("mg{creatinine}/dL", "umol{creatinine}/L"),
    ("umol{creatinine}/L", "mg{creatinine}/dL"),
    # No declared path: both the engine and the oracle must refuse.
    ("mg{hydromorphone}", "mg{oxycodone}"), ("mg{morphine}", "nmol"), ("mg", "nmol{morphine}"),
    ("mg{creatinine}", "mg{morphine}"),
]


def conversions():
    rows = []
    for source, target in CONVERSION_PAIRS:
        engine = json.loads(run(["units", source, "--to", target, "--unit-definitions",
                                 rel(OPIOIDS)], check=True).stdout)
        oracle = oracle_factor(source, target)
        conversion = engine.get("conversion")
        row = {"from": source, "to": target,
               "engine_factor": conversion["factor"] if conversion else None,
               "engine_basis": conversion["basis"] if conversion else None,
               "engine_steps": len(conversion.get("steps", [])) if conversion else None,
               "engine_refusal": engine.get("conversion_error"),
               "oracle_factor": None if oracle is None else float(oracle)}
        if oracle is not None and conversion:
            row["relative_error"] = abs(conversion["factor"] / float(oracle) - 1.0)
            row["agree"] = row["relative_error"] < 1e-12
        else:
            row["relative_error"] = None
            row["agree"] = (oracle is None) and (conversion is None)
        rows.append(row)
    creatinine = next(r for r in rows if r["from"] == "mg{creatinine}/dL")
    return {"pairs": rows,
            "creatinine_clinical": {"exact": creatinine["oracle_factor"], "clinical": 88.4,
                                    "relative_difference": abs(88.4 / creatinine["oracle_factor"] - 1.0)}}


# ------------------------------------------------------------------- shared authoring helpers
def fixed(i):
    return {"op": "fixed", "id": i}


def ind(i):
    return {"op": "individual", "id": i}


def state(i):
    return {"op": "state", "id": i}


def cov(i):
    return {"op": "covariate", "id": i}


def const(v):
    return {"op": "constant", "value": v}


def mul(*args):
    return {"op": "multiply", "args": list(args)}


def add(*args):
    return {"op": "add", "args": list(args)}


def sub(a, b):
    return {"op": "subtract", "left": a, "right": b}


def div(a, b):
    return {"op": "divide", "numerator": a, "denominator": b}


def cf(source, target):
    return {"op": "conversion_factor", "from": {"symbol": source}, "to": {"symbol": target}}


def exp_eta(i):
    return {"op": "exp", "arg": {"op": "random_effect", "id": i}}


def param(i, value, unit, role="structural"):
    return {"id": i, "value": value, "unit": {"symbol": unit}, "domain": "positive", "role": role}


def package(model):
    return {"schema_version": "mantra.model-package/v1alpha5", "scientific_model": model,
            "data_bindings": [], "capability_requirements": []}


ORAL = load("fixtures/one_compartment_oral.model.json")


def oral_with(x=None, unit=None, extra=(), definitions=True):
    model = copy.deepcopy(ORAL)
    sm = model["scientific_model"]
    if definitions:
        sm["unit_definitions"] = load(rel(OPIOIDS))
    for p in extra:
        sm["parameters"].append(param(*p))
    if x is not None:
        sm["individual_parameters"].append({"id": "X", "unit": {"symbol": unit}, "expression": x})
    return model


# ------------------------------------------------------------------- 2. adversarial cases
def case_model(ident, description, model, expected, check=None):
    path = write(FIXTURES / "cases" / f"{ident}.model.json", model)
    result = run(["inspect-model", rel(path)])
    return ident, "model", description, result, expected, check


def case_units(ident, description, source, target, definitions, expected):
    path = write(FIXTURES / "cases" / f"{ident}.unit-definitions.json", definitions)
    result = run(["units", source, "--to", target, "--unit-definitions", rel(path)])
    if result.returncode == 0:
        report = json.loads(result.stdout)
        if "conversion_error" in report:
            result = subprocess.CompletedProcess(result.args, 1, result.stdout,
                                                 report["conversion_error"])
    return ident, "definitions", description, result, expected, None


def oral_csv_profile(amount, concentration, rate, factor, digest=None):
    profile = load("fixtures/one_compartment_oral.binding.json")
    profile["units"]["amount"] = {"source_unit": amount[0], "canonical_unit": amount[1], "factor": factor}
    profile["units"]["concentration"] = {"source_unit": concentration[0],
                                         "canonical_unit": concentration[1], "factor": factor}
    profile["units"]["rate"] = {"source_unit": rate[0], "canonical_unit": rate[1], "factor": factor}
    if digest is not None:
        profile["unit_definitions"] = {"digest": digest}
    return profile


def case_bind(ident, description, profile, definitions, expected):
    path = write(FIXTURES / "cases" / f"{ident}.binding.json", profile)
    args = ["bind-data", "fixtures/one_compartment_oral.csv", "--binding", rel(path)]
    if definitions is not None:
        args += ["--unit-definitions", rel(definitions)]
    return ident, "binding", description, run(args), expected, None


def case_boundary(ident, description, model, events, expected):
    model_path = write(FIXTURES / "cases" / f"{ident}.model.json", model)
    events_path = write(FIXTURES / "cases" / f"{ident}.events.json", events)
    result = run(["simulate", rel(model_path), rel(events_path), "--no-random-effects",
                  "--no-residual-noise"])
    return ident, "boundary", description, result, expected, None


def digest_of(path):
    return json.loads(run(["units", "mg", "--unit-definitions", rel(path)], check=True).stdout)[
        "unit_definitions"]


def molar_oral_model():
    """The oral fixture in nmol of morphine per litre, with the opioid definitions embedded."""
    model = oral_with()
    sm = model["scientific_model"]
    for p in sm["parameters"]:
        if p["id"] == "SIGMA_ADD":
            p["unit"] = {"symbol": "nmol{morphine}/L"}
    sm["endpoints"][0]["unit"] = {"symbol": "nmol{morphine}/L"}
    return model


def molar_oral_events(definitions):
    events = load("fixtures/one_compartment_oral.events.json")
    events["units"] = {"time": "h", "amount": "nmol{morphine}", "concentration": "nmol{morphine}/L"}
    events["unit_definitions"] = definitions
    return events


def cases():
    opioids = load(rel(OPIOIDS))
    digest = digest_of(OPIOIDS)
    doses = [("MOR", 10.0, "mg{morphine}"), ("HYD", 2.0, "mg{hydromorphone}"),
             ("OXY", 5.0, "mg{oxycodone}"), ("PLAIN", 1.0, "mg"),
             ("POT", 4.0, "mg{morphine}/mg{hydromorphone}")]
    morphine_moved = copy.deepcopy(opioids)
    morphine_moved["substances"][0]["molar_mass"]["value"] = 285.0
    in_litres = copy.deepcopy(opioids)
    in_litres["substances"][3]["molar_mass"]["unit"] = {"symbol": "g/L"}
    duplicate = copy.deepcopy(opioids)
    duplicate["substances"].append(copy.deepcopy(duplicate["substances"][1]))
    per_mg = 1e6 / 285.34
    molar = ((("mg{morphine}", "nmol{morphine}")), ("mg{morphine}/L", "nmol{morphine}/L"),
             ("mg{morphine}/h", "nmol{morphine}/h"))
    specs = [
        case_model("two_substances_add", "morphine mg + hydromorphone mg in one expression",
                   oral_with(add(fixed("MOR"), fixed("HYD")), "mg{morphine}", doses),
                   "individual parameter X"),
        case_model("tagged_plus_untagged", "morphine mg + an untagged mg",
                   oral_with(add(fixed("MOR"), fixed("PLAIN")), "mg{morphine}", doses),
                   "individual parameter X"),
        case_model("molar_factor_on_another_substance",
                   "oxycodone mg times morphine's mg -> nmol factor, declared nmol of oxycodone",
                   oral_with(mul(fixed("OXY"), cf("mg{morphine}", "nmol{morphine}")),
                             "nmol{oxycodone}", doses), "individual parameter X"),
        case_model("molar_factor_on_untagged", "an untagged mg times morphine's mg -> nmol factor",
                   oral_with(mul(fixed("PLAIN"), cf("mg{morphine}", "nmol{morphine}")), "nmol", doses),
                   "individual parameter X"),
        case_model("conversion_over_undeclared_substance", "conversion_factor from mg{codeine}",
                   oral_with(mul(fixed("MOR"), cf("mg{codeine}", "mg{morphine}")), "mg{morphine}", doses),
                   "conversion_factor"),
        case_model("conversion_between_non_references",
                   "conversion_factor hydromorphone -> oxycodone (two non-reference substances)",
                   oral_with(mul(fixed("HYD"), cf("mg{hydromorphone}", "mg{oxycodone}")),
                             "mg{oxycodone}", doses), "no equivalence is declared"),
        case_model("conversion_without_definitions", "a molar conversion_factor with no definitions",
                   oral_with(mul(fixed("V"), cf("mg{morphine}", "nmol{morphine}")), "L", (),
                             definitions=False), "conversion_factor"),
        case_model("annotation_after_a_volume", "`umol/L{creatinine}`: the substance follows a litre",
                   oral_with(const(1.0), "umol/L{creatinine}"), "attach it to the mass or amount atom"),
        case_units("molar_mass_in_g_per_litre", "a molar mass declared in g/L",
                   "mg{creatinine}", "umol{creatinine}", in_litres, "not a mass per amount of substance"),
        case_units("duplicate_substance", "hydromorphone declared twice", "mg", "ug", duplicate,
                   "declared twice"),
        case_bind("binding_factor_contradicts_molar_mass",
                  "a molar binding whose factor is 1e6/285 (the definitions say 285.34)",
                  oral_csv_profile(*molar, factor=1e6 / 285.0, digest=digest), OPIOIDS,
                  "but the units imply"),
        case_bind("binding_mass_to_moles_without_definitions",
                  "mg -> nmol with no unit definitions in scope",
                  oral_csv_profile(("mg", "nmol"), ("mg/L", "nmol/L"), ("mg/h", "nmol/h"), per_mg),
                  None, "no unit definitions are in scope"),
        case_bind("binding_digest_mismatch", "the profile names the opioid digest; another document is supplied",
                  oral_csv_profile(*molar, factor=per_mg, digest=digest),
                  write(FIXTURES / "cases" / "morphine_moved.unit-definitions.json", morphine_moved),
                  "but the supplied document is"),
        case_bind("binding_definitions_not_supplied", "the profile names definitions that were not supplied",
                  oral_csv_profile(*molar, factor=per_mg, digest=digest), None, "which were not supplied"),
        case_boundary("model_and_events_definitions_disagree",
                      "the model and its events declare morphine's molar mass differently",
                      molar_oral_model(), molar_oral_events(morphine_moved), "disagree"),
        case_boundary("events_in_another_substance", "events in nmol of oxycodone against a morphine model",
                      molar_oral_model(), {**molar_oral_events(opioids), "units": {
                          "time": "h", "amount": "nmol{oxycodone}", "concentration": "nmol{oxycodone}/L"}},
                      "concentration"),
        # Controls: accepted, and what they report.
        case_model("control_undeclared_annotation_is_listed", "`L{tank}`: no declared substance",
                   oral_with(mul(fixed("V"), const(2.0)), "L{tank}"), None,
                   lambda r: r["units"]["ignored_annotations"] == ["individual parameter X: `{tank}` in `L{tank}`"]),
        case_model("control_estimated_potency", "MOR + POT * HYD with POT in mg{morphine}/mg{hydromorphone}",
                   oral_with(add(fixed("MOR"), mul(fixed("POT"), fixed("HYD"))), "mg{morphine}", doses),
                   None, lambda r: r["units"]["unit_definitions"] == digest),
        case_model("control_declared_equivalence", "MOR + HYD * conversion_factor(mg{hydromorphone}, mg{morphine})",
                   oral_with(add(fixed("MOR"), mul(fixed("HYD"), cf("mg{hydromorphone}", "mg{morphine}"))),
                             "mg{morphine}", doses), None, None),
        case_bind("control_molar_binding", "the molar binding with the declared factor 1e6/285.34",
                  oral_csv_profile(*molar, factor=per_mg, digest=digest), OPIOIDS, None),
        case_boundary("control_molar_model_and_events", "a molar morphine model against molar morphine events",
                      molar_oral_model(), molar_oral_events(opioids), None),
    ]
    rows = []
    for ident, category, description, result, expected, check in specs:
        accepted = result.returncode == 0
        message = "" if accepted else last_line(result)
        if expected is None:
            passed = accepted and (check is None or check(json.loads(result.stdout)))
        else:
            passed = (not accepted) and expected in message
        rows.append({"id": ident, "category": "control" if expected is None else category,
                     "description": description,
                     "expected": "accepted" if expected is None else f"refused: {expected}",
                     "outcome": "accepted" if accepted else "refused", "message": message,
                     "passed": passed})
    return rows


# ------------------------------------------------------------------- 3. mass vs molar authoring
def population_csv():
    """`validation/basic`'s simulated population as one long-form CSV."""
    events = load("validation/basic/fixtures/simple_population.events.json")
    buffer = io.StringIO()
    out = csv.writer(buffer, lineterminator="\n")
    out.writerow(["ID", "TIME", "EVID", "AMT", "DV", "MDV", "CENS", "LLOQ", "ORDER"])
    for r in events["records"]:
        if r["kind"] == "dose":
            out.writerow([r["subject"], r["time"], 1, r["amount"], "", 1, 0, "", r["order"]])
        else:
            out.writerow([r["subject"], r["time"], 0, "", r["value"], 0, 0, "", ""])
    return buffer.getvalue(), sum(1 for r in events["records"] if r["kind"] == "observation")


def fit(model_path, events_path, extra=()):
    result = run(["fit", rel(model_path), rel(events_path), *extra], check=True)
    return json.loads(result.stdout)


def mass_molar():
    directory = FIXTURES / "mass_molar"
    text, n_obs = population_csv()
    source = write(directory / "population.csv", text)
    per_mg = 1e6 / 285.34
    digest = digest_of(OPIOIDS)
    profiles = {
        "mass": oral_csv_profile(("mg", "mg"), ("mg/L", "mg/L"), ("mg/h", "mg/h"), 1.0),
        "molar": oral_csv_profile(("mg{morphine}", "nmol{morphine}"),
                                  ("mg{morphine}/L", "nmol{morphine}/L"),
                                  ("mg{morphine}/h", "nmol{morphine}/h"), per_mg, digest),
    }
    base = load("validation/basic/fixtures/simple_initial.model.json")
    base["scientific_model"]["endpoints"][0]["unit"] = {"symbol": "mg/L"}
    molar_model = copy.deepcopy(base)
    sm = molar_model["scientific_model"]
    sm["unit_definitions"] = load(rel(OPIOIDS))
    sm["endpoints"][0]["unit"] = {"symbol": "nmol{morphine}/L"}
    for p in sm["parameters"]:
        if p["id"] == "SIGMA_ADD":
            p["unit"] = {"symbol": "nmol{morphine}/L"}
            p["value"] *= per_mg
    models = {"mass": base, "molar": molar_model}
    fits, bindings = {}, {}
    for name in ("mass", "molar"):
        profile = write(directory / f"{name}.binding.json", profiles[name])
        events = directory / f"{name}.events.json"
        report = directory / f"{name}.binding-report.json"
        args = ["bind-data", rel(source), "--binding", rel(profile), "--output", rel(events),
                "--report-output", rel(report)]
        if name == "molar":
            args += ["--unit-definitions", rel(OPIOIDS)]
        run(args, check=True)
        bindings[name] = json.loads(report.read_text())
        model = write(directory / f"{name}.model.json", models[name])
        fits[name] = fit(model, events, ["--no-uncertainty", "--max-iterations", "60"])
    a, b = fits["mass"], fits["molar"]
    rows = []
    for pa, pb in zip(a["model"]["parameters"], b["model"]["parameters"]):
        factor = per_mg if pa["id"] == "SIGMA_ADD" else 1.0
        rows.append({"id": pa["id"], "unit_mass": pa["unit"]["symbol"], "unit_molar": pb["unit"]["symbol"],
                     "value_mass": pa["value"], "value_molar": pb["value"], "expected_factor": factor,
                     "relative_difference": abs(pb["value"] / (pa["value"] * factor) - 1.0)})
    omega_a = a["model"]["random_effects"][0]["covariance"]
    omega_b = b["model"]["random_effects"][0]["covariance"]
    amount = next(c for c in bindings["molar"]["conversions"] if c["quantity"] == "amount")
    delta = b["objective"] - a["objective"]
    return {
        "optimizer": a["optimizer"], "converged": {"mass": a["converged"], "molar": b["converged"]},
        "iterations": {"mass": len(a["iterations"]), "molar": len(b["iterations"])},
        "binding": {"unit_definitions": bindings["molar"].get("unit_definitions"),
                    "amount_conversion": amount},
        "parameters": rows,
        "max_omega_absolute_difference": max(abs(x - y) for ra, rb in zip(omega_a, omega_b)
                                             for x, y in zip(ra, rb)),
        "objective": {"mass": a["objective"], "molar": b["objective"], "difference": delta,
                      "n_observations": n_obs, "ln_factor": math.log(per_mg),
                      "difference_over_n_ln_factor": delta / (n_obs * math.log(per_mg))},
    }


# ------------------------------------------------------------------- 4. parent and metabolite
M6G = {"schema_version": "mantra.unit-definitions/v1alpha1",
       "description": "Morphine and morphine-6-glucuronide for the issue #240 parent/metabolite example.",
       "substances": [
           {"id": "morphine", "molar_mass": {"value": 285.34, "unit": {"symbol": "g/mol"}},
            "source": "C17H19NO3, standard atomic weights"},
           {"id": "M6G", "molar_mass": {"value": 461.46, "unit": {"symbol": "g/mol"}},
            "source": "C23H27NO9, standard atomic weights"}]}


def parent_metabolite_model(molar_parent):
    amount = "nmol{morphine}" if molar_parent else "mg{morphine}"
    to_metabolite = (mul(div(fixed("CLM"), fixed("V")), state("Central"), fixed("STOICH"))
                     if molar_parent else
                     mul(div(fixed("CLM"), fixed("V")), state("Central"),
                         cf("mg{morphine}", "nmol{morphine}"), fixed("STOICH")))
    sigma_parent = 0.002 * (1e6 / 285.34 if molar_parent else 1.0)
    return package({
        "id": f"morphine-m6g-{'molar' if molar_parent else 'mass'}",
        "unit_definitions": M6G,
        "parameters": [
            param("KA", 1.2, "1/h"), param("CL", 30.0, "L/h"), param("CLM", 15.0, "L/h"),
            param("V", 200.0, "L"), param("CLMET", 6.0, "L/h"), param("VM", 25.0, "L"),
            param("STOICH", 1.0, "nmol{M6G}/nmol{morphine}"),
            param("SIGMA_P", sigma_parent, f"{amount}/L", "residual"),
            param("SIGMA_M", 5.0, "nmol{M6G}/L", "residual")],
        "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]}],
        "individual_parameters": [{"id": "CL_i", "unit": {"symbol": "L/h"},
                                   "expression": mul(fixed("CL"), exp_eta("ETA_CL"))}],
        "components": [{
            "kind": "generic_ode", "id": "PKM", "compartments": ["Gut", "Central", "Met"],
            "derivatives": [
                {"op": "negate", "arg": mul(fixed("KA"), state("Gut"))},
                sub(mul(fixed("KA"), state("Gut")),
                    mul(div(add(ind("CL_i"), fixed("CLM")), fixed("V")), state("Central"))),
                sub(to_metabolite, mul(div(fixed("CLMET"), fixed("VM")), state("Met")))],
            "dosing": {"mode": "routes", "extravascular": {"kind": "direct", "compartment": "Gut"}},
            "state_units": {"Gut": {"symbol": amount}, "Central": {"symbol": amount},
                            "Met": {"symbol": "nmol{M6G}"}}}],
        "endpoints": [
            {"id": "PARENT", "component": "PKM", "prediction": {"output": {"id": "CP"}},
             "unit": {"symbol": f"{amount}/L"},
             "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_P"}},
            {"id": "METABOLITE", "component": "PKM", "prediction": {"output": {"id": "CM"}},
             "unit": {"symbol": "nmol{M6G}/L"},
             "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_M"}}],
        "interface": {"outputs": [
            {"id": "CP", "unit": {"symbol": f"{amount}/L"}, "expression": div(state("Central"), fixed("V"))},
            {"id": "CM", "unit": {"symbol": "nmol{M6G}/L"}, "expression": div(state("Met"), fixed("VM"))}]},
    })


def parent_metabolite_events(molar_parent):
    dose = 10.0 * (1e6 / 285.34 if molar_parent else 1.0)
    amount = "nmol{morphine}" if molar_parent else "mg{morphine}"
    records, row = [], 0
    for s in range(1, 4):
        subject = f"pm-{s:02d}"
        records.append({"subject": subject, "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
                        "administration": "extravascular", "amount": dose * s})
        row += 1
        for t in (0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24):
            for endpoint in ("PARENT", "METABOLITE"):
                records.append({"subject": subject, "time": float(t), "order": None, "source_row": row,
                                "endpoint": endpoint, "kind": "observation", "value": 1.0})
                row += 1
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": amount, "concentration": f"{amount}/L"},
            "records": records}


def parent_metabolite():
    directory = FIXTURES / "parent_metabolite"
    write(directory / "morphine_m6g.unit-definitions.json", M6G)
    out = {}
    for name, molar in (("mass", False), ("molar", True)):
        model = write(directory / f"{name}.model.json", parent_metabolite_model(molar))
        events = write(directory / f"{name}.events.json", parent_metabolite_events(molar))
        sim = run(["simulate", rel(model), rel(events), "--no-random-effects", "--no-residual-noise"],
                  check=True)
        inspect = json.loads(run(["inspect-model", rel(model)], check=True).stdout)
        out[name] = {"rows": [r for r in json.loads(sim.stdout) if r["record_state"] == "observed"],
                     "backend": inspect["execution"], "units": inspect.get("units")}
    per_mg = 1e6 / 285.34
    points = []
    for a, b in zip(out["mass"]["rows"], out["molar"]["rows"]):
        endpoint = "PARENT" if len(points) % 2 == 0 else "METABOLITE"
        factor = per_mg if endpoint == "PARENT" else 1.0
        points.append({"subject": a["subject"], "time": a["time"], "endpoint": endpoint,
                       "mass_authoring": a["prediction"], "molar_authoring": b["prediction"],
                       "relative_difference": abs(b["prediction"] / (a["prediction"] * factor) - 1.0)})
    # The control: the metabolite fed the parent's milligrams as if they were nanomoles.
    control_model = parent_metabolite_model(False)
    control_model["scientific_model"]["components"][0]["derivatives"][2]["left"]["args"].pop(2)
    control = run(["inspect-model", rel(write(directory / "control_no_conversion.model.json", control_model))])
    by = {e: [p for p in points if p["endpoint"] == e] for e in ("PARENT", "METABOLITE")}
    return {"points": points,
            "max_relative_difference": {e: max(p["relative_difference"] for p in v) for e, v in by.items()},
            "units": out["mass"]["units"],
            "control_without_conversion": {"refused": control.returncode != 0, "message": last_line(control)}}


# ------------------------------------------------------------------- 5. potency in morphine equivalents
TRUE_POTENCY = 4.0


def concentration(dose_mg, v, ka, k, t):
    """One-compartment oral concentration in ng/mL from a dose in mg (bioavailability one)."""
    if t <= 0.0:
        return 0.0
    return dose_mg / v * ka / (ka - k) * (math.exp(-k * t) - math.exp(-ka * t)) * 1000.0


def potency_model(kind, start=TRUE_POTENCY):
    hydromorphone = mul(cov("CHYD"), cf("ng{hydromorphone}/mL", "ng{morphine}/mL")) if kind == "declared" \
        else mul(cov("CHYD"), fixed("POT"))
    parameters = [param("KE0", 0.6, "1/h"), param("E0", 6.0, "{score}"), param("EMAX", 0.8, "1"),
                  param("EC50", 30.0, "ng{morphine}/mL"), param("SIGMA", 0.3, "{score}", "residual")]
    if kind != "declared":
        parameters.append(param("POT", start, "mg{morphine}/mg{hydromorphone}"))
    return package({
        "id": f"morphine-equivalents-{kind}", "unit_definitions": load(rel(OPIOIDS)),
        "parameters": parameters,
        "random_effects": [{"id": "IIV", "effects": ["ETA_EC50", "ETA_E0"],
                            "covariance": [[0.09, 0.0], [0.0, 0.04]]}],
        "individual_parameters": [
            {"id": "EC50_i", "unit": {"symbol": "ng{morphine}/mL"}, "expression": mul(fixed("EC50"), exp_eta("ETA_EC50"))},
            {"id": "E0_i", "unit": {"symbol": "{score}"}, "expression": mul(fixed("E0"), exp_eta("ETA_E0"))}],
        "covariates": [{"id": "CMOR", "imputation": {"smooth": {"curve": "linear"}}},
                       {"id": "CHYD", "imputation": {"smooth": {"curve": "linear"}}}],
        "components": [{
            "kind": "generic_ode", "id": "PD", "compartments": ["Ce"],
            "derivatives": [mul(fixed("KE0"), sub(add(cov("CMOR"), hydromorphone), state("Ce")))],
            "dosing": {"mode": "routes", "iv": {"compartment": "Ce"}},
            "state_units": {"Ce": {"symbol": "ng{morphine}/mL"}}}],
        "endpoints": [{"id": "EFFECT", "component": "PD", "prediction": {"output": {"id": "EFFECT"}},
                       "unit": {"symbol": "{score}"},
                       "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}],
        "interface": {
            "inputs": [{"id": "CMOR_IN", "covariate": "CMOR", "unit": {"symbol": "ng{morphine}/mL"}},
                       {"id": "CHYD_IN", "covariate": "CHYD", "unit": {"symbol": "ng{hydromorphone}/mL"}}],
            "outputs": [{"id": "EFFECT", "unit": {"symbol": "{score}"}, "expression": mul(
                ind("E0_i"), sub(const(1.0), div(mul(fixed("EMAX"), state("Ce")), add(ind("EC50_i"), state("Ce")))))}]},
    })


def potency_events():
    """36 subjects: a third on oral morphine, a third on oral hydromorphone, a third on both, with
    their concentrations recorded every half hour and the effect observed at nine times."""
    records, row = [], 0
    for s in range(36):
        subject = f"mme-{s + 1:02d}"
        arm = s % 3
        morphine = (10.0 + 5.0 * (s % 4)) if arm in (0, 2) else 0.0
        hydromorphone = (2.0 + 1.0 * (s % 4)) if arm in (1, 2) else 0.0
        for i in range(0, 49):
            t = 0.5 * i
            for order, (series, dose, v, ka, k) in enumerate((("CMOR", morphine, 250.0, 1.0, 0.25),
                                                              ("CHYD", hydromorphone, 200.0, 1.4, 0.3))):
                records.append({"subject": subject, "time": t, "order": order, "source_row": row,
                                "kind": "series_event", "series": series,
                                "value": round(concentration(dose, v, ka, k, t), 6)})
                row += 1
        for t in (0.5, 1, 2, 3, 4, 6, 8, 12, 24):
            # Each effect observation follows the concentrations recorded at its own time.
            records.append({"subject": subject, "time": float(t), "order": 2, "source_row": row,
                            "kind": "observation", "value": 0.0})
            row += 1
    declare = lambda i, unit: {"id": i, "value": {"type": "numeric", "unit": unit, "lower": 0.0},
                               "missingness": {"policy": "forbidden"}}
    return {"schema_version": "mantra.events/v1alpha5",
            "series": [declare("CMOR", "ng{morphine}/mL"), declare("CHYD", "ng{hydromorphone}/mL")],
            "records": records}


def held(ids):
    return {"schema_version": "mantra.held-parameter-request/v1alpha1",
            "held": [{"kind": "parameter", "id": i} for i in ids]}


def potency():
    directory = FIXTURES / "potency"
    truth = write(directory / "truth.model.json", potency_model("declared"))
    template = write(directory / "design.events.json", potency_events())
    simulated = json.loads(run(["simulate", rel(truth), rel(template), "--seed", "240",
                                "--with-variability"], check=True).stdout)["records"]
    events = potency_events()
    values = iter(r["simulated_observation"] for r in simulated)
    for record in events["records"]:
        if record["kind"] == "observation":
            record["value"] = next(values)
    data = write(directory / "population.events.json", events)
    fits = {}
    declared = write(directory / "declared.model.json", potency_model("declared"))
    fits["declared"] = fit(declared, data, ["--no-uncertainty"])
    estimated = write(directory / "estimated.model.json", potency_model("estimated", start=2.0))
    fits["estimated"] = fit(estimated, data)
    naive = write(directory / "naive.model.json", potency_model("estimated", start=1.0))
    naive_held = write(directory / "naive.held-request.json", held(["POT"]))
    fits["naive"] = fit(naive, data, ["--no-uncertainty", "--held-request", rel(naive_held)])
    truth_values = {p["id"]: p["value"] for p in potency_model("declared")["scientific_model"]["parameters"]}
    truth_values["POT"] = TRUE_POTENCY
    out = {}
    for name, result in fits.items():
        values = {p["id"]: p["value"] for p in result["model"]["parameters"]}
        entry = {"converged": result["converged"], "objective": result["objective"],
                 "parameters": {i: {"estimate": v, "truth": truth_values.get(i),
                                    "relative_error": abs(v / truth_values[i] - 1.0)}
                                for i, v in values.items() if i in truth_values}}
        uncertainty = result.get("uncertainty") or {}
        for summary in uncertainty.get("parameter_summaries", []):
            if summary["descriptor"]["parameter"] == "POT":
                # Wald on the log chart the fit steps in, mapped back: a positive interval.
                log, sd = summary["coordinate"]["estimate"], summary["coordinate"]["standard_deviation"]
                entry["potency_uncertainty"] = {
                    "qualified": uncertainty["qualification"]["qualified"],
                    "standard_error": summary["natural"]["standard_deviation"],
                    "interval_95": [math.exp(log - 1.959963984540054 * sd),
                                    math.exp(log + 1.959963984540054 * sd)],
                    "truth_inside": math.exp(log - 1.959963984540054 * sd) <= TRUE_POTENCY
                    <= math.exp(log + 1.959963984540054 * sd),
                    "z": (summary["natural"]["estimate"] - TRUE_POTENCY) / summary["natural"]["standard_deviation"]}
        out[name] = entry
    return {"true_potency": TRUE_POTENCY, "subjects": 36, "seed": 240, "fits": out,
            "declared_vs_naive_objective": fits["naive"]["objective"] - fits["declared"]["objective"]}


def main():
    OUT.joinpath("reports").mkdir(parents=True, exist_ok=True)
    reports = {
        "definitions_conversions": conversions(),
        "definitions_cases": cases(),
        "definitions_mass_molar": mass_molar(),
        "definitions_parent_metabolite": parent_metabolite(),
        "definitions_potency": potency(),
    }
    for name, value in reports.items():
        write(OUT / "reports" / f"{name}.json", value)
    bad = [c["id"] for c in reports["definitions_cases"] if not c["passed"]]
    disagree = [f"{r['from']} -> {r['to']}" for r in reports["definitions_conversions"]["pairs"] if not r["agree"]]
    pairs = reports["definitions_conversions"]["pairs"]
    print(f"definition conversions: {len(pairs) - len(disagree)}/{len(pairs)} agree; "
          f"cases: {len(reports['definitions_cases']) - len(bad)}/{len(reports['definitions_cases'])} as expected"
          + (f"; FAILED: {bad}" if bad else "") + (f"; DISAGREE: {disagree}" if disagree else ""))
    if bad or disagree:
        sys.exit(1)


if __name__ == "__main__":
    main()
