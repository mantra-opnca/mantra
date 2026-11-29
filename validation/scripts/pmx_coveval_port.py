"""PMX-CovEval's scenarios as MANTRA inputs (issue #318, Stage 8): bindings, base models, truth, ledger.

Reads the pinned upstream checkout (`fetch_pmx_coveval.py`) and writes, for each of the 127 scenarios,
what MANTRA needs to run it, without modifying upstream:

- a data binding profile (`mantra.data-binding/v1alpha2`) of the scenario's dataset as
  `derived_dataset` writes it (NONMEM's `.` as an empty cell, plus a file-order `ORDER` column): ID,
  TIME, EVID, AMT, DV, MDV, ORDER, the ADDL/II repeats (issue #364), CMT 1 as the depot's
  extravascular dose, and every
  baseline covariate column as a declared time-invariant covariate (the six 0/1 or 1/2 codes as
  categorical levels); a time-varying CLCR column (`TIMEVARCLCR`) is a declared series;
- the base model package (`mantra.model-package/v1alpha5`) transcribed from upstream's base NONMEM
  model (`BM_NONMEM/<scenario>.mod`): the same structure, parameters, initial estimates, random-effect
  covariance (diagonal or the declared block) and proportional error. strm_1 is a one-compartment
  oral `one_compartment_linear`; strm_2 a two-compartment oral `mammillary_linear`; strm_3 (Michaelis-
  Menten) and strm_4 (first-order plus Michaelis-Menten elimination) a `generic_ode` observed through a
  concentration output;
- the truth: each true parameter-covariate pair and its form, from `scenario_table.csv`;
- a ledger row: the family, and for PostRe whether the scenario is in scope or why not (a truth on a
  time-varying covariate is out of scope by name, issue #318 refusing series covariates).

`python3 validation/scripts/pmx_coveval_port.py . [--write]` checks (or writes) the committed
transforms in `validation/pmx_coveval/transforms/` and `ledger.json`.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fetch_pmx_coveval  # noqa: E402

# Upstream's covariate columns, their units and kinds. Units are UCUM; upstream does not state them,
# so they are read from the values and the usual clinical units (they enter no computation: every
# continuous candidate is centred and scaled on its own values).
CONTINUOUS = {
    "AGE": "a", "WEIGHT": "kg", "HEIGHT": "cm", "FAT": "kg", "SCR": "mg/dL", "ALT": "U/L",
    "AST": "U/L", "ALP": "U/L", "ALBUMIN": "g/dL", "BILIRUBIN": "mg/dL", "CLCR": "mL/min",
    "BMI": "kg/m2",
}
# Categorical codes and the reference level upstream's full models use (the level whose factor is 1).
CATEGORICAL = {
    "HISP": (["0", "1"], "0"), "WHITE": (["0", "1"], "0"), "AFRAMER": (["0", "1"], "0"),
    "ASIAN": (["0", "1"], "0"), "SEX": (["1", "2"], "2"), "OBESE": (["0", "1"], "0"),
}
SERIES = {"TIMEVARCLCR": "mL/min"}
# Upstream's parameter labels to MANTRA's population parameters, per structural model.
PARAMETERS = {
    "1": {"POP_V": "V", "POP_KA": "KA", "POP_CL": "CL"},
    "2": {"POP_V2": "V", "POP_V3": "VP", "POP_Q": "Q", "POP_KA": "KA", "POP_CL": "CL"},
    "3": {"POP_V1": "V", "POP_V2": "VP", "POP_Q": "Q", "POP_KA": "KA", "POP_VMAX": "VMAX", "POP_KM": "KM"},
    "4": {"POP_V1": "V", "POP_V2": "VP", "POP_Q": "Q", "POP_KA": "KA", "POP_CL": "CL", "POP_VMAX": "VMAX",
          "POP_KM": "KM"},
}
UNITS = {"V": "L", "VP": "L", "Q": "L/h", "KA": "1/h", "CL": "L/h", "VMAX": "mg/h", "KM": "mg/L"}
# Upstream's parameter targets in the scenario table (`covariates_<target>`).
TARGETS = {"elim": None, "centrvol": "V", "abs": "KA"}  # elim is CL, or VMAX for strm_3


def ind(name):
    return {"op": "individual", "id": name}


def state(name):
    return {"op": "state", "id": name}


def mul(*args):
    return {"op": "multiply", "args": list(args)}


def div(numerator, denominator):
    return {"op": "divide", "numerator": numerator, "denominator": denominator}


def parse_mod(text):
    """Thetas (label, value), the random effects in ETA order with their covariance, sigma, and which
    parameter each effect enters."""
    thetas = [(m.group(2), float(m.group(1))) for m in
              re.finditer(r"^\$THETA\s+\(0,([0-9.eE+-]+)\)\s*;\s*(\S+)", text, re.M)]
    order = {int(m.group(2)): m.group(1) for m in re.finditer(r"^(ETA_\w+)=ETA\((\d+)\)", text, re.M)}
    effects = [order[k] for k in sorted(order)]
    entered = {m.group(1): m.group(2) for m in
               re.finditer(r"^(\w+) = TV\w+\*EXP\((ETA_\w+)\)", text, re.M)}
    q = len(effects)
    omega = [[0.0] * q for _ in range(q)]
    lines = text.splitlines()
    position = 0
    groups = []
    k = 0
    while k < len(lines):
        line = lines[k]
        block = re.match(r"^\$OMEGA BLOCK\((\d+)\)", line)
        single = re.match(r"^\$OMEGA\s+([0-9.eE+-]+)", line)
        if block:
            n = int(block.group(1))
            values = []
            k += 1
            while len(values) < n * (n + 1) // 2:
                values.append(float(lines[k].split(";")[0].split()[0]))
                k += 1
            v = 0
            for i in range(n):
                for j in range(i + 1):
                    omega[position + i][position + j] = omega[position + j][position + i] = values[v]
                    v += 1
            groups.append(list(range(position, position + n)))
            position += n
            continue
        if single:
            omega[position][position] = float(single.group(1))
            groups.append([position])
            position += 1
        k += 1
    if position != q:
        raise ValueError(f"{q} effects but {position} Omega rows")
    sigma = float(re.search(r"^\$SIGMA\s+([0-9.eE+-]+)", text, re.M).group(1))
    return {"thetas": thetas, "effects": effects, "omega": omega, "sigma": sigma, "entered": entered,
            "groups": groups}


def base_model(name, strm, mod):
    """The base model package, transcribed from upstream's base NONMEM model."""
    labels = PARAMETERS[strm]
    population = {labels[label]: value for label, value in mod["thetas"]}
    if set(population) != set(labels.values()):
        raise ValueError(f"{name}: thetas {sorted(population)}")
    # Upstream's `X = TVX*EXP(ETA_..)` targets: the central volume is V, V1 or V2 by family (only the
    # central volume carries an effect), the others keep their names. Effects are renamed ETA_<parameter>.
    central = {"V": "V", "V1": "V", "V2": "V"}
    effect_of = {}
    rename = {}
    for target, eta in mod["entered"].items():
        parameter = central.get(target, target)
        effect_of[parameter] = rename[eta] = f"ETA_{parameter}"
    effects = [rename[e] for e in mod["effects"]]
    parameters = [{"id": p, "value": population[p], "unit": {"symbol": UNITS[p]}, "domain": "positive",
                   "role": "structural"} for p in labels.values()]
    parameters.append({"id": "SIGMA_PROP", "value": mod["sigma"] ** 0.5, "unit": {"symbol": "1"},
                       "domain": "positive", "role": "residual"})
    individual = []
    for p in labels.values():
        expression = {"op": "fixed", "id": p}
        if p in effect_of:
            expression = mul(expression, {"op": "exp", "arg": {"op": "random_effect", "id": effect_of[p]}})
        individual.append({"id": f"{p}_i", "unit": {"symbol": UNITS[p]}, "expression": expression})
    likelihood = {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}
    sm = {
        "id": f"pmx-coveval-{name}",
        "parameters": parameters,
        # Upstream's $OMEGA records: a diagonal record is an uncorrelated effect, a BLOCK estimates its
        # covariances; between records the covariance is a structural zero.
        "random_effects": [{"id": "IIV", "effects": effects, "covariance": mod["omega"],
                            "structure": {"kind": "block_diagonal",
                                          "blocks": [[effects[i] for i in g] for g in mod["groups"]]}}],
        "individual_parameters": individual,
    }
    if strm == "1":
        sm["components"] = [{"kind": "one_compartment_linear", "id": "PK", "administration": "extravascular_first_order",
                             "absorption_rate": "KA_i", "clearance": "CL_i", "volume": "V_i"}]
        sm["endpoints"] = [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                            "likelihood": likelihood}]
    elif strm == "2":
        sm["components"] = [{"kind": "mammillary_linear", "id": "PK",
                             "dosing": {"mode": "depot", "depots": [
                                 {"rate_constant": "KA_i", "dosing": "bolus", "dose_fraction": None}]},
                             "central_clearance": "CL_i", "central_volume": "V_i",
                             "peripherals": [{"clearance": "Q_i", "volume": "VP_i"}]}]
        sm["endpoints"] = [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                            "likelihood": likelihood}]
    else:
        concentration = div(state("Central"), ind("V_i"))
        # Michaelis-Menten elimination VMAX * C / (KM + C), plus CL * C on strm_4.
        elimination = div(mul(ind("VMAX_i"), concentration),
                          {"op": "add", "args": [ind("KM_i"), concentration]})
        if strm == "4":
            elimination = {"op": "add", "args": [elimination, mul(ind("CL_i"), concentration)]}
        distribution = {"op": "subtract", "left": mul(ind("Q_i"), concentration),
                        "right": mul(ind("Q_i"), div(state("Peripheral"), ind("VP_i")))}
        sm["components"] = [{
            "kind": "generic_ode", "id": "PK", "compartments": ["Depot", "Central", "Peripheral"],
            "derivatives": [
                {"op": "negate", "arg": mul(ind("KA_i"), state("Depot"))},
                {"op": "subtract", "left": mul(ind("KA_i"), state("Depot")),
                 "right": {"op": "add", "args": [elimination, distribution]}},
                distribution,
            ],
            "dosing": {"mode": "routes", "extravascular": {"kind": "direct", "compartment": "Depot"}},
        }]
        sm["interface"] = {"inputs": [], "outputs": [
            {"id": "CONC", "unit": {"symbol": "mg/L"}, "expression": concentration}]}
        sm["endpoints"] = [{"id": "DV", "component": "PK", "prediction": {"output": {"id": "CONC"}},
                            "likelihood": likelihood}]
    return {"schema_version": "mantra.model-package/v1alpha5", "scientific_model": sm,
            "data_bindings": [], "capability_requirements": [], "extensions": {}}


def binding(name, headers):
    covariates = []
    for column in headers:
        if column in CONTINUOUS:
            unit = CONTINUOUS[column]
            covariates.append({
                "column": column,
                "declaration": {"id": column, "value": {"type": "numeric", "unit": unit},
                                "missingness": {"policy": "forbidden"}},
                "unit_conversion": {"source_unit": unit, "canonical_unit": unit, "factor": 1.0}})
        elif column in CATEGORICAL:
            levels, _ = CATEGORICAL[column]
            covariates.append({
                "column": column,
                "declaration": {"id": column, "value": {"type": "categorical", "levels": levels},
                                "missingness": {"policy": "forbidden"}},
                "level_codes": {level: level for level in levels}})
    series = [{"column": column,
               "declaration": {"id": column, "value": {"type": "numeric", "unit": unit},
                               "missingness": {"policy": "forbidden"}},
               "unit_conversion": {"source_unit": unit, "canonical_unit": unit, "factor": 1.0}}
              for column, unit in SERIES.items() if column in headers]
    profile = {
        "schema_version": "mantra.data-binding/v1alpha2",
        "id": f"pmx-coveval-{name}",
        "columns": {"id": "ID", "time": "TIME", "evid": "EVID", "amt": "AMT", "dv": "DV", "mdv": "MDV",
                    "addl": "ADDL", "ii": "II", "compartment": "CMT", "order": "ORDER"},
        "event_codes": {"0": "observation", "1": "dose"},
        "mdv_mapping": {"true_values": ["1"], "false_values": ["0"], "blank_is_false": False},
        "compartment_mappings": {"1": "extravascular"},
        "units": {
            "time": {"source_unit": "h", "canonical_unit": "h", "factor": 1.0},
            "amount": {"source_unit": "mg", "canonical_unit": "mg", "factor": 1.0},
            "concentration": {"source_unit": "mg/L", "canonical_unit": "mg/L", "factor": 1.0},
            "rate": {"source_unit": "mg/h", "canonical_unit": "mg/h", "factor": 1.0},
        },
        "covariate_columns": covariates,
    }
    if series:
        profile["series_columns"] = series
    return profile


def derived_dataset(checkout, name, out):
    """The dataset as the binding reads it: NONMEM's `.` (an empty cell) written as an empty cell, and
    an `ORDER` column holding each row's position in the file, since NONMEM takes the records at one
    time in file order (a pre-dose observation is written before its dose). Nothing else changes."""
    with open(checkout / "datasets" / f"{name}_table.csv", newline="") as f:
        rows = list(csv.reader(f))
    with open(out, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(rows[0] + ["ORDER"])
        for k, row in enumerate(rows[1:]):
            writer.writerow(["" if cell == "." else cell for cell in row] + [str(k)])
    return out


def truth(row):
    """The true pairs `PARAM~COV` and their forms, from the scenario table."""
    pairs = {}
    for target, parameter in TARGETS.items():
        cell = row[f"covariates_{target}"]
        if cell == "NA":
            continue
        if parameter is None:
            parameter = "VMAX" if row["strm_ID"] == "3" else "CL"
        for item in cell.split(","):
            covariate, form = item.strip().rsplit("-", 1)
            pairs[f"{parameter}_i~{covariate}"] = form
    return pairs


def scenarios(checkout):
    with open(checkout / "scenario_table.csv", newline="") as f:
        return list(csv.DictReader(f))


def transforms_for(checkout, name, row=None):
    """One scenario's model, binding and ledger row."""
    if row is None:
        row = next(r for r in scenarios(checkout) if r["scenario_name"] == name)
    mod = parse_mod((checkout / "BM_NONMEM" / f"{name}.mod").read_text())
    with open(checkout / "datasets" / f"{name}_table.csv", newline="") as f:
        headers = next(csv.reader(f))
    pairs = truth(row)
    series_truth = sorted(p for p in pairs if p.split("~")[1] in SERIES)
    ledger = {
        "scenario": name, "strm": row["strm_ID"], "statm": row["statm_ID"], "covm": row["covm_ID"],
        "clint": row["clint"], "covs": row["covs"], "truth": pairs,
        "postre": ("unsupported" if series_truth else "in_scope"),
    }
    if series_truth:
        ledger["postre_reason"] = (f"the true pair {', '.join(series_truth)} is on a time-varying "
                                   "covariate; PostRe refuses series covariates (docs/postre.md)")
    return {"model": base_model(name, row["strm_ID"], mod), "binding": binding(name, headers),
            "ledger": ledger}


def transforms(checkout):
    return {row["scenario_name"]: transforms_for(checkout, row["scenario_name"], row)
            for row in scenarios(checkout)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    checkout = fetch_pmx_coveval.ensure(args.root)
    layer = Path(args.root) / "validation" / "pmx_coveval"
    built = transforms(checkout)
    files = {}
    for name, entry in built.items():
        files[f"transforms/{name}.model.json"] = entry["model"]
        files[f"transforms/{name}.binding.json"] = entry["binding"]
    files["ledger.json"] = {"schema_version": "mantra.pmx-coveval-ledger/v1", "issue": 318,
                            "commit": fetch_pmx_coveval.COMMIT,
                            "scenarios": [built[n]["ledger"] for n in sorted(built)]}
    stale = []
    for relative, document in files.items():
        path = layer / relative
        text = json.dumps(document, indent=1) + "\n"
        if args.write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((text).encode())
        elif not path.exists() or path.read_text() != text:
            stale.append(relative)
    if stale:
        sys.exit(f"pmx_coveval: {len(stale)} transforms differ from the generator ({stale[:3]}); "
                 "rerun with --write")
    print(f"pmx_coveval: {len(built)} scenarios {'written' if args.write else 'match the generator'}")


if __name__ == "__main__":
    main()
