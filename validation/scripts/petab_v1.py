"""Write a PEtab v1 problem as PEtab v2, keeping each noise law exactly or refusing it by name.

`mantra exchange petab-import` reads v2 only, and the benchmark collection is v1 (issue #479). What
v1 says that v2 spells another way:

- **Observable transformation.** v1 states the noise on the transformed scale and v2 has no
  transformation, so `log` with normal (Laplace) noise is v2's `log-normal` (`log-laplace`), and
  `log10` is the same law with its scale times `ln(10)`: `log10 y ~ N(log10 m, s)` is
  `ln y ~ N(ln m, s ln 10)`, and both densities are of `y` itself.
- **Conditions.** v1's wide table, one column a target, is v2's long one. An empty or `nan` value of
  a species leaves it as it is (v1, "Detailed field description"); of anything else it is refused.
- **Experiments.** Each pair of a pre-equilibration and a simulation condition is an experiment: the
  first from `-inf`, the second from 0.
- **Placeholders** are v1's `observableParameter<n>_<id>` and `noiseParameter<n>_<id>`, declared in
  v2's columns in the order of their numbers.
- **Priors** are dropped and counted: the objective compared is the likelihood.

A parameter's scale changes how a fit steps, never a value at the nominal point, so it is not
carried.
"""

import csv
import re

csv.field_size_limit(10**9)

LAWS = {
    ("lin", "normal"): ("normal", None),
    ("lin", "laplace"): ("laplace", None),
    ("log", "normal"): ("log-normal", None),
    ("log", "laplace"): ("log-laplace", None),
    ("log10", "normal"): ("log-normal", "ln(10)"),
    ("log10", "laplace"): ("log-laplace", "ln(10)"),
}


class Refused(Exception):
    """What this conversion does not read, by name."""


def tsv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path, header, rows):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def tables(problem):
    """The problem file's tables by kind, each a list of rows, and its one SBML file.

    The YAML of a v1 problem only lists file names, and a table's kind is stated by its columns, so
    no YAML reader is needed.
    """
    text = problem.read_text()
    if text.count("sbml_files") > 1:
        raise Refused("a problem file with several problems")
    found = {"conditions": [], "measurements": [], "observables": [], "parameters": []}
    models = []
    for name in re.findall(r"[\w./-]+\.(?:tsv|xml)\b", text):
        path = problem.parent / name
        if name.endswith(".xml"):
            models.append(path)
            continue
        with path.open() as handle:
            header = handle.readline().rstrip("\r\n").split("\t")
        for kind, column in (("observables", "observableFormula"), ("measurements", "measurement"),
                             ("parameters", "estimate"), ("conditions", "conditionId")):
            if column in header:
                found[kind] += tsv(path)
                break
    if len(models) != 1:
        raise Refused(f"{len(models)} SBML models")
    return found, models[0]


def species_of(model):
    return set(re.findall(r"<species\b[^>]*?\sid=\"([^\"]+)\"", model.read_text()))


def placeholders(kind, observable, text):
    found = {int(n) for n in re.findall(rf"\b{kind}Parameter(\d+)_{re.escape(observable)}\b", text)}
    if found and found != set(range(1, max(found) + 1)):
        raise Refused(f"observable {observable}'s {kind} placeholders are not numbered from 1")
    return [f"{kind}Parameter{n}_{observable}" for n in sorted(found)]


def write(problem, target):
    """Writes `problem` under `target` as v2; returns the v2 problem file and what was dropped."""
    found, model = tables(problem)
    target.mkdir(parents=True)
    species = species_of(model)
    dropped = {}

    changes = []
    for row in found["conditions"]:
        for name, value in row.items():
            if name in ("conditionId", "conditionName") or name is None:
                continue
            if (value or "").strip().lower() in ("", "nan"):
                if name not in species:
                    raise Refused(f"condition {row['conditionId']} gives {name} no value")
                continue
            changes.append([row["conditionId"], name, value])
    write_tsv(target / "conditions.tsv", ["conditionId", "targetId", "targetValue"], changes)
    named = {change[0] for change in changes}

    experiments, measurements = {}, []
    for row in found["measurements"]:
        pre = (row.get("preequilibrationConditionId") or "").strip()
        simulated = row["simulationConditionId"]
        experiment = f"{pre}__{simulated}" if pre else simulated
        experiments[experiment] = (pre, simulated)
        measurements.append([row["observableId"], experiment, row["time"], row["measurement"],
                             row.get("observableParameters") or "", row.get("noiseParameters") or ""])
    periods = []
    for experiment, (pre, simulated) in experiments.items():
        # A condition with no change of its own is v2's period with no condition.
        if pre:
            periods.append([experiment, "-inf", pre if pre in named else ""])
        periods.append([experiment, "0", simulated if simulated in named else ""])
    write_tsv(target / "experiments.tsv", ["experimentId", "time", "conditionId"], periods)
    write_tsv(target / "measurements.tsv", ["observableId", "experimentId", "time", "measurement",
                                            "observableParameters", "noiseParameters"], measurements)

    rows = []
    for row in found["observables"]:
        law = (row.get("observableTransformation") or "lin", row.get("noiseDistribution") or "normal")
        if law not in LAWS:
            raise Refused(f"observable {row['observableId']}'s noise law {law}")
        distribution, scale = LAWS[law]
        noise = row["noiseFormula"]
        rows.append([row["observableId"], row["observableFormula"],
                     f"({noise}) * {scale}" if scale else noise, distribution,
                     ";".join(placeholders("observable", row["observableId"], row["observableFormula"])),
                     ";".join(placeholders("noise", row["observableId"], noise))])
    write_tsv(target / "observables.tsv",
              ["observableId", "observableFormula", "noiseFormula", "noiseDistribution",
               "observablePlaceholders", "noisePlaceholders"], rows)

    priors = [row["parameterId"] for row in found["parameters"]
              if row["estimate"] == "1" and (row.get("objectivePriorType") or "").strip()]
    if priors:
        dropped["priors"] = len(priors)
    write_tsv(target / "parameters.tsv",
              ["parameterId", "lowerBound", "upperBound", "nominalValue", "estimate"],
              [[row["parameterId"], row.get("lowerBound") or "", row.get("upperBound") or "",
                row["nominalValue"], {"1": "true", "0": "false"}[row["estimate"]]]
               for row in found["parameters"]])

    (target / "model.xml").write_bytes(model.read_bytes())
    (target / "problem.yaml").write_bytes((
        "format_version: 2.0.0\nparameter_files: [parameters.tsv]\nmodel_files:\n  model:\n"
        "    location: model.xml\n    language: sbml\nobservable_files: [observables.tsv]\n"
        "measurement_files: [measurements.tsv]\n"
        + ("condition_files: [conditions.tsv]\n" if changes else "")
        + "experiment_files: [experiments.tsv]\n").encode())
    return target / "problem.yaml", dropped
