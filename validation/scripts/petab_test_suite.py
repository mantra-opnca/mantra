#!/usr/bin/env python3
"""`mantra exchange petab-import` against the PEtab v2 test suite's SBML cases (issue #329, slice 3).

The PEtab test suite (PEtab-dev/petab_test_suite, commit pinned below, BSD 3-Clause) gives, for each
v2 case, a PEtab problem and its solution computed by the suite's authors at the parameter table's
nominal values: the log-likelihood (`llh`), the simulated value of every measurement row, and a
tolerance for each. None of its files is committed here: this script fetches the commit's archive,
refuses it if its sha256 differs from the pinned digest, and reads it in a temporary directory.

For every case under `cases/v2.0.0/sbml` the script imports the problem with `--allow-lossy`
(PEtab's tables carry no units; priors are dropped, the objective being the likelihood), naming
the time `s` where the model declares no `timeUnits`. It evaluates the imported calibration at its
start, the nominal values (`mantra qsp fit` with `max_iterations` 0 and no trust-region box, which
moves nothing: a start on a bound is valid for PEtab and refused by the box), reads the total negative log-likelihood, and writes every measured record's
prediction (`mantra qsp simulate --fit`).

Stated before the first run (the suite's own criteria, `petabtests.evaluate`): a case passes when
`|llh - expected| < tol_llh` with `llh = -total`, and the mean absolute difference between each
measurement row's prediction and the suite's simulation is below `tol_simulations`; the largest
single difference is recorded beside it. A case is `refused` when the import refuses it (the
sentence is recorded and grouped by construct), `refused_at_evaluation` when it imports and the
evaluation refuses a construct by name (an equilibrium whose conserved total no reaction declares),
`evaluation_failed` when it imports and does not evaluate for any other reason, and `failed` when it
evaluates and misses either criterion. The expected result is that
no case fails: a construct the importer does not hold is refused by name, never imported wrong.

Beside the suite, Fujita_SciSignal2010 (the benchmark `just on-demand qsp-fujita` reads, fetched
by that study's own pinned digests) goes through the importer. The collection writes it in PEtab
v1, so this script converts the subset it uses (wide conditions, one period per experiment,
`lin`/`normal` observables, numbered placeholders, 0/1 `estimate`) to v2 itself, refusing anything
else. The imported problem's log-likelihood at the nominal values, under the Fujita study's
declared solver tolerances, is held to AMICI's recorded value within 1e-3 and to the hand
translation's recorded value within 1e-5 nats (that study's own tolerances against the same two).

    petab_test_suite.py [ROOT]            run the study (needs network access to github.com)
    petab_test_suite.py [ROOT] --check    check the README against the report only
"""

import argparse
import csv
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe, stamp  # noqa: E402
from render_parallel_readmes import replace_block, table  # noqa: E402
import qsp_fujita  # noqa: E402

LAYER = Path("validation/petab_exchange")
REPORT = LAYER / "reports" / "test_suite.json"
COMMIT = "ea4203023e380dc0464e365977e76222bdf2f0ee"
ARCHIVE = f"https://github.com/PEtab-dev/petab_test_suite/archive/{COMMIT}.tar.gz"
ARCHIVE_SHA256 = "a3c9dc67665dec8d8dfecf0d8fc4a3e61eec28f6c88171ab556e78fcaf110465"
CASES = "petabtests/cases/v2.0.0/sbml"

# The construct a refusal names, by the first pattern its sentence matches.
CONSTRUCTS = [
    ("SBML events", r"SBML events are not read"),
    ("a later period changing a parameter", r"later change of a parameter"),
    ("a species target before an equilibration", r"pre-equilibration period sets a species"),
    ("a target value reading the state", r"reads the species|a value that reads the state"),
    ("a target value reading time", r"reads `time`"),
    ("a steady state after later periods", r"steady-state measurement"),
    ("a mapping alias", r"aliases"),
    ("a rate rule on a compartment", r"a rate rule names"),
    ("an initial assignment replaced with no value", r"has no value of its own"),
    ("a target set by an assignment rule", r"set by a rule"),
    ("a condition overriding an initial assignment", r"initial assignment in the model"),
    ("a start on a bound its domain holds", r"chart cannot hold a point on a bound"),
    ("a start outside its bounds", r"lies outside"),
    ("an estimated parameter only a prior reads", r"estimated and read by nothing"),
    ("a compartment that changes size", r"compartment that is not constant|compartment a rate rule"),
]

# A refusal the evaluation states by name, a construct the import cannot see: kept apart from a
# failure.
EVALUATION_REFUSALS = [
    ("an equilibrium whose conserved total no reaction declares",
     r"a conserved total the model does not declare"),
]


def fetch(directory):
    with urllib.request.urlopen(ARCHIVE, timeout=120) as response:
        body = response.read()
    found = hashlib.sha256(body).hexdigest()
    if found != ARCHIVE_SHA256:
        raise SystemExit(f"{ARCHIVE} has sha256 {found}, not the pinned {ARCHIVE_SHA256}")
    with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as opened:
        members = []
        for member in opened.getmembers():
            target = (directory / member.name).resolve()
            if directory.resolve() not in target.parents:
                raise SystemExit(f"the archive names a path outside its directory: {member.name}")
            if member.isfile() or member.isdir():
                members.append(member)
        opened.extractall(directory, members=members)
    root = next(directory.glob("petab_test_suite-*"))
    cases = sorted(p for p in (root / CASES).iterdir() if p.is_dir())
    return {"archive": ARCHIVE, "sha256": found}, cases


def readme_titles(cases_dir):
    titles = {}
    text = (cases_dir / "README.md").read_text()
    for match in re.finditer(r"^# \[(\d+)\]\([^)]*\)\s*\n\s*\n(.*?)(?=\n# |\Z)", text, re.S | re.M):
        titles[match.group(1)] = " ".join(match.group(2).split())
    return titles


def tsv(path):
    return list(csv.DictReader(path.open(), delimiter="\t"))


def solution(case):
    found = {}
    for line in (case / f"_{case.name}_solution.yaml").read_text().splitlines():
        match = re.match(r"^(llh|tol_llh|tol_simulations):\s*(\S+)", line)
        if match:
            found[match.group(1)] = float(match.group(2))
    return found


def construct(reason):
    for name, pattern in CONSTRUCTS:
        if re.search(pattern, reason):
            return name
    return "other"


def last_line(stderr):
    lines = [line for line in stderr.strip().splitlines() if not line.startswith("warning:")]
    sentence = lines[-1] if lines else "?"
    return re.sub(r"^Error: \S+\.yaml: ", "", sentence)


def run_case(mantra, case, titles):
    result = {"case": case.name, "description": titles.get(case.name, "")}
    expected = solution(case)
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        out = scratch / "imported"
        arguments = [mantra, "exchange", "petab-import", str(case / f"_{case.name}.yaml"),
                     "--output-dir", str(out), "--allow-lossy"]
        if 'timeUnits="' not in (case / "_model.xml").read_text(errors="replace"):
            arguments += ["--time-unit", "s"]
        imported = subprocess.run(arguments, capture_output=True, text=True)
        if imported.returncode != 0:
            reason = last_line(imported.stderr)
            return {**result, "outcome": "refused", "reason": reason, "construct": construct(reason)}
        certificate = json.loads((out / "certificate.json").read_text())
        result["lossy_entries"] = sorted(
            e["construct"] for e in certificate["entries"] if e["class"] == "lossy")
        request = json.loads((out / "request.json").read_text())
        request["max_iterations"] = 0
        request.pop("trust_region_step", None)
        (out / "evaluate.json").write_bytes(json.dumps(request).encode())
        inputs = [str(out / n) for n in ("model.json", "protocol.json", "measurements.json")]
        fitted = subprocess.run([mantra, "qsp", "fit", *inputs, str(out / "evaluate.json"),
                                 "--output", str(scratch / "fit.json")],
                                capture_output=True, text=True)
        if not (scratch / "fit.json").exists():
            return evaluation_failure(result, last_line(fitted.stderr))
        fit = json.loads((scratch / "fit.json").read_text())
        if fit.get("total") is None:
            failures = "; ".join(f["reason"] for f in fit.get("failures", []))
            return evaluation_failure(result, failures or last_line(fitted.stderr))
        viewed = subprocess.run([mantra, "qsp", "simulate", str(out / "model.json"),
                                 str(out / "protocol.json"), "--fit", str(scratch / "fit.json"),
                                 "--measurements", str(out / "measurements.json"),
                                 "--request", str(out / "evaluate.json"),
                                 "--output", str(scratch / "view.json")],
                                capture_output=True, text=True)
        if viewed.returncode != 0:
            return {**result, "outcome": "evaluation_failed", "reason": last_line(viewed.stderr)}
        records = json.loads((scratch / "view.json").read_text())["fitted"]["records"]
    predictions = {r["row"]: r["prediction"] for r in records}
    simulations = [float(r["simulation"]) for r in tsv(case / "_simulations.tsv")]
    rows = tsv(case / "_measurements.tsv")
    if len(simulations) != len(rows) or len(predictions) != len(rows):
        return {**result, "outcome": "evaluation_failed",
                "reason": f"{len(predictions)} predictions for {len(rows)} rows and {len(simulations)} simulations"}
    differences = [abs(predictions[i] - simulations[i]) if predictions[i] is not None else float("inf")
                   for i in range(len(rows))]
    llh = -fit["total"]
    mean = sum(differences) / len(differences)
    passed = abs(llh - expected["llh"]) < expected["tol_llh"] and mean < expected["tol_simulations"]
    return {**result, "outcome": "passed" if passed else "failed",
            "llh": llh, "expected_llh": expected["llh"], "llh_error": abs(llh - expected["llh"]),
            "tol_llh": expected["tol_llh"], "rows": len(rows),
            "mean_simulation_error": mean, "max_simulation_error": max(differences),
            "tol_simulations": expected["tol_simulations"]}


def evaluation_failure(result, reason):
    for name, pattern in EVALUATION_REFUSALS:
        if re.search(pattern, reason):
            return {**result, "outcome": "refused_at_evaluation", "reason": reason, "construct": name}
    return {**result, "outcome": "evaluation_failed", "reason": reason}


FUJITA_REPORT = Path("validation/qsp_calibration/reports/fujita_petab.json")
FUJITA_TOLERANCES = {"llh_vs_amici": 1e-3, "llh_vs_hand_translation": 1e-5}


def write_tsv(path, header, rows):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def v1_to_v2(source, target):
    """The subset of PEtab v1 Fujita uses, written as v2; anything else is refused."""
    target.mkdir(parents=True)
    conditions = tsv(source / "conditions.tsv")
    write_tsv(target / "conditions.tsv", ["conditionId", "targetId", "targetValue"],
              [[c["conditionId"], k, v] for c in conditions for k, v in c.items()
               if k not in ("conditionId", "conditionName")])
    measurements = tsv(source / "measurements.tsv")
    for m in measurements:
        if m.get("preequilibrationConditionId"):
            raise SystemExit("the v1 conversion reads no pre-equilibration")
    experiments = sorted({m["simulationConditionId"] for m in measurements})
    write_tsv(target / "experiments.tsv", ["experimentId", "time", "conditionId"],
              [[e, "0", e] for e in experiments])
    write_tsv(target / "measurements.tsv",
              ["observableId", "experimentId", "time", "measurement", "observableParameters", "noiseParameters"],
              [[m["observableId"], m["simulationConditionId"], m["time"], m["measurement"],
                m["observableParameters"], m["noiseParameters"]] for m in measurements])
    rows = []
    for o in tsv(source / "observables.tsv"):
        if (o["observableTransformation"], o["noiseDistribution"]) != ("lin", "normal"):
            raise SystemExit(f"the v1 conversion reads lin/normal observables only, not {o['observableId']}")
        placeholders = lambda kind, text: ";".join(  # noqa: E731
            sorted(set(re.findall(rf"{kind}\d+_{o['observableId']}", text))))
        rows.append([o["observableId"], o["observableFormula"], o["noiseFormula"], "normal",
                     placeholders("observableParameter", o["observableFormula"]),
                     placeholders("noiseParameter", o["noiseFormula"])])
    write_tsv(target / "observables.tsv",
              ["observableId", "observableFormula", "noiseFormula", "noiseDistribution",
               "observablePlaceholders", "noisePlaceholders"], rows)
    write_tsv(target / "parameters.tsv",
              ["parameterId", "lowerBound", "upperBound", "nominalValue", "estimate"],
              [[p["parameterId"], p["lowerBound"], p["upperBound"], p["nominalValue"],
                {"1": "true", "0": "false"}[p["estimate"]]] for p in tsv(source / "parameters.tsv")])
    (target / "model.xml").write_bytes((source / "model.xml").read_bytes())
    (target / "problem.yaml").write_bytes((
        "format_version: 2.0.0\nparameter_files: [parameters.tsv]\nmodel_files:\n  fujita:\n"
        "    location: model.xml\n    language: sbml\nobservable_files: [observables.tsv]\n"
        "measurement_files: [measurements.tsv]\ncondition_files: [conditions.tsv]\n"
        "experiment_files: [experiments.tsv]\n").encode())
    return target / "problem.yaml"


def fujita(root, mantra):
    """Fujita through the importer, evaluated at its nominal values."""
    hand = json.loads((root / FUJITA_REPORT).read_text())
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        (directory / "v1").mkdir()
        sources = qsp_fujita.fetch(directory / "v1")
        problem = v1_to_v2(directory / "v1", directory / "v2")
        out = directory / "imported"
        imported = subprocess.run([mantra, "exchange", "petab-import", str(problem), "--output-dir",
                                   str(out), "--allow-lossy", "--time-unit", "s"],
                                  capture_output=True, text=True)
        if imported.returncode != 0:
            raise SystemExit(f"Fujita's import failed:\n{imported.stderr}")
        request = json.loads((out / "request.json").read_text())
        request["max_iterations"] = 0
        request.pop("trust_region_step", None)
        (out / "evaluate.json").write_bytes(json.dumps(request).encode())
        fitted = subprocess.run([mantra, "qsp", "fit", *(str(out / n) for n in (
            "model.json", "protocol.json", "measurements.json", "evaluate.json")),
            *qsp_fujita.TIGHT, "--output", str(directory / "fit.json")], capture_output=True, text=True)
        if fitted.returncode != 0:
            raise SystemExit(f"Fujita's evaluation failed:\n{fitted.stderr}")
        llh = -json.loads((directory / "fit.json").read_text())["total"]
        lossy = sorted(e["construct"] for e in json.loads((out / "certificate.json").read_text())["entries"]
                       if e["class"] == "lossy")
    hand_llh = hand["objective"]["declared"]["llh"]
    return {
        "sources": sources,
        "solver_flags": qsp_fujita.TIGHT,
        "tolerances": FUJITA_TOLERANCES,
        "llh": llh,
        "amici_llh": qsp_fujita.AMICI_LLH,
        "hand_translation_llh": hand_llh,
        "hand_translation_head": hand["head"],
        "lossy_entries": lossy,
        "holds_amici": abs(llh - qsp_fujita.AMICI_LLH) <= FUJITA_TOLERANCES["llh_vs_amici"],
        "holds_hand_translation": abs(llh - hand_llh) <= FUJITA_TOLERANCES["llh_vs_hand_translation"],
    }


def run(root):
    mantra = str(root / "target" / "release" / "mantra")
    with tempfile.TemporaryDirectory() as directory:
        source, cases = fetch(Path(directory))
        titles = readme_titles(cases[0].parent)
        results = [run_case(mantra, case, titles) for case in cases]
    fujita_check = fujita(root, mantra)
    report = {
        "schema": "mantra.validation.petab-test-suite/v1",
        "issue": 329,
        "commit": COMMIT,
        "source": source,
        "cases_directory": CASES,
        "criterion": "|llh - expected| < tol_llh and the mean absolute difference of the measurement "
                     "rows' predictions from the suite's simulations < tol_simulations (each case's solution)",
        "counts": dict(sorted(Counter(r["outcome"] for r in results).items())),
        "cases": results,
        "fujita": fujita_check,
    }
    stamp(report, root)
    (root / REPORT).parent.mkdir(parents=True, exist_ok=True)
    (root / REPORT).write_bytes((json.dumps(report, indent=1) + "\n").encode())
    failed = [r["case"] for r in results if r["outcome"] in ("failed", "evaluation_failed")]
    if failed:
        print(f"cases that imported and failed: {failed}", file=sys.stderr)
    if not (fujita_check["holds_amici"] and fujita_check["holds_hand_translation"]):
        print(f"Fujita through PEtab does not hold: {fujita_check}", file=sys.stderr)


def block(report):
    cases = report["cases"]
    f = report["fujita"]
    counts = Counter(c["outcome"] for c in cases)
    failed = counts["failed"] + counts["evaluation_failed"]
    passed = [c for c in cases if c["outcome"] == "passed"]
    verdict = (
        "No case that imported failed: every construct outside the subset was refused by name."
        if failed == 0
        else f"**{failed} cases imported and failed** (listed below): the importer is wrong on them."
    )
    worst_llh = max((c["llh_error"] for c in passed), default=0.0)
    worst_sim = max((c["max_simulation_error"] for c in passed), default=0.0)
    rows = []
    for c in cases:
        if c["outcome"] in ("passed", "failed"):
            detail = f"llh error {c['llh_error']:.2g}; largest row error {c['max_simulation_error']:.2g}"
        else:
            detail = c.get("construct", c["outcome"].replace("_", " ")) + ": " + c["reason"]
        rows.append([c["case"], c["description"], c["outcome"].replace("_", " "), detail.replace("|", "/")])
    return "\n".join([
        f"Recorded at {describe(report)} on the PEtab test suite at `{report['commit'][:12]}` "
        f"(archive `{report['source']['sha256'][:12]}`, fetched and checked, never committed): "
        f"{len(cases)} v2 SBML cases.",
        "",
        table(["outcome", "cases"], ["---", "---:"], [
            ["passed (llh and simulations within the case's own tolerances)", str(counts["passed"])],
            ["refused by name at import", str(counts["refused"])],
            ["refused by name at evaluation", str(counts["refused_at_evaluation"])],
            ["imported and failed", str(failed)],
        ]),
        "",
        f"{verdict} The largest log-likelihood error of a passing case is {worst_llh:.2g} and its "
        f"largest single prediction error {worst_sim:.2g}.",
        "",
        table(["case", "what it tests (the suite's words)", "outcome", "detail"],
              ["---", "---", "---", "---"], rows),
        "",
        "**Fujita through PEtab.** Fujita_SciSignal2010, converted from the collection's PEtab v1 by "
        "this script, imported and evaluated at its nominal values under "
        f"`{' '.join(f['solver_flags'])}`:",
        "",
        table(["log L", "value", "tolerance", "holds"], ["---", "---:", "---:", "---"], [
            ["imported through PEtab", f"{f['llh']:.6f}", "", ""],
            ["AMICI's recorded value", f"{f['amici_llh']:.6f}", f"{f['tolerances']['llh_vs_amici']:.0e}",
             "yes" if f["holds_amici"] else "no"],
            [f"the hand translation (`qsp-fujita` at `{f['hand_translation_head'][:10]}`)",
             f"{f['hand_translation_llh']:.6f}", f"{f['tolerances']['llh_vs_hand_translation']:.0e}",
             "yes" if f["holds_hand_translation"] else "no"],
        ]),
    ])


def render(root, check):
    report_path = root / REPORT
    readme = root / LAYER / "README.md"
    text = readme.read_text()
    if not report_path.exists():
        if check and "petab-test-suite:begin" in text:
            raise SystemExit(f"{REPORT} is missing; run `just on-demand petab-test-suite`")
        return
    report = json.loads(report_path.read_text())
    rendered = replace_block(text, "petab-test-suite", block(report), readme)
    if check:
        if rendered != text:
            raise SystemExit(f"{readme} is not what {REPORT} renders to")
        return
    readme.write_bytes(rendered.encode())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if not args.check:
        run(root)
    render(root, args.check)


if __name__ == "__main__":
    main()
