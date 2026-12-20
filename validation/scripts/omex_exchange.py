#!/usr/bin/env python3
"""`mantra exchange omex-export` read back by an independent reader (issue #329, slice 3).

Each case is a model package and a QSP protocol. MANTRA writes the archive (`exchange
omex-export`, the release binary) and simulates the protocol itself (`qsp simulate`), both
under the same declared solver tolerances (`FLAGS`). The reader, `validation/omex_exchange/
reader.py`, runs in its own virtual environment from `validation/omex_exchange/
requirements.txt` (libcombine, libsedml, libsbml, libroadrunner) and shares no code with MANTRA:
it opens the archive, applies each SED-ML model change to the SBML, and solves each task with
roadrunner's CVODE at the tolerances the archive states.

Stated before the run:

- The reader opens every archive, finds the SED-ML as its master file, and libsedml logs no
  error.
- Every report MANTRA's provenance lists is read, and every declared output time's row agrees
  with MANTRA's own prediction within a relative deviation of 1e-6, floored at 1e-12 absolute
  (`qsp_fujita`'s trajectory tolerance); a steady state's every state agrees with MANTRA's root
  (its equilibrium certificate) within the same tolerance.
- Every experiment the archive does not write is named in the provenance with its reason.

Cases: the ligand-receptor example (`examples/models/qsp-ligand-receptor-signal`, its dosed
re-challenge not written); the binding fixture (`fixtures/reactions/binding.model.json`), one
experiment from its declared state and one at a Newton equilibrium; and Fujita_SciSignal2010
imported through PEtab (`petab_test_suite.py`'s conversion of the collection's v1 files, fetched
at `qsp_fujita`'s pinned digests).

    omex_exchange.py [ROOT]            run the study (needs network access for the reader and Fujita)
    omex_exchange.py [ROOT] --check    check the README against the report only
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe, stamp  # noqa: E402
from render_parallel_readmes import replace_block, table  # noqa: E402
import petab_test_suite  # noqa: E402
import qsp_fujita  # noqa: E402

LAYER = Path("validation/omex_exchange")
REPORT = LAYER / "reports" / "omex_exchange.json"
READER = LAYER / "reader.py"
REQUIREMENTS = LAYER / "requirements.txt"
READER_PYTHON = "3.12"
FLAGS = ["--generic-ode-rtol", "1e-10", "--generic-ode-atol", "1e-14"]
TOLERANCE = {"relative": 1e-6, "absolute_floor": 1e-12}

BINDING_PROTOCOL = {
    "schema_version": "mantra.qsp-protocol/v1alpha1",
    "id": "binding-omex",
    "context_of_use": {
        "question": "Where does the closed binding system go, and where does it settle?",
        "intended_outputs": ["complex concentration"],
    },
    "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"},
    "conditions": [{"id": "baseline", "values": {}}],
    "experiments": [
        {
            "id": "approach",
            "condition": "baseline",
            "split": "calibration",
            "initial_state": {"policy": "declared"},
            "outputs": [{"endpoint": "COMPLEX", "times": [0.5, 1.0, 2.0, 4.0, 8.0, 24.0]}],
        },
        {
            "id": "settled",
            "condition": "baseline",
            "split": "calibration",
            "initial_state": {
                "policy": "equilibrated",
                "method": "newton",
                "residual_tolerance": 1e-12,
                "absolute_floor": 1e-12,
                "max_iterations": 100,
            },
            "outputs": [{"endpoint": "COMPLEX", "times": [0.0, 2.0]}],
        },
    ],
}


def run_command(args, what):
    done = subprocess.run(args, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"{what} failed:\n{done.stderr}")
    return done


def reader_environment(root, directory):
    """The reader's own environment, from the pinned requirements."""
    venv = directory / "reader-env"
    run_command(["uv", "venv", "-q", "--python", READER_PYTHON, str(venv)], "the reader's venv")
    python = venv / "bin" / "python"
    run_command(["uv", "pip", "install", "-q", "--python", str(python), "-r",
                 str(root / REQUIREMENTS)], "the reader's install")
    return python


def deviation(a, b):
    return abs(a - b) / max(abs(b), TOLERANCE["absolute_floor"] / TOLERANCE["relative"])


def compare(mantra, root, python, directory, name, model, protocol, extra=()):
    case_dir = directory / name
    case_dir.mkdir()
    archive, certificate = case_dir / "archive.omex", case_dir / "certificate.json"
    run_command([mantra, "exchange", "omex-export", str(model), str(protocol), "--output",
                 str(archive), "--certificate", str(certificate), "--allow-lossy", *FLAGS, *extra],
                f"{name}'s export")
    simulated = case_dir / "simulated.json"
    run_command([mantra, "qsp", "simulate", str(model), str(protocol), *FLAGS, "--output",
                 str(simulated)], f"{name}'s simulation")
    read = case_dir / "read.json"
    run_command([str(python), "-I", str(root / READER), str(archive), str(read)], f"{name}'s reader")
    import zipfile

    with zipfile.ZipFile(archive) as z:
        provenance = json.loads(z.read("mantra/provenance.json"))
    reader = json.loads(read.read_text())
    mine = json.loads(simulated.read_text())
    by_experiment = {e["id"]: e for e in mine["experiments"]}
    equilibria = {c["experiment"]: c for c in mine.get("equilibria", [])}
    compared, missing, worst, rows = 0, [], 0.0, []
    for record in provenance["experiments"]:
        experiment = record["experiment"]
        course = record.get("time_course")
        if course:
            report = reader["reports"].get(course["report"])
            if report is None:
                missing.append(course["report"])
            else:
                endpoints = {e["endpoint"]: e for e in by_experiment[experiment]["endpoints"]}
                largest = 0.0
                for output in course["outputs"]:
                    series = endpoints[output["endpoint"]]
                    column = report[output["endpoint"]]
                    for time, row in output["rows"]:
                        value = series["values"][series["times"].index(time)]
                        largest = max(largest, deviation(column[row], value))
                        compared += 1
                worst = max(worst, largest)
                rows.append([experiment, "time course", course["number_of_steps"], largest])
        steady = record.get("steady_state")
        if steady:
            report = reader["reports"].get(steady["report"])
            if report is None:
                missing.append(steady["report"])
            else:
                amounts = {s["state"]: s["amount"] for s in equilibria[experiment]["states"]}
                largest = max(deviation(report[state][0], amounts[state]) for state, _ in steady["states"])
                compared += len(steady["states"])
                worst = max(worst, largest)
                rows.append([experiment, f"steady state ({steady['method']})", None, largest])
    return {
        "case": name,
        "archive_sha256": provenance["files"],
        "solver": provenance["solver"],
        "reader": reader["reader"],
        "sedml_level_version": reader["sedml_level_version"],
        "sedml_errors": reader["sedml_errors"],
        "master": reader["master"],
        "reader_refusals": reader["refusals"],
        "reports_missing": missing,
        "values_compared": compared,
        "largest_deviation": worst,
        "tasks": rows,
        "not_written": {r["experiment"]: r["not_written"] for r in provenance["experiments"] if r.get("not_written")},
        "holds": (not reader["sedml_errors"] and not reader["refusals"] and not missing
                  and reader["master"].endswith("simulation.sedml") and worst <= TOLERANCE["relative"]),
    }


def run(root):
    mantra = str(root / "target" / "release" / "mantra")
    cases = []
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        python = reader_environment(root, directory)
        example = root / "examples/models/qsp-ligand-receptor-signal"
        cases.append(compare(mantra, root, python, directory, "ligand-receptor example",
                             example / "model.json", example / "protocol.json"))
        binding = directory / "binding.protocol.json"
        binding.write_bytes(json.dumps(BINDING_PROTOCOL).encode())
        cases.append(compare(mantra, root, python, directory, "binding fixture",
                             root / "fixtures/reactions/binding.model.json", binding))
        (directory / "fujita-v1").mkdir()
        sources = qsp_fujita.fetch(directory / "fujita-v1")
        problem = petab_test_suite.v1_to_v2(directory / "fujita-v1", directory / "fujita-v2")
        imported = directory / "fujita-imported"
        run_command([mantra, "exchange", "petab-import", str(problem), "--output-dir", str(imported),
                     "--allow-lossy", "--time-unit", "s"], "Fujita's import")
        fujita = compare(mantra, root, python, directory, "Fujita_SciSignal2010 through PEtab",
                         imported / "model.json", imported / "protocol.json")
        fujita["sources"] = sources
        cases.append(fujita)
    report = {
        "schema": "mantra.validation.omex-exchange/v1",
        "issue": 329,
        "flags": FLAGS,
        "tolerance": TOLERANCE,
        "requirements": [line for line in (root / REQUIREMENTS).read_text().splitlines()
                         if line and not line.startswith("#")],
        "cases": cases,
    }
    stamp(report, root)
    (root / REPORT).parent.mkdir(parents=True, exist_ok=True)
    (root / REPORT).write_bytes((json.dumps(report, indent=1) + "\n").encode())
    failed = [c["case"] for c in cases if not c["holds"]]
    if failed:
        print(f"cases that do not hold: {failed}", file=sys.stderr)


def block(report):
    rows = []
    for case in report["cases"]:
        for experiment, task, steps, largest in case["tasks"]:
            rows.append([case["case"], experiment, task, "" if steps is None else str(steps),
                         f"{largest:.1e}", "yes" if largest <= report["tolerance"]["relative"] else "no"])
    unwritten = []
    for case in report["cases"]:
        for experiment, reasons in case["not_written"].items():
            for reason in reasons:
                unwritten.append([case["case"], experiment, reason])
    reader = report["cases"][0]["reader"]
    lines = [
        f"Recorded at {describe(report)}, MANTRA's solves under `{' '.join(report['flags'])}`; the "
        f"reader on libroadrunner {reader['libroadrunner']}, libsedml {reader['libsedml']}, libsbml "
        f"{reader['libsbml']} and libcombine {reader['libcombine']}.",
        "",
        table(["case", "experiment", "task", "grid steps", "largest relative deviation", "within 1e-6"],
              ["---", "---", "---", "---:", "---:", "---"], rows),
        "",
        "Every archive opened with the SED-ML as its master file; " + (
            "libsedml logged no error, and the reader refused nothing."
            if all(not c["sedml_errors"] and not c["reader_refusals"] for c in report["cases"])
            else "**libsedml or the reader reported a problem: see the report.**"),
        f" {sum(c['values_compared'] for c in report['cases'])} values were compared.",
        "",
        "Not written, each named in the archive's provenance:",
        "",
        table(["case", "experiment", "reason"], ["---", "---", "---"], unwritten),
    ]
    return "\n".join(lines)


def render(root, check):
    report_path = root / REPORT
    readme = root / LAYER / "README.md"
    text = readme.read_text()
    if not report_path.exists():
        if check and "omex-exchange:begin" in text:
            raise SystemExit(f"{REPORT} is missing; run `just on-demand omex-exchange`")
        return
    report = json.loads(report_path.read_text())
    rendered = replace_block(text, "omex-exchange", block(report), readme)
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
