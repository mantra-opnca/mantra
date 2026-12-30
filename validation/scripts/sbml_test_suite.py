#!/usr/bin/env python3
"""`mantra exchange sbml-import` against the SBML Test Suite's semantic cases (issue #329, slice 3).

The SBML Test Suite (sbmlteam/sbml-test-suite, release pinned below, LGPL) gives, for each case, a
model at several SBML levels, the simulation settings (variables, amounts or concentrations, an
absolute and a relative tolerance) and the expected time course computed by its authors. None of
its files is committed here: this script fetches the release's semantic archive, refuses it if its
sha256 differs from the pinned digest, and reads it in a temporary directory.

For every case whose test type is a time course, the script imports the model at the first level
the importer reads (Level 3 Version 2, then 3.1, then 2.5, 2.4 and 2.3) with `--allow-lossy` (most cases carry no
units), observing each variable of the settings as an amount (`amount(ID)`), a concentration
(`concentration(ID)`) or as SBML math reads it, as the settings list it. Where the model declares no
`timeUnits`, `--time-unit s` names its time. It then simulates the package with `mantra simulate` at
every time of the expected results and compares each value.

Stated before the first run (the suite's own criterion, from each case's settings): a case passes
when every value of every variable satisfies `|simulated - expected| <= absolute + relative *
|expected|`. A case is `refused` when the import refuses it (the sentence is recorded and grouped by
construct below), `refused_at_simulation` when the solve refuses it by name (two events due together
that no priority orders, which the suite orders by chance), `simulation_failed` when the package imports and does not simulate, and `failed`
when it simulates and any value misses the criterion. The expected result is that no case fails:
a construct the importer does not hold is refused by name, never imported wrong.

The figure (`assets/test_suite_cases.svg`) draws one case per component tag in `FIGURE_TAGS`,
chosen before the run by a rule that does not read the outcome: the lowest-numbered time course
carrying the tag. The suite's expected values are its lines and MANTRA's its markers; a case the
importer refused is drawn as the sentence it was refused with.

    sbml_test_suite.py [ROOT]            run the study (needs network access to github.com)
    sbml_test_suite.py [ROOT] --check    check the README against the report only
"""

import argparse
import concurrent.futures
import csv
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe, stamp  # noqa: E402
from render_parallel_readmes import replace_block, table  # noqa: E402
import petab_v1  # noqa: E402

LAYER = Path("validation/sbml_exchange")
REPORT = LAYER / "reports" / "test_suite.json"
RELEASE = "3.5.0"
ARCHIVE = f"https://github.com/sbmlteam/sbml-test-suite/releases/download/{RELEASE}/semantic_tests_v{RELEASE}.zip"
ARCHIVE_SHA256 = "523bed258b384f761da211c233c5b4a7f28cd6cc2197ff709c6e253a6eacea77"
LEVELS = ["l3v2", "l3v1", "l2v5", "l2v4", "l2v3"]
FIGURE_TAGS = ["Reaction", "RateRule", "AssignmentRule", "InitialAssignment", "FunctionDefinition", "CSymbolTime"]
ASSETS = LAYER / "assets"
WORKERS = 6

# The construct a refusal names, by the first pattern its sentence matches.
CONSTRUCTS = [
    ("events beside an algebraic rule", r"events beside an algebraic rule"),
    ("an event value read where it fires, for a compartment that resizes", r"computed where it fires"),
    ("a required package", r"requires the SBML package"),
    ("variable stoichiometry", r"variable stoichiometry"),
    ("algebraic rule", r"algebraic rule"),
    ("conversion factor", r"conversion factor"),
    ("compartment without a size", r"has no size"),
    ("fast reaction", r"is fast"),
    ("delay", r"delay symbol"),
    ("piecewise reading a state", r"piecewise condition that reads a species"),
    ("MathML outside the subset", r"MathML|is not held|the rule <"),
    ("rate rule on another kind of symbol", r"a rate rule names"),
    ("the unit check", r"unit check"),
    ("a negative initial state", r"must be finite and non-negative"),
    ("no structural parameter", r"at least one structural fixed parameter"),
    ("piecewise undefined somewhere", r"no <otherwise>"),
    ("piecewise reading a parameter alone", r"and not the time"),
    ("a value that is not finite", r"value is not finite"),
]

# A refusal only the solve can state, by name: which events coincide, and where, is known there.
SIMULATION_REFUSALS = [
    ("events due together that no priority orders", r"are due together at"),
    ("a trigger left undecided by its own event's jump", r"which the solve does not tell apart"),
]


def fetch(directory):
    with urllib.request.urlopen(ARCHIVE, timeout=120) as response:
        body = response.read()
    found = hashlib.sha256(body).hexdigest()
    if found != ARCHIVE_SHA256:
        raise SystemExit(f"{ARCHIVE} has sha256 {found}, not the pinned {ARCHIVE_SHA256}")
    archive = directory / "semantic.zip"
    archive.write_bytes(body)
    with zipfile.ZipFile(archive) as opened:
        for member in opened.namelist():
            target = (directory / member).resolve()
            if directory.resolve() not in target.parents and target != directory.resolve():
                raise SystemExit(f"the archive names a path outside its directory: {member}")
        opened.extractall(directory)
    cases = sorted({p.parent for p in directory.rglob("*-settings.txt")}, key=lambda p: p.name)
    return {"archive": ARCHIVE, "sha256": found}, cases


def names(value):
    return [v.strip() for v in value.split(",") if v.strip()]


def header(case):
    text = (case / f"{case.name}-model.m").read_text(errors="replace")
    found = {}
    for key in ["componentTags", "testTags", "testType"]:
        match = re.search(rf"^{key}:[ \t]*(.*)$", text, re.M)
        found[key] = match.group(1).strip() if match else ""
    return found


def settings(case):
    found = {}
    for line in (case / f"{case.name}-settings.txt").read_text().splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            found[key.strip()] = value.strip()
    return found


def construct(reason):
    for name, pattern in CONSTRUCTS:
        if re.search(pattern, reason):
            return name
    return "other"


def last_line(stderr):
    lines = [line for line in stderr.strip().splitlines() if not line.startswith("warning:")]
    sentence = lines[-1] if lines else "?"
    # The file a refusal names is in a fresh temporary directory: the sentence is kept without it.
    return re.sub(r"^Error: \S+\.(xml|json): ", "", sentence)


def run_case(mantra, case):
    tags = header(case)
    result = {
        "case": case.name,
        "test_type": tags["testType"],
        "component_tags": names(tags["componentTags"]),
        "test_tags": names(tags["testTags"]),
    }
    if tags["testType"] != "TimeCourse":
        return {**result, "outcome": "not_a_time_course"}
    model = next(
        (case / f"{case.name}-sbml-{level}.xml" for level in LEVELS if (case / f"{case.name}-sbml-{level}.xml").exists()),
        None,
    )
    if model is None:
        return {**result, "outcome": "no_level_read"}
    result["level"] = model.stem.rsplit("-", 1)[1]
    case_settings = settings(case)
    variables = names(case_settings.get("variables", ""))
    amounts = set(names(case_settings.get("amount", "")))
    concentrations = set(names(case_settings.get("concentration", "")))
    # The settings may list a compartment or a parameter as an amount, which only a species has.
    species = petab_v1.species_of(model)
    observe = [
        v if v not in species else f"amount({v})" if v in amounts
        else f"concentration({v})" if v in concentrations else v
        for v in variables
    ]
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        arguments = [
            mantra, "exchange", "sbml-import", str(model),
            "--output", str(scratch / "model.json"),
            "--certificate", str(scratch / "certificate.json"),
            "--allow-lossy",
        ]
        if 'timeUnits="' not in model.read_text(errors="replace"):
            arguments += ["--time-unit", "s"]
        for entry in observe:
            arguments += ["--observe", entry]
        imported = subprocess.run(arguments, capture_output=True, text=True)
        if imported.returncode != 0:
            reason = last_line(imported.stderr)
            return {**result, "outcome": "refused", "reason": reason, "construct": construct(reason)}
        package = json.loads((scratch / "model.json").read_text())
        certificate = json.loads((scratch / "certificate.json").read_text())
        endpoints = [e["id"] for e in package["scientific_model"]["endpoints"]]
        time_unit = re.search(r'"op":\s*"time",\s*"unit":\s*\{"symbol":\s*"([^"]+)"', json.dumps(package))
        rows = list(csv.reader((case / f"{case.name}-results.csv").open()))
        columns = [c.strip() for c in rows[0]]
        values = [[float(v) for v in row] for row in rows[1:] if row]
        records = []
        for row in values:
            for endpoint in endpoints:
                records.append({"subject": "case", "time": row[0], "order": len(records),
                                "source_row": len(records), "kind": "observation",
                                "endpoint": endpoint, "value": 0.0})
        events = {"schema_version": "mantra.events/v1alpha5",
                  "units": {"time": time_unit.group(1) if time_unit else "s",
                            "amount": "mol", "concentration": "mol/L"},
                  "records": records}
        (scratch / "events.json").write_bytes(json.dumps(events).encode())
        simulated = simulate(mantra, scratch / "model.json", scratch / "events.json")
        if isinstance(simulated, str):
            for name, pattern in SIMULATION_REFUSALS:
                if re.search(pattern, simulated):
                    return {**result, "outcome": "refused_at_simulation", "reason": simulated,
                            "construct": name}
            return {**result, "outcome": "simulation_failed", "reason": simulated}
        absolute = float(case_settings.get("absolute", "0"))
        relative = float(case_settings.get("relative", "0"))
        score = compare(simulated, values, columns, variables, absolute, relative)
        index = {name: i for i, name in enumerate(columns)}
        result["_series"] = {
            "times": [row[0] for row in values],
            "variables": {
                variable: {
                    "expected": [row[index[variable]] for row in values],
                    "simulated": [simulated[r * len(variables) + v]["prediction"] for r in range(len(values))],
                }
                for v, variable in enumerate(variables)
            },
        }
        lossy = sum(1 for entry in certificate.get("entries", []) if entry.get("class") == "lossy")
        result = {**result, "outcome": "passed" if score["missed_points"] == 0 else "failed",
                  **score, "lossy_entries": lossy, "absolute": absolute, "relative": relative}
        if result["outcome"] == "passed":
            result["round_trip"] = round_trip(mantra, scratch, endpoints, time_unit, values, columns,
                                              variables, absolute, relative)
        return result


def simulate(mantra, package, events):
    """The predictions, in record order, or the refusal's sentence."""
    simulated = subprocess.run([mantra, "simulate", str(package), str(events)],
                               capture_output=True, text=True)
    if simulated.returncode != 0:
        return last_line(simulated.stderr)
    return json.loads(simulated.stdout)


def compare(predictions, values, columns, variables, absolute, relative):
    """The suite's criterion over every value: points, missed points and the largest error over
    its bound."""
    worst, missed, points = 0.0, 0, 0
    index = {name: i for i, name in enumerate(columns)}
    for r, row in enumerate(values):
        for v, variable in enumerate(variables):
            expected = row[index[variable]]
            simulated_value = predictions[r * len(variables) + v]["prediction"]
            points += 1
            bound = absolute + relative * abs(expected)
            if simulated_value is None or simulated_value != simulated_value or expected != expected:
                missed += 1
                continue
            error = abs(simulated_value - expected)
            worst = max(worst, error / bound if bound > 0 else (0.0 if error == 0 else float("inf")))
            missed += error > bound
    return {"points": points, "missed_points": missed, "worst_error_over_bound": worst}


def round_trip(mantra, scratch, endpoints, time_unit, values, columns, variables, absolute, relative):
    """The imported package exported as SBML, imported again observing the same outputs, simulated
    and held to the same criterion."""
    exported = subprocess.run(
        [mantra, "exchange", "sbml-export", str(scratch / "model.json"),
         "--output", str(scratch / "exported.xml"),
         "--certificate", str(scratch / "exported.certificate.json"), "--allow-lossy"],
        capture_output=True, text=True,
    )
    if exported.returncode != 0:
        return {"outcome": "export_refused", "reason": last_line(exported.stderr)}
    arguments = [mantra, "exchange", "sbml-import", str(scratch / "exported.xml"),
                 "--output", str(scratch / "again.json"),
                 "--certificate", str(scratch / "again.certificate.json"), "--allow-lossy"]
    if 'timeUnits="' not in (scratch / "exported.xml").read_text():
        arguments += ["--time-unit", time_unit.group(1) if time_unit else "s"]
    for endpoint in endpoints:
        arguments += ["--observe", endpoint]
    imported = subprocess.run(arguments, capture_output=True, text=True)
    if imported.returncode != 0:
        return {"outcome": "import_refused", "reason": last_line(imported.stderr)}
    simulated = simulate(mantra, scratch / "again.json", scratch / "events.json")
    if isinstance(simulated, str):
        return {"outcome": "simulation_failed", "reason": simulated}
    score = compare(simulated, values, columns, variables, absolute, relative)
    return {"outcome": "passed" if score["missed_points"] == 0 else "failed", **score}


def run(root):
    mantra = str(root / "target" / "release" / "mantra")
    with tempfile.TemporaryDirectory() as directory:
        source, cases = fetch(Path(directory))
        with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
            results = list(pool.map(lambda case: run_case(mantra, case), cases))
    results.sort(key=lambda r: r["case"])
    figure = []
    for tag in FIGURE_TAGS:
        case = next(r for r in results if r["outcome"] != "not_a_time_course" and tag in r["component_tags"])
        figure.append({"tag": tag, "case": case["case"], "outcome": case["outcome"],
                       **({"reason": case["reason"]} if "reason" in case else {}),
                       **({"series": case["_series"]} if "_series" in case else {})})
    for r in results:
        r.pop("_series", None)
    report = {
        "schema": "mantra.validation.sbml-test-suite/v1",
        "issue": 329,
        "release": RELEASE,
        "source": source,
        "levels_read_in_order": LEVELS,
        "criterion": "every value: |simulated - expected| <= absolute + relative * |expected| (each case's settings)",
        "counts": dict(sorted(Counter(r["outcome"] for r in results).items())),
        "cases": results,
        "figure": figure,
    }
    stamp(report, root)
    (root / REPORT).parent.mkdir(parents=True, exist_ok=True)
    (root / REPORT).write_bytes((json.dumps(report, indent=1) + "\n").encode())
    draw(root, report)
    failed = [r["case"] for r in results if r["outcome"] in ("failed", "simulation_failed")]
    if failed:
        print(f"cases that imported and failed: {failed}", file=sys.stderr)


def draw(root, report):
    """One panel per figure case: the suite's expected values against MANTRA's."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import dashboard_style as style

    style.use()
    panels = report["figure"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, panel in zip(axes.flat, panels):
        ax.set_title(f"{panel['tag']}: case {panel['case']} ({panel['outcome'].replace('_', ' ')})", fontsize=10)
        series = panel.get("series")
        if series is None:
            ax.text(0.5, 0.5, "\n".join(wrap(panel.get("reason", panel["outcome"]), 40)), ha="center", va="center",
                    transform=ax.transAxes, fontsize=8, color=style.TEXT_MUTED)
            ax.set_xticks([])
            ax.set_yticks([])
            continue
        for colour, (name, values) in zip(style.SERIES * 4, series["variables"].items()):
            ax.plot(series["times"], values["expected"], "-", color=colour, lw=1.5, label=f"{name}: suite")
            simulated = [float("nan") if v is None else v for v in values["simulated"]]
            ax.plot(series["times"], simulated, "o", color=colour, ms=3, mfc="none", label=f"{name}: MANTRA")
        ax.set_xlabel("time")
        ax.legend(fontsize=7, ncol=2 if len(series["variables"]) > 2 else 1)
    fig.suptitle("SBML Test Suite: one case per component tag, chosen before the run (lines: the suite's "
                 "expected values; markers: MANTRA)", fontsize=11)
    fig.tight_layout()
    (root / ASSETS).mkdir(parents=True, exist_ok=True)
    fig.savefig(root / ASSETS / "test_suite_cases.svg")
    plt.close(fig)


def wrap(text, width):
    lines, line = [], ""
    for word in text.split():
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return lines + ([line] if line else [])


def matrix(cases, key):
    tally = {}
    for case in cases:
        if case["outcome"] == "not_a_time_course":
            continue
        for tag in case[key]:
            row = tally.setdefault(tag, Counter())
            row["cases"] += 1
            row[case["outcome"]] += 1
    return [
        [f"`{tag}`", str(row["cases"]), str(row["passed"]),
         str(row["refused"] + row["refused_at_simulation"]),
         str(row["failed"] + row["simulation_failed"])]
        for tag, row in sorted(tally.items(), key=lambda item: (-item[1]["passed"], item[0]))
    ]


def block(report):
    cases = report["cases"]
    counts = Counter(c["outcome"] for c in cases)
    time_courses = sum(1 for c in cases if c["outcome"] != "not_a_time_course")
    failed = counts["failed"]
    stopped = [c for c in cases if c["outcome"] == "simulation_failed"]
    passed = [c for c in cases if c["outcome"] == "passed"]
    worst = max((c["worst_error_over_bound"] for c in passed), default=0.0)
    levels = Counter(c["level"] for c in passed)
    lossy = sum(1 for c in passed if c["lossy_entries"])
    constructs = Counter(c["construct"] for c in cases if "construct" in c)
    trips = Counter(c["round_trip"]["outcome"] for c in passed)
    trip_worst = max((c["round_trip"]["worst_error_over_bound"] for c in passed
                      if c["round_trip"]["outcome"] == "passed"), default=0.0)
    trip_reasons = Counter(c["round_trip"].get("reason", "") for c in passed
                           if c["round_trip"]["outcome"] != "passed")
    wrong = (
        "No case that imported gave a value outside the criterion"
        if failed == 0
        else f"**{failed} of the imported cases gave a value outside the criterion** (listed in the "
             "report): the importer is wrong on them"
    )
    verdict = wrong + (
        ": every construct outside the subset was refused by name." if not stopped
        else ". The criterion stated above is still not met, because the simulation stopped with an error "
             "in " + "; ".join(f"case {c['case']} (`{c['reason']}`)" for c in stopped) + "."
    )
    lines = [
        f"Recorded at {describe(report)} on SBML Test Suite release {report['release']} "
        f"(`{report['source']['sha256'][:12]}`, fetched and checked, never committed): "
        f"{len(cases)} semantic cases, {time_courses} of them time courses.",
        "",
        table(
            ["outcome", "cases"],
            ["---", "---:"],
            [
                ["passed (every value within the case's own tolerance)", str(counts["passed"])],
                ["refused by name at import", str(counts["refused"])],
                ["refused by name where the solve met it", str(counts["refused_at_simulation"])],
                ["imported and gave a wrong value", str(failed)],
                ["imported, and the simulation stopped with an error", str(len(stopped))],
                ["not a time course (flux balance, stochastic)", str(counts["not_a_time_course"])],
                ["no level the importer reads", str(counts["no_level_read"])],
            ],
        ),
        "",
        f"{verdict} The largest error of a passing case is {worst:.3g} of its bound. The passing cases "
        f"were read at " + ", ".join(f"{level.upper()} ({n})" for level, n in sorted(levels.items(), reverse=True))
        + f"; {lossy} of them imported with a lossy entry (units the document does not give).",
        "",
        "**Round trip.** Each passing case's package was exported (`mantra exchange sbml-export`), "
        "imported again observing the same outputs, simulated and held to the same criterion:",
        "",
        table(
            ["round trip", "cases"],
            ["---", "---:"],
            [[outcome.replace("_", " "), str(n)] for outcome, n in sorted(trips.items())],
        ),
        "",
        f"The largest error of a passing round trip is {trip_worst:.3g} of its bound."
        + ("" if not trip_reasons else " Round trips that did not pass: "
           + "; ".join(f"{n} x {reason}" for reason, n in trip_reasons.most_common()) + "."),
        "",
        "Refusals, by the construct the sentence names:",
        "",
        table(
            ["construct refused", "cases"],
            ["---", "---:"],
            [[name, str(n)] for name, n in constructs.most_common()],
        ),
        "",
        "By the suite's component tags (time courses only; a case counts under each of its tags):",
        "",
        table(["component tag", "cases", "passed", "refused", "failed"], ["---", "---:", "---:", "---:", "---:"],
              matrix(cases, "component_tags")),
        "",
        "By the suite's test tags:",
        "",
        table(["test tag", "cases", "passed", "refused", "failed"], ["---", "---:", "---:", "---:", "---:"],
              matrix(cases, "test_tags")),
    ]
    if "figure" in report:
        lines += [
            "",
            "One case per component tag, the lowest-numbered time course carrying it (chosen before the run, "
            "whatever its outcome): "
            + ", ".join(f"{p['tag']} {p['case']} ({p['outcome'].replace('_', ' ')})" for p in report["figure"]) + ".",
            "",
            "![SBML Test Suite cases against their expected values](assets/test_suite_cases.svg)",
        ]
    return "\n".join(lines)


def render(root, check):
    report_path = root / REPORT
    readme = root / LAYER / "README.md"
    text = readme.read_text()
    if not report_path.exists():
        if check and "sbml-test-suite:begin" in text:
            raise SystemExit(f"{REPORT} is missing; run `just on-demand sbml-test-suite`")
        return
    report = json.loads(report_path.read_text())
    rendered = replace_block(text, "sbml-test-suite", block(report), readme)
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
