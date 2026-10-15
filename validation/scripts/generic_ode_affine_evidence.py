#!/usr/bin/env python3
"""The affine-in-state survey of validation/generic_ode_affine (issue #139).

Every checked-in model package with a `generic_ode` component (under `fixtures/` and `validation/`)
is compiled by `mantra inspect-model`, which reports whether compilation proved the component's
dynamics affine in its state (`y' = A y + b`, `A` and `b` constant between events) and, where it
did not, every reason by name. The verdicts are written to `reports/affine_survey.json`, the
README's survey tables are rendered from that report, and the figure is drawn from it.

`--check` runs nothing and writes nothing: it fails if the README is not what the report renders
to, or if the report contradicts what the README says of it.

Usage: generic_ode_affine_evidence.py [ROOT] [--check] [--mantra PATH]
"""

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_parallel_readmes import replace_block, table  # noqa: E402

LAYER = Path("validation/generic_ode_affine")
REPORT = LAYER / "reports" / "affine_survey.json"
FIGURE = LAYER / "assets" / "affine_survey.svg"

REASONS = {
    "product_of_states": "product of state-reading factors",
    "state_in_denominator": "state in a denominator",
    "nonlinear_operation": "nonlinear operation on the state",
    "state_reading_parameter": "state-reading individual parameter",
    "smooth_covariate_coefficient": "coefficient reads a smooth covariate",
    "transit_input": "transit input",
}


def generic_ode_packages(root):
    found = []
    for base in ("fixtures", "validation"):
        for path in sorted((root / base).rglob("*.json")):
            relative = path.relative_to(root)
            if "reports" in relative.parts:
                continue
            try:
                document = json.loads(path.read_text())
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            model = document.get("scientific_model") if isinstance(document, dict) else None
            if not isinstance(model, dict):
                continue
            if any(isinstance(c, dict) and c.get("kind") == "generic_ode"
                   for c in model.get("components", [])):
                found.append((relative, model))
    return found


def reason_text(reason):
    kind = reason["reason"]["kind"]
    text = REASONS[kind]
    if kind == "nonlinear_operation":
        text = f"`{reason['reason']['op']}` of the state"
    elif kind == "smooth_covariate_coefficient":
        source = reason["reason"].get("covariate") or reason["reason"].get("through")
        text = f"{text} (`{source}`)"
    compartment = reason.get("compartment")
    return f"{text} in d{compartment}/dt" if compartment else text


def survey(root, mantra):
    entries = []
    for relative, model in generic_ode_packages(root):
        component = next(c for c in model["components"] if c.get("kind") == "generic_ode")
        run = subprocess.run([mantra, "inspect-model", str(root / relative)],
                             capture_output=True, text=True)
        entry = {
            "path": str(relative),
            "model": model.get("id"),
            "compartments": len(component.get("compartments", [])),
        }
        if run.returncode != 0:
            entry["compiles"] = False
            entry["error"] = run.stderr.strip().splitlines()[-1] if run.stderr.strip() else ""
        else:
            analysis = json.loads(run.stdout)["execution"]["components"][0]["affine_in_state"]
            entry["compiles"] = True
            entry["affine"] = analysis["affine"]
            if analysis["affine"]:
                entry["nonzero_rates"] = analysis["nonzero_rates"]
                entry["constant_terms"] = analysis["constant_terms"]
            else:
                entry["reasons"] = analysis["reasons"]
        entries.append(entry)
    return {"issue": 139, "packages": entries}


def verdict(entry):
    if not entry["compiles"]:
        return "does not compile"
    if entry["affine"]:
        return "affine, with constant input" if entry["constant_terms"] else "affine"
    return "not affine"


def counts(report):
    return Counter(verdict(entry) for entry in report["packages"])


def reason_counts(report):
    tally = Counter()
    for entry in report["packages"]:
        for kind in {reason["reason"]["kind"] for reason in entry.get("reasons", [])}:
            tally[kind] += 1
    return tally


def verify(report):
    packages = report["packages"]
    if not packages:
        raise SystemExit("the survey found no generic_ode package")
    for entry in packages:
        if entry["compiles"] and not entry["affine"] and not entry["reasons"]:
            raise SystemExit(f"{entry['path']}: refused without a reason")
    # The README's controls: the fixtures it names must have the verdicts it gives them.
    expected = {
        "fixtures/two_compartment_iv_bolus.model.json": "affine",
        "fixtures/generic_ode_multi_route.model.json": "affine",
        "fixtures/one_compartment_iv_bolus_michaelis_menten.model.json": "not affine",
        "fixtures/generic_ode_transit_fixed_n.model.json": "not affine",
        "validation/covariates_time_varying/fixtures/initial_covariate_generic_ode_smooth.model.json":
            "not affine",
    }
    by_path = {entry["path"]: entry for entry in packages}
    for path, wanted in expected.items():
        if path not in by_path or verdict(by_path[path]) != wanted:
            raise SystemExit(f"{path}: expected `{wanted}`, the survey says "
                             f"`{verdict(by_path[path]) if path in by_path else 'absent'}`")


def summary_block(report):
    tally = counts(report)
    total = len(report["packages"])
    rows = [[name, tally[name]] for name in
            ("affine", "affine, with constant input", "not affine", "does not compile")]
    rows.append(["**total**", total])
    return table(["verdict", "packages"], [":--", "--:"], rows)


def reasons_block(report):
    tally = reason_counts(report)
    rows = [[REASONS[kind], tally[kind]] for kind in REASONS if tally[kind]]
    return table(["reason (a package may have several)", "packages"], [":--", "--:"], rows)


def packages_block(report):
    rows = []
    for entry in report["packages"]:
        if not entry["compiles"]:
            detail = entry["error"]
        elif entry["affine"]:
            detail = f"{entry['nonzero_rates']} rates, {entry['constant_terms']} constant terms"
        else:
            detail = "; ".join(reason_text(reason) for reason in entry["reasons"])
        rows.append([f"`{entry['path']}`", entry["compartments"], verdict(entry), detail])
    return table(["package", "compartments", "verdict", "detail"], [":--", "--:", ":--", ":--"], rows)


BLOCKS = {
    "affine-survey-summary": summary_block,
    "affine-survey-reasons": reasons_block,
    "affine-survey-packages": packages_block,
}


def plot(root, report):
    import matplotlib.pyplot as plt
    import dashboard_style

    dashboard_style.use()
    tally = counts(report)
    reasons = reason_counts(report)
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [2, 3]})
    names = ["affine", "affine, with constant input", "not affine"]
    left.barh(names, [tally[name] for name in names],
              color=[dashboard_style.TEAL, dashboard_style.BLUE, dashboard_style.ORANGE])
    left.invert_yaxis()
    left.set_xlabel("packages")
    left.set_title("Checked-in generic_ode packages")
    kinds = [kind for kind in REASONS if reasons[kind]]
    right.barh([REASONS[kind] for kind in kinds], [reasons[kind] for kind in kinds],
               color=dashboard_style.ORANGE)
    right.invert_yaxis()
    right.set_xlabel("packages")
    right.set_title("Why the rest are not affine")
    for axis in (left, right):
        axis.set_axisbelow(True)
        axis.grid(axis="x")
    figure.tight_layout()
    (root / FIGURE).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(root / FIGURE)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--mantra", default="target/release/mantra")
    args = parser.parse_args()
    root = Path(args.root)
    if args.check:
        report = json.loads((root / REPORT).read_text())
    else:
        report = survey(root, str(root / args.mantra))
    verify(report)
    readme = root / LAYER / "README.md"
    text = readme.read_text()
    rendered = text
    for name, block in BLOCKS.items():
        rendered = replace_block(rendered, name, block(report), readme)
    if args.check:
        if rendered != text:
            raise SystemExit(f"{readme} is not what its report renders to; run "
                             "generic_ode_affine_evidence.py")
        return
    (root / REPORT).parent.mkdir(parents=True, exist_ok=True)
    (root / REPORT).write_text(json.dumps(report, indent=2) + "\n")
    readme.write_text(rendered)
    plot(root, report)


if __name__ == "__main__":
    main()
