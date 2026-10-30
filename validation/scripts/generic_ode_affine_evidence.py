#!/usr/bin/env python3
"""The evidence of validation/generic_ode_affine (issue #139): the affine-in-state survey, the
matrix-exponential backend's agreement tables and its cost study.

Every checked-in model package with a `generic_ode` component (under `fixtures/` and `validation/`)
is compiled by `mantra inspect-model`, which reports whether compilation proved the component's
dynamics affine in its state (`y' = A y + b`, `A` and `b` constant between events) and, where it
did not, every reason by name. The verdicts are written to `reports/affine_survey.json`, the
README's survey tables are rendered from that report, and the figure is drawn from it.

The backend's agreement tables are written by `crates/mantra-engine/tests/
generic_ode_exponential_backend.rs` under `MANTRA_GENERIC_ODE_AFFINE_TABLE_DIR` (`just validation`),
and the cost study by `crates/mantra-fit/examples/generic_ode_affine_benchmark.rs` (on demand,
`just generic-ode-affine-benchmark`, stamped with its revision); both are rendered here.

`--check` runs nothing and writes nothing: it fails if the README is not what the reports render
to, or if a report contradicts what the README says of it.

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
# Written by `crates/mantra-engine/tests/generic_ode_exponential_backend.rs` under
# `MANTRA_GENERIC_ODE_AFFINE_TABLE_DIR` (`just validation`).
TABLES = LAYER / "reports" / "backend"
# The on-demand cost study (`just generic-ode-affine-benchmark`), stamped with its revision.
BENCHMARK = LAYER / "reports" / "benchmark.json"
BENCHMARK_FIGURE = LAYER / "assets" / "benchmark.svg"
ORDERS = ["value", "first", "second", "third", "fourth"]

REASONS = {
    "product_of_states": "product of state-reading factors",
    "state_in_denominator": "state in a denominator",
    "nonlinear_operation": "nonlinear operation on the state",
    "state_reading_parameter": "state-reading individual parameter",
    "smooth_covariate_coefficient": "coefficient reads a smooth covariate",
    "transit_input": "transit input",
    "time_coefficient": "term reads the event time",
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
    elif kind == "time_coefficient" and reason["reason"].get("through"):
        text = f"{text} (`{reason['reason']['through']}`)"
    compartment = reason.get("compartment")
    return f"{text} in d{compartment}/dt" if compartment else text


def survey(root, mantra):
    entries = []
    for relative, model in generic_ode_packages(root):
        component = next(c for c in model["components"] if c.get("kind") == "generic_ode")
        run = subprocess.run([mantra, "inspect-model", str(root / relative)],
                             capture_output=True, text=True)
        entry = {
            "path": relative.as_posix(),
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


def sci(value):
    return "0" if value == 0 else f"{value:.1e}"


def load_tables(root):
    names = ["integrator_agreement_pkpd", "integrator_agreement_state_dependent_dose",
             "integrator_agreement_covariates", "reference_pkpd", "authored_twin"]
    return {name: json.loads((root / TABLES / f"{name}.json").read_text()) for name in names}


def agreement_block(evidence):
    tables = evidence["tables"]
    rows = []
    for name in ("integrator_agreement_pkpd", "integrator_agreement_state_dependent_dose",
                 "integrator_agreement_covariates"):
        for row in tables[name]:
            rows.append([row["scenario"]] + [sci(row["errors"][order]) for order in ORDERS])
    return table(["scenario", "value", "first", "second", "third", "fourth"],
                 [":--"] + ["--:"] * 5, rows)


def reference_block(evidence):
    tables = evidence["tables"]
    rows = [[row["backend"]] + [sci(row["error"][order]) for order in ORDERS]
            for row in tables["reference_pkpd"]]
    rows += [[row["scenario"]] + [sci(row["errors"][order]) for order in ORDERS]
             for row in tables["authored_twin"]]
    return table(["against", "value", "first", "second", "third", "fourth"],
                 [":--"] + ["--:"] * 5, rows)


def benchmark_block(evidence):
    benchmark = evidence["benchmark"]
    if benchmark is None:
        return "_Not yet run: `just generic-ode-affine-benchmark`._"
    rows = []
    for case in benchmark["cases"]:
        integrator, exponential = case["integrator"], case["matrix_exponential"]

        def pair(key):
            return f"{integrator[key] * 1e3:.3g} / {exponential[key] * 1e3:.3g}"

        def fit(arm):
            if "error" in arm["fit"]:
                return "failed"
            converged = "" if arm["fit"]["converged"] else ", not converged"
            return f"{arm['fit']['seconds']:.3g} s, {arm['fit']['iterations']} it{converged}"

        gap = case["fit_objective_gap"]
        difference = case["fit_parameter_largest_relative_difference"]
        rows.append([
            case["case"], case["subjects"], pair("simulate_seconds"), pair("objective_seconds"),
            pair("gradient_seconds"), f"{fit(integrator)} / {fit(exponential)}",
            f"{case['speedup']['fit']:.1f}x",
            "-" if gap is None else sci(gap),
            "-" if difference is None else sci(difference),
        ])
    head = (f"Revision `{benchmark.get('head', '?')}`"
            f"{' (dirty tree)' if benchmark.get('working_tree_dirty') else ''}; "
            f"optimizer `{benchmark['optimizer']}`; times in ms, integrator / matrix exponential, "
            f"median of {benchmark['repeats']}.\n\n")
    return head + table(
        ["case", "subjects", "simulate", "objective", "gradient", "fit", "fit speedup",
         "fit objective gap", "largest parameter difference"],
        [":--", "--:", "--:", "--:", "--:", "--:", "--:", "--:", "--:"], rows)


def findings_block(evidence):
    """The three 'what this shows' bullets: every figure is a range over the reports' rows."""
    tables = evidence["tables"]
    reference = {row["backend"]: row["error"] for row in tables["reference_pkpd"]}

    def span(values):
        return f"{sci(min(values))} to {sci(max(values))}"

    exponential = span(list(reference["matrix exponential"].values()))
    default = span(list(reference["integrator (default tolerance)"].values()))
    tight = span(list(reference["integrator (rtol 1e-11)"].values()))
    lines = [
        "- **Accuracy.** Against the independent reference the exponential backend's error, over every order "
        f"through the fourth, is {exponential}. The integrator at its default tolerance is {default} from the "
        f"same reference, and {tight} at `rtol 1e-11`. On an affine component the exponential is the more "
        "accurate of the two, not merely the faster.",
    ]
    benchmark = evidence["benchmark"]
    if benchmark is not None:
        cases = benchmark["cases"]
        trivial = min(cases, key=lambda case: case["speedup"]["fit"])
        rest = [case for case in cases if case is not trivial]

        def ratio(key, group):
            values = [case["speedup"][key] for case in group]
            if len(values) == 1:
                return f"{values[0]:.2f}"
            return f"{min(values):.2f} to {max(values):.2f}"

        largest = max(rest, key=lambda case: case["speedup"]["fit"])
        gaps = [case["fit_objective_gap"] for case in cases if case["fit_objective_gap"] is not None]
        lines += [
            "- **Cost.** Measured against today's integrator, after the `generic_ode` speed work of issues #253/#254, "
            f"the gain on the {len(rest)} cases other than `{trivial['case']}` is {ratio('objective', rest)} times on the "
            f"objective, {ratio('gradient', rest)} times on the gradient and {ratio('fit', rest)} times on a fit "
            "(integrator time over matrix-exponential time, one run). It is largest on "
            f"`{largest['case']}`. Where the right-hand side is trivial (`{trivial['case']}`) the two cost about the "
            f"same: {ratio('objective', [trivial])} on the objective, {ratio('gradient', [trivial])} on the gradient and "
            f"{ratio('fit', [trivial])} on the fit. The cost of the same study against the integrator of "
            "[`validation/matrix_exponential/README.md`](../matrix_exponential/README.md) is that page's.",
            "- **Fits.** Each fit takes as many iterations on either backend and reaches the same optimum, up to "
            f"the integrator's tolerance (objective gaps {span(gaps)}).",
        ]
    return "\n".join(lines)


SURVEY_BLOCKS = {
    "affine-survey-summary": summary_block,
    "affine-survey-reasons": reasons_block,
    "affine-survey-packages": packages_block,
}

EVIDENCE_BLOCKS = {
    "backend-integrator-agreement": agreement_block,
    "backend-reference": reference_block,
    "backend-benchmark": benchmark_block,
    "backend-findings": findings_block,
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


def verify_backend(evidence):
    tables = evidence["tables"]
    reference = {row["backend"]: row["error"] for row in tables["reference_pkpd"]}
    exponential = max(reference["matrix exponential"].values())
    if exponential >= 1e-11:
        raise SystemExit(f"the README says the exponential meets the reference to 1e-11: {exponential}")
    default = max(reference["integrator (default tolerance)"].values())
    if default <= 1e3 * exponential:
        raise SystemExit("the README says the default integrator is far from the reference")
    for row in tables["authored_twin"]:
        if max(row["errors"].values()) >= 1e-12:
            raise SystemExit("the README says the authored twin agrees to 1e-12")
    benchmark = evidence["benchmark"]
    if benchmark is not None:
        # Timings are not asserted (they move with the machine); what the README says of the fits
        # is: both backends converge, in the same number of iterations, to the same optimum.
        for case in benchmark["cases"]:
            arms = (case["integrator"]["fit"], case["matrix_exponential"]["fit"])
            if not all(arm.get("converged") for arm in arms):
                raise SystemExit(f"{case['case']}: the README says both fits converge")
            if arms[0]["iterations"] != arms[1]["iterations"]:
                raise SystemExit(f"{case['case']}: the README says both fits take as many steps")
            if case["fit_objective_gap"] > 1e-6 * max(1.0, abs(arms[0]["objective"])):
                raise SystemExit(f"{case['case']}: the README says both fits reach one optimum")


def plot_benchmark(root, evidence):
    import matplotlib.pyplot as plt
    import dashboard_style

    benchmark = evidence["benchmark"]
    if benchmark is None:
        return
    dashboard_style.use()
    cases = benchmark["cases"]
    keys = [("simulate", "simulate"), ("objective", "Laplace objective"),
            ("gradient", "gradient"), ("fit", "fit")]
    figure, axis = plt.subplots(figsize=(10, 4))
    width = 0.8 / len(keys)
    for index, ((key, label), color) in enumerate(zip(keys, dashboard_style.SERIES)):
        positions = [case_index + (index - (len(keys) - 1) / 2) * width
                     for case_index in range(len(cases))]
        axis.bar(positions, [case["speedup"][key] for case in cases], width, label=label,
                 color=color)
    axis.set_xticks(range(len(cases)))
    axis.set_xticklabels([case["case"] for case in cases], fontsize=8)
    axis.set_yscale("log")
    axis.axhline(1.0, color=dashboard_style.TEXT_MUTED, linewidth=0.8)
    axis.set_ylabel("integrator time / matrix-exponential time")
    axis.set_title("Matrix-exponential execution of an affine generic_ode")
    axis.set_axisbelow(True)
    axis.grid(axis="y")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(root / BENCHMARK_FIGURE)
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
    evidence = {
        "tables": load_tables(root),
        "benchmark": json.loads((root / BENCHMARK).read_text())
        if (root / BENCHMARK).exists() else None,
    }
    verify_backend(evidence)
    readme = root / LAYER / "README.md"
    text = readme.read_text()
    rendered = text
    for name, block in SURVEY_BLOCKS.items():
        rendered = replace_block(rendered, name, block(report), readme)
    for name, block in EVIDENCE_BLOCKS.items():
        rendered = replace_block(rendered, name, block(evidence), readme)
    if args.check:
        if rendered != text:
            raise SystemExit(f"{readme} is not what its report renders to; run "
                             "generic_ode_affine_evidence.py")
        return
    (root / REPORT).parent.mkdir(parents=True, exist_ok=True)
    (root / REPORT).write_bytes((json.dumps(report, indent=2) + "\n").encode())
    readme.write_bytes(rendered.encode())
    plot(root, report)
    plot_benchmark(root, evidence)


if __name__ == "__main__":
    main()
