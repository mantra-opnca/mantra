#!/usr/bin/env python3
"""Render the failure-capture summary table and report list of `validation/error-handling/README.md`
from the four committed reports (issue #174). `--check` writes nothing and fails when the page is
out of date.

    python3 validation/scripts/render_error_handling.py [ROOT] [--check]

The two default (short-circuit) rows have no report: the run exits non-zero and writes nothing. What
the page says of them (exit code 1, the error text names the failing subject and the opt-in flag) is
asserted by `crates/mantra-cli/tests/error_handling_cli.rs`, which `just check` runs.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

MODEL = "oral_lognormal.model.json"
MIXED_EVENTS = "mixed_population.events.json"
ALL_EVENTS = "all_adversarial_population.events.json"


def load(layer, name):
    return json.loads((layer / "reports" / name).read_text())


def eta(values):
    return "[" + ", ".join(f"{value:g}" for value in values) + "]"


def summary(partial, total, sim_partial, sim_total):
    failure = partial["failures"][0]
    sim_failure = sim_partial["failures"][0]
    rows = [
        [
            "**Population Evaluation (Default)**",
            "Mixed (3 subjects: 2 valid, 1 adversarial)",
            f"`mantra evaluate-population {MODEL} {MIXED_EVENTS}`",
            "`1`",
            "`Err`",
            "n/a",
            "n/a",
            "n/a",
            "n/a",
            f"Short-circuits on `{failure['subject']}` and writes no report. The error names the subject and the stage and gives an actionable hint to opt in via `--capture-failures` (asserted by `crates/mantra-cli/tests/error_handling_cli.rs`).",
        ],
        [
            "**Population Evaluation (Captured)**",
            "Mixed (3 subjects: 2 valid, 1 adversarial)",
            "`mantra evaluate-population ... --capture-failures --output reports/evaluation_partial_success.json`",
            "`0`",
            f"`{partial['status']}`",
            partial["total_subjects"],
            partial["evaluated_subjects"],
            partial["failed_subjects"],
            f"`{partial['objective']:.6f}`",
            f"`{failure['subject']}` captured in `failures` at `{failure['stage']}` with `{failure['error_kind']}` and partial state $\\eta = {eta(failure['partial_state']['eta'])}$. "
            + " and ".join(f"`{subject['subject']}`" for subject in partial["subjects"])
            + (" converged." if all(subject["converged"] for subject in partial["subjects"]) else " were evaluated, not all converged."),
        ],
        [
            "**Population Evaluation (All Fail)**",
            "All Adversarial (2 subjects: 2 adversarial)",
            "`mantra evaluate-population ... --capture-failures --output reports/evaluation_total_failure.json`",
            "`0`",
            f"`{total['status']}`",
            total["total_subjects"],
            total["evaluated_subjects"],
            total["failed_subjects"],
            "`null`" if total.get("objective") is None else f"`{total['objective']}`",
            f"All {len(total['failures'])} subjects documented in `failures`. `population_failure` is `\"{total['population_failure']}\"`; the objective is `null` (avoiding a false zero loss).",
        ],
        [
            "**Stochastic Simulation (Default)**",
            "Mixed (3 subjects: 2 valid, 1 adversarial)",
            f"`mantra simulate {MODEL} {MIXED_EVENTS} --with-variability`",
            "`1`",
            "`Err`",
            "n/a",
            "n/a",
            "n/a",
            "N/A",
            "Short-circuits on `subject-2` during observation noise generation and writes no report. The error names the replicate and subject and gives an actionable hint (asserted by the same test file).",
        ],
        [
            "**Stochastic Simulation (Captured)**",
            "Mixed (3 subjects: 2 valid, 1 adversarial)",
            "`mantra simulate ... --with-variability --capture-failures --output reports/simulation_partial_success.json`",
            "`0`",
            "`Ok`",
            *subject_counts(sim_partial),
            "N/A",
            f"{len(sim_partial['records'])} simulated records generated for "
            + " and ".join(f"`{subject}`" for subject in sorted({record["subject"] for record in sim_partial["records"]}))
            + f". `{sim_failure['subject']}` recorded in `failures` with `{sim_failure['error_kind']}`.",
        ],
        [
            "**Stochastic Simulation (All Fail)**",
            "All Adversarial (2 subjects: 2 adversarial)",
            "`mantra simulate ... --with-variability --capture-failures --output reports/simulation_total_failure.json`",
            "`0`",
            "`Ok`",
            *subject_counts(sim_total),
            "N/A",
            f"{len(sim_total['records'])} records generated. All {len(sim_total['failures'])} subjects documented in `failures`. `simulation_failure` is `\"{sim_total['simulation_failure']}\"`.",
        ],
    ]
    header = ["Workflow", "Population Fixture", "CLI Arguments / Flags", "Exit Code", "Result Status", "Total Subj", "Eval Subj", "Fail Subj", "Objective ($\\text{NLL}$)", "Diagnostic / Failure Context"]
    return table(header, ["---", "---", "---", ":---:", ":---:", ":---:", ":---:", ":---:", ":---:", "---"], rows)


def subject_counts(report):
    """Total, evaluated and failed subjects of a simulation report: subjects with records, subjects
    in `failures`, never inferred from the fixture."""
    evaluated = {record["subject"] for record in report["records"]}
    failed = {failure["subject"] for failure in report["failures"]}
    return len(evaluated | failed), len(evaluated), len(failed)


def reports(partial, total, sim_partial, sim_total):
    return "\n".join(
        [
            f"- [`reports/evaluation_partial_success.json`](reports/evaluation_partial_success.json): Partial success population evaluation report demonstrating preserved denominators (`total_subjects: {partial['total_subjects']}`, `evaluated_subjects: {partial['evaluated_subjects']}`, `failed_subjects: {partial['failed_subjects']}`), evaluated subjects array, and detailed subject failure record.",
            f"- [`reports/evaluation_total_failure.json`](reports/evaluation_total_failure.json): Total population failure report demonstrating `status: \"{total['status']}\"`, `objective: null`, `evaluated_subjects: {total['evaluated_subjects']}`, and explicit `population_failure` string.",
            f"- [`reports/simulation_partial_success.json`](reports/simulation_partial_success.json): Stochastic simulation report with partial failure capture ({len(sim_partial['records'])} records, {len(sim_partial['failures'])} failure).",
            f"- [`reports/simulation_total_failure.json`](reports/simulation_total_failure.json): Stochastic simulation report with total failure capture ({len(sim_total['records'])} records, {len(sim_total['failures'])} failures).",
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "error-handling"
    partial, total = load(layer, "evaluation_partial_success.json"), load(layer, "evaluation_total_failure.json")
    sim_partial, sim_total = load(layer, "simulation_partial_success.json"), load(layer, "simulation_total_failure.json")
    render(
        layer / "README.md",
        {"summary": summary(partial, total, sim_partial, sim_total), "reports": reports(partial, total, sim_partial, sim_total)},
        args.check,
        "python3 validation/scripts/render_error_handling.py",
    )


if __name__ == "__main__":
    main()
