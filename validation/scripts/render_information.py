#!/usr/bin/env python3
"""Render the information-metric comparison of `validation/information/README.md` (section 2) from
`reports/information_metrics.json`, which `information_metrics.py` writes (issue #174). Where an
observation states a qualitative premise the report settles (the conditional operators exceed the
marginal ones, the score outer product is rank deficient), the renderer asserts it, so a rerun that
breaks it fails the render instead of leaving the page describing an older run. `--check` writes
nothing and fails when the page is out of date.

    python3 validation/scripts/render_information.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

COMMAND = "python3 validation/scripts/render_information.py"
CONDITIONAL = ("individual_expected_fim_at_eta_zero", "conditional_gauss_newton")
MARGINAL = ("population_observed_hessian", "monte_carlo_expected_fim")


def require(condition, message):
    if not condition:
        raise SystemExit(f"{message}; the page's prose no longer matches its report")


def status_cell(metric, subjects, dimension):
    status = metric["factorization_status"]
    if status == "spd_cholesky":
        return "`spd_cholesky`"
    name = status.split(":")[0]
    return f"`{name}` (rank-deficient, $N={subjects} < p={dimension}$)"


def blocks(report):
    by_kind = {metric["kind"]: metric for metric in report["metrics"]}
    subjects = report["subjects"]
    dimension = len(report["parameters"])
    samples = report["monte_carlo"]["samples"]
    diagonals = {kind: metric["diagonal"] for kind, metric in by_kind.items()}

    rows = []
    for metric in report["metrics"]:
        label = metric["label"]
        if metric["kind"] == "monte_carlo_expected_fim":
            label = f"{label} ($S={samples}$)"
        rows.append(
            [f"**{label}**"]
            + [f"{value:.2f}" for value in metric["diagonal"]]
            + [status_cell(metric, subjects, dimension)]
        )
    header = ["Metric"] + [
        f"$\\mathcal{{I}}_{{{i + 1},{i + 1}}}$ ({name})" for i, name in enumerate(report["parameters"])
    ] + ["Factorization Status"]
    metrics_table = table(header, ["---"] + [":---:"] * (dimension + 1), rows)

    # 1. conditional versus marginal curvature
    ratios = [
        diagonals[conditional][i] / diagonals[marginal][i]
        for conditional in CONDITIONAL
        for marginal in MARGINAL
        for i in range(dimension)
    ]
    require(min(ratios) > 1.0, "a conditional diagonal no longer exceeds a marginal one")
    conditional_all = [value for kind in CONDITIONAL for value in diagonals[kind]]
    marginal_all = [value for kind in MARGINAL for value in diagonals[kind]]
    first = (
        "1. **Conditional vs. Marginal Curvature**: The conditional metrics (`Expected at eta=0` and "
        "`Conditional Gauss-Newton`) yield diagonal curvatures between "
        f"{min(conditional_all):.0f} and {max(conditional_all):.0f}, because they condition on fixed "
        "individual random effects without marginalization. The marginal population metrics "
        "(`Observed Hessian` and `Monte Carlo Expected FIM`) properly reflect population-level "
        f"uncertainty, yielding diagonal curvatures between {min(marginal_all):.0f} and "
        f"{max(marginal_all):.0f}. Every conditional diagonal is at least {min(ratios):.0f} times the "
        "marginal diagonal of the same parameter."
    )

    # 2. Monte Carlo against the observed Hessian
    spread = [
        max(a, b) / min(a, b)
        for a, b in zip(diagonals["monte_carlo_expected_fim"], diagonals["population_observed_hessian"])
    ]
    require(max(spread) < 2.0, "the Monte Carlo and observed-Hessian diagonals differ by more than a factor of 2")
    second = (
        f"2. **Information Equality at S={samples}**: the empirical score outer product "
        "`MonteCarloExpectedFim` and the `PopulationObservedHessian` have diagonals within a factor of "
        f"{max(spread):.1f} of each other (table above), as the Fisher information equality "
        "$\\mathbb{E}[\\nabla \\ell \\nabla \\ell^T] = \\mathbb{E}[\\nabla^2 \\ell]$ for the Laplace "
        f"objective predicts. This report has one replicate count ($S={samples}$); how the agreement "
        "changes with $S$ is not measured here."
    )

    # 3. OPG rank honesty
    opg = by_kind["subject_score_outer_product"]
    require(subjects < dimension, "the fixture no longer has fewer subjects than parameters")
    require(opg["factorization_status"].startswith("not_positive_definite"), "the OPG is no longer reported rank deficient")
    third = (
        f"3. **OPG Rank Honesty**: With $N={subjects}$ subjects, `SubjectScoreOuterProduct` has "
        f"mathematical rank $\\le {subjects}$ in a {dimension}-dimensional parameter space. Rather than "
        f"silently regularizing, MANTRA reports `{opg['factorization_status']}`, preserving strict "
        "diagnostic honesty."
    )
    return {
        "metrics": metrics_table,
        "observation-1": first,
        "observation-2": second,
        "observation-3": third,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "information"
    report = json.loads((layer / "reports" / "information_metrics.json").read_text())
    render(layer / "README.md", blocks(report), args.check, COMMAND)


if __name__ == "__main__":
    main()
