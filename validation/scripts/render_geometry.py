#!/usr/bin/env python3
"""Render the numbers of `validation/geometry/README.md` from its six oral geometry reports (issue #174).

The operator table states, per report, its status, factorization, shape, rank and diagnostics; the
last paragraph (the exact Laplace observed Hessian at a non-optimum) is formatted from
`reports/oral_geometry_report.population_laplace_nll_observed_hessian.json`. `--check` writes nothing
and fails when the page is out of date.

    python3 validation/scripts/render_geometry.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

REPORTS = [
    ("oral_geometry_report.json", "expected information at eta = 0 (`oral.geometry-request.json`)"),
    ("oral_geometry_report.conditional_gauss_newton.json", "`conditional-gauss-newton`"),
    ("oral_geometry_report.population_observed_hessian.json", "`population-observed-hessian`"),
    ("oral_geometry_report.population_laplace_nll_observed_hessian.json", "`population-laplace-nll-observed-hessian`"),
    ("oral_geometry_report.subject_score_outer_product.json", "`subject-score-outer-product`"),
    ("oral_geometry_report.monte_carlo_expected_fim.json", "`monte-carlo-expected-fim`"),
]
LAPLACE = "oral_geometry_report.population_laplace_nll_observed_hessian.json"


def load(reports, name):
    return json.loads((reports / name).read_text())


def operator_table(reports):
    rows = []
    for name, label in REPORTS:
        d = load(reports, name)
        eig = d["spectrum"]["eigenvalues"]
        status = d["information"]["factorization_status"].split(":")[0]
        rows.append(
            [
                label,
                f"`{d['status']}`",
                f"`{status}`",
                str(len(d["subject_contributions"])),
                str(len(d["information"]["parameters"])),
                str(d["spectrum"]["numerical_rank"]),
                str(sum(1 for e in eig if e < 0)),
                ", ".join(f"`{x['code']}`" for x in d["diagnostics"]) or "none",
            ]
        )
    return table(
        ["Operator", "Status", "Factorization", "Subjects", "Coordinates", "Numerical rank", "Negative eigenvalues", "Diagnostics"],
        ["---", "---", "---", "---:", "---:", "---:", "---:", "---"],
        rows,
    )


def laplace_paragraph(reports):
    d = load(reports, LAPLACE)
    eig = d["spectrum"]["eigenvalues"]
    negative = [e for e in eig if e < 0]
    codes = [x["code"] for x in d["diagnostics"]]
    most = min(d["weak_direction_probes"], key=lambda p: p["eigenvalue"])
    probes = []
    for p in d["weak_direction_probes"]:
        lowering = [b for b in p["branches"] if b["objective_change"] < 0]
        probes.append((p["scaling"], lowering))
    def branch_text(lowering):
        signs = ", ".join("{:+d}".format(b["sign"]) for b in lowering) or "none"
        changes = ", ".join("{:.3f}".format(b["objective_change"]) for b in lowering) or "n/a"
        return signs, changes

    lowering_text = "; ".join(
        "at `{}` the branch with sign {} lowers the objective (`objective_change` = {})".format(scaling, *branch_text(lowering))
        for scaling, lowering in probes
    )
    return (
        "`oral.geometry-request.population-laplace-nll-observed-hessian.json` runs the exact\n"
        f"Laplace observed Hessian on the oral fixture ({len(d['information']['parameters'])} coordinates).\n"
        f"`{LAPLACE}` is shipped as\n"
        "evidence rather than smoothed over: the fixture's parameters are not a fitted optimum\n"
        f"and the population has {len(d['subject_contributions'])} subjects, so this observed Hessian has {len(negative)} negative\n"
        f"eigenvalue{'s' if len(negative) != 1 else ''} ({', '.join(f'`{e:.3f}`' for e in negative)}), the report status is `{d['status']}`\n"
        f"({', '.join(f'`{c}`' for c in codes[:1])}), and the weak-direction probe along the most negative direction (eigenvalue "
        f"`{most['eigenvalue']:.3f}`) shows the objective is not at a minimum: {lowering_text}. "
        "Curvature and\ngeodesics are still rejected for every observed-Hessian kind."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "geometry"
    reports = layer / "reports"
    render(
        layer / "README.md",
        {"operators": operator_table(reports), "laplace-hessian": laplace_paragraph(reports)},
        args.check,
        "python3 validation/scripts/render_geometry.py .",
    )


if __name__ == "__main__":
    main()
