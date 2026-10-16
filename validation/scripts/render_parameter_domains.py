#!/usr/bin/env python3
"""Render the numbers of `validation/parameter_domains/README.md` from
`reports/parameter_domain_step_size_grid.json` (`just validation`; issue #174): the finite-difference
step-size table, the boundary-asymptotics table, the bounded-sampling statistics and the figures the
prose quotes. `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_parameter_domains.py [ROOT] [--check]
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


def sci(value, digits=3):
    """Scientific notation as LaTeX; plain decimals inside [1e-2, 1e3)."""
    if value == 0:
        return "$0$"
    if 1e-2 <= abs(value) < 1e3:
        return f"${value:.{digits}g}$"
    mantissa, exponent = f"{value:.{digits - 1}e}".split("e")
    return f"${mantissa} \\times 10^{{{int(exponent)}}}$"


def power_of_ten(value):
    exponent = round(math.log10(value))
    return f"$10^{{{exponent}}}$"


def fixture_block(report):
    fixture = report["canonical_fixture"]
    domain = fixture["domain"]
    steps = [item["step"] for item in fixture["step_size_grid"]]
    return (
        f"`reports/parameter_domain_step_size_grid.json` compares the exact analytic derivatives against "
        f"`mantra_reference::parameter_domains::reference_bounded_finite_difference_derivatives` (an "
        f"independent central-difference oracle) across step sizes $h = {power_of_ten(max(steps))[1:-1]}$ down to "
        f"${power_of_ten(min(steps))[1:-1]}$ for the canonical fixture "
        f"`fixtures/one_compartment_oral_bounded.model.json` ($Ka \\in ({domain['lower']:g}, "
        f"{domain['upper']:g})$ at nominal $Ka = {fixture['nominal_value']:g}$, $\\theta = "
        f"{fixture['chart_coordinate']:.4f}$):"
    )


def grid_block(report):
    rows = []
    for item in report["canonical_fixture"]["step_size_grid"]:
        rows.append(
            [power_of_ten(item["step"])]
            + [sci(item[f"d{order}_error"], 4) for order in (1, 2, 3, 4)]
        )
    return table(
        ["Step $h$", "$d1$ Abs Error", "$d2$ Abs Error", "$d3$ Abs Error", "$d4$ Abs Error"],
        [":---", ":---", ":---", ":---", ":---"],
        rows,
    )


def noise_block(report):
    item = next(i for i in report["canonical_fixture"]["step_size_grid"] if abs(i["step"] - 1e-5) < 1e-12)
    return (
        f"At $h = 10^{{-5}}$ the fourth-derivative stencil is off by {sci(item['d4_error'], 3)} in absolute "
        f"terms, against an exact value of ${report['canonical_fixture']['exact_derivatives']['d4']:.4f}$."
    )


def boundary_block(report):
    rows = []
    for item in report["boundary_asymptotics"]:
        lower, upper = item["near_lower"], item["near_upper"]
        rows.append(
            [
                power_of_ten(item["epsilon"]),
                f"${lower['p']:.10g}$",
                f"${lower['theta']:.3f}$",
                sci(lower["d1"], 4),
                f"${upper['p']:.12g}$",
                f"${upper['theta']:+.3f}$",
                sci(upper["d1"], 4),
            ]
        )
    return table(
        [
            "$\\epsilon$",
            "$p_{\\text{lower}} = L + \\epsilon$",
            "$\\theta_{\\text{lower}}$",
            "$d1_{\\text{lower}}$",
            "$p_{\\text{upper}} = U - \\epsilon$",
            "$\\theta_{\\text{upper}}$",
            "$d1_{\\text{upper}}$",
        ],
        [":---"] * 7,
        rows,
    )


def smallest_epsilon_block(report):
    item = min(report["boundary_asymptotics"], key=lambda i: i["epsilon"])
    theta = abs(item["near_lower"]["theta"])
    finite = all(
        math.isfinite(value)
        for row in report["boundary_asymptotics"]
        for side in ("near_lower", "near_upper")
        for value in row[side].values()
    )
    return (
        f"The smallest distance traced, $\\epsilon = {power_of_ten(item['epsilon'])[1:-1]}$, sits at "
        f"$\\theta \\approx \\pm {theta:.1f}$ with $d1$ = {sci(item['near_lower']['d1'], 3)} and "
        f"{sci(item['near_upper']['d1'], 3)} at the two ends; "
        + ("every quantity in the table is finite." if finite else "a quantity in the table is NOT finite.")
    )


def sampling_block(report):
    sample = report["uncertainty_sampling"]
    domain = report["canonical_fixture"]["domain"]
    lower, upper = domain["lower"], domain["upper"]
    breaches = sample["boundary_breaches"]
    n = sample["n_samples"]
    above = "strictly above" if sample["min_p"] > lower else "NOT above"
    below = "strictly below" if sample["max_p"] < upper else "NOT below"
    rows = [
        ["**Nominal value ($p$)**", f"${report['canonical_fixture']['nominal_value']:.3f}$", "Point estimate"],
        ["**Chart mean ($\\mu_\\theta$)**", f"${sample['mu_theta']:.3f}$", "Nominal chart coordinate"],
        ["**Chart dispersion ($\\sigma_\\theta$)**", f"${sample['sigma_theta']:.3f}$", "Standard deviation in chart coordinates"],
        ["**Minimum realized sample**", f"$\\mathbf{{{sample['min_p']:.4f}}}$", f"{above} $L = {lower:.4f}$"],
        ["**Maximum realized sample**", f"$\\mathbf{{{sample['max_p']:.4f}}}$", f"{below} $U = {upper:.4f}$"],
        ["**Boundary breaches**", f"$\\mathbf{{{breaches}}}$ (${100 * breaches / n:.2f}\\%$)", "Samples outside $(L, U)$"],
        ["**2.5% empirical quantile**", f"${sample['q025']:.4f}$", "Lower credible bound"],
        ["**25% empirical quantile**", f"${sample['q25']:.4f}$", "Lower quartile"],
        ["**Median (50%)**", f"${sample['median_p']:.4f}$", "Empirical median"],
        ["**75% empirical quantile**", f"${sample['q75']:.4f}$", "Upper quartile"],
        ["**97.5% empirical quantile**", f"${sample['q975']:.4f}$", "Upper credible bound"],
    ]
    return table(
        ["Statistic", f"Value ($N = {n:,}$)", "Description"], [":---", ":---", ":---"], rows
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "parameter_domains"
    report = json.loads((layer / "reports" / "parameter_domain_step_size_grid.json").read_text())
    render(
        layer / "README.md",
        {
            "pd-fixture": fixture_block(report),
            "pd-grid": grid_block(report),
            "pd-noise": noise_block(report),
            "pd-boundary": boundary_block(report),
            "pd-epsilon": smallest_epsilon_block(report),
            "pd-sampling": sampling_block(report),
        },
        args.check,
        "python3 validation/scripts/render_parameter_domains.py",
    )


if __name__ == "__main__":
    main()
