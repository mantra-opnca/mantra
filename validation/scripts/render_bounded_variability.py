#!/usr/bin/env python3
"""Render the bounded-variability quadrature table, IOV decomposition, SHASH cohorts and the
numbers its prose reads into `validation/bounded_variability/README.md` from
`reports/bounded_variability_report.json`, `reports/scipy_oracle_comparison.json` and
`reports/declared_recovery.json` (issue #174). The declared-evidence block is owned by
`plot_bounded_variability_declared.py`. `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_bounded_variability.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

# The quadrature table shows these (F_pop, omega) rows of the grid; the report holds all of it.
SHOWN = [(f, w) for f in (0.01, 0.1, 0.5, 0.9, 0.99) for w in (0.5, 1.5)]


def sci(value, percent=False):
    mantissa, exponent = f"{value:.2e}".split("e")
    suffix = "\\%" if percent else ""
    return f"${mantissa} \\times 10^{{{int(exponent)}}}{suffix}$"


def grid_block(report, scipy):
    grid = report["unit_interval_grid"]
    by = {(p["typical_value"], p["omega"]): p for p in grid}
    rows = []
    for key in SHOWN:
        p = by[key]
        rows.append(
            [f"${key[0]:.2f}$", f"${key[1]:.2f}$", f"${p['intrinsic_riemannian_dispersion']:.3f}$",
             f"${p['integration_cv_percent']:.2f}\\%$", f"${p['delta_cv_percent']:.2f}\\%$",
             f"${p['delta_relative_error_percent']:.2f}\\%$", sci(p["simpson_cv_abs_error"], True),
             f"${p['mc_z_score']:.2f}$"]
        )
    body = table(
        ["$F_{\\mathrm{pop}}$", "$\\omega$", "Intrinsic $\\sigma_g$", "Exact Integ CV%", "Delta CV%", "Delta Rel Err",
         "Simpson Abs Err", "MC $z$-score"],
        [":---"] * 8,
        rows,
    )
    return f"The {len(rows)} rows shown are a selection of the {len(grid)}-point grid in `reports/bounded_variability_report.json`.\n\n{body}"


def intro_block(report):
    grid = report["unit_interval_grid"]
    f = sorted({p["typical_value"] for p in grid})
    w = sorted({p["omega"] for p in grid})
    return (
        f"Across {len(grid)} points on the unit interval $F \\in (0, 1)$ ($F_{{\\mathrm{{pop}}}} \\in [{f[0]:g}, {f[-1]:g}]$, "
        f"$\\omega \\in [{w[0]:g}, {w[-1]:g}]$), MANTRA's 32-node Gauss-Hermite quadrature was benchmarked against:"
    )


def conclusion_block(report, scipy):
    grid = report["unit_interval_grid"]
    z = max(abs(p["mc_z_score"]) for p in grid)
    return (
        f"**Conclusion**: across all {len(grid)} configurations the maximum discrepancy of MANTRA's production "
        f"Gauss-Hermite quadrature from the Simpson oracle is {sci(max(p['simpson_cv_abs_error'] for p in grid), True)} "
        f"and from the SciPy oracle {sci(scipy['max_unit_cv_abs_error_percent'], True)}; the SciPy comparison also "
        f"holds the mean to {sci(scipy['max_unit_mean_abs_error'])} and the delta-method formula to "
        f"{sci(scipy['max_unit_delta_formula_error'])}. The largest Monte Carlo $|z|$ is ${z:.2f}$."
    )


def delta_block(report):
    grid = report["unit_interval_grid"]
    worst = max(grid, key=lambda p: p["delta_relative_error_percent"])
    return (
        "As shown in Panel B of the dashboard, as $P_{\\mathrm{pop}}$ approaches the physical boundaries ($F \\to 0$ or "
        "$F \\to 1$) the delta-method's error grows: its relative error against the integrated CV% reaches "
        f"${worst['delta_relative_error_percent']:.1f}\\%$ on the validation grid of section 3 (at "
        f"$F_{{\\mathrm{{pop}}}} = {worst['typical_value']:g}$, $\\omega = {worst['omega']:g}$). The delta-method assumes "
        "symmetric local linearity, ignoring the substantial second-order curvature $P''(0)$ over the spread of "
        "$\\omega$. MANTRA mandates integration-based CV% for all bounded parameters."
    )


def iov_intro_block(report):
    rows = report["iov_decomposition"]
    draws = sum(r["monte_carlo_draws"] for r in rows)
    breaches = sum(r["boundary_breaches"] for r in rows)
    return (
        "By construction, $P_{i, j} \\in (L, U)$ with probability 1. "
        f"In numerical validation across {len(rows)} configurations and {draws:,} draws, {breaches} boundary breaches "
        f"occurred ({100 * breaches / draws:.2f}%)."
    )


def iov_block(report):
    rows = []
    for r in report["iov_decomposition"]:
        rows.append(
            [f"${r['omega_iiv']:.2f}$", f"${r['pi_iov']:.2f}$", f"${r['total_intrinsic_dispersion']:.4f}$",
             f"${r['total_natural_variance']:.6f}$", f"${100 * r['iiv_variance_fraction']:.2f}\\%$",
             f"${100 * r['iov_variance_fraction']:.2f}\\%$",
             f"${r['boundary_breaches']} / {r['monte_carlo_draws']:,}$ (${r['breach_rate_percent']:.1f}\\%$)"]
        )
    return table(
        ["$\\omega_{\\mathrm{IIV}}$", "$\\pi_{\\mathrm{IOV}}$", "Total $\\sigma_g$", "Total Var", "IIV Var Fraction",
         "IOV Var Fraction", "Breaches"],
        [":---"] * 7,
        rows,
    )


def additivity_block(scipy, report):
    return (
        "MANTRA computes both components using 2D Gauss-Hermite product quadrature. Verification confirms additivity: the largest discrepancy "
        f"$|\\operatorname{{Var}}(P) - (\\operatorname{{Var}}_{{\\mathrm{{IIV}}}} + \\operatorname{{Var}}_{{\\mathrm{{IOV}}}})|$ over "
        f"the {scipy['iov_decomposition_count']} configurations is {scipy['max_iov_total_variance_discrepancy']:.1e} "
        "in the SciPy comparison."
    )


def cohort_block(report):
    cohorts = report["shash_manifold_diagnostics"]
    names = {"cohort_a_gaussian": "A: Gaussian", "cohort_b_skewed": "B: Skewed", "cohort_c_heavy_tail": "C: Heavy-tailed"}
    rows = []
    for key, label in names.items():
        c = cohorts[key]
        screened = c["optimization_status"] == "score_screened_gaussian"
        decision = c["classification"].split(" (")[0]
        rows.append(
            [f"**{label}**", f"${c['score_statistic']:.2f}$", f"${c['optimizer_iterations']}$",
             f"$({c['shash_epsilon']:g},{c['shash_delta']:g})$" if screened else f"$({c['shash_epsilon']:.2f},{c['shash_delta']:.2f})$",
             "not evaluated" if screened else f"${c['deviance']:.2f}$", decision]
        )
    return table(
        ["Cohort", "Rao statistic", "Iterations", "Fitted $(\\hat\\epsilon,\\hat\\delta)$", "LRT deviance", "Decision"],
        ["---", "---:", "---:", "---", "---:", "---"],
        rows,
    )


def evidence_block(report):
    cohorts = report["shash_manifold_diagnostics"]
    orders = [c["maximum_local_convergence_order"] for c in cohorts.values() if "maximum_local_convergence_order" in c]
    oracle = max(c["score_oracle_absolute_error"] for c in cohorts.values())
    cov = report["shash_standard_error_coverage"]
    return (
        f"**Independent evidence**: Composite-Simpson score oracles agree with production to at most {sci(oracle)}. "
        "Independent golden-section fits make the same Gaussian/non-Gaussian decisions as the score gate. Both fitted "
        f"alternatives exhibit local convergence orders of {min(orders):.2f} and {max(orders):.2f}. In a deterministic "
        f"{cov['replicates']}-replicate, {cov['subjects_per_replicate']}-subject simulation, unconditional "
        f"{100 * cov['nominal_coverage']:.0f}% interval coverage was ${100 * cov['epsilon_coverage_including_all_replicates']:.1f}\\%$ "
        f"for $\\epsilon$ and ${100 * cov['delta_coverage_including_all_replicates']:.1f}\\%$ for $\\delta$; "
        f"{cov['score_screened_replicates']} score-screened replicate(s) remained in the denominator and "
        f"{cov['failed_fit_replicates']} fits failed. Exact chart gradients and Hessians are also checked against "
        "central finite differences."
    )


def declared_convergence_block(recovery):
    rows = recovery["declared_inverse_logit"] + recovery["log_scale_control"]
    converged = sum(1 for r in rows if r["converged"])
    worst = max(rows, key=lambda r: r["gradient_norm"])
    return (
        f"{converged} of the {len(rows)} fits (four seeds, declared and control) report convergence; the largest final "
        f"gradient norm is {worst['gradient_norm']:.1e}."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "bounded_variability"
    load = lambda name: json.loads((layer / "reports" / name).read_text())  # noqa: E731
    report, scipy, recovery = load("bounded_variability_report.json"), load("scipy_oracle_comparison.json"), load("declared_recovery.json")
    render(
        layer / "README.md",
        {
            "delta-error": delta_block(report),
            "quadrature-intro": intro_block(report),
            "quadrature": grid_block(report, scipy),
            "quadrature-conclusion": conclusion_block(report, scipy),
            "iov-intro": iov_intro_block(report),
            "iov-additivity": additivity_block(scipy, report),
            "iov": iov_block(report),
            "shash-cohorts": cohort_block(report),
            "shash-evidence": evidence_block(report),
            "declared-convergence": declared_convergence_block(recovery),
        },
        args.check,
        "python3 validation/scripts/render_bounded_variability.py .",
    )


if __name__ == "__main__":
    main()
