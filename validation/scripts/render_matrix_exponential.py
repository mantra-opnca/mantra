#!/usr/bin/env python3
"""Render the matrix-exponential oracle tables, the SciPy comparison and the benchmark tables into
`validation/matrix_exponential/README.md` from `reports/matrix_exponential_validation.json`,
`reports/external_oracle_validation.json` and `reports/matrix_exponential_vs_ode_benchmark.json`
(issue #174). `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_matrix_exponential.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

# Labels for the enterohepatic timepoints; the numbers come from the report.
PHASES = {
    0.5: "Primary Absorption Peak",
    1.0: "Post-Distribution Clearance",
    2.0: "Hepatic Clearance Phase",
    3.0: "Post-Absorption Trough",
    4.0: "Early Gallbladder Emptying Surge",
    5.5: "Rising Enterohepatic Rebound",
    7.5: "Secondary Rebound Peak",
    10.0: "Sustained Biliary Recirculation",
    14.0: "Terminal Multi-Organ Elimination",
    24.0: "Terminal Plateau",
}


def e(value):
    return f"{value:.2e}"


def amount(value):
    return f"{value:.14f}"


def sci(value):
    mantissa, exponent = f"{value:.2e}".split("e")
    return f"${mantissa} \\times 10^{{{int(exponent)}}}$"


def rate(value):
    return f"{value / 1e6:.2f} M / sec" if value >= 1e6 else f"{value / 1e3:.0f} K / sec"


def ehc_rebound(points):
    """The observation-grid trough before the rebound and the largest value after it."""
    values = [p["central_parent"] for p in points]
    trough = min(range(1, len(values)), key=lambda i: values[i])
    peak = max(range(trough, len(values)), key=lambda i: values[i])
    return points[trough], points[peak], values[peak] / values[trough] - 1.0


def analytical_block(validation):
    rows = [
        [f"{p['time']:.1f}", amount(p["production_prediction"]), amount(p["analytical_prediction"]),
         e(p["absolute_error"]), e(p["relative_error"])]
        for p in validation["two_compartment_analytical_oracle"]
    ]
    body = table(
        ["Time (h)", "MANTRA Prediction (mg)", "Analytical Oracle (mg)", "Absolute Error", "Relative Error"],
        [":---"] * 5,
        rows,
    )
    maximum = validation["summary"]["two_comp_analytical_max_abs_err"]
    return f"{body}\n\nMaximum absolute error across all observation times is **{sci(maximum)}**, within double-precision rounding."


def reference_block(validation):
    rows = [
        [f"{p['time']:.1f}", amount(p["production_state"]), amount(p["reference_state"]),
         e(p["state_abs_err"]), e(p["sens_max_abs_err"])]
        for p in validation["two_compartment_reference_oracle"]
    ]
    return table(
        ["Time (h)", "Production State", "Reference State", "State Abs Error", "Sensitivity Max Abs Error"],
        [":---"] * 5,
        rows,
    )


def infusion_block(validation):
    rows = [
        [f"{p['time']:g}", amount(p["augmented_state_amount"]), amount(p["exact_integral_amount"]),
         e(p["absolute_error"])]
        for p in validation["augmented_infusion_oracle"]
    ]
    body = table(
        ["Time (h)", "Augmented State Amount (mg)", "Exact Analytical Integral (mg)", "Absolute Error"],
        [":---"] * 4,
        rows,
    )
    largest = max(validation["augmented_infusion_oracle"], key=lambda p: p["absolute_error"])
    relative = largest["absolute_error"] / abs(largest["exact_integral_amount"])
    return (
        f"{body}\n\nMax error is **{sci(validation['summary']['infusion_max_abs_err'])}** (at "
        f"$t = {largest['time']:g}$ h, a relative error of {e(relative)}), with no matrix inversion."
    )


def ehc_block(validation):
    ehc = validation["complex_enterohepatic_recirculation"]
    points = ehc["timepoints"]
    _, peak, rebound = ehc_rebound(points)
    rows = []
    for p in points:
        label = PHASES.get(p["time"], "")
        if p is peak:
            label = f"**{label} (+{100 * rebound:.1f}%)**"
        rows.append([f"{p['time']:.1f}", amount(p["central_parent"]), amount(p["reference_central"]), e(p["abs_err"]), label])
    body = table(
        ["Time (h)", "MANTRA Central Parent (mg)", "Reference Oracle (mg)", "Absolute Error", "Physiological Phase"],
        [":---"] * 5,
        rows,
    )
    trough, peak, rebound = ehc_rebound(points)
    sub = "verified" if ehc["sub_stochastic_verified"] else "**not** verified"
    bullets = [
        f"- **Sub-stochasticity:** entrywise non-negativity ($\\boldsymbol{{\\Phi}}_{{ij}} \\ge 0$) and column sums $\\le 1.0$ {sub} across all time intervals.",
        f"- **Mass Conservation:** the zero-elimination conservative network preserves total dose to within **{sci(ehc['mass_conservation_max_err'])}**.",
        f"- **Reference Oracle Agreement:** max absolute error across all timepoints is **{sci(ehc['reference_expm_max_abs_err'])}**.",
        f"- **Secondary Rebound:** on the observation grid the central parent rises **+{100 * rebound:.1f}%** from its trough "
        f"({trough['central_parent']:.2f} mg at {trough['time']:g} h) to {peak['central_parent']:.2f} mg at {peak['time']:g} h; "
        f"the report's secondary-rebound prominence is **{ehc['secondary_rebound_prominence_mg']:.2f} mg**.",
    ]
    return body + "\n\n" + "\n".join(bullets)


def scipy_block(external):
    s = external["summary"]
    cases = {
        "two_comp": external["two_compartment_fixture"],
        "seven_comp": external["seven_compartment_ehc_fixture"],
        "stiffness_sweep": external["stiffness_sweep"],
        "dimension_sweep": external["dimension_sweep"],
    }
    labels = {
        "two_comp": "Two-Compartment Fixture",
        "seven_comp": "Seven-Compartment Physiological EHC Fixture",
        "stiffness_sweep": "Extreme Stiffness Sweep ($1:1$ to $1:10\\,000$)",
        "dimension_sweep": "Random Metzler Dimension Sweep ($N \\in [2, 16]$)",
    }
    rows = [
        [
            labels[key],
            e(s[f"{key}_max_abs_error"]),
            f"{max(row['squarings'] for row in cases[key])}",
            f"{max(row['error_over_bound'] for row in cases[key]):.3f}",
        ]
        for key in cases
    ]
    table_text = table(
        ["Test Suite", "Max Absolute Error vs SciPy", "Most squarings $m$", "Worst error / bound"],
        [":---", ":---", "---:", "---:"],
        rows,
    )
    note = (
        f"\n\nA case agrees when its error is within `{s['rounding_slack']:g} * eps * 2^m * max(1, |expm|)` for the "
        f"$m$ squarings its norm needs (a squaring doubles the error it inherits, so scaling and squaring loses a factor "
        f"$2^m$ whichever Pad\u00e9 degree it uses). The worst case is at **{s['max_error_over_bound']:.3f}** of its bound: "
        f"agreement is **{'confirmed' if s['external_oracle_agreement'] else 'NOT confirmed'}**."
    )
    return table_text + note


def runtime_block(bench):
    c = bench["two_compartment_comparison"]
    rows = []
    for label, key in (("State Simulation", "state"), ("1st-Order Sensitivities", "sens"), ("Joint 2nd-Order (Hessian)", "hessian")):
        rows.append(
            [f"**{label}**", f"{c[f'mat_exp_{key}_us']:,.2f} µs", f"{c[f'ode_{key}_us']:,.2f} µs", f"**{c[f'{key}_speedup']:.1f}x**"]
        )
    body = table(
        ["Evaluation Mode", "Matrix Exponential (µs)", "diffsol BDF ODE (µs)", "Measured Speedup"],
        [":---"] * 4,
        rows,
    )
    return f"Mean over {c['iterations']:,} iterations per mode.\n\n{body}"


def scaling_block(bench):
    rows = [
        [f"**$N = {d['dimension']}$**", f"{d['mat_exp_time_ns']:,.1f} ns", rate(d["mat_exp_evals_per_sec"]),
         f"{d['cached_step_time_ns']:,.1f} ns", rate(d["cached_evals_per_sec"])]
        for d in bench["dimension_scaling"]
    ]
    return table(
        ["Dimension $N$", "Uncached Padé Solve Time", "Uncached Solves / sec",
         "Cached Transition Step ($\\boldsymbol{\\Phi} \\mathbf{x}$)", "Cached Solves / sec"],
        [":---"] * 5,
        rows,
    )


def caching_block(bench):
    c = bench["caching_speedup"]
    return (
        f"Over a {c['steps']}-step trajectory on the $N={c['dimension']}$ enterohepatic recirculation model, caching "
        f"achieves **${c['speedup']:.1f}\\times$ additional acceleration** "
        f"(${c['uncached_total_us']:.1f}\\,\\mu\\text{{s}} \\to {c['cached_total_us']:.2f}\\,\\mu\\text{{s}}$)."
    )


def caption_block(bench):
    c = bench["two_compartment_comparison"]
    top = max(d["cached_evals_per_sec"] for d in bench["dimension_scaling"])
    return (
        f"*Left: Execution time per subject (log scale): {c['state_speedup']:.1f}x faster for state simulation, "
        f"{c['sens_speedup']:.1f}x for first-order sensitivities and {c['hessian_speedup']:.1f}x for the joint Hessian "
        f"than diffsol BDF. Right: Evaluation throughput, up to {top / 1e6:.1f} million steps/sec under transition "
        f"matrix caching.*"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "matrix_exponential"
    reports = layer / "reports"
    validation = json.loads((reports / "matrix_exponential_validation.json").read_text())
    external = json.loads((reports / "external_oracle_validation.json").read_text())
    bench = json.loads((reports / "matrix_exponential_vs_ode_benchmark.json").read_text())
    render(
        layer / "README.md",
        {
            "analytical-oracle": analytical_block(validation),
            "reference-oracle": reference_block(validation),
            "infusion-oracle": infusion_block(validation),
            "enterohepatic-oracle": ehc_block(validation),
            "scipy-oracle": scipy_block(external),
            "runtime": runtime_block(bench),
            "dimension-scaling": scaling_block(bench),
            "caching": caching_block(bench),
            "speedup-caption": caption_block(bench),
        },
        args.check,
        "python3 validation/scripts/render_matrix_exponential.py .",
    )


if __name__ == "__main__":
    main()
