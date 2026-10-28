#!/usr/bin/env python3
"""Verifies and renders the complex-administration evidence of validation/mammillary (issue #171).

Reads, from `validation/mammillary/reports/`:

- `mammillary_complex_transit_late_depot.json`, the production kernel against the two independent
  oracles (`crates/mantra-engine/examples/mammillary_complex_independent_oracle_validation.rs`);
- `complex_recovery_fit.json`, the complex model fitted by the default `rtr` optimizer from a
  displaced start to the population `generate_mammillary_complex_population.py` simulates with
  SciPy alone;
- `complex_control_no_transit_fit.json` and `complex_control_no_release_fit.json`, the two
  misspecified controls fitted to the same data.

Every claim the README's "Complex administration" section makes is asserted here, its tables are
rendered into its `<!-- complex-*:start -->` blocks, and the figure is drawn from the same reports.
`--check` writes nothing and fails when the page is not what the reports render to.

    python3 validation/scripts/mammillary_complex_evidence.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

LAYER = Path("validation/mammillary")
ORACLE = "mammillary_complex_transit_late_depot.json"
FITS = {
    "complex (transit + released depot)": "complex_recovery_fit.json",
    "control (a): first-order in place of transit": "complex_control_no_transit_fit.json",
    "control (b): late share enters its depot at once": "complex_control_no_release_fit.json",
}
TRUTH = {
    "CL": 4.0, "V": 30.0, "Q": 6.0, "VP": 50.0, "KTR": 2.5, "NTR": 3.5,
    "KA_LATE": 0.6, "F_LATE": 0.3, "D_LATE": 3.0, "LAG_LATE": 4.0,
}
START = {
    "CL": 5.0, "V": 24.0, "Q": 4.5, "VP": 65.0, "KTR": 1.8, "NTR": 2.4,
    "KA_LATE": 0.9, "F_LATE": 0.45, "D_LATE": 2.0, "LAG_LATE": 3.0,
}
# What the README states.
ORACLE_A_BOUND = 1e-10
ORACLE_B_BOUND = 1e-10
FIRST_ORDER_BOUND = 1e-9
SE_BOUND = 3.0
CONTROL_MARGIN = 20.0


def sci(value):
    return "0" if value == 0 else f"{value:.1e}"


def load(root, name):
    return json.loads((root / LAYER / "reports" / name).read_text())


def estimates(fit):
    """Natural-scale estimate and standard deviation of each fixed parameter of a fit report."""
    out = {}
    for summary in fit["uncertainty"]["parameter_summaries"]:
        name = summary["descriptor"]["parameter"]
        natural = summary["natural"]
        out[name] = (natural["estimate"], natural["standard_deviation"])
    return out


def verify(root):
    oracle = load(root, ORACLE)
    state = oracle["state"]
    assert state["oracle_a_max_relative_error"] < ORACLE_A_BOUND, state
    assert state["oracle_b_max_relative_error"] < ORACLE_B_BOUND, state
    # Oracle B's own step error is below what it is compared at.
    assert state["oracle_b_step_halving_change"] < ORACLE_B_BOUND, state
    first = oracle["first_order"]
    assert first["max_error_relative_to_largest"] < FIRST_ORDER_BOUND, first
    for row in first["parameters"]:
        # Every parameter moves the response: no derivative is identically zero.
        assert row["max_abs_derivative"] > 1e-4, row

    fits = {label: load(root, name) for label, name in FITS.items()}
    full = fits["complex (transit + released depot)"]
    assert full["converged"], "the complex fit did not converge"
    assert full["optimizer"] == "riemannian_trust_region_product_manifold", full["optimizer"]
    assert full["uncertainty"]["qualification"]["qualified"], full["uncertainty"]["qualification"]
    recovered = estimates(full)
    for name, truth in TRUTH.items():
        estimate, sd = recovered[name]
        assert abs(estimate - truth) <= SE_BOUND * sd, (name, estimate, truth, sd)
    for label, fit in fits.items():
        assert fit["converged"], f"{label} did not converge"
        if fit is not full:
            assert fit["objective"] - full["objective"] >= CONTROL_MARGIN, (
                label, fit["objective"], full["objective"])
    return oracle, fits, recovered


def blocks(oracle, fits, recovered):
    state = oracle["state"]
    oracle_rows = [
        ["A: transit quadrature + depot matrix exponential",
         sci(state["oracle_a_max_relative_error"])],
        ["B: one RK4 integration of the forced system",
         sci(state["oracle_b_max_relative_error"])],
        ["B against itself at twice the step", sci(state["oracle_b_step_halving_change"])],
        ["A against B", sci(state["oracle_a_vs_b_max_relative_difference"])],
    ]
    sensitivity_rows = [
        [row["parameter"], sci(row["max_abs_error"]), sci(row["max_abs_derivative"]),
         sci(row["relative_to_largest"])]
        for row in oracle["first_order"]["parameters"]
    ]
    recovery_rows = []
    for name, truth in TRUTH.items():
        estimate, sd = recovered[name]
        recovery_rows.append([
            name, f"{truth:g}", f"{START[name]:g}", f"{estimate:.4g}", f"{sd:.2g}",
            f"{100 * (estimate - truth) / truth:+.1f}%", f"{(estimate - truth) / sd:+.2f}",
        ])
    full = fits["complex (transit + released depot)"]["objective"]
    control_rows = [
        [label, f"{fit['objective']:.2f}", "—" if fit["objective"] == full
         else f"{fit['objective'] - full:+.2f}", str(len(fit["iterations"])),
         "yes" if fit["converged"] else "no"]
        for label, fit in fits.items()
    ]
    return {
        "complex-oracle": table(["oracle", "max relative error of the concentration"],
                                ["---", "---:"], oracle_rows),
        "complex-sensitivities": table(
            ["parameter (eta of)", "max abs error", "largest derivative", "relative"],
            ["---", "---:", "---:", "---:"], sensitivity_rows),
        "complex-recovery": table(
            ["parameter", "truth", "start", "estimate", "SE", "error", "error / SE"],
            ["---", "---:", "---:", "---:", "---:", "---:", "---:"], recovery_rows),
        "complex-controls": table(
            ["model", "objective", "vs complex", "iterations", "converged"],
            ["---", "---:", "---:", "---:", "---"], control_rows),
    }


def plot(root, oracle, fits):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import dashboard_style

    dashboard_style.use()
    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 4.6))
    rows = oracle["rows"]
    time = [r["time"] for r in rows]
    left.plot(time, [r["transit_share"] for r in rows], color=dashboard_style.BLUE,
              label="transit share (oracle A)")
    left.plot(time, [r["depot_share"] for r in rows], color=dashboard_style.PURPLE,
              label="released-depot share (oracle A)")
    left.plot(time, [r["production"] for r in rows], color=dashboard_style.TEXT_LIGHT, linewidth=2.0,
              label="production, whole dose")
    left.scatter(time[::3], [r["oracle_b"] for r in rows][::3], s=10,
                 color=dashboard_style.PINK, zorder=3, label="oracle B (RK4)")
    for dose in oracle["design"]["doses"]:
        left.axvline(dose["time"], color=dashboard_style.TEXT_MUTED, linewidth=0.6,
                     linestyle=":")
    left.set_xlabel("time (h)")
    left.set_ylabel("central concentration (mg/L)")
    left.set_title("One dose, two shares: production against both oracles")
    left.legend(fontsize=8)
    left.grid(True)

    labels = list(fits)
    full = fits[labels[0]]["objective"]
    deltas = [fits[label]["objective"] - full for label in labels]
    colours = [dashboard_style.TEAL, dashboard_style.ORANGE, dashboard_style.ORANGE]
    bars = right.barh(range(len(labels)), deltas, color=colours)
    right.bar_label(bars, labels=["reference"] + [f"+{d:.0f}" for d in deltas[1:]], padding=4,
                    color=dashboard_style.TEXT_LIGHT, fontsize=8)
    right.set_yticks(range(len(labels)))
    right.set_yticklabels([label.replace(": ", ":\n") for label in labels], fontsize=8)
    right.invert_yaxis()
    right.set_xlabel("objective above the complex model's")
    right.set_title("Recovery data: what each declaration explains")
    right.grid(True, axis="x")
    figure.tight_layout()
    assets = root / LAYER / "assets"
    assets.mkdir(exist_ok=True)
    figure.savefig(assets / "complex-administration.png", dpi=130)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    oracle, fits, recovered = verify(root)
    render(root / LAYER / "README.md", blocks(oracle, fits, recovered), args.check,
           "python3 validation/scripts/mammillary_complex_evidence.py .")
    if not args.check:
        plot(root, oracle, fits)
    print("mammillary complex administration: every README claim holds")


if __name__ == "__main__":
    main()
