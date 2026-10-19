#!/usr/bin/env python3
"""Verifies and renders the matrix-exponential backend evidence of validation/mammillary (issue #92).

The tables come from the runs that assert on them:

- `reports/matrix_exponential_backend/mammillary_backend_*.json`, written by
  `crates/mantra-engine/tests/mammillary_matrix_exponential_backend.rs` and the adversarial grid in
  `crates/mantra-engine/src/mammillary_exponential.rs` under `MANTRA_MAMMILLARY_BACKEND_TABLE_DIR`
  (`just validation`);
- `reports/five_compartment_inspect.json` and `reports/five_compartment_fit.json`, the CLI on
  `fixtures/mammillary_five_compartment` (`just validation`);
- `reports/matrix_exponential_backend/benchmark.json`, the on-demand cost sweep
  (`just mammillary-matrix-exponential-benchmark`), stamped with the revision it ran at.

Every claim `validation/mammillary/README.md` makes about them is asserted here, every table is a
generated block (`<!-- generated:NAME:begin -->`) rendered from them, and the figure is drawn from
them. `--check` writes nothing and fails if the README is not what the reports render to.

Usage: mammillary_matrix_exponential_evidence.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_parallel_readmes import replace_block, table  # noqa: E402

LAYER = Path("validation/mammillary")
TABLES = LAYER / "reports" / "matrix_exponential_backend"
ORDERS = ["value", "first", "second", "third", "fourth"]
SLOPE_BOUND = 3.5


def sci(value):
    return "0" if value == 0 else f"{value:.1e}"


def load(root, name):
    return json.loads((root / TABLES / f"mammillary_backend_{name}.json").read_text())["rows"]


def verify(root):
    """Asserts every claim the README makes; returns what it rendered from."""
    agreement = []
    for name in ["central", "depots", "route_set", "initial_state", "fitted_lag",
                 "absorption_1_peripherals"]:
        for row in load(root, name):
            worst = max(row["disagreement"].values())
            assert worst < row["tolerance"], (name, row)
            agreement.append(row)
    assert len(agreement) == 13, len(agreement)

    reference = load(root, "reference")
    assert {row["peripherals"] for row in reference} == {1, 2, 3, 4, 7}
    for row in reference:
        assert max(row["error"].values()) < row["tolerance"] == 1e-11, row
    exponential = [r for r in reference if r["backend"] == "matrix exponential"]
    # The backend is exact to rounding through the fourth order at every dimension checked.
    assert max(max(r["error"].values()) for r in exponential) < 1e-12

    post_dose = load(root, "post_dose_reference")
    assert {(r["peripherals"], r["backend"]) for r in post_dose} >= {
        (2, "analytical"), (2, "matrix exponential"), (4, "matrix exponential"),
        (7, "matrix exponential")}
    assert any(r["case"] == "two depots, fitted fractions" for r in post_dose)
    for row in post_dose:
        assert max(row["error"].values()) < row["tolerance"] == 1e-11, row

    near = load(root, "near_resonance")
    by = {(r["placement"], r["backend"]): r for r in near}
    for placement in ["separated", "near", "on"]:
        assert max(by[(placement, "matrix exponential")]["error"].values()) < 1e-11
        assert max(by[(placement, "analytical")]["error"].values()) < 1e-9
    assert max(by[("k0ka_star near", "analytical vs matrix exponential")]["disagreement"].values()) < 1e-9

    zero = {r["backend"]: r for r in load(root, "zero_order_slow_mode")}
    assert all(max(r["error"].values()) < 1e-9 for r in zero.values())

    grid = json.loads((root / TABLES / "mammillary_backend_adversarial_grid.json").read_text())
    for key in ["worst_negative_entry", "worst_column_sum_excess", "worst_mass_conservation_error",
                "reference_mass_conservation_error"]:
        assert grid[key] < grid["bound"], (key, grid)
    # The Padé path loses no more mass than the independent Taylor reference does, give or take
    # rounding.
    assert grid["worst_mass_conservation_error"] < 2 * grid["reference_mass_conservation_error"]

    inspect = json.loads((root / LAYER / "reports" / "five_compartment_inspect.json").read_text())
    execution = inspect["execution"]
    assert execution["components"] == [{"id": "PK", "authored_kind": "mammillary_linear",
                                         "resolved_backend": "matrix_exponential"}], execution
    (notice,) = execution["notices"]
    assert notice["code"] == "inferred_matrix_exponential_backend"
    assert notice["peripheral_count"] == 4
    fit = json.loads((root / LAYER / "reports" / "five_compartment_fit.json").read_text())
    assert fit["converged"], "the five-compartment fit converges"

    benchmark_path = root / TABLES / "benchmark.json"
    benchmark = json.loads(benchmark_path.read_text()) if benchmark_path.exists() else None
    if benchmark is not None:
        slopes = benchmark["matrix_exponential_log_log_slope"]
        assert set(slopes) == {"value", "first", "joint_second", "joint_fourth"}
        assert all(slope < SLOPE_BOUND for slope in slopes.values()), slopes
        assert benchmark["head"] is not None
    return {
        "agreement": agreement,
        "reference": reference,
        "post_dose": post_dose,
        "near": near,
        "zero": zero,
        "grid": grid,
        "inspect": inspect,
        "fit": fit,
        "benchmark": benchmark,
    }


def agreement_block(evidence):
    rows = [[row["case"]] + [sci(row["disagreement"][o]) for o in ORDERS] for row in evidence["agreement"]]
    return table(["Case (forced backend vs analytical)"] + ORDERS,
                 ["---"] + ["---:"] * 5, rows)


def reference_block(evidence):
    rows = [[str(row["peripherals"]), row["backend"]] + [sci(row["error"][o]) for o in ORDERS]
            for row in sorted(evidence["reference"], key=lambda r: (r["peripherals"], r["backend"]))]
    return table(["Peripherals", "Backend"] + ORDERS, ["---:", "---"] + ["---:"] * 5, rows)


def post_dose_block(evidence):
    orders = ORDERS[:4]
    rows = [[row["case"], str(row["peripherals"]), row["backend"]] + [sci(row["error"][o]) for o in orders]
            for row in evidence["post_dose"]]
    return table(["Trajectory", "Peripherals", "Backend"] + orders, ["---", "---:", "---"] + ["---:"] * 4,
                 rows)


def near_block(evidence):
    rows = []
    for row in evidence["near"]:
        errors = row.get("error") or row["disagreement"]
        rows.append([f"{row['ka']:.4f}", row["placement"], row["backend"]]
                    + [sci(errors[o]) for o in ORDERS])
    for backend, row in evidence["zero"].items():
        rows.append(["-", "zero-order, slow mode", backend] + [sci(row["error"][o]) for o in ORDERS])
    return table(["ka", "Placement", "Backend"] + ORDERS, ["---:", "---", "---"] + ["---:"] * 5, rows)


def grid_block(evidence):
    grid = evidence["grid"]
    rows = [
        ["Most negative propagator entry", sci(grid["worst_negative_entry"])],
        ["Largest column-sum excess over one", sci(grid["worst_column_sum_excess"])],
        ["Largest mass change with CL = 0 (Padé backend)", sci(grid["worst_mass_conservation_error"])],
        ["Largest mass change with CL = 0 (Taylor reference)", sci(grid["reference_mass_conservation_error"])],
        ["Bound asserted", sci(grid["bound"])],
    ]
    return table([f"Over {grid['cases']} grids, each relative to {grid['relative_to']}", "Worst"],
                 ["---", "---:"], rows)


def cli_block(evidence):
    notice = evidence["inspect"]["execution"]["notices"][0]
    fit = evidence["fit"]
    rows = [
        ["`inspect-model` resolved backend", evidence["inspect"]["execution"]["components"][0]["resolved_backend"]],
        ["notice code", f"`{notice['code']}`"],
        ["peripheral count", str(notice["peripheral_count"])],
        ["`fit` (default `Rtr`) converged", str(fit["converged"]).lower()],
        ["`fit` iterations", str(len(fit["iterations"]))],
        ["`fit` objective", f"{fit['objective']:.4f}"],
    ]
    return table(["fixtures/mammillary_five_compartment", "Result"], ["---", "---"], rows)


def benchmark_block(evidence):
    benchmark = evidence["benchmark"]
    if benchmark is None:
        return "_The on-demand sweep has not been run (`just mammillary-matrix-exponential-benchmark`)._"
    order_names = {"value": "value", "first": "first", "joint_second": "joint second",
                   "joint_fourth": "joint fourth"}
    rows = []
    for row in benchmark["rows"]:
        rows.append([order_names[row["order"]], row["backend"], str(row["dimension"]),
                     f"{row['median_seconds'] * 1e3:.3f}", f"{row['peak_bytes'] / 1024:.0f}"])
    slopes = benchmark["matrix_exponential_log_log_slope"]
    lines = [
        table(["Order", "Backend", "Compartments", "ms per subject", "Peak KiB"],
              ["---", "---", "---:", "---:", "---:"], rows),
        "",
        table(["Order", "log-log slope, 5 to 12 compartments"], ["---", "---:"],
              [[order_names[o], f"{s:.2f}"] for o, s in slopes.items()]),
        "",
        f"Computed at `{benchmark['head']}` (working tree dirty: "
        f"{str(benchmark['working_tree_dirty']).lower()}).",
    ]
    return "\n".join(lines)


BLOCKS = {
    "backend_agreement": agreement_block,
    "backend_reference": reference_block,
    "backend_post_dose": post_dose_block,
    "backend_near_resonance": near_block,
    "backend_adversarial_grid": grid_block,
    "backend_cli": cli_block,
    "backend_benchmark": benchmark_block,
}


def plot(root, evidence):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    import dashboard_style

    dashboard_style.use()
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    left, right = axes
    for backend, colour, marker in [("matrix exponential", dashboard_style.TEAL, "o"),
                                    ("analytical", dashboard_style.ORANGE, "s")]:
        rows = sorted((r for r in evidence["reference"] if r["backend"] == backend),
                      key=lambda r: r["peripherals"])
        for order_index, order in enumerate(ORDERS):
            xs = [r["peripherals"] + 1 + 0.06 * (order_index - 2) for r in rows]
            ys = [max(r["error"][order], 1e-17) for r in rows]
            left.scatter(xs, ys, color=colour, marker=marker, s=18, alpha=0.85,
                         label=backend if order_index == 0 else None)
    left.axhline(1e-11, color=dashboard_style.TEXT_MUTED, linestyle="--", linewidth=0.8)
    left.set_yscale("log")
    left.set_xlabel("disposition compartments (central + peripherals)")
    left.set_ylabel("normwise error vs reference, value to 4th order")
    left.set_title("Agreement with the independent reference")
    left.legend(loc="upper left")
    left.grid(True)

    benchmark = evidence["benchmark"]
    if benchmark is not None:
        colours = dict(zip(["value", "first", "joint_second", "joint_fourth"], dashboard_style.SERIES))
        for order, colour in colours.items():
            for backend, style in [("matrix exponential", "-o"), ("analytical", "--s")]:
                rows = sorted((r for r in benchmark["rows"]
                               if r["order"] == order and r["backend"] == backend),
                              key=lambda r: r["dimension"])
                if rows:
                    right.plot([r["dimension"] for r in rows],
                               [r["median_seconds"] * 1e3 for r in rows], style, color=colour,
                               markersize=4, label=f"{order.replace('_', ' ')}, {backend}")
        right.set_xscale("log")
        right.set_yscale("log")
        dimensions = sorted({r["dimension"] for r in benchmark["rows"]})
        right.set_xticks(dimensions)
        right.set_xticklabels([str(d) for d in dimensions])
        right.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        right.set_xlabel("disposition compartments")
        right.set_ylabel("ms per subject evaluation")
        right.set_title("Cost by dimension (on-demand sweep)")
        right.legend(fontsize=7, loc="upper left")
        right.grid(True, which="both")
    figure.tight_layout()
    assets = root / LAYER / "assets"
    assets.mkdir(exist_ok=True)
    figure.savefig(assets / "matrix-exponential-backend.png", dpi=130)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    evidence = verify(root)
    readme = root / LAYER / "README.md"
    text = readme.read_text()
    rendered = text
    for name, block in BLOCKS.items():
        rendered = replace_block(rendered, name, block(evidence), readme)
    if args.check:
        if rendered != text:
            raise SystemExit(f"{readme} is not what its reports render to; run "
                             "mammillary_matrix_exponential_evidence.py")
        return
    readme.write_bytes(rendered.encode())
    plot(root, evidence)


if __name__ == "__main__":
    main()
