#!/usr/bin/env python3
"""Render the cost and accuracy tables of `validation/rodas4_jet_comparison/README.md`, and the prose
that states their numbers, from `reports/rodas4_jet_comparison.json` and
`reports/rodas4_jet_fit_cost_comparison.json` (issue #174; the study is issue #145). The qualitative
claims the page makes of those numbers are checked here: when a rerun moves one, rendering fails and
names the claim, so the prose is rewritten rather than left describing an older run. `--check`
writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_rodas4_jet_comparison.py [ROOT] [--check]
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

FIXTURES = ["linear_twin", "mm_stiff", "dense_observations", "infusion_boundary", "stiff_linear",
            "wide_carrier", "wide_carrier_15"]
ORDERS = ["second_order", "higher_order"]
# Joint dimension of the n_phys = 1 fixtures (the Method table's inputs), for the dimension curve.
DIMENSION = {"linear_twin": 2, "wide_carrier": 7, "wide_carrier_15": 17}
GENTLE = ("infusion_boundary", "stiff_linear")


def sci(value):
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def span(values):
    lo, hi = sci(min(values)), sci(max(values))
    return lo if lo == hi else f"{lo} to {hi}"


def x(value):
    return f"{value:.2f}x" if value < 10 else f"{value:.1f}x"


def require(condition, claim):
    if not condition:
        raise SystemExit(f"the README says {claim}; the report no longer does: rewrite that prose")


class Matrix:
    def __init__(self, report):
        self.runs = {(r["fixture"], r["order"], r["method"]): r for r in report["runs"]}

    def run(self, fixture, order, method):
        return self.runs[(fixture, order, method)]

    def ms(self, fixture, order, method="bdf"):
        run = self.run(fixture, order, method)
        return run["wall_time_ms_median"] if run["ok"] else None

    def ratio(self, fixture, order, method):
        ms = self.ms(fixture, order, method)
        return None if ms is None else ms / self.ms(fixture, order)

    def diffs(self, fixture, method, key):
        return [self.run(fixture, o, method)[key] for o in ORDERS if self.run(fixture, o, method).get(key) is not None]


def skipped(m):
    cells = [k for k, r in m.runs.items() if not r["ok"]]
    require(cells == [("wide_carrier_15", "higher_order", "rodas4")] and
            m.run(*cells[0])["error"].startswith("deliberately skipped"),
            "the only run that did not complete is wide_carrier_15's higher-order rodas4, skipped")


def results_block(m):
    skipped(m)
    rows = []
    for fixture in FIXTURES:
        for order in ORDERS:
            r4, jet = m.ratio(fixture, order, "rodas4"), m.ratio(fixture, order, "rodas4_jet")
            name = f"{fixture} (`n_phys=2`)" if fixture == "stiff_linear" else fixture
            rows.append([
                name, order, f"{m.ms(fixture, order):.3f}",
                x(r4) if r4 is not None else "skipped (did not complete within 5 minutes)",
                x(jet) + (" (faster than bdf)" if jet < 1 else ""),
                x(r4 / jet) if r4 is not None else "not measured",
            ])
    return table(["fixture", "order", "bdf (ms)", "rodas4 (x bdf)", "rodas4_jet (x bdf)", "speedup vs rodas4"],
                 ["---", "---", "---:", "---:", "---:", "---:"], rows)


def results_prose_block(m):
    second = {f: m.ratio(f, "second_order", "rodas4_jet") for f in DIMENSION}
    jet_higher = [m.ratio(f, "higher_order", "rodas4_jet") for f in FIXTURES if f != "stiff_linear"]
    r4_higher = {f: m.ratio(f, "higher_order", "rodas4") for f in ("linear_twin", "wide_carrier")}
    faster = [(f, o) for f in FIXTURES for o in ORDERS if m.ratio(f, o, "rodas4_jet") < 1]
    require(faster == [("wide_carrier_15", "second_order")], "rodas4_jet beats bdf only on wide_carrier_15's second-order solve")
    require(all(m.ratio(f, o, "rodas4_jet") <= m.ratio(f, o, "rodas4") for f in FIXTURES for o in ORDERS
                if m.ratio(f, o, "rodas4") is not None), "rodas4_jet is never slower than rodas4")
    require(max(jet_higher) < 4, "rodas4_jet's higher-order cost against bdf stays within a narrow band")
    stiff = m.ratio("stiff_linear", "higher_order", "rodas4_jet")
    return (
        f"`wide_carrier_15`/`second_order` is the standout result: `rodas4_jet` is not just cheaper than "
        f"the existing `rodas4` there, it is **faster than `bdf` itself** ({x(second['wide_carrier_15'])}), "
        f"the only cell where it is: at high enough joint dimension, `bdf`'s own per-iteration cost grows "
        f"faster than `rodas4_jet`'s jet-arithmetic overhead. At lower dimension `rodas4_jet` costs "
        f"{x(second['linear_twin'])} `bdf`'s time at dimension 2 and {x(second['wide_carrier'])} at "
        f"dimension 7 at `second_order`. At `higher_order`, `rodas4_jet` stays within {x(min(jet_higher))} to "
        f"{x(max(jet_higher))} `bdf` on every `n_phys = 1` fixture regardless of joint dimension (2 through "
        f"17; {x(stiff)} on the `n_phys = 2` `stiff_linear`), unlike `rodas4`, whose cost vs `bdf` grows "
        f"from {x(r4_higher['linear_twin'])} (dimension 2) to {x(r4_higher['wide_carrier'])} (dimension 7) "
        f"to uncompleted-in-5-minutes (dimension 17). `rodas4_jet` is never slower than `rodas4`."
    )


def accuracy_block(m):
    rows = []
    for fixture in FIXTURES:
        rows.append([fixture, "second/higher"] + [
            span(m.diffs(fixture, method, key)) for method in ("rodas4", "rodas4_jet")
            for key in ("prediction_max_abs_diff_vs_bdf", "gradient_max_abs_diff_vs_bdf")])
    return table(["fixture", "order", "rodas4 pred diff", "rodas4 grad diff", "rodas4_jet pred diff",
                  "rodas4_jet grad diff"], ["---", "---", "---:", "---:", "---:", "---:"], rows)


def accuracy_prose_block(m):
    pred = [v for f in FIXTURES for meth in ("rodas4", "rodas4_jet")
            for v in m.diffs(f, meth, "prediction_max_abs_diff_vs_bdf")]
    factor = {f: max(m.diffs(f, "rodas4", "gradient_max_abs_diff_vs_bdf")) /
              max(m.diffs(f, "rodas4_jet", "gradient_max_abs_diff_vs_bdf")) for f in FIXTURES}
    wide = [f for f in FIXTURES if f not in GENTLE]
    linear = ("linear_twin", "wide_carrier", "wide_carrier_15")
    mm = ("mm_stiff", "dense_observations")
    gentle = [v for f in GENTLE for meth in ("rodas4", "rodas4_jet")
              for v in m.diffs(f, meth, "gradient_max_abs_diff_vs_bdf")]
    require(min(factor[f] for f in wide) > 10, "rodas4_jet's gradient is tighter than rodas4's on every non-gentle fixture")
    orders = lambda fs: f"{math.log10(min(factor[f] for f in fs)):.1f} to {math.log10(max(factor[f] for f in fs)):.1f}"
    return (
        f"Predicted-value accuracy is comparable between `rodas4` and `rodas4_jet` (both track `bdf` to "
        f"{span(pred)}). Gradient accuracy is where they diverge: `rodas4_jet`'s exact jet-valued "
        f"Jacobian tracks `bdf` {orders(linear)} orders of magnitude tighter than `rodas4`'s "
        f"forward-differenced, block-diagonal-approximate one on the linear fixtures (`linear_twin`, "
        f"`wide_carrier`, `wide_carrier_15`) and {orders(mm)} orders tighter on the Michaelis-Menten "
        f"ones (`mm_stiff`, `dense_observations`). On `infusion_boundary` and `stiff_linear` the two "
        f"methods already agree closely (both {span(gentle)}), because those fixtures' physical dynamics "
        f"are gentle enough that the approximate-Jacobian penalty barely registers."
    )


def fit_block(fit):
    rows = {r["method"]: r for r in fit["fit_cost"]}
    base = rows["bdf"]["wall_time_ms"]
    out = []
    for method in ("bdf", "rodas4", "rodas4_jet"):
        r = rows[method]
        wall = f"{r['wall_time_ms']:.1f} ms" + ("" if method == "bdf" else f" ({r['wall_time_ms'] / base:.1f}x)")
        diff = r["max_abs_fitted_parameter_diff_vs_bdf"]
        out.append([method, wall, r["outer_iterations"], str(r["converged"]).lower(),
                    f"{r['final_objective']:.4f}", "—" if diff is None else sci(diff)])
    return table(["method", "wall time", "iterations", "converged", "final NLL", "max fitted-parameter diff vs `bdf`"],
                 ["---", "---:", "---:", "---", "---:", "---:"], out)


def fit_prose_block(fit):
    rows = {r["method"]: r for r in fit["fit_cost"]}
    bdf, r4, jet = rows["bdf"], rows["rodas4"], rows["rodas4_jet"]
    nll = lambda r: f"{r['final_objective']:.4f}"
    require(nll(jet) == nll(bdf) and nll(r4) != nll(bdf), "rodas4_jet's final NLL matches bdf's to the printed precision and rodas4's does not")
    require(not any(r["converged"] for r in rows.values()), "no method converges within the iteration cap")
    require(len({r["outer_iterations"] for r in rows.values()}) == 1, "every method ran the same number of iterations")
    return (
        f"A reproducible **end-to-end** win: `rodas4_jet` is {r4['wall_time_ms'] / jet['wall_time_ms']:.1f}x "
        f"faster than the existing `rodas4` at full population-fit scale. Both fitted parameter sets are "
        f"within {sci(max(r4['max_abs_fitted_parameter_diff_vs_bdf'], jet['max_abs_fitted_parameter_diff_vs_bdf']))} "
        f"of `bdf`'s, and `rodas4_jet`'s final NLL matches `bdf`'s to the printed precision while "
        f"`rodas4`'s does not. No method converges within {bdf['outer_iterations']} iterations on this "
        f"fixture (a `FitConfig` choice for a bounded-cost comparison, not a claim about either solver's "
        f"fitting quality): comparing iteration-matched cost, not convergence outcome, is exactly the point "
        f"of a bounded-iteration-count cost harness."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "rodas4_jet_comparison"
    m = Matrix(json.loads((layer / "reports" / "rodas4_jet_comparison.json").read_text()))
    fit = json.loads((layer / "reports" / "rodas4_jet_fit_cost_comparison.json").read_text())
    render(layer / "README.md", {
        "results": results_block(m), "results-prose": results_prose_block(m),
        "accuracy": accuracy_block(m), "accuracy-prose": accuracy_prose_block(m),
        "fit-cost": fit_block(fit), "fit-cost-prose": fit_prose_block(fit),
    }, args.check, "python3 validation/scripts/render_rodas4_jet_comparison.py")


if __name__ == "__main__":
    main()
