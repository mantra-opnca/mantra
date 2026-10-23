#!/usr/bin/env python3
"""Render the tables of `validation/design_simest/README.md` (full tier) or `README.smoke.md` (smoke
tier) from `reports/summary.json` / `reports/summary_smoke.json` (issue #49), failing when a statement
of the page no longer holds:
* every design's replicates add up to the requested count;
* every design of a scenario was simulated on the same replicate count;
* the misspecified scenario's truth is the declared one.

In the full tier it also fails when:
* the FO operator's SD/SE for the fixed effects of the base scenario's selected design is outside
  [0.8, 1.25];
* the Laplace search's fresh-draw value is missing.

`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_design_simest.py [ROOT] --mode smoke|full [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import add_mode_argument, check_readme_blocks, report_path, splice_readme_blocks  # noqa: E402
from readme_blocks import table  # noqa: E402

TITLE = "Simulation-estimation of population designs (issue #49)"
FIXED = ("log_CL", "log_V", "log_Ka", "log_KEL", "log_KIN", "log_KOUT", "log_IMAX", "log_IC50")
OPERATORS = {"first_order_fisher_rao/full": "FO", "laplace_expected_information/score_outer_product": "Laplace",
             "individual_expected_fim_at_eta_zero": "eta-zero"}


def fmt(v, spec=".3f"):
    return "" if v is None else format(v, spec)


def fail(message):
    raise SystemExit(f"design_simest: {message}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "design_simest"
    s = json.loads(report_path(layer / "reports", "summary", args.mode).read_text())
    den_rows, rec_rows, gain_rows = [], [], []
    for name, sc in s["scenarios"].items():
        counts = set()
        for label, d in sc["designs"].items():
            den = d["denominators"]
            total = den["converged"] + den["not_converged"] + den["fit_errors"] + den["simulation_failures"]
            if total != den["requested"]:
                fail(f"{name}/{label}: replicates add to {total}, not {den['requested']}")
            counts.add(den["requested"])
            groups = "; ".join(f"{g['group']} n={g.get('size')}: " + ", ".join(f"{t:.2f}" for t in g["times"].values())
                               for g in d["design"]["groups"])
            den_rows.append([f"`{name}`", label, groups, fmt(d["criterion"]),
                             f"{den['converged']}/{den['requested']}", str(den["covariance_succeeded"]),
                             str(den["boundary_or_runaway"]), str(den["fit_errors"] + den["simulation_failures"])])
            if label == "selected" or (name == "misspecified" and label.startswith("reference")):
                for p, v in d["parameters"].items():
                    if p not in FIXED:
                        continue
                    ratios = ", ".join(f"{OPERATORS.get(op, op)} {pr['sd_over_se']:.2f}"
                                       for op, pr in v["predicted"].items() if pr["sd_over_se"] is not None)
                    rec_rows.append([f"`{name}`", label, f"`{p}`",
                                     f"{fmt(v['bias_converged'], '+.4f')} ± {fmt(v['bias_mc_error'], '.4f')}",
                                     fmt(v["bias_all"], "+.4f"), fmt(v["rmse"], ".4f"), fmt(v["sd"], ".4f"), ratios,
                                     f"{fmt(v['coverage'], '.3f')} ± {fmt(v['coverage_mc_error'], '.3f')}",
                                     fmt(v["sd_over_mean_fit_se"], ".2f")])
        if len(counts) != 1:
            fail(f"{name}: designs simulated on different replicate counts {counts}")
        for g in sc["gains"]:
            predicted = ", ".join(f"{OPERATORS.get(op, op)} {v:+.2f}" for op, v in g["predicted"])
            emp = g.get("empirical")
            gain_rows.append([f"`{name}`", g["design"], predicted,
                              "" if emp is None else f"{emp:+.2f} ± {g['empirical_standard_error']:.2f}"])
    mis = s["scenarios"]["misspecified"]
    if not mis["truth_source"].startswith("CL 50% above"):
        fail("the misspecified scenario's truth is not the declared one")
    blocks = {
        "denominators": table(["scenario", "design", "groups: size, times (h)", "criterion", "converged",
                               "covariance", "boundary or runaway", "failed"],
                              ["---", "---", "---", "---:", "---:", "---:", "---:", "---:"], den_rows),
        "recovery": table(["scenario", "design", "parameter", "bias (converged) ± MC", "bias (all returned)", "RMSE",
                           "SD", "SD / predicted SE", "coverage ± MC", "SD / mean fit SE"],
                          ["---", "---", "---", "---:", "---:", "---:", "---:", "---", "---:", "---:"], rec_rows),
        "gains": table(["scenario", "design", "predicted gain over the baseline (ln det)", "realized ± approx. SE"],
                       ["---", "---", "---", "---:"], gain_rows),
    }
    if args.mode == "full":
        base = s["scenarios"]["base"]["designs"]["selected"]["parameters"]
        for p in ("log_CL", "log_V", "log_Ka"):
            r = base[p]["predicted"]["first_order_fisher_rao/full"]["sd_over_se"]
            if not 0.8 <= r <= 1.25:
                fail(f"base: FO SD/SE for {p} is {r:.2f}")
        lap = s["scenarios"]["laplace"]
        if "fresh_draws" not in lap:
            fail("the Laplace search has no fresh-draw re-evaluation")
        f = lap["fresh_draws"]
        blocks["laplace"] = table(["", "value"], ["---", "---:"], [
            ["Laplace criterion of the selected design, search draws", fmt(f.get("search_draws_value"), ".4f")],
            ["the same design, fresh draws", fmt(f.get("fresh_draws_value"), ".4f")],
            ["the baseline, fresh draws", fmt(f.get("baseline_fresh_draws_value"), ".4f")],
        ])
    if args.check:
        check_readme_blocks(layer, args.mode, blocks, TITLE, "design-simest", "render_design_simest.py")
    else:
        splice_readme_blocks(layer, args.mode, blocks, TITLE, "design-simest")


if __name__ == "__main__":
    main()
