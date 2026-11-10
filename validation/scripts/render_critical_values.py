#!/usr/bin/env python3
"""Render the tables of `validation/critical_values/README.md` (full tier) or `README.smoke.md`
(smoke tier) from `reports/oracle.json` and `reports/study.json` (or their `_smoke` names), issue #195.

`--check` writes nothing and fails when the page is out of date. The statements of the page that
depend on the numbers are held to the reports by `verify_critical_values.py`.

    python3 validation/scripts/render_critical_values.py [ROOT] --mode smoke|full [--check]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import (  # noqa: E402
    add_mode_argument,
    asset_name,
    check_readme_blocks,
    report_path,
    splice_readme_blocks,
)
from readme_blocks import table as aligned_table  # noqa: E402

TITLE = "Critical values from score and likelihood geometry (issue #195)"
FULL_RECIPE = "critical-values"
STUDY_STATISTICS = [
    ("rao_observed_chi", "Rao, observed, chi-square"), ("rao_observed_weighted", "Rao, observed, weighted"),
    ("rao_expected_chi", "Rao, expected, chi-square"), ("rao_expected_weighted", "Rao, expected, weighted"),
    ("robust_chi", "robust score"), ("lrt_chi", "LR, chi-square"),
    ("lrt_weighted_observed", "LR, weighted (observed)"), ("lrt_weighted_expected", "LR, weighted (expected)"),
]


def table(headers, rows, left=1):
    return aligned_table(headers, ["---"] * left + ["---:"] * (len(headers) - left), rows)


def rate(entry):
    if entry is None or entry["rate"] is None:
        return ""
    return f"{entry['rate']:.3f} ± {entry['monte_carlo_se']:.3f} (n={entry['count']})"


def fmt(value, spec=".3f"):
    return "" if value is None else format(value, spec)


def sci(value):
    return "" if value is None else f"{value:.1e}"


def render_blocks(oracle, study, mode):
    blocks = {}
    law = oracle["law"]
    rows = []
    for c in law["cases"]:
        weights = ", ".join(f"{w:g}" for w in c["weights"])
        if "refused" in c:
            rows.append([c["name"], weights, "refused", "", "", "", "", "", c["refused"]])
        else:
            rows.append([c["name"], weights, str(c["terms"]), sci(c["truncation_bound"]),
                         sci(c["max_abs_error_vs_imhof"]), fmt(c["max_z_vs_monte_carlo"], ".1f"),
                         sci(c["max_level_error_of_quantiles"]), sci(c["max_abs_error_moment_matched"]),
                         sci(c["max_abs_error_unweighted_chi_square"])])
    blocks["law"] = table(
        ["case", "weights", "series terms", "truncation bound", "max error vs Imhof", "max z vs Monte Carlo",
         "quantile level error", "moment-matched error", "unweighted chi-square error / note"], rows, 2)

    rows = []
    for r in oracle["exact_linear_gaussian"]:
        rows.append([r["model"].replace("_", " "), str(r["subjects"]), str(r["tested"]),
                     ", ".join(f"{w:.2f}" for w in r["analytic_weights"]),
                     rate(r["size"]["chi_square"]), rate(r["size"]["weighted_analytic"]),
                     rate(r["size_estimated"]["chi_square"]), rate(r["size_estimated"]["weighted_estimated"]),
                     rate(r["size_estimated"]["robust"]), rate(r["weight_interval_coverage_of_largest"])])
    blocks["exact"] = table(
        ["working model", "subjects", "k", "analytic weights", "size, chi-square", "size, analytic weights",
         "chi-square, same data as estimated", "size, estimated weights", "size, robust score",
         "bootstrap interval covers the largest weight"], rows, 3)

    inv = oracle["invariance"]
    blocks["invariance"] = table(
        ["curvature of the reparameterization", "statistic, original", "statistic, expected information",
         "statistic, observed Hessian"],
        [[f"{r['curvature_of_reparameterization']:g}", fmt(r["statistic_original"], ".6f"),
          fmt(r["statistic_expected_information"], ".6f"), fmt(r["statistic_observed_hessian"], ".6f")]
         for r in inv["rows"]], 1)

    b = oracle["boundary"]
    rows = [[f"{r['information_correlation']:g}", ", ".join(f"{w:.3f}" for w in r["closed_form_weights"]),
             ", ".join(f"{w:.3f}" for w in r["monte_carlo_weights"]), fmt(r["critical_value_chi_bar"]),
             fmt(r["critical_value_monte_carlo"]),
             fmt(r["critical_value_half_half_mixture_of_chi_square_1_and_2"]), fmt(r["critical_value_chi_square_2"])]
            for r in b["two_components"]]
    blocks["boundary"] = table(
        ["information correlation", "orthant weights (w0, w1, w2)", "Monte Carlo weights", "chi-bar-square critical",
         "Monte Carlo critical", "1/2 : 1/2 mixture critical", "chi-square(2) critical"], rows, 1)

    for key, name, k in (("linear", "design_k1", 1), ("rcs3", "design_k2", 2)):
        rows = []
        for c in study["cells"]:
            size = c["candidates"][key]["size"]
            rows.append([f"{c['subjects']} subjects, {c['sampling']}, omega {c['variance']}"]
                        + [rate(size[s]) for s, _ in STUDY_STATISTICS])
        blocks[name] = table(["cell"] + [label for _, label in STUDY_STATISTICS], rows, 1)
        rows = []
        for c in study["cells"]:
            size = c["candidates"][key]["size_qualified_rows_only"]
            rows.append([f"{c['subjects']} subjects, {c['sampling']}, omega {c['variance']}"]
                        + [rate(size[s]) for s, _ in STUDY_STATISTICS])
        blocks[name + "_qualified"] = table(["cell"] + [label for _, label in STUDY_STATISTICS], rows, 1)

    for key, name in (("linear", "critical_k1"), ("rcs3", "critical_k2")):
        rows = []
        for c in study["cells"]:
            cv = c["candidates"][key]["critical_values"]
            row = [f"{c['subjects']} subjects, {c['sampling']}, omega {c['variance']}", fmt(cv.get("chi_square"), ".2f")]
            for source in ("observed", "expected"):
                entry = cv.get(source, {})
                bench = entry.get("empirical_benchmark")
                q = entry.get("weighted_quartiles")
                row += [
                    "" if not bench else f"{bench['value']:.2f} [{bench['low']:.2f}, {bench['high']:.2f}]",
                    "" if not q else f"{entry['weighted_median']:.2f} [{q[0]:.2f}, {q[1]:.2f}]",
                    rate(entry.get("interval_covers_benchmark")),
                ]
            lrt = cv.get("lrt_benchmark")
            row.append("" if not lrt else f"{lrt['value']:.2f} [{lrt['low']:.2f}, {lrt['high']:.2f}]")
            rows.append(row)
        blocks[name] = table(
            ["cell", "chi-square", "benchmark, observed statistic", "weighted median [IQR], observed",
             "bootstrap interval covers it", "benchmark, expected statistic", "weighted median [IQR], expected",
             "bootstrap interval covers it", "benchmark, LR statistic"], rows, 1)

    rows = []
    for c in study["cells"]:
        d = c["denominators"]
        rows.append([f"{c['subjects']} subjects, {c['sampling']}, omega {c['variance']}", str(d["replicates"]),
                     str(d["null_fit_failed"]), str(d["null_fit_not_converged"]), str(d["screen_failed"]),
                     str(d["evaluated"]), str(d["unqualified"]), str(d["weighted_withheld"]),
                     str(d["confirm_not_converged"]), str(d["confirm_failed"]), str(d["confirm_above_null"])])
    blocks["denominators"] = table(
        ["cell", "replicates", "null fit failed", "null fit not converged", "screen failed",
         "candidate rows evaluated", "unqualified", "weighted reference withheld",
         "LR fit not converged", "LR fit failed", "LR fit above the null"], rows, 1)

    control = study.get("log_chart_control", [])
    compared = [r for r in control if r.get("relative_difference") is not None]
    worst = max((r["relative_difference"] for r in compared), default=None)
    blocks["control"] = table(
        ["pairs compared", "pairs not compared", "largest relative difference of a statistic"],
        [[str(len(compared)), str(len(control) - len(compared)), sci(worst)]], 0)

    cost = study.get("cost", {})
    blocks["cost"] = "Measured in the full tier only." if not cost else table(
        ["command", "median seconds", "median peak MB", "runs"],
        [[n.replace("_", " "), fmt(v["median_seconds"], ".3f"), fmt(v["median_peak_megabytes"], ".1f"),
          f"{v['runs']} of {v['attempted']}"] for n, v in cost.items()], 1)

    names = ["law_error", "exact_size", "size_k1", "size_k2", "critical_values", "boundary"] + (["cost"] if cost else [])
    blocks["figures"] = "\n\n".join(f"![{n}](assets/{asset_name(n, 'png', mode)})" for n in names)
    return blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root).resolve() / "validation/critical_values"
    oracle = json.loads(report_path(layer / "reports", "oracle", args.mode).read_text())
    study = json.loads(report_path(layer / "reports", "study", args.mode).read_text())
    blocks = render_blocks(oracle, study, args.mode)
    if args.check:
        check_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE, "render_critical_values.py")
    else:
        print("wrote", splice_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE))


if __name__ == "__main__":
    main()
