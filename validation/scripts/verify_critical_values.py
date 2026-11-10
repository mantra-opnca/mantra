#!/usr/bin/env python3
"""Hold the prose of `validation/critical_values/README.md` (full tier) to its reports (issue #195).

    python3 validation/scripts/verify_critical_values.py [ROOT] --mode smoke|full

The smoke tier asserts what a handful of replicates can carry (the law against Imhof, the exact
fixture's analytic weights, the invariance, the boundary weights, the denominators); the full tier
asserts every sentence of the page that quotes a number.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import add_mode_argument, report_path  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("root", nargs="?", default=".")
add_mode_argument(parser)
args = parser.parse_args()
layer = Path(args.root).resolve() / "validation/critical_values"
oracle = json.loads(report_path(layer / "reports", "oracle", args.mode).read_text())
study = json.loads(report_path(layer / "reports", "study", args.mode).read_text())
FULL = args.mode == "full"


def fail(message):
    raise SystemExit(f"critical_values: {message}")


def check(condition, message):
    if not condition:
        fail(message)


# -- the law --------------------------------------------------------------------------------------
cases = oracle["law"]["cases"]
answered = [c for c in cases if "refused" not in c]
check(answered, "no law case was answered")
for c in answered:
    check(c["max_abs_error_vs_imhof"] < 1e-12, f"{c['name']}: error against Imhof {c['max_abs_error_vs_imhof']}")
    check(c["max_level_error_of_quantiles"] < 1e-12, f"{c['name']}: quantile level error")
    check(c["cdf_plus_sf_error"] < 1e-12, f"{c['name']}: cdf + sf")
    check(c["truncation_bound"] <= 1e-13 + 1e-15, f"{c['name']}: truncation bound {c['truncation_bound']}")
    check(c["max_z_vs_monte_carlo"] < 4.0, f"{c['name']}: {c['max_z_vs_monte_carlo']} SE from the Monte Carlo draw")
    if len(set(c["weights"])) > 1:
        check(c["max_abs_error_moment_matched"] > 1e-3, f"{c['name']}: moment matching became accurate")
        check(c["max_abs_error_unweighted_chi_square"] > 1e-2, f"{c['name']}: unweighted chi-square became accurate")
refused = [c for c in cases if "refused" in c]
check(all("terms of Ruben's series" in c["refused"] for c in refused) and refused,
      "the extreme spread is no longer refused by name")

# -- the exact linear-Gaussian fixture -------------------------------------------------------------
for r in oracle["exact_linear_gaussian"]:
    entry = r["size"]["weighted_analytic"]
    check(abs(entry["rate"] - 0.05) <= 4 * entry["monte_carlo_se"] + 1e-9,
          f"{r['model']} n={r['subjects']} k={r['tested']}: analytic weights give size {entry['rate']}")
    if r["model"] == "well_specified":
        check(all(abs(w - 1.0) < 1e-9 for w in r["analytic_weights"]), "the well-specified weights are not one")
        chi = r["size"]["chi_square"]
        check(abs(chi["rate"] - 0.05) <= 4 * chi["monte_carlo_se"] + 1e-9, "the chi-square is not exact when weights are one")
    if r["model"] == "ignores_correlation":
        check(r["size"]["chi_square"]["rate"] > 0.15, f"ignores correlation k={r['tested']}: chi-square size")
    if r["model"] == "overstates_correlation" and r["tested"] == 1:
        check(r["size"]["chi_square"]["rate"] < 0.02, "overstated correlation k=1: chi-square size")
    check(r["estimated_withheld"] == 0, "an estimated reference was withheld in the exact fixture")
if FULL:
    ratios = [r["size"]["chi_square"]["rate"] / 0.05 for r in oracle["exact_linear_gaussian"]
              if r["model"] != "well_specified" and r["tested"] == 1]
    check(max(ratios) > 5 and min(ratios) < 1 / 5, f"the chi-square's size factors {ratios} left [1/5, 5]")
    for r in oracle["exact_linear_gaussian"]:
        if r["subjects"] == 20 and r["tested"] == 1:
            check(r["weight_interval_coverage_of_largest"]["rate"] < 0.9,
                  f"{r['model']}: the bootstrap interval no longer under-covers at 20 subjects")
        e = r["size_estimated"]["weighted_estimated"]
        check(e["rate"] < 0.075, f"{r['model']} n={r['subjects']} k={r['tested']}: estimated-weight size {e['rate']}")

# -- invariance ------------------------------------------------------------------------------------
rows = oracle["invariance"]["rows"]
for row in rows:
    check(row["statistic_expected_information"] == row["statistic_original"], "the expected-information statistic moved")
    if row["curvature_of_reparameterization"] == 0:
        check(row["statistic_observed_hessian"] == row["statistic_original"], "c = 0 moved the observed statistic")
    else:
        check(abs(row["statistic_observed_hessian"] - row["statistic_original"]) > 1e-3 * row["statistic_original"],
              "the observed-Hessian statistic no longer depends on the tested reparameterization")
control = study["log_chart_control"]
compared = [r for r in control if r.get("relative_difference") is not None]
check(compared, "the log-chart control compared nothing")
check(max(r["relative_difference"] for r in compared) < 1e-9, "the log-chart control moved a statistic")

# -- boundary --------------------------------------------------------------------------------------
boundary = oracle["boundary"]
check(abs(boundary["one_component"]["critical_value_chi_bar"] - 2.7055) < 1e-3, "the one-component critical value")
for r in boundary["two_components"]:
    check(r["max_weight_error"] < (0.02 if not FULL else 0.004), f"orthant weights vs Monte Carlo: {r['max_weight_error']}")
    tolerance = 0.2 if not FULL else 0.05
    check(abs(r["critical_value_chi_bar"] - r["critical_value_monte_carlo"]) < tolerance,
          f"chi-bar critical value vs Monte Carlo at correlation {r['information_correlation']}")
    check(sum(r["closed_form_weights"]) > 0.999999, "chi-bar weights do not sum to one")
check(max(abs(r["critical_value_chi_bar"] - r["critical_value_half_half_mixture_of_chi_square_1_and_2"])
          for r in boundary["two_components"]) > 0.3, "the 50:50 mixture became universal")

# -- the study -------------------------------------------------------------------------------------
cells = {(c["subjects"], c["sampling"], c["variance"]): c for c in study["cells"]}
replicates = study["replicates_per_cell"]
for c in study["cells"]:
    d = c["denominators"]
    check(d["replicates"] == replicates, f"{c['cell']}: {d['replicates']} replicates")
    check(d["candidate_rows"] <= 2 * replicates, f"{c['cell']}: more rows than candidates x replicates")
    check(d["null_fit_failed"] + d["null_fit_not_converged"] + d["screen_failed"] <= replicates,
          f"{c['cell']}: failures exceed the replicates")
check(sum(c["denominators"]["evaluated"] for c in study["cells"]) > 0, "nothing was evaluated")

if FULL:
    def size(subjects, sampling, variance, candidate, statistic):
        return cells[(subjects, sampling, variance)]["candidates"][candidate]["size"][statistic]["rate"]

    at20 = [(s, v) for s in ("sparse", "rich") for v in ("small", "large")]
    for s, v in at20:
        check(size(20, s, v, "linear", "rao_observed_chi") > 0.105, f"20 {s} {v}: observed Rao size k=1")
        check(size(20, s, v, "rcs3", "rao_observed_chi") > 0.175, f"20 {s} {v}: observed Rao size k=2")
        for k in ("linear", "rcs3"):
            check(size(20, s, v, k, "rao_observed_weighted") < size(20, s, v, k, "rao_observed_chi"),
                  f"20 {s} {v} {k}: the weighted reference no longer lowers the observed Rao size")
        check(size(20, s, v, "rcs3", "rao_observed_weighted") > 0.11, f"20 {s} {v}: weighted observed Rao k=2 left its band")
        check(0.04 < size(20, s, v, "rcs3", "lrt_weighted_expected") < 0.06, f"20 {s} {v}: LR weighted (expected) k=2")
        check(size(20, s, v, "rcs3", "lrt_chi") > 0.08, f"20 {s} {v}: LR chi-square k=2")
        check(size(20, s, v, "rcs3", "rao_expected_weighted") < 0.035, f"20 {s} {v}: weighted expected Rao k=2")
        check(size(20, s, v, "linear", "lrt_weighted_observed") < 0.025, f"20 {s} {v}: LR weighted (observed) k=1")
        check(0.03 < size(20, s, v, "linear", "lrt_weighted_expected") < 0.075, f"20 {s} {v}: LR weighted (expected) k=1")
        check(0.049 <= size(20, s, v, "linear", "rao_expected_chi") < 0.08, f"20 {s} {v}: expected Rao k=1")
        for k, bound in (("linear", 3.0), ("rcs3", 3.0)):
            cv = cells[(20, s, v)]["candidates"][k]["critical_values"]
            ratio = cv["observed"]["empirical_benchmark"]["value"] / cv["observed"]["weighted_median"]
            check(1.45 <= ratio <= 2.65, f"20 {s} {v} {k}: benchmark over weighted critical value {ratio}")
            check(cv["observed"]["interval_covers_benchmark"]["rate"] < 0.7,
                  f"20 {s} {v} {k}: the observed critical interval covers the benchmark too often")
    check(size(100, "rich", "small", "linear", "rao_observed_chi") < 0.065, "100 rich: observed Rao left nominal")
    for key, cell in cells.items():
        if key[0] >= 50:
            for k in ("linear", "rcs3"):
                cv = cell["candidates"][k]["critical_values"]
                for name in ("expected",):
                    ratio = cv[name]["empirical_benchmark"]["value"] / cv[name]["weighted_median"]
                    check(0.75 <= ratio <= 1.25, f"{key} {k}: expected benchmark over weighted critical value {ratio}")
                lrt = cv["lrt_benchmark"]["value"] / cv["expected"]["weighted_median"]
                check(0.75 <= lrt <= 1.25, f"{key} {k}: LR benchmark over weighted critical value {lrt}")
    cost = study["cost"]
    for base, weighted in (("screen_observed_chi_square", "screen_observed_weighted_bootstrap"),
                           ("screen_expected_chi_square", "screen_expected_weighted_bootstrap")):
        extra = cost[weighted]["median_seconds"] / cost[base]["median_seconds"] - 1
        check(-0.15 <= extra <= 0.2, f"the weighted reference adds {extra:.2f} to {base}")
    check(cost["screen_observed_and_fit_every_candidate"]["median_seconds"] > 3 * cost["screen_observed_chi_square"]["median_seconds"],
          "fitting every candidate is no longer several times the screen")
    check(cost["screen_observed_weighted_bootstrap"]["median_seconds"] < cost["null_fit"]["median_seconds"],
          "the weighted screen costs more than the null fit")

print(f"critical_values: {args.mode} claims hold")
