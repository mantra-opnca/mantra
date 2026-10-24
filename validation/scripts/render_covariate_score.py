#!/usr/bin/env python3
"""Render the tables of `validation/covariate_score_screening/README.md` (full tier) or
`README.smoke.md` (smoke tier) from `reports/study.json` / `reports/study_smoke.json` (issue #85),
failing when a statement of the page no longer holds:
* every scenario's candidate rows add up: refused + evaluation failed + evaluated;
* the two candidates the study declares to be refused (a covariate admitting missing states, a
  constant one) are refused under their own codes, in every replicate that screened.

`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_covariate_score.py [ROOT] --mode smoke|full [--check]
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

TITLE = "Covariate screening by a score test at a fitted null (issue #85)"
FULL_RECIPE = "covariate-score-screening"
STATISTICS = [("observed", "score, observed"), ("robust", "score, robust"),
              ("laplace_expected", "score, Laplace expected"), ("first_order", "score, FO full"), ("first_order_block", "score, FO block-diagonal"),
              ("lrt", "LRT (fitted)")]
SCORES = STATISTICS[:-1]
CLASSES = {"true": "true effect", "decoy": "correlated decoy", "unassociated": "unassociated"}


def table(headers, rows, left=2):
    """A table whose first `left` columns are labels and the rest numbers."""
    return aligned_table(headers, ["---"] * left + ["---:"] * (len(headers) - left), rows)


def fail(message):
    raise SystemExit(f"covariate_score_screening: {message}")


def rate(entry):
    if entry is None or entry["rate"] is None:
        return ""
    return f"{entry['rate']:.3f} ± {entry['monte_carlo_se']:.3f} (n={entry['count']})"


def fmt(value, spec=".2f"):
    return "" if value is None else format(value, spec)


def check_claims(study):
    """What the full page's prose states, held to the report."""
    by = {sc["scenario"]: sc for sc in study["scenarios"]}

    def size(scenario, stat):
        return by[scenario]["rejection_at_alpha"]["unassociated"][stat]

    for scenario in ("null", "null_sparse"):
        observed, expected = size(scenario, "observed"), size(scenario, "laplace_expected")
        if observed["rate"] - 2 * observed["monte_carlo_se"] <= 0.05:
            fail(f"{scenario}: the observed statistic's size is no longer above 0.05 by two Monte Carlo SEs")
        if abs(expected["rate"] - 0.05) > 3 * max(expected["monte_carlo_se"], 0.007):
            fail(f"{scenario}: the Laplace expected statistic's size is no longer within three SEs of 0.05")
        if size(scenario, "first_order")["rate"] > 0.01:
            fail(f"{scenario}: the full first-order statistic now rejects more than 1%")
    ratios = [by[s]["true_candidate_ratio"]["observed"]["median_ratio_to_lrt"]
              for s in ("power_025", "power_050", "power_075")]
    if not ratios == sorted(ratios) or ratios[-1] < 1.5:
        fail(f"the observed statistic's ratio to 2 dNLL no longer grows with the weight effect: {ratios}")
    for sc in study["scenarios"]:
        ratio = sc["true_candidate_ratio"]["laplace_expected"]["median_ratio_to_lrt"]
        if ratio is not None and not 0.8 <= ratio <= 1.05:
            fail(f"{sc['scenario']}: the Laplace expected ratio to 2 dNLL {ratio} left [0.8, 1.05]")
    if by["rare_genotype"]["true_candidate_ratio"]["robust"]["median_ratio_to_lrt"] > 0.7:
        fail("the robust statistic no longer falls short of 2 dNLL for the rare genotype")
    step = by["step"]["attribution"]["residual_rejects"]["rate"]
    null = by["null"]["attribution"]["residual_rejects"]["rate"]
    if step < 0.5 or null > 0.15:
        fail(f"the spline residual's rates moved: step {step}, null {null}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "covariate_score_screening"
    study = json.loads(report_path(layer / "reports", "study", args.mode).read_text())

    denominator_rows, rejection_rows, agreement_rows, ratio_rows, attribution_rows, cost_rows = (
        [], [], [], [], [], [])
    for sc in study["scenarios"]:
        name, den = sc["scenario"], sc["denominators"]
        if den["refused"] + den["evaluation_failed"] + den["evaluated"] != den["candidate_rows"]:
            fail(f"{name}: candidate rows do not add up: {den}")
        screened = den["replicates"] - den["null_fit_failed"] - den["screen_failed"]
        for code in ("covariate_admits_missing", "covariate_constant"):
            if screened and code not in den["refusal_codes"]:
                fail(f"{name}: no candidate was refused as {code}")
        if screened and den["refused"] != 2 * screened:
            fail(f"{name}: {den['refused']} refusals over {screened} screened replicates, not two each")
        simulation = sc["simulation"]
        effect = simulation["effect"]
        denominator_rows.append([
            f"`{name}`", str(simulation["n"]), str(len(simulation["times"])),
            "none" if effect is None else f"{effect[0]} {effect[1]}",
            f"{den['replicates'] - den['null_fit_failed'] - den['null_fit_not_converged']}/{den['replicates']}",
            str(den["evaluated"]), str(den["unqualified"]), str(den["refused"]), str(den["evaluation_failed"]),
            str(den["confirm_not_converged"] + den["confirm_failed"] + den["confirm_above_null"]),
        ])
        for cls, label in CLASSES.items():
            entry = sc["rejection_at_alpha"].get(cls)
            if entry is None:
                continue
            rejection_rows.append([f"`{name}`", label] + [rate(entry[s]) for s, _ in STATISTICS])
        for stat, label in SCORES:
            a = sc["agreement_with_lrt"][stat]
            agreement_rows.append([f"`{name}`", label, str(a["score_and_lrt_reject"]), str(a["score_only"]),
                                   str(a["lrt_only"]), str(a["neither"])])
        if effect is not None:
            ratio_rows.append([f"`{name}`"] + [
                f"{fmt(sc['true_candidate_ratio'][s]['median_ratio_to_lrt'])} "
                f"(n={sc['true_candidate_ratio'][s]['count']})" for s, _ in SCORES])
        att = sc["attribution"]
        if att["residual_rejects"]["count"] or att["aic_picks_spline"]["count"]:
            attribution_rows.append([f"`{name}`", rate(att["residual_rejects"]), rate(att["aic_picks_spline"]),
                                     ", ".join(f"`{k}` {v}" for k, v in sorted(att["lowest_aic"].items()))])
        if sc.get("cost"):
            c = sc["cost"]
            cost_rows.append([f"`{name}`", fmt(c["median_screen_seconds"]),
                              fmt(c["median_laplace_expected_screen_seconds"]),
                              fmt(c["median_screen_and_fit_all_seconds"]), fmt(c["median_cost_ratio"], ".1f")])

    if args.mode == "full":
        check_claims(study)
    blocks = {
        "denominators": table(
            ["scenario", "subjects", "samples", "effect on CL (log scale)", "null fits converged",
             "evaluated", "unqualified", "refused", "evaluation failed", "confirm fits not converged"],
            denominator_rows, left=1),
        "rejection": table(["scenario", "candidates", *[label for _, label in STATISTICS]], rejection_rows),
        "agreement": table(["scenario", "score statistic", "both reject", "score only", "LRT only", "neither"],
                           agreement_rows),
        "ratio": table(["scenario", *[label for _, label in SCORES]], ratio_rows, left=1),
        "attribution": table(["scenario", "spline residual rejects linear-log", "AIC picks the spline",
                              "lowest AIC"], attribution_rows, left=1),
        "figures": "\n".join([
            f"![Rejection rates]({'assets/' + asset_name('rejection', 'png', args.mode)})",
            "",
            f"![Score statistic against 2 dNLL]({'assets/' + asset_name('score_vs_lrt', 'png', args.mode)})",
        ]),
    }
    if cost_rows:
        blocks["cost"] = table(["scenario", "screen, observed (s)", "screen, Laplace expected (s)",
                                "observed screen and fit every candidate (s)", "ratio to the observed screen"],
                               cost_rows, left=1)
    if args.check:
        check_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE, "render_covariate_score.py")
    else:
        print("wrote", splice_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE))


if __name__ == "__main__":
    main()
