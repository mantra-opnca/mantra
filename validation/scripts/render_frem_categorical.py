#!/usr/bin/env python3
"""Render the categorical FREM evidence pages (issue #302) from their reports, failing when a
statement of the page no longer holds.

    python3 validation/scripts/render_frem_categorical.py [ROOT] --page exactness [--check]
    python3 validation/scripts/render_frem_categorical.py [ROOT] --page recovery --mode smoke|full [--check]

The exactness page (`validation/frem/categorical/exactness/README.md`, every commit) states: every
subject's term within `1e-9` of the oracle; every wrong objective at least `1e6` times as far from
the exact one as the production objective; the ordinal covariate term at fixed response effects
within `1e-9` of the oracle, and exact where no ordinal level is recorded; the Laplace term's gap
to the exact density shrinking as the records grow; Genz's bivariate normal within `1e-12` of the
oracle's quadrature.

The recovery page (`validation/frem/categorical/README.md`, full; `README.smoke.md`, smoke)
states: the general location model puts no mass on impossible combinations and both controls put
some; and, in the full tier, which declared verdicts hold, each missed one explained by the draws.

The example page (`validation/frem/categorical/example/README.md`, on demand) states: Pharmpy's
categorical effect equals the same draws' formula within `1e-9`.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import (  # noqa: E402
    MODES,
    asset_name,
    check_readme_blocks,
    report_path,
    splice_readme_blocks,
)
from readme_blocks import render as render_blocks  # noqa: E402
from readme_blocks import table as aligned_table  # noqa: E402

TITLE = "Categorical FREM covariates: recovery against naive controls (issue #302)"
FULL_RECIPE = "frem-categorical-recovery"


def table(headers, rows, left=1):
    return aligned_table(headers, ["---"] * left + ["---:"] * (len(headers) - left), rows)


def fail(message):
    raise SystemExit(f"frem categorical: {message}")


def g(value, spec=".3g"):
    return "" if value is None else format(value, spec)


def exactness_blocks(report):
    oracle = report["oracle"]
    largest = max(row["absolute_error"] for row in oracle)
    if largest > 1e-9:
        fail(f"a subject's term is {largest:g} from the oracle")
    oracle_table = table(
        ["subject", "category", "weight", "cells evaluated", "MANTRA", "oracle", "absolute error"],
        [[r["subject"], r["category"], r["weight"], r["cells"], g(r["mantra"], ".10g"),
          g(r["oracle"], ".10g"), g(r["absolute_error"], ".2g")] for r in oracle],
        left=3)
    mutants = report["mutants"]
    for m in mutants:
        if m["margin"] < 1e6:
            fail(f"mutant {m['mutant']} is only {m['margin']:g} times as far as production")
    mutant_table = table(
        ["wrong objective", "what it computes", "distance from exact (nats)", "times production's distance"],
        [[m["mutant"], m["description"], g(m["distance_from_exact"]), g(m["margin"], ".2e")] for m in mutants],
        left=2)
    ordinal = report["ordinal"]
    if ordinal["largest_term_error"] > 1e-9:
        fail(f"the ordinal term is {ordinal['largest_term_error']:g} from the oracle")
    if ordinal["no_ordinal_recorded_error"] > 1e-9:
        fail("a subject with no ordinal level recorded is not the exact density")
    gaps = [abs(row["gap"]) for row in ordinal["laplace_gap"]]
    if any(later >= earlier for earlier, later in zip(gaps, gaps[1:])):
        fail(f"the Laplace gap does not shrink as the records grow: {gaps}")
    gap_table = table(["records per endpoint", "Laplace", "exact", "gap (nats)"],
                      [[r["records_per_endpoint"], g(r["laplace"], ".10g"), g(r["exact"], ".10g"),
                        g(r["gap"], ".3g")] for r in ordinal["laplace_gap"]])
    bivariate = report["bivariate"]
    if bivariate["largest_absolute_error"] > 1e-12:
        fail(f"Genz's Phi_2 is {bivariate['largest_absolute_error']:g} from the oracle")
    checks = table(["check", "result"], [
        [f"ordinal term at fixed response effects, {ordinal['term_points']} points",
         f"largest relative error {g(ordinal['largest_term_error'], '.2g')}"],
        ["no ordinal level recorded: Laplace against the exact density",
         f"difference {g(ordinal['no_ordinal_recorded_error'], '.2g')}"],
        [f"Genz's bivariate normal against adaptive quadrature, {bivariate['points']} points",
         f"largest absolute error {g(bivariate['largest_absolute_error'], '.2g')}"],
    ])
    return {"oracle": oracle_table, "mutants": mutant_table, "gap": gap_table, "checks": checks}


def example_blocks(report):
    s, gl, truth = report["surrogate"], report["general_location"], report["truth"]
    if abs(s["difference"]) > 1e-9:
        fail("Pharmpy's categorical effect differs from the same draws' formula beyond rounding")
    import math
    ci = lambda m, se: f"{math.exp(m - 1.96 * se):.4g} to {math.exp(m + 1.96 * se):.4g}" if se else ""  # noqa: E731
    stamp = "" if not report.get("head") else f"Revision `{report['head'][:12]}`" + (
        " (working tree dirty)" if report.get("working_tree_dirty") else "") + ". "
    head = (f"{stamp}pharmpy-core {report['pharmpy_core']}, {report['subjects']} subjects "
            f"({report['sexes_recorded']} sexes recorded), {report['draws']} draws; "
            f"fits converged: general location {gl['converged']}, surrogate {s['converged']}.")
    rows = [
        ["truth: F against M", g(truth["ratio"], ".4g"), ""],
        ["truth: F against M, adjusted for weight", g(truth["adjusted_ratio"], ".4g"), ""],
        ["this population's drawn effects: F against M", g(truth["drawn_ratio"], ".4g"), ""],
        ["general location: F against M", g(math.exp(gl["shift"]), ".4g"), ci(gl["shift"], gl["shift_se"])],
        ["general location: adjusted for weight", g(math.exp(gl["adjusted_shift"]), ".4g"),
         ci(gl["adjusted_shift"], gl["adjusted_se"])],
        ["surrogate, Pharmpy (draw mean of the ratio)", g(s["pharmpy_draw_mean"], ".4g"), ""],
        ["surrogate, the same draws by formula", g(s["formula_draw_mean"], ".4g"), ""],
        ["surrogate at its estimate", g(s["at_estimate"], ".4g"), ""],
    ]
    effects = table(["CL ratio", "estimate", "95% interval"], rows)
    other = table(["quantity", "value"], [
        ["P(F), general location", g(gl["probability_F"], ".4g")],
        ["mean of the 0/1 column, surrogate", g(s["mean_of_column"], ".4g")],
        ["surrogate's mass below -0.5 or above 1.5", g(s["mass_off_the_levels"], ".3g")],
        ["Pharmpy's mode and other value", f"{report['pharmpy_mode']:g}, {report['pharmpy_other']:g}"],
    ])
    return {"example": f"{head}\n\n{effects}\n\n{other}"}


def summary_table(summary, name):
    rows = []
    for estimand, entry in summary["estimands"].items():
        verdict = entry.get("verdict")
        mark = "" if not verdict else ("ok" if all(verdict.values()) else "MISSED")
        rows.append([name, estimand, g(entry["truth"], ".4g"), g(entry["mean"], ".4g"),
                     g(entry["relative_bias"], ".3f"), g(entry["rmse"], ".3g"),
                     g(entry.get("coverage"), ".2f"), mark])
    return rows


def findings(report, missed):
    """What the full run shows, each sentence checked against the report."""
    nominal, ordinal = report["nominal"], report["ordinal"]
    general = nominal["general_location"]["estimands"]
    control = nominal["draw_control"]
    lo = report["tolerances"]["coverage"][0]
    lines = []
    for model, name in missed:
        entry = (nominal["general_location"] if model == "general location" else ordinal["threshold_model"])["estimands"][name]
        level = name[len("probability["):-1] if name.startswith("probability[") else None
        draws = control.get(level) if level else None
        if not (entry["verdict"].get("bias") and draws and draws["coverage"] <= lo + 1e-12):
            fail(f"{model} {name} misses a tolerance the draws do not explain")
        lines.append(
            f"- **{model}, {name}: the draws', not the model's.** Its coverage is "
            f"{entry['coverage']:.3f}, short of {lo}. But on the same draws, the level's proportion among "
            f"every subject (an estimator that saw every category) covers only {draws['coverage']:.2f}, "
            f"with mean {draws['mean']:.4f} against {draws['truth']:g}, and the estimate's mean, "
            f"{entry['mean']:.4f}, follows the draws.")
    dummies = nominal["dummies"]["estimands"]
    per_dummy = nominal["per_dummy"]["estimands"]
    worst = max(abs(e["relative_bias"] or 0) for e in dummies.values())
    if worst > report["tolerances"]["location_relative_bias"]:
        lines.append(f"- **Gaussian dummies.** Their weight-adjusted contrasts miss by up to {worst:.0%}.")
    else:
        lines.append(
            f"- **Gaussian dummies.** Their weight-adjusted contrasts are within {worst:.0%} of the truth "
            f"here (categories missing completely at random, linear contrasts). What they get wrong is the "
            f"law: they put {sum(nominal['impossible_mass']['dummies']) / len(nominal['impossible_mass']['dummies']):.3f} "
            f"of their probability on two levels at once, and their objective is not the likelihood of the "
            f"data.")
    biased = {n: e for n, e in per_dummy.items() if abs(e["relative_bias"] or 0) > report["tolerances"]["location_relative_bias"]}
    if not biased:
        fail("the per-dummy thresholds recovered every contrast; the page says they do not")
    lines.append(
        "- **Per-dummy thresholds.** Each indicator's contrast is its level against every other level, "
        "not against the reference, so " + ", ".join(
            f"{n} is off by {e['relative_bias']:+.0%}" for n, e in biased.items())
        + f"; they put {sum(nominal['impossible_mass']['per_dummy']) / len(nominal['impossible_mass']['per_dummy']):.3f} "
        "of their probability on two levels at once.")
    gl_worst = max(abs(e["relative_bias"] or 0) for e in general.values() if e["relative_bias"] is not None)
    lines.append(
        f"- **General location.** Every shift, contrast, probability and coefficient is within "
        f"{gl_worst:.0%} of the truth. The threshold model's every verdict holds, its approximation "
        f"included.")
    return "\n".join(lines)


def recovery_blocks(report, mode):
    nominal, ordinal = report["nominal"], report["ordinal"]
    masses = nominal["impossible_mass"]
    for key in ("dummies", "per_dummy"):
        if masses[key] and min(masses[key]) <= 0.0:
            fail(f"the {key} control put no mass on impossible combinations")
    rows = (summary_table(nominal["general_location"], "general location")
            + summary_table(nominal["dummies"], "Gaussian dummies")
            + summary_table(nominal["per_dummy"], "per-dummy thresholds")
            + summary_table(ordinal["threshold_model"], "threshold model"))
    headers = ["model", "estimand", "truth", "mean", "relative bias", "RMSE", "95% coverage", "verdict"]
    blocks = {"recovery": table(headers, rows, left=2)}
    counts = []
    for name, summary in (("general location", nominal["general_location"]),
                          ("Gaussian dummies", nominal["dummies"]),
                          ("per-dummy thresholds", nominal["per_dummy"]),
                          ("threshold model", ordinal["threshold_model"])):
        counts.append([name, summary["replicates"], summary.get("refused_sparse", 0), summary["failed"],
                       summary["unconverged"]])
    blocks["counts"] = table(["model", "replicates", "refused (sparse cell)", "failed", "unconverged"], counts)
    mean = lambda values: sum(values) / len(values) if values else None  # noqa: E731
    blocks["impossible"] = table(["model", "mean probability of two levels at once", "replicates"], [
        ["general location", "0 (its cells are the only outcomes)", ""],
        ["Gaussian dummies (rounded at one half)", g(mean(masses["dummies"]), ".3g"), len(masses["dummies"])],
        ["per-dummy thresholds (independent marginals)", g(mean(masses["per_dummy"]), ".3g"), len(masses["per_dummy"])],
    ])
    control = nominal.get("draw_control")
    if control:
        blocks["draws"] = table(
            ["level", "probability", "mean drawn proportion (every subject)", "binomial 95% coverage"],
            [[name, g(row["truth"], ".3g"), g(row["mean"], ".4g"), g(row["coverage"], ".2f")]
             for name, row in control.items()])
    blocks["figures"] = f"![Level contrasts and impossible mass]({'assets/' + asset_name('recovery', 'png', mode)})"
    if mode == "full":
        missed = [(model, name) for model, summary in (("general location", nominal["general_location"]),
                                                        ("threshold model", ordinal["threshold_model"]))
                  for name, entry in summary["estimands"].items()
                  if entry.get("verdict") and not all(entry["verdict"].values())]
        stamp = "" if not report.get("head") else f"Revision `{report['head'][:12]}`" + (
            " (working tree dirty)" if report.get("working_tree_dirty") else "") + ". "
        blocks["verdicts"] = stamp + ("Every declared tolerance holds." if not missed else
                                      "Tolerances missed: " + ", ".join(f"{m} {n}" for m, n in missed) + ".")
        blocks["findings"] = findings(report, missed)
    return blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--page", required=True, choices=["exactness", "recovery", "example"])
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    layer = root / "validation/frem/categorical"
    if args.page == "exactness":
        report = json.loads((layer / "exactness/reports/exactness.json").read_text())
        render_blocks(layer / "exactness/README.md", exactness_blocks(report), args.check,
                      "python3 validation/scripts/render_frem_categorical.py . --page exactness")
        return
    if args.page == "example":
        report = json.loads((layer / "example/reports/comparison.json").read_text())
        render_blocks(layer / "example/README.md", example_blocks(report), args.check,
                      "python3 validation/scripts/render_frem_categorical.py . --page example")
        return
    if args.mode is None:
        fail("--page recovery needs --mode")
    report = json.loads(report_path(layer / "reports", "recovery", args.mode).read_text())
    blocks = recovery_blocks(report, args.mode)
    renderer = f"render_frem_categorical.py . --page recovery --mode {args.mode}"
    if args.check:
        check_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE, renderer)
    else:
        splice_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE)


main()
