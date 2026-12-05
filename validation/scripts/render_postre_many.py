#!/usr/bin/env python3
"""Render the tables of `validation/postre/many/README.md` (full tier) or `README.smoke.md` (smoke
tier) from `reports/many.json` / `reports/many_smoke.json` (issue #318), failing when a statement
of the page no longer holds:

* every planned replicate is in each method's denominator;
* on complete data the bank's full model and the bank's FREM give the same effects (the joint
  model is the full fixed-effects model plus the covariates' own density), and so do the refitted
  pair, within the declared tolerance.

`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_postre_many.py [ROOT] --mode smoke|full [--check]
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import add_mode_argument, asset_name, check_readme_blocks, report_path, splice_readme_blocks  # noqa: E402
from readme_blocks import table as aligned_table  # noqa: E402

TITLE = "PostRe's many-covariate stage: effect sizes (issue #318)"
FULL_RECIPE = "postre-many"
METHODS = {
    "bank_ffem": "full model on the bank (FFEM)", "bank_frem": "FREM on the bank",
    "exact_ffem": "full model, refitted (FFEM)", "native_frem": "FREM, refitted",
    "draw_stepwise": "draw stepwise", "draw_scm_plus": "draw SCM+",
    "draw_cossac_like": "draw COSSAC-like", "draw_samba_like": "draw SAMBA-like",
    "draw_lasso": "draw LASSO", "draw_aalasso": "draw AALASSO (PsN rule)",
    "draw_aalasso_one_se": "draw AALASSO (one-SE)",
    "draw_projpred_cv": "draw projpred (CV Gaussian)",
    "draw_projpred_cv_best": "draw projpred (CV Gaussian, best size)",
    "exact_stepwise": "stepwise, every structure refitted",
    "cossac": "COSSAC, Laplace refits", "samba": "SAMBA, Laplace refits", "covsamba": "covSAMBA, Laplace refits",
    "cossac_saem": "COSSAC, SAEM + importance sampling", "samba_saem": "SAMBA, SAEM + importance sampling",
    "covsamba_saem": "covSAMBA, SAEM + importance sampling",
}
CLASSES = [("zero", "none"), ("small", "small"), ("large", "large")]
# The two readings of one model agree to this on complete data (a fit's tolerance apart).
IDENTITY_TOLERANCE = 2e-3


def table(headers, rows, left=2):
    return aligned_table(headers, ["---"] * left + ["---:"] * (len(headers) - left), rows)


def fail(message):
    raise SystemExit(f"postre many: {message}")


def fmt(value, spec=".3f"):
    return "" if value is None else format(value, spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "postre" / "many"
    study = json.loads(report_path(layer / "reports", "many", args.mode).read_text())
    rows = study["rows"]
    complete = {name for name, spec in study["scenarios"].items() if spec["missing"] == 0}
    worst = {"bank": 0.0, "refitted": 0.0}
    for row in rows:
        if row["scenario"] not in complete:
            continue
        for key, (a, b) in (("bank", ("bank_ffem", "bank_frem")), ("refitted", ("exact_ffem", "native_frem"))):
            left, right = row["estimates"].get(a), row["estimates"].get(b)
            if left is None or right is None:
                continue
            for pair in left:
                worst[key] = max(worst[key], abs(left[pair]["estimate"] - right[pair]["estimate"]))
    for key, value in worst.items():
        if value > IDENTITY_TOLERANCE:
            fail(f"on complete data the {key} full model and FREM differ by {value} in an effect")
    effect_rows, selection_rows, cost_rows = [], [], []
    selecting = {entry["method"] for entry in study["summary"] if entry.get("selection") is not None}
    for entry in study["summary"]:
        if entry["planned"] != study["replicates"]:
            fail(f"{entry['scenario']} {entry['method']}: {entry['planned']} planned, not {study['replicates']}")
        for kind, label in CLASSES:
            cell = entry["by_class"][kind]
            if cell["estimates"]:
                effect_rows.append([f"`{entry['scenario']}`", METHODS[entry["method"]], label,
                                    str(cell["estimates"]), fmt(cell["bias"], "+.4f"), fmt(cell["rmse"], ".4f"),
                                    fmt(cell["coverage"]), str(cell["intervals"]) if cell["intervals"] else ""])
        selection = entry.get("selection")
        if selection is not None:
            selection_rows.append([f"`{entry['scenario']}`", METHODS[entry["method"]], str(entry["planned"]),
                                   str(entry["failed"]), fmt(selection["tpr"]), fmt(selection["fpr"]),
                                   fmt(selection["exact"])])
        elif entry["method"] in selecting and entry["failed"] == entry["planned"]:
            # A search that failed in every run keeps its row and its denominator.
            selection_rows.append([f"`{entry['scenario']}`", METHODS[entry["method"]], str(entry["planned"]),
                                   str(entry["failed"]), "", "", ""])
    for method, label in [("base_fit", "base model fit"), ("bank", "draw bank build"), *METHODS.items()]:
        values = [row["seconds"][method] for row in rows if method in row["seconds"]]
        fits = [row["fits"][method] for row in rows if method in row.get("fits", {})]
        if values:
            cost_rows.append([label, str(len(values)), fmt(statistics.median(values), ".2f"), fmt(max(values), ".2f"),
                              fmt(statistics.median(fits), ".0f") if fits else ""])
    # Issue #365: what each conventional search ran on, per scenario.
    conventional_rows = []
    for scenario in study["scenarios"]:
        for method in ("cossac", "samba", "covsamba", "cossac_saem", "samba_saem", "covsamba_saem"):
            records = [row["conventional"][method] for row in rows
                       if row["scenario"] == scenario and method in row.get("conventional", {})]
            if not records:
                continue
            errors = [r["value_standard_error"] for r in records if r["value_standard_error"] is not None]
            conventional_rows.append([
                f"`{scenario}`", METHODS[method], f"`{records[0]['objective']}`", str(len(records)),
                fmt(statistics.median(r["replicates"] for r in records if r["replicates"]), ".0f"),
                fmt(statistics.median(r["sample_sets"] for r in records), ".0f"),
                str(sum(r["failed_fits"] for r in records)), str(sum(r["failed_proposals"] for r in records)),
                str(sum(1 for r in records if r["fit_notes"])),
                fmt(statistics.median(errors), ".3f") if errors else ""])
    ratio_rows = []
    for entry in study["cost"]:
        for pair in entry["pairs"]:
            ratio_rows.append([f"`{entry['scenario']}`", METHODS[pair["bank_method"]], METHODS[pair["refit_method"]],
                               fmt(pair["bank_method_seconds"], ".2f"), fmt(pair["bank_plus_method_seconds"], ".2f"),
                               fmt(pair["refit_method_seconds"], ".2f"),
                               fmt(pair["refit_over_bank_seconds_ratio"], ".1f")])
    # One row per (scenario, stage, failure): the replicates that share it are listed together.
    grouped = {}
    for row in rows:
        for stage, message in sorted(row["failures"].items()):
            text = message.splitlines()[-1][:160].replace("|", "/")
            grouped.setdefault((row["scenario"], stage, text), []).append(row["replicate"])
    failures = [[f"`{scenario}`", stage, "all" if len(replicates) == study["replicates"] else
                 ", ".join(str(k) for k in replicates), str(len(replicates)), text]
                for (scenario, stage, text), replicates in grouped.items()]
    figures = {"effects": "Estimated against true effects, by effect-size estimator",
               "error": "RMSE of each method's effects by the truth's size",
               "coverage": "Coverage of the 95% intervals",
               "selection": "Pair selection by method",
               "cost": "Run time by method, on the bank and by model refits"}
    blocks = {
        "identity": table(["pair of readings", "largest difference in an effect (complete data)"],
                          [["full model and FREM on the bank", fmt(worst["bank"], ".2e")],
                           ["full model and FREM, refitted", fmt(worst["refitted"], ".2e")]], left=1),
        "effects": table(["scenario", "method", "true effect", "estimates", "bias along the truth's sign", "RMSE", "95% coverage",
                          "intervals"], effect_rows, left=3),
        "selection": table(["scenario", "method", "planned", "failed", "TPR (pair)", "FPR (pair)",
                            "exactly the truth"], selection_rows),
        "conventional": table(
            ["scenario", "method", "objective", "runs", "samples per subject", "sample sets (median)",
             "failed fits", "failed proposals", "runs whose selected fit carries a note",
             "standard error of the selected objective (median)"],
            conventional_rows or [["", "not run in this report", "", "0", "", "", "", "", "", ""]], left=3),
        "cost": table(["stage or method", "replicates", "median (s)", "max (s)", "median structure fits"],
                      cost_rows, left=1),
        "cost_ratio": table(["scenario", "on the bank", "by model refits", "bank method (s)",
                             "bank build + method (s)", "refits (s)", "refits / (bank build + method)"],
                            ratio_rows, left=3),
        "failures": table(["scenario", "stage", "replicates", "count", "named failure"],
                          failures or [["", "", "", "0", "none"]], left=3),
        "figures": "\n\n".join(f"![{caption}](assets/{asset_name(name, 'png', args.mode)})"
                               for name, caption in figures.items()),
    }
    if args.check:
        check_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE, "render_postre_many.py")
    else:
        print("wrote", splice_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE))


if __name__ == "__main__":
    main()
