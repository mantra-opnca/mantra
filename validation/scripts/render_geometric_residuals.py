#!/usr/bin/env python3
"""Render the shortest-distance evidence into `validation/geometric_residuals/README.md` (issue #501):
the every-commit checks of `reports/law.json` and the study of `reports/study.json`. A smoke study is
rendered into `README.smoke.md`. `--check` writes nothing and fails when the page is out of date.

    uv run python3 validation/scripts/render_geometric_residuals.py --mode smoke|full [ROOT] [--check]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_tier  # noqa: E402
from readme_blocks import table  # noqa: E402

LAYER, STEM = "validation/geometric_residuals", "study"
TITLE = "Shortest-distance residuals and their likelihood (issue #501)"
RECIPE = "geometric-residuals-study"
STRUCTURAL = ("CL", "V", "Ka")
NAMES = {"additive": "additive", "combined": "combined", "geometric": "geometric",
         "geometric_quadrature": "geometric, by quadrature",
         "minimum_distance": "minimum distance"}


def word(passed):
    return "pass" if passed else "**fail**"


def signed(value):
    return "" if value is None else f"{value:+.3f}"


def right(names, first=1):
    return ["---"] * first + ["---:"] * (len(names) - first)


def law_block(law):
    checks = law["checks"]
    optimum, marginal, drawn = checks["optimum"], checks["one_effect_marginal"], checks["simulation"]
    gap = checks["records"]["largest_difference"]
    wrong = ", ".join(f"{k} {v:.3f}" for k, v in optimum["wrong_laws_ka"].items())
    z = ", ".join(f"{k} {v:+.1f}" for k, v in drawn["score_mean_in_standard_errors"].items())
    rows = [
        [f"{checks['records']['records']} records: distance, density, moments, probability",
         ", ".join(f"{k.replace('_', ' ')} {v:.1e}" for k, v in gap.items()), word(checks["records"]["passed"])],
        [f"`Ka` least over {optimum['records']} absorption-phase records",
         f"`mantra` {optimum['mantra_ka']:.4f}, oracle {optimum['oracle_ka']:.4f}; wrong laws: {wrong}",
         word(optimum["passed"])],
        [f"one random effect, {marginal['subjects']} subjects, against a direct integral",
         f"25-node quadrature {marginal['quadrature_25_nodes']['difference']:.1e} nats, "
         f"`LaplaceContinuous` {marginal['laplace']['difference']:.1e}", word(marginal["passed"])],
        [f"{drawn['draws']} simulated responses",
         f"uniform under the law, p = {drawn['uniformity_p']:.2f}; under a normal law of the vertical "
         f"residual p = {drawn['vertical_normal_p']:.0e}; mean score in standard errors: {z}",
         word(drawn["passed"])]]
    return table(["check", "measured", "outcome"], ["---"] * 3, rows)


def confounding_block(law):
    own = law["checks"]["confounding"]
    pairs, ratios = list(own["cells"][0]["pairwise_correlation"]), list(own["cells"][0]["standard_error_ratio"])
    head = ["curve", "design"] + [f"with {p}" for p in pairs] + [f"SE ratio, {r} unknown" for r in ratios]
    rows = [[c["curve"], c["design"], *(f"{c['pairwise_correlation'][p]:+.2f}" for p in pairs),
             *(f"{c['standard_error_ratio'][r]:.2f}" for r in ratios)] for c in own["cells"]]
    bends = ", ".join(f"{b['pairwise_correlation']:+.2f} at {b['curvature']:g}" for b in own["parabola"])
    return (table(head, right(head, 2), rows)
            + f"\n\nOn a parabola sampled across its bend, the correlation of `s` with the curvature is {bends}.")


def sensitivity_block(law):
    cases = law["checks"]["sensitivity"]["cases"]
    head = ["declared instead", "generating Ka", "CL", "V", "Ka", "s"]
    rows = [[c["change"], f"{c['ka']:g}", *(f"{100 * c['relative_change'][k]:+.1f}%" for k in ("CL", "V", "Ka", "s"))]
            for c in cases]
    return table(head, right(head), rows)


def cost_block(study):
    own = study["cost"]
    head = ["fitted", "one evaluation, s", "fit, s", "iterations", "outcome"]
    rows = [[NAMES[r["analysis"]], f"{r['evaluation_seconds']:.2f}", f"{r['fit_seconds']:.1f}",
             str(r.get("iterations", "")), r["failure"].replace("|", "/") if "failure" in r else
             "converged" if r["converged"] else "not converged"] for r in own["rows"]]
    n = own["searches"]
    text = (f"no count: {n['failure']}" if "failure" in n else
            f"A record's normalizer takes {n['median']:.0f} nearest-point searches at the median and "
            f"{n['largest']} at most over its {n['records']} records.")
    return table(head, ["---"] + ["---:"] * 3 + ["---"], rows) + f"\n\nOne dataset ({own['dataset']}), one thread. {text}"


def provenance_block(study):
    where = f"Run at `{(study.get('head') or 'unknown')[:8]}`"
    if study.get("working_tree_dirty"):
        where += " on a modified tree"
    counts = study["replicates"]
    return (f"{where}, {counts['curve']} replicates of each curve cell and {counts['population']} of each "
            f"population cell, {study['total_seconds'] / 60:.0f} minutes. The quadrature arm has "
            f"{max((a['asked'] for c in study['cells'] for n, a in c['analyses'].items() if n == 'geometric_quadrature'), default=0)}"
            " of each rich population cell.")


def criteria_block(study, protocol):
    c = study["criteria"]
    worst = max(c["recovery"]["mean_log_error"].items(), key=lambda kv: abs(kv[1]))
    read = {
        "failures": f"largest share {100 * c['failures']['largest']:.0f}% ({c['failures']['cell']})",
        "recovery": f"largest mean log error {worst[1]:+.3f} ({worst[0]})",
        "coverage": ", ".join(f"{k} {100 * v:.0f}% of {c['coverage']['intervals'][k]}"
                              for k, v in c["coverage"]["rate"].items()),
        "calibration": ", ".join(f"{k} mean {v['mean']:.3f}, variance {v['variance']:.4f}"
                                 for k, v in c["calibration"]["transforms"].items()),
        "discrimination": ", ".join(f"{k} data {signed(v)}" for k, v in
                                    c["discrimination"]["geometric_advantage_per_record"].items())}
    rows = [[f"{k}. {protocol['criteria'][k]}", read[k], word(c[k]["passed"])] for k in protocol["criteria"]]
    return table(["criterion", "measured", "outcome"], ["---"] * 3, rows)


def cells_of(study, tier, design):
    return [c for c in study["cells"] if c["tier"] == tier and c["design"] == design]


def recovery_block(study, tier, design):
    head = ["curve", "data from", "fitted", "converged of asked", *(f"{k} bias" for k in STRUCTURAL),
            *(f"{k} RMSE" for k in STRUCTURAL)]
    rows = []
    for c in cells_of(study, tier, design):
        for name, a in c["analyses"].items():
            bias, rmse = a.get("log_bias"), a.get("log_rmse")
            rows.append([c["truth"], c["generator"], NAMES[name], f"{a['converged']} of {a['asked']}",
                         *(signed(bias[k]["mean"]) if bias else "" for k in STRUCTURAL),
                         *(f"{rmse[k]:.3f}" if rmse else "" for k in STRUCTURAL)])
    return table(head, right(head, 3), rows)


def score_block(study):
    head = ["tier", "design", "curve", "data from", "over additive", "over combined"]
    rows = []
    for c in study["cells"]:
        gain = c["geometric_advantage_per_record"]

        def cell(name):
            v = gain.get(name)
            if not v:
                return ""
            return signed(v["mean"]) + (f" ± {v['standard_error']:.3f}" if v["standard_error"] is not None else "")
        rows.append([c["tier"], c["design"], c["truth"], c["generator"], cell("additive"), cell("combined")])
    return table(head, right(head, 4), rows)


def variances_block(study):
    names = ["CL", "V", "Ka", "ETA_CL", "ETA_V", "ETA_Ka"]
    # The report's labels of a diagonal covariance's own coordinates.
    labels = {n: f"omega_log_cholesky_{i}_{i}" for i, n in enumerate(names[3:])}
    head = ["curve", "design", *(f"with {'the variance of ' if n.startswith('ETA') else ''}{n.removeprefix('ETA_')}"
                                 for n in names)]
    rows = []
    for c in study["cells"]:
        own = c["analyses"]["geometric"].get("dispersion_correlation")
        if own and c["tier"] == "population" and c["generator"] == "geometric":
            found = [next((v for k, v in own.items() if k == labels.get(n, n)), None) for n in names]
            rows.append([c["truth"], c["design"], *("" if v is None else f"{v:+.2f}" for v in found)])
    return table(head, right(head, 2), rows)


def failures_block(study):
    seen = {}
    for c in study["cells"]:
        for name, a in c["analyses"].items():
            for why, n in a["failures"].items():
                key = (NAMES[name], why.replace("|", "/"))
                seen[key] = seen.get(key, 0) + n
    unconverged = sum(a["unconverged"] for c in study["cells"] for a in c["analyses"].values())
    asked = sum(a["asked"] for c in study["cells"] for a in c["analyses"].values())
    lines = [f"Of {asked} fits, {sum(seen.values())} gave no result and {unconverged} did not converge."]
    lines += [f"- {n} of {who}: {why}" for (who, why), n in sorted(seen.items(), key=lambda kv: -kv[1])[:12]]
    return "\n".join(lines[:1] + [""] * (len(lines) > 1) + lines[1:])


def blocks(law, study, protocol, mode):
    asset = evidence_tier.asset_name(STEM, "png", mode)
    return {"law": law_block(law), "confounding": confounding_block(law), "sensitivity": sensitivity_block(law),
            "cost": cost_block(study), "provenance": provenance_block(study),
            "criteria": criteria_block(study, protocol),
            "figure": f"![Root mean squared log error of the absorption rate by fitted law, for each curve and "
                      f"each way the data were made](assets/{asset})",
            "population": recovery_block(study, "population", "rich"),
            "population-sparse": recovery_block(study, "population", "sparse"),
            "curve": recovery_block(study, "curve", "rich"),
            "curve-sparse": recovery_block(study, "curve", "sparse"),
            "variances": variances_block(study), "scores": score_block(study), "failures": failures_block(study)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    parser.add_argument("--check", action="store_true", help="fail when the page is out of date, writing nothing")
    args = parser.parse_args()
    layer = Path(args.root) / LAYER
    law = json.loads((layer / "reports" / "law.json").read_text())
    study = json.loads(evidence_tier.report_path(layer / "reports", STEM, args.mode).read_text())
    rendered = blocks(law, study, json.loads((layer / "protocol.json").read_text()), args.mode)
    if args.check:
        evidence_tier.check_readme_blocks(layer, args.mode, rendered, TITLE, RECIPE,
                                          f"render_geometric_residuals.py --mode {args.mode}")
    else:
        evidence_tier.splice_readme_blocks(layer, args.mode, rendered, TITLE, RECIPE)


if __name__ == "__main__":
    main()
