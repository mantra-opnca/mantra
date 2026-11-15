#!/usr/bin/env python3
"""Render the longitudinal FREM evidence pages (issue #212, Stage 2) from their reports, failing
when a statement of the page no longer holds.

    python3 validation/scripts/render_frem_longitudinal.py [ROOT] --page exactness [--check]
    python3 validation/scripts/render_frem_longitudinal.py [ROOT] --page recovery --mode smoke|full [--check]

The exactness page (`validation/frem/longitudinal/exactness/README.md`, every commit) states: every
oracle subject's term within `1e-10`, its mode within `1e-8` and its posterior covariance within
`1e-9`; both prediction modes' means within `1e-8` of the oracle's posterior predictive and their
variances within the 10% Monte Carlo tolerance; the prospective report unchanged by moving every
later value and the retrospective one changed; each weight package's weight within `1e-6` and
its concentration within `1e-5` of the independent integration, the smoothed package against the
simulator's smoothed switch and the exact one against its exact switch; the closure's gradient and Hessian
within `1e-4` of central differences; the flat trajectory's pathways a null and refused, the
sloped one's separable; the one-time and two-time measurement designs not identified, the repeated
and three-time ones identified; and every refusal named.

The recovery page (`validation/frem/longitudinal/README.md`, full; `README.smoke.md`, smoke)
renders each arm's recovery, its uncertainty against the empirical spread, the runtime, and in the
full tier the joint arm's verdicts against the tolerances declared before the run, with how many
hold.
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

TITLE = "Longitudinal FREM: the weight/paracetamol example (issue #212, Stage 2)"
FULL_RECIPE = "frem-longitudinal-recovery"
ARM_LABELS = {"joint": "joint (FREM)", "joint_exact": "joint, exact switch",
              "baseline": "baseline only", "interpolation": "interpolation",
              "plug_in": "plug-in (ipp)"}


def table(headers, rows, left=1):
    return aligned_table(headers, ["---"] * left + ["---:"] * (len(headers) - left), rows)


def fail(message):
    raise SystemExit(f"frem longitudinal: {message}")


def g(value, spec=".3g"):
    return "" if value is None else format(value, spec)


def need(condition, message):
    if not condition:
        fail(message)


def exactness_blocks(r):
    blocks = {}
    oracle = r["oracle"]["subjects"]
    for s in oracle:
        need(s["objective_error"] <= 1e-10, f"{s['subject']}'s term is {s['objective_error']:g} from the oracle")
        need(s["mode_error"] <= 1e-8, f"{s['subject']}'s mode is {s['mode_error']:g} from the oracle")
        need(s["covariance_relative_error"] <= 1e-9, f"{s['subject']}'s posterior covariance is off")
    blocks["oracle"] = table(
        ["subject", "measurements (observed, missing)", "responses", "MANTRA term", "oracle",
         "term error", "mode error", "covariance error"],
        [[s["subject"], f"{s['measurements_observed']}, {s['measurements_missing']}",
          str(s["responses_observed"]), g(s["objective_term"], ".10g"),
          g(s["oracle_negative_loglik"], ".10g"), g(s["objective_error"], ".2g"),
          g(s["mode_error"], ".2g"), g(s["covariance_relative_error"], ".2g")] for s in oracle])
    p = r["prediction"]
    for m in p["modes"]:
        need(m["largest_mean_error"] <= 1e-8, f"{m['mode']} prediction mean is off")
        need(m["largest_relative_variance_error"] <= m["variance_tolerance"],
             f"{m['mode']} prediction variance is off by {m['largest_relative_variance_error']:g}")
    need(p["prospective_unchanged_by_later_values"], "the prospective report moved with later values")
    need(p["retrospective_changed_by_later_values"], "the retrospective report ignored later values")
    blocks["prediction"] = table(
        ["mode", "cutoff", "requested points", "largest mean error",
         "largest variance error (4000 draws)"],
        [[m["mode"], g(m["cutoff"]), str(m["requested_points"]), g(m["largest_mean_error"], ".2g"),
          f"{100 * m['largest_relative_variance_error']:.1f}%"] for m in p["modes"]]) + (
        "\n\nMoving every measurement and response after the cutoff by 30% leaves the prospective "
        "report bit-identical: "
        f"**{'yes' if p['prospective_unchanged_by_later_values'] else 'no'}**. The same change moves "
        f"the retrospective report: **{'yes' if p['retrospective_changed_by_later_values'] else 'no'}**.")
    i = r["integration"]
    x = i["exact_switch"]
    for label, w, c in [("smoothed", i["largest_weight_relative_error"],
                         i["largest_concentration_relative_error"]),
                        ("exact-switch", x["largest_weight_relative_error"],
                         x["largest_concentration_relative_error"])]:
        need(w <= 1e-6, f"the {label} package's weight is off the independent integration")
        need(c <= 1e-5, f"the {label} package's concentration is off the independent integration")
    d = r["derivatives"]
    need(d["largest_gradient_relative_error"] <= 1e-4, "the closure's gradient is off")
    need(d["largest_adjoint_closure_gradient_difference"] <= 1e-4,
         "the adjoint gradient is off the closure's")
    need(d["hessian_differences"] == "implicit_adjoint_gradient",
         "the page states the Hessian is differenced from the adjoint gradient")
    need(d["largest_hessian_error_over_scale"] <= 1e-4, "the closure's Hessian is off")
    blocks["integration"] = table(
        ["check", "subjects", "records or coordinates", "largest error"],
        [["weight, smoothed switch, against scipy DOP853 (relative)", str(i["subjects"]),
          str(i["records"]), g(i["largest_weight_relative_error"], ".2g")],
         ["concentration, smoothed switch, against scipy DOP853 (relative)", str(i["subjects"]),
          str(i["records"]), g(i["largest_concentration_relative_error"], ".2g")],
         ["weight, exact switch, against scipy DOP853 (relative)", str(i["subjects"]),
          str(i["records"]), g(x["largest_weight_relative_error"], ".2g")],
         ["concentration, exact switch, against scipy DOP853 (relative)", str(i["subjects"]),
          str(i["records"]), g(x["largest_concentration_relative_error"], ".2g")],
         ["closure gradient against central differences (relative)", str(d["subjects"]),
          str(len(d["coordinates"])), g(d["largest_gradient_relative_error"], ".2g")],
         ["implicit adjoint gradient against the closure's (relative)", str(d["subjects"]),
          str(len(d["coordinates"])), g(d["largest_adjoint_closure_gradient_difference"], ".2g")],
         ["closure Hessian against differences of the adjoint gradient (over its largest entry)",
          str(d["subjects"]), str(len(d["coordinates"])), g(d["largest_hessian_error_over_scale"], ".2g")]])
    sim = r["simulator"]
    need(sim["smoothing"]["relative"] <= 1e-3,
         "the page states the declared smoothing moves a weight by under 0.1%")
    need(sim["koutbase"]["relative"] <= 0.02,
         "the page states the two koutbase readings put a weight within 2%")
    dip = sim["dip_and_regain"]
    need(dip["printed"]["every_subject"] and dip["scaled"]["every_subject"],
         "the page states every subject's weight dips and regains under both readings")
    need(0.05 <= dip["printed"]["largest_loss"] <= 0.10,
         "the page states the weight loses up to between 5% and 10% of its birth value")
    blocks["simulator"] = table(
        ["the simulator's weight, at the truth", "largest difference (kg)",
         "largest difference (relative)"],
        [[f"declared smoothing of the switch ({sim['smoothing_width_h']:g} h) against the exact "
          "switch", g(sim["smoothing"]["kg"], ".2g"), g(sim["smoothing"]["relative"], ".2g")],
         [f"`koutbase` {sim['koutbase_readings']['scaled']:g} against "
          f"{sim['koutbase_readings']['printed']:g} 1/h", g(sim["koutbase"]["kg"], ".2g"),
          g(sim["koutbase"]["relative"], ".2g")]]) + (
        f"\n\nUnder either reading every subject's weight dips and regains, as in the paper: its "
        f"lightest weight is neither its first nor its last, the largest loss from birth is "
        f"{100 * dip['printed']['largest_loss']:.1f}%, and the last weight is "
        f"{100 * dip['printed']['last_over_birth'][0]:.0f}% to "
        f"{100 * dip['printed']['last_over_birth'][1]:.0f}% of the birth weight "
        f"({100 * dip['scaled']['last_over_birth'][0]:.0f}% to "
        f"{100 * dip['scaled']['last_over_birth'][1]:.0f}% under the scaled reading).")
    o = r["overlap"]["trajectories"]
    need(o[0]["outcome"] == "null" and o[0]["refusal"], "the flat trajectory is not refused")
    need(o[1]["outcome"] == "separable" and not o[1]["refusal"], "the sloped trajectory is refused")
    blocks["overlap"] = table(
        ["trajectory", "tested", "smallest relative eigenvalue", "outcome"],
        [[t["trajectory"], ", ".join(t["structural_coordinates"] + t["association_coordinates"]),
          g(t["relative_eigenvalue"], ".2g"), t["outcome"]] for t in o], left=2) + \
        f"\n\nThe flat trajectory's fit is refused:\n\n> {o[0]['refusal']}"
    designs = r["identification"]["designs"]
    expected = [False, False, True, True]
    need([x["identified"] for x in designs] == expected, "a design's identification changed")
    rows = []
    for x in designs:
        nulls = "; ".join(
            " ".join(f"{c['component']:+.2f} {c['coordinate']}" for c in n["carried_by"])
            for n in x["null_directions"]) or "none"
        rows.append([x["design"], ", ".join(g(t) for t in x["times"]), g(x["relative_eigenvalue"], ".2g"),
                     str(len(x["null_directions"])), nulls])
    blocks["identification"] = table(
        ["design", "times", "smallest relative eigenvalue", "nulls", "null directions"], rows, left=2)
    refusals = r["refusals"]
    for x in refusals:
        need(x["refusal"], f"{x['case']} is not refused")
    blocks["refusals"] = table(["case", "stage", "refusal"],
                               [[x["case"], x["stage"], x["refusal"]] for x in refusals], left=3)
    return blocks


def findings(report):
    """The page's reading of the full run, each claim checked against the report."""
    rows = {(s["scenario"], r["arm"], r["estimand"]): r for s in report["scenarios"] for r in s["rows"]}
    exponents = ("BWCL", "BWV")
    fixed = ("CL0", "V0", "BWCL", "BWV")
    designs = ("rich", "sparse")

    def ratio(r):
        return r["mean_standard_error"] / r["empirical_sd"]

    verdicts = [r for (s, a, e), r in rows.items() if a == "joint"]
    held = sum(r["verdict"]["relative_bias_ok"] and r["verdict"]["coverage_ok"] for r in verdicts)
    need(held == len(verdicts), "the page states every joint-arm verdict holds")
    joint_bias = max(abs(rows[(s, "joint", e)]["relative_bias"]) for s in designs for e in fixed)
    need(joint_bias <= 0.04, "the page states the joint arm's PK fixed effects are within 4%")
    baseline = [rows[(s, "baseline", e)]["relative_bias"] for s in designs for e in exponents]
    need(all(b <= -0.10 for b in baseline), "the page states baseline weight understates both exponents by 10% or more")
    interp = rows[("rich", "interpolation", "BWCL")]
    need(interp["relative_bias"] <= -0.30 and interp["coverage"] <= 0.25,
         "the page states rich interpolation attenuates BWCL by 30% or more and covers it at most 0.25")
    plug_bias = max(abs(rows[("rich", "plug_in", e)]["relative_bias"]) for e in fixed)
    plug_ratio = [ratio(rows[("rich", "plug_in", e)]) for e in fixed]
    plug_cover = [rows[("rich", "plug_in", e)]["coverage"] for e in fixed]
    need(plug_bias <= 0.03 and all(0.85 <= x <= 1.15 for x in plug_ratio) and min(plug_cover) >= 0.88,
         "the page states the plug-in arm matches the joint arm on the rich design")
    sparse_plug = rows[("sparse", "plug_in", "BWCL")]
    sparse_joint = rows[("sparse", "joint", "BWCL")]
    need(abs(sparse_plug["relative_bias"]) <= 0.03 and ratio(sparse_plug) <= 0.70
         and sparse_plug["coverage"] < 0.85 and ratio(sparse_joint) >= 0.90
         and sparse_joint["coverage"] >= 0.85,
         "the page states the sparse plug-in understates the clearance exponent's uncertainty and the joint arm does not")
    exact_n = report["exact_switch_replicates"]
    exact = {s: rows[(s, "joint_exact", "CL0")]["unconverged"] for s in designs}
    exact_bias = max(abs(rows[("rich", "joint_exact", e)]["relative_bias"]) for e in fixed)
    need(exact["rich"] == exact_n and exact["sparse"] <= exact_n // 5 and exact_bias <= 0.05,
         "the page states no rich exact-switch fit converged, few sparse ones failed to, and the rich "
         "exact-switch PK fixed effects are within 5%")
    return "\n".join([
        f"- **Joint (FREM).** All {len(verdicts)} verdicts hold, and every PK fixed effect is within "
        f"{100 * joint_bias:.1f}% of its truth in both designs.",
        f"- **Baseline weight** understates both weight exponents in both designs (relative bias "
        f"{100 * min(baseline):+.0f}% to {100 * max(baseline):+.0f}%): the baseline is one weight "
        f"measured with error, and the weight keeps changing after it.",
        f"- **Interpolated weight** reads measurement error as weight. In the rich design it "
        f"attenuates the clearance exponent by {-100 * interp['relative_bias']:.0f}%, and its interval "
        f"covers the truth in {interp['coverage']:.2f} of replicates.",
        f"- **The frozen plug-in matches the joint model in the rich design.** Its PK fixed effects are "
        f"within {100 * plug_bias:.1f}%, its standard errors are {min(plug_ratio):.2f} to "
        f"{max(plug_ratio):.2f} of the estimates' spread, and its coverage is at least "
        f"{min(plug_cover):.2f}: with a weight every day, each subject's weight curve is well "
        f"determined from the weights alone and freezing it costs little.",
        f"- **In the sparse design, the paper's, the plug-in's intervals are too narrow.** Its "
        f"clearance exponent is unbiased ({100 * sparse_plug['relative_bias']:+.1f}%), but its "
        f"standard error is {ratio(sparse_plug):.2f} of the estimates' spread and its interval covers "
        f"the truth in {sparse_plug['coverage']:.2f} of replicates, against the joint model's "
        f"{ratio(sparse_joint):.2f} and {sparse_joint['coverage']:.2f}. With two weights per subject, "
        f"the weight curve after the first dose is uncertain, and freezing it drops that uncertainty "
        f"from the PK estimates.",
        f"- **The exact switch does not converge where a weight sits on it.** None of the "
        f"{exact_n} rich-design fits of the package without the smoothing converged, and "
        f"{exact['sparse']} of {exact_n} sparse ones did not. The rich design weighs every subject "
        f"at 48 h, the population lag: a subject whose lag the data barely inform has its switch "
        f"there, on the kink in the weight's prediction, and the trust region shrinks to nothing "
        f"before the gradient test is met. Its PK fixed effects stay within "
        f"{100 * exact_bias:.1f}% in the rich design. This is why the package declares the "
        f"smoothing.",
    ])


def recovery_blocks(report, mode):
    blocks = {}
    root = Path(report["_root"])
    tables = []
    for scenario in report["scenarios"]:
        rows = []
        for row in scenario["rows"]:
            rows.append([ARM_LABELS[row["arm"]], row["estimand"], g(row["truth"], ".4g"),
                         g(row.get("mean"), ".4g"), f"{100 * row['relative_bias']:+.1f}%" if "relative_bias" in row else "",
                         g(row.get("rmse"), ".3g"), g(row.get("coverage"), ".2f"),
                         f"{row['failed']} / {row['unconverged']}"])
        tables.append(f"**{scenario['scenario']}** ({report['replicates']} replicates of "
                      f"{report['subjects']} subjects)\n\n" + table(
                          ["arm", "estimand", "truth", "mean", "relative bias", "RMSE",
                           "95% coverage", "failed / unconverged"], rows, left=2))
    blocks["recovery"] = "\n\n".join(tables)
    for scenario in report["scenarios"]:
        if scenario["scenario"] != "sparse":
            continue
        means = {arm: {row["estimand"]: row.get("mean") for row in scenario["rows"] if row["arm"] == arm}
                 for arm in ("baseline", "interpolation")}
        need(means["baseline"].keys() == means["interpolation"].keys()
             and all(b is not None and abs(means["interpolation"][k] / b - 1) < 1e-5
                     for k, b in means["baseline"].items()),
             "the page states the sparse interpolation and baseline arms' mean estimates agree to 1e-5")
    tables = []
    for scenario in report["scenarios"]:
        rows = []
        for row in scenario["rows"]:
            if row["estimand"] not in ("CL0", "V0", "BWCL", "BWV"):
                continue
            se, sd = row.get("mean_standard_error"), row.get("empirical_sd")
            rows.append([ARM_LABELS[row["arm"]], row["estimand"], g(se, ".3g"), g(sd, ".3g"),
                         g(se / sd if se and sd else None, ".2f")])
        tables.append(f"**{scenario['scenario']}**\n\n" + table(
            ["arm", "estimand", "mean reported SE", "empirical SD", "ratio"], rows, left=2))
    blocks["uncertainty"] = "\n\n".join(tables)
    rows = [[scenario["scenario"], ARM_LABELS[row["arm"]], row["estimand"], g(row.get("coverage"), ".2f"),
             g(row.get("chart_coverage"), ".2f")]
            for scenario in report["scenarios"] for row in scenario["rows"] if "chart_coverage" in row]
    blocks["variance_coverage"] = table(
        ["scenario", "arm", "estimand", "natural scale (declared)", "chart"], rows, left=3)
    rows = []
    for scenario in report["scenarios"]:
        for arm, t in scenario["runtime"].items():
            rows.append([scenario["scenario"], ARM_LABELS[arm], g(t["median_seconds"], ".3g"),
                         g(t["median_peak_rss_mib"], ".0f")])
    blocks["runtime"] = table(["scenario", "arm", "median wall seconds", "median peak RSS (MiB)"], rows,
                              left=2)
    failures = [f"- {s['scenario']} replicate {f['replicate']}, {ARM_LABELS[f['arm']]}: {f['error']}"
                for s in report["scenarios"] for f in s["failures"]]
    blocks["failures"] = "\n".join(failures) if failures else "No fit failed."
    verdicts = [(s["scenario"], row) for s in report["scenarios"] for row in s["rows"] if "verdict" in row]
    held = sum(row["verdict"]["relative_bias_ok"] and row["verdict"]["coverage_ok"] for _, row in verdicts)
    rows = [[s, row["estimand"], f"{100 * row.get('relative_bias', float('nan')):+.1f}%",
             f"±{100 * row['verdict']['relative_bias_within']:.0f}%",
             g(row.get("coverage"), ".2f"),
             f"[{row['verdict']['coverage_within'][0]:.2f}, {row['verdict']['coverage_within'][1]:.2f}]",
             "holds" if row["verdict"]["relative_bias_ok"] and row["verdict"]["coverage_ok"] else "**misses**"]
            for s, row in verdicts]
    blocks["verdicts"] = (f"{held} of {len(verdicts)} joint-arm verdicts hold.\n\n" + table(
        ["scenario", "estimand", "relative bias", "tolerance", "coverage", "tolerance", "verdict"], rows,
        left=2)) if mode == "full" else "The smoke tier declares no verdicts."
    blocks["findings"] = findings(report) if mode == "full" else "The smoke tier states no findings."
    figures = []
    for stem, caption in [("recovery-bias", "Relative bias of the PK estimates by arm."),
                          ("recovery-uncertainty", "Mean reported standard error over the empirical "
                                                   "standard deviation: below one, the interval does "
                                                   "not carry the trajectory's uncertainty."),
                          ("prediction", "History-conditioned prediction of one subject: prospective "
                                         "from the records up to the first dose, and retrospective.")]:
        name = asset_name(stem, "svg", mode)
        if (root / "validation/frem/longitudinal/assets" / name).exists():
            figures.append(f"![{caption}](assets/{name})\n\n*{caption}*")
    blocks["figures"] = "\n\n".join(figures)
    return blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--page", required=True, choices=["exactness", "recovery"])
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    layer = root / "validation/frem/longitudinal"
    if args.page == "exactness":
        report = json.loads((layer / "exactness/reports/exactness.json").read_text())
        render_blocks(layer / "exactness/README.md", exactness_blocks(report), args.check,
                      "python3 validation/scripts/render_frem_longitudinal.py . --page exactness")
        return
    if args.mode is None:
        fail("--page recovery needs --mode")
    report = json.loads(report_path(layer / "reports", "recovery", args.mode).read_text())
    report["_root"] = str(root)
    blocks = recovery_blocks(report, args.mode)
    renderer = f"render_frem_longitudinal.py . --page recovery --mode {args.mode}"
    if args.check:
        check_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE, renderer)
    else:
        splice_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE)


main()
