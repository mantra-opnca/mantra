"""Renders the tables of `validation/causal_er/followups/README.md` (issue #338) from
`followups/reports/summary[_smoke].json` and, when present, `lmtp_comparison.json`.

    uv run python3 validation/scripts/render_causal_er_followups.py . --mode smoke|full [--check]
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_provenance  # noqa: E402
import evidence_tier  # noqa: E402

TITLE = "Causal exposure-response follow-ups: dynamic regimes, competing events, censoring, doubly robust estimators and the joint route (issue #338)"
FULL_RECIPE = "causal-er-followups"


def f(x, digits=2, sign=False):
    if x is None:
        return "—"
    return f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"


def cell(s):
    """`bias (rmse)` of a `stats` record, or a dash."""
    if s is None or s.get("n", 0) == 0:
        return "—"
    return f"{f(s['bias'], sign=True)} ({f(s['rmse'])})"


def dynamic_table(arm):
    lines = ["| regime | rule fired (mean fraction) | MANTRA bias (RMSE) | oracle, rule after draw | mutant, rule before draw | MANTRA − oracle |",
             "|---|---:|---:|---:|---:|---:|"]
    for regime, row in arm.items():
        lines.append(f"| `{regime}` | {f(row['fired_mean'])} | {cell(row['mantra'])} | {cell(row.get('oracle'))} | "
                     f"{cell(row.get('mutant_rule_before_draw'))} | {cell(row.get('mantra_minus_oracle'))} |")
    return "\n".join(lines)


def competing_table(arm):
    lines = ["| level | total effect | competing incidence | controlled direct effect | blind hazard, read as the total effect | blind hazard, read as the CDE | oracle total effect | MANTRA − oracle |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for level, row in arm.items():
        lines.append(f"| {float(level):g} | {cell(row['total_effect'])} | {cell(row['competing'])} | {cell(row['cde'])} | "
                     f"{cell(row['blind_as_total'])} | {cell(row['blind_as_cde'])} | {cell(row['oracle_total'])} | {cell(row['mantra_minus_oracle'])} |")
    return "\n".join(lines)


def censoring_table(arm):
    out = []
    for mechanism, label in (("mar", "dropout on the biomarker (missing at random)"), ("mnar", "dropout on the next interval's event (not at random)")):
        rows = arm.get(mechanism)
        if rows is None:
            continue
        lines = [f"**{label}**, {f(rows['dropped_mean'], 1)} subjects dropped per trial:", "",
                 "| level | weighted (shift 0) | unweighted | oracle weighted | oracle unweighted | MANTRA − oracle | range brackets truth |",
                 "|---:|---:|---:|---:|---:|---:|---:|"]
        for level in ("1.0", "2.0"):
            r = rows[level]
            lines.append(f"| {float(level):g} | {cell(r['weighted'])} | {cell(r['unweighted'])} | {cell(r['oracle_weighted'])} | "
                         f"{cell(r['oracle_unweighted'])} | {cell(r['mantra_minus_oracle'])} | {f(r['range_brackets_truth'])} |")
        shifts = list(rows["2.0"]["tipping"])
        lines += ["", "Tipping point at e = 2 (bias at each declared log-odds shift of dropout for a subject whose next interval holds the event):", "",
                  "| shift | " + " | ".join(f"{float(s):+g}" for s in shifts) + " |", "|---|" + "---:|" * len(shifts),
                  "| bias (pp) | " + " | ".join(f(rows["2.0"]["tipping"][s]["bias"], sign=True) for s in shifts) + " |"]
        out.append("\n".join(lines))
    return "\n\n".join(out)


def doubly_robust_table(arm):
    methods = arm["mantra"]
    arms = ["1.0", "1.5", "up", "down"]
    lines = ["| estimator | " + " | ".join(f"bin e={a}" if a[0].isdigit() else f"shift {a}" for a in arms) + " | mean IC SE / empirical SD |",
             "|---|" + "---:|" * (len(arms) + 1)]
    for method, rows in methods.items():
        ratios = [rows[a]["mean_ic_se"] / rows[a]["empirical_sd"] for a in arms
                  if rows[a].get("mean_ic_se") and rows[a].get("empirical_sd")]
        lines.append(f"| `{method}` | " + " | ".join(cell(rows[a]) for a in arms) + f" | {f(sum(ratios) / len(ratios)) if ratios else '—'} |")
    lines += ["", "The independent sequential regressions on the same rows (bias (RMSE), pp):", "",
              "| estimator | outcome regression | " + " | ".join(f"bin e={a}" if a[0].isdigit() else f"shift {a}" for a in arms) + " |",
              "|---|---|" + "---:|" * len(arms)]
    for key, rows in arm["oracle"].items():
        estimator, q = key.split("_")
        lines.append(f"| oracle {estimator.upper() if estimator != 'plugin' else 'plug-in'} | {q} | " + " | ".join(cell(rows.get(a)) for a in arms) + " |")
    lines += ["", "MANTRA − oracle on the same estimator (pp): " + "; ".join(
        f"{m} {a}: {f(s['bias'], sign=True)}" for m, rows in arm["mantra_minus_oracle"].items() for a, s in rows.items() if s.get("n"))]
    if arm.get("bin_misses"):
        lines += ["", "Fraction of reference subject-intervals the binned regime could not reach by rejection (a positivity gap of the bin): "
                  + ", ".join(f"{k}: {v:.3f}" for k, v in arm["bin_misses"].items())]
    return "\n".join(lines)


def joint_table(arm):
    weak, rich = arm["weak"], arm["rich"]
    lines = [f"Weak PK design (one concentration per subject), {weak['replicates']} trials, {weak['joint_fit_converged']} joint fits converged, "
             f"{f(weak['events_mean'], 1)} events per trial, {f(weak['joint_seconds_mean'], 0)} s per joint route:", "",
             "| level | joint route | two-step plug-in | oracle joint (same fit) | typical-subject mutant | MANTRA − oracle | mean MC SE (pp) |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for level in ("1.0", "2.0"):
        r = weak[level]
        lines.append(f"| {float(level):g} | {cell(r['joint'])} | {cell(r['two_step'])} | {cell(r['oracle_joint'])} | "
                     f"{cell(r['mutant_typical_subject'])} | {cell(r['mantra_minus_oracle'])} | {f(r['mean_mc_se'])} |")
    lines += ["", f"Rich PK design (three concentrations per interval), {rich['replicates']} trials: the discrete-time estimate as the grid "
              "refines. Bias against the truth, then the discrete estimate's distance from the joint route's estimate on the same trial.", "",
              "| level | joint route | discrete, width 1 | width 1/2 | width 1/4 | discrete − joint, width 1 | width 1/2 | width 1/4 |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for level in ("1.0", "2.0"):
        r = rich[level]
        lines.append(f"| {float(level):g} | {cell(r['joint'])} | {cell(r['two_step_w1'])} | {cell(r['two_step_w0.5'])} | {cell(r['two_step_w0.25'])} | "
                     f"{cell(r['two_step_w1_minus_joint'])} | {cell(r['two_step_w0.5_minus_joint'])} | {cell(r['two_step_w0.25_minus_joint'])} |")
    return "\n".join(lines)


def denominators_table(summary):
    lines = ["| arm | replicates | with a failed stage | oracle failures |", "|---|---:|---:|---:|"]
    for name, d in summary["denominators"].items():
        lines.append(f"| {name} | {d['requested']} | {d['with_failed_stage']} | {d['oracle_failed']} |")
    failures = [(name, fl) for name, d in summary["denominators"].items() for fl in d["failures"]]
    if failures:
        lines += ["", "Failed stages, by arm:", ""] + [f"* {name}: `{json.dumps(fl)[:300]}`" for name, fl in failures[:20]]
    return "\n".join(lines)


def coverage_block(layer):
    reports = {arm: layer / f"reports/coverage_{arm}.json" for arm in ("pilot", "standard")}
    present = {arm: json.loads(p.read_text()) for arm, p in reports.items() if p.exists()}
    if not present:
        return "_Not yet run: `just causal-er-followups-coverage-pilot` (on demand)._"
    out = []
    for arm, report in present.items():
        band = 100 * report["binomial_band"]
        lines = [f"**{arm}**: {report['configuration']['trials']} trials of {SUBJECTS_PER_TRIAL} subjects, "
                 f"{report['configuration']['bootstrap']} bootstrap replicates; the binomial band is ±{band:.1f} points; "
                 f"run at {evidence_provenance.describe(report)}; {f(report['seconds'], 0)} s.", "",
                 "| estimator | interval | estimand | coverage (trial truth) | coverage (population truth) | mean width | verdict |",
                 "|---|---|---|---:|---:|---:|---|"]
        for name, s in report["summary"].items():
            for method in ("influence_curve", "bootstrap"):
                for q, v in s[method].items():
                    if q == "verdict":
                        continue
                    lines.append(f"| `{name}` | {method} | {q} | {f(v['coverage'], 3)} | {f(v['population_coverage'], 3)} | "
                                 f"{f(v['mean_width'], 3)} | {s[method]['verdict']} |")
        out.append("\n".join(lines))
    return "\n\n".join(out)


SUBJECTS_PER_TRIAL = 500


def lmtp_block(report):
    if report is None:
        return "_Not yet run: `just causal-er-lmtp` (on demand; R with lmtp, SuperLearner, origami and nnls)._"
    v = report["versions"]
    lines = [f"lmtp {v['lmtp']}, SuperLearner {v['SuperLearner']}, {v['R']}; {report['succeeded']} of {report['trials']} trials.", "",
             "| shift | estimator | bias (pp) | RMSE (pp) |", "|---|---|---:|---:|"]
    for key, s in report["summary"].items():
        if "minus" in key:
            continue
        shift, method = key.split("/")
        lines.append(f"| {shift} | `{method}` | {f(s['bias_pp'], sign=True)} | {f(s['rmse_pp'])} |")
    lines += ["", "MANTRA TMLE − lmtp TMLE: " + "; ".join(
        f"{k.split('/')[0]}: mean {f(s['mean_pp'], sign=True)} pp, SD {f(s['sd_pp'])}, max abs {f(s['max_abs_pp'])}"
        for k, s in report["summary"].items() if "minus" in k)]
    return "\n".join(lines)


def figures(mode):
    names = [("discrete_arms", "Bias by arm: dynamic regimes, competing events, censoring"),
             ("doubly_robust", "The doubly robust estimators against the plug-in"),
             ("joint", "The joint route, the two-step plug-in and the grid refinement")]
    return "\n\n".join(f"![{alt}](assets/{evidence_tier.asset_name(stem, 'png', mode)})" for stem, alt in names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation/causal_er/followups"
    summary = json.loads(evidence_tier.report_path(layer / "reports", "summary", args.mode).read_text())
    arms = summary["arms"]
    tier = summary["tier"]
    blocks = {
        "setup": f"{tier['replicates']} trials of {tier['subjects']} subjects per discrete arm ({tier['doubly_robust_subjects']} for the doubly "
                 f"robust arm), {tier['draws']} draws per subject, a reference population of {tier['reference']}; "
                 f"{tier['joint_replicates']} trials of {tier['joint_subjects']} subjects per joint design. "
                 f"Run at {evidence_provenance.describe(summary)}; {f(summary.get('seconds'), 0)} s.",
        "dynamic": dynamic_table(arms["dynamic"]) if "dynamic" in arms else "_not run_",
        "competing": competing_table(arms["competing"]) if "competing" in arms else "_not run_",
        "censoring": censoring_table(arms["censoring"]) if "censoring" in arms else "_not run_",
        "doubly_robust": doubly_robust_table(arms["doubly_robust"]) if "doubly_robust" in arms else "_not run_",
        "joint": joint_table(arms["joint"]) if "joint" in arms else "_not run_",
        "denominators": denominators_table(summary),
        "figures": figures(args.mode),
    }
    if args.mode == "full":
        lmtp = layer / "reports/lmtp_comparison.json"
        blocks["lmtp"] = lmtp_block(json.loads(lmtp.read_text()) if lmtp.exists() else None)
        blocks["coverage"] = coverage_block(layer)
    if args.check:
        evidence_tier.check_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE, "render_causal_er_followups.py")
    else:
        print(evidence_tier.splice_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE))


if __name__ == "__main__":
    main()
