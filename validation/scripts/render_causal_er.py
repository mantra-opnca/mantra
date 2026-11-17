"""Renders the causal exposure-response study's README blocks (issue #281) from its reports.

    uv run python3 validation/scripts/render_causal_er.py . --mode smoke|full [--check]
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_tier  # noqa: E402

TITLE = "Causal exposure-response curves by the parametric g-formula (issue #281)"
FULL_RECIPE = "causal-er"
SCENARIO = {"dose": "Dose-mediated confounding", "pk": "PK-mediated confounding"}
QUANTITIES = ("ATE", "R(e=1)", "R(e=2)")


def f(x, digits=2):
    return "—" if x is None else f"{x:.{digits}f}"


def accuracy_table(summary, scenario):
    rows = summary["accuracy"][scenario]
    truth = summary["truth"][scenario]
    paper = summary["paper"][scenario]
    header = (
        "| method | ATE est. | ATE bias | ATE RMSE | R(e=1) est. | R(e=1) bias | R(e=1) RMSE "
        "| R(e=2) est. | R(e=2) bias | R(e=2) RMSE | failed |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header, "| ground truth (sampled trials) | " + " | ".join(
        f"{f(truth[q])} | — | —" for q in QUANTITIES) + " | — |"]
    for row in rows:
        cells = " | ".join(f"{f(row[q]['estimate'])} | {f(row[q]['bias'])} | {f(row[q]['rmse'])}" for q in QUANTITIES)
        lines.append(f"| {row['method']} | {cells} | {row['failed']}/{row['replicates']} |")
    lines.append("| *paper ground truth* | " + " | ".join(f"*{f(paper['truth'][q])}* | — | —" for q in QUANTITIES) + " | — |")
    lines.append("| *paper G-formula* | " + " | ".join(
        f"*{f(paper['G-formula'][q][0])}* | *{f(paper['G-formula'][q][2])}* | *{f(paper['G-formula'][q][1])}*"
        for q in QUANTITIES) + " | — |")
    return f"**{SCENARIO[scenario]}** (percentage points)\n\n" + "\n".join(lines)


def agreement_table(summary):
    lines = ["| scenario | level | replicates | mean MANTRA − oracle (pp) | max abs (pp) | RMS z |",
             "|---|---:|---:|---:|---:|---:|"]
    for scenario, levels in summary["agreement"].items():
        for level, a in levels.items():
            lines.append(f"| {SCENARIO[scenario]} | {float(level):g} | {a['replicates']} | "
                         f"{f(a['mean_difference_pp'], 3)} | {f(a['max_abs_difference_pp'])} | {f(a['rms_z'])} |")
    return "\n".join(lines)


def denominators_table(summary):
    lines = ["| set | requested | succeeded | failed (stage) | imputed exposure RMS error |",
             "|---|---:|---:|---|---:|"]
    for scenario, d in summary["denominators"].items():
        failed = ", ".join(f"{x['stage']}" for x in d["failed"]) or "none"
        lines.append(f"| {SCENARIO[scenario]} | {d['requested']} | {d['succeeded']} | {failed} | "
                     f"{100 * d['exposure_rms_error']:.2f}% |")
    ex = summary["extras"]
    for name, label in (("sparse_pk", "sparse PK"), ("missing_and_censored", "missing biomarker + censoring")):
        e = ex[name]
        lines.append(f"| {label} | {e['replicates']} | {e['succeeded']} | none | {100 * e['exposure_rms_error']:.2f}% |")
    fr = ex["failed_replicate"]
    stages = ", ".join(x["stage"] for x in fr["failures"]) or "none"
    lines.append(f"| forced failure (no events) | {fr['replicates']} | {fr['replicates'] - len(fr['failures'])} | {stages} | — |")
    return "\n".join(lines)


def extras_table(summary):
    ex = summary["extras"]
    lines = ["| fixture | method | R(e=1) bias | R(e=2) bias | ATE bias | ATE RMSE |",
             "|---|---|---:|---:|---:|---:|"]
    for name, label in (("no_confounding", "no time-varying confounding"), ("sparse_pk", "sparse PK"),
                        ("missing_and_censored", "missing biomarker + censoring")):
        for row in ex[name]["accuracy"]:
            if row["method"] not in ("MANTRA g-formula", "Adj. TV Survival", "TV Survival"):
                continue
            lines.append(f"| {label} | {row['method']} | {f(row['R(e=1)']['bias'])} | {f(row['R(e=2)']['bias'])} | "
                         f"{f(row['ATE']['bias'])} | {f(row['ATE']['rmse'])} |")
    ladder = ["| gamma_B | " + " | ".join(f"supported e={float(k):g}" for k in ex["positivity_ladder"][0]["supported_fraction"]) + " | bias e=1 | bias e=2 |",
              "|---:|" + "---:|" * (len(ex["positivity_ladder"][0]["supported_fraction"]) + 2)]
    for step in ex["positivity_ladder"]:
        ladder.append(f"| {step['gamma_b']:g} | " + " | ".join(f"{v:.2f}" for v in step["supported_fraction"].values())
                      + f" | {f(step['bias_pp']['1.0'])} | {f(step['bias_pp']['2.0'])} |")
    return "\n".join(lines) + "\n\nPositivity stress (fraction of intervals with support; MANTRA bias in pp):\n\n" + "\n".join(ladder)


def grid_table(summary):
    lines = ["| scenario | " + " | ".join(f"e={float(k):g}" for k in next(iter(summary["denominators"].values()))["grid_shift_pp"]) + " |",
             "|---|" + "---:|" * 5]
    for scenario, d in summary["denominators"].items():
        lines.append(f"| {SCENARIO[scenario]} | " + " | ".join(f"{v:+.2f}" for v in d["grid_shift_pp"].values()) + " |")
    return "\n".join(lines)


def figures(mode):
    names = [("characteristics_dose", "The dose-mediated natural course"),
             ("characteristics_pk", "The PK-mediated natural course"),
             ("er_curves_dose", "Curves by method, dose-mediated"),
             ("er_curves_pk", "Curves by method, PK-mediated"),
             ("cumulative_risk", "Cumulative risk by interval"),
             ("accuracy", "Bias and RMSE"),
             ("agreement", "Agreement with the independent g-formula and the frozen-mediator mutant"),
             ("positivity", "Exposure support by biomarker tertile"),
             ("extras", "Positivity stress and exposure imputation"),
             ("grid_sensitivity", "Discretization sensitivity")]
    return "\n\n".join(f"![{alt}](assets/{evidence_tier.asset_name(stem, 'png', mode)})" for stem, alt in names)


def optional(layer, name):
    path = layer / "reports" / f"{name}.json"
    return json.loads(path.read_text()) if path.is_file() else None


def median(m):
    return "—" if m["median_iterations"] is None else f"{m['median_iterations']:g}"


def gates_block(report, mode):
    if report is None:
        return "_Not yet run: `just causal-er-gates` (on demand)._"
    g1, g2, g3 = report["gate1"], report["gate2"], report["gate3"]
    lines = ["**Gate 1: nuisance-fit metric.** " + g1["rule"] + ".", "",
             "| fixture | metric | analyses failed | median iterations |", "|---|---|---:|---:|"]
    for name, fixture in g1["fixtures"].items():
        for metric in ("expected_information", "observed_hessian", "euclidean"):
            m = fixture[metric]
            lines.append(f"| {name.replace('_', ' ')} | {metric.replace('_', ' ')} | {m['failed']}/{m['fits']} | "
                         f"{median(m)} |")
    lines += ["", f"Verdict: the expected information {'stays' if g1['default_kept'] else 'does **not** stay'} the default.", "",
              "**Gate 2: intervention pullback metric.** " + g2["operator"] + ". " + g2["rule"] + ".", "",
              "| fixture | points | Euclidean error | arc-length error | reduction |", "|---|---:|---:|---:|---:|"]
    for name, fixture in g2["fixtures"].items():
        for a in fixture.get("allocations", []):
            lines.append(f"| {name.replace('_', ' ')} | {a['points']} | {a['euclidean_error']:.2e} | {a['arc_length_error']:.2e} | {100 * a['reduction']:+.1f}% |")
    lines += ["", f"Verdict: {'promoted' if g2['promoted'] else 'not promoted (a negative result): Euclidean spacing stays'}.", "",
              "**Gate 3: overlap operator.** " + g3["operator"] + ". " + g3["rule"] + ".", "",
              "| diagnostic | level-rungs with mean absolute error > 5 pp flagged | other level-rungs flagged |", "|---|---:|---:|",
              f"| ordinary support verdicts | {g3['ordinary']['biased_flagged']}/{g3['biased_cells']} | {g3['ordinary']['false_flags']}/{g3['cells'] - g3['biased_cells']} |",
              f"| support operator | {g3['geometric']['biased_flagged']}/{g3['biased_cells']} | {g3['geometric']['false_flags']}/{g3['cells'] - g3['biased_cells']} |",
              "", f"Verdict: {'promoted' if g3['promoted'] else 'not promoted (a negative result): the ordinary support count stays'}.", "",
              f"![Gates](assets/{evidence_tier.asset_name('gates', 'png', mode)})"]
    return "\n".join(lines)


def coverage_block(reports, mode):
    arms = [a for a in ("pilot", "standard", "extended") if reports.get(a)]
    if not arms:
        return "_Not yet run: `just causal-er-coverage-pilot`, `-standard`, `-extended` (on demand)._"
    lines = ["Each coverage is against the trial's own truth / the population ACERC.", "",
             "| arm | trials | B | fixture | method | psi(1) | psi(2) | RD | mean RD width (pp) | empirical SD of RD (pp) | succeeded | s per trial |",
             "|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in arms:
        r = reports[arm]
        for name, fixture in r["fixtures"].items():
            sd = fixture["summary"].get("empirical_sd_rd")
            for method in ("refit", "fixed_imputation", "delta"):
                m = fixture["summary"][method]

                def cov(q):
                    c, p = m[q]["coverage"], m[q]["population_coverage"]
                    return "—" if c is None else f"{c:.2f} / {p:.2f}"

                width = "—" if m["rd"]["mean_width"] is None else f"{100 * m['rd']['mean_width']:.1f}"
                secs = "—" if m.get("mean_seconds") is None else f"{m['mean_seconds']:.1f}"
                lines.append(f"| {arm} | {r['configuration']['trials']} | {r['configuration']['bootstrap']} | {name.replace('_', ' ')} | "
                             f"{method.replace('_', ' ')} | {cov('1.0')} | {cov('2.0')} | {cov('rd')} | {width} | "
                             f"{'—' if sd is None else f'{100 * sd:.1f}'} | {m['succeeded']}/{m['trials']} | {secs} |")
        verdicts = [("verdict", "pre-declared band")]
        if "verdict_tolerant" in r:
            verdicts.append(("verdict_tolerant", f"band + {round(100 * r['tolerance']['points'])} points"))
        for key, rule in verdicts:
            for target, label in (("coverage", "trial truth"), ("population_coverage", "population ACERC")):
                v = r[key][target]
                lines.append(f"| {arm} verdict ({label}, {rule}) | | | | " + "; ".join(f"{k.replace('_', ' ')}: {x.replace('_', ' ')}" for k, x in v.items()) + " | | | | | | | |")
    lines += ["", f"![Coverage](assets/{evidence_tier.asset_name('coverage', 'png', mode)})"]
    return "\n".join(lines)


def gformula_block(report, mode):
    if report is None:
        return "_Not yet run: `just causal-er-gformula` (on demand; R with gfoRmula, nlme and data.table)._"
    lines = [f"gfoRmula {report['versions']['gfoRmula']}, nlme {report['versions']['nlme']}, {report['versions']['R']}.", "",
             "| scenario | level | trials | mean MANTRA − gfoRmula (pp) | SD (pp) | max abs (pp) | MANTRA bias (pp) | gfoRmula bias (pp) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for scenario, data in report["scenarios"].items():
        for level, s in data["summary"].items():
            lines.append(f"| {scenario} | {float(level):g} | {data['succeeded']} | {s['mean_difference_pp']:+.2f} | {s['sd_difference_pp']:.2f} | "
                         f"{s['max_abs_difference_pp']:.2f} | {s['mantra_bias_pp']:+.2f} | {s['gformula_bias_pp']:+.2f} |")
    lines += ["", f"![gfoRmula](assets/{evidence_tier.asset_name('gformula', 'png', mode)})"]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation/causal_er"
    summary = json.loads(evidence_tier.report_path(layer / "reports", "summary", args.mode).read_text())
    blocks = {
        "accuracy": accuracy_table(summary, "dose") + "\n\n" + accuracy_table(summary, "pk"),
        "agreement": agreement_table(summary),
        "extras": extras_table(summary),
        "grid": grid_table(summary),
        "denominators": denominators_table(summary),
        "figures": figures(args.mode),
    }
    if args.mode == "full":
        blocks["gates"] = gates_block(optional(layer, "gates"), args.mode)
        blocks["coverage"] = coverage_block({a: optional(layer, f"coverage_{a}") for a in ("pilot", "standard", "extended")}, args.mode)
        blocks["gformula"] = gformula_block(optional(layer, "gformula_comparison"), args.mode)
    if args.check:
        evidence_tier.check_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE, "render_causal_er.py")
    else:
        print(evidence_tier.splice_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE))


if __name__ == "__main__":
    main()
