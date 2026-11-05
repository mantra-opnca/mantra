#!/usr/bin/env python3
"""Render `validation/parameter_relations/README.md` (full) or `README.smoke.md` (smoke) and its
figure from the study's report (issue #98). `--check` writes nothing and fails when the page is out
of date with the report.

    python3 validation/scripts/render_parameter_relations.py [ROOT] --mode smoke|full [--check]

Every number the page states is computed here from the report, and so is every sentence that
reads one: a rerun cannot leave the page describing an older run.
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_tier  # noqa: E402
from readme_blocks import table  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("root", nargs="?", default=".")
evidence_tier.add_mode_argument(parser)
parser.add_argument("--check", action="store_true")
parser.add_argument("--no-figure", action="store_true")
args = parser.parse_args()

ROOT = Path(args.root).resolve()
LAYER = ROOT / "validation/parameter_relations"
REPORT = json.loads(evidence_tier.report_path(LAYER / "reports", "parameter_relations",
                                              args.mode).read_text())
CHI2_95 = 3.841458820694124      # chi^2(1) 0.95 quantile
MIXTURE_95 = 2.705543454095404   # 0.95 quantile of the 50:50 mixture of 0 and chi^2(1)
Z = 1.959963984540054

ARM_LABEL = {
    "untied": "untied (control)", "same": "`same`", "ge": "`ge` (square-chart gap)",
    "gt": "`gt` (log-chart gap)", "factor": "`factor`",
    "ratio_h": "`gt`, ratio, hours", "difference_h": "`gt`, difference, hours",
    "untied_h": "untied, hours", "ratio_min": "`gt`, ratio, minutes",
    "difference_min": "`gt`, difference, minutes", "untied_min": "untied, minutes",
}


def fmt(value, digits=4):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    return f"{value:.{digits}g}"


def share(numerator, denominator):
    return f"{numerator}/{denominator}" if denominator else "0/0"


def arm_summary(records, parameter, truth, scale=1.0):
    """Convergence, iterations, and for `parameter`: mean, relative bias, RMSE and Wald coverage
    (a failed or unconverged fit, or one without a standard deviation, is a miss)."""
    n = len(records)
    converged = [r for r in records if r.get("converged")]
    estimates = [r["estimates"][parameter] * scale for r in converged
                 if parameter in r.get("estimates", {})]
    covered = 0
    for r in records:
        sd = (r.get("standard_deviations") or {}).get(parameter)
        if r.get("converged") and sd is not None and parameter in r.get("estimates", {}):
            est = r["estimates"][parameter] * scale
            if abs(est - truth) <= Z * sd * scale:
                covered += 1
    mean = sum(estimates) / len(estimates) if estimates else float("nan")
    rmse = math.sqrt(sum((e - truth) ** 2 for e in estimates) / len(estimates)) if estimates \
        else float("nan")
    iterations = [r["iterations"] for r in converged]
    return {
        "n": n,
        "converged": len(converged),
        "failed": sum(1 for r in records if r.get("failure")),
        "iterations": sum(iterations) / len(iterations) if iterations else float("nan"),
        "mean": mean,
        "relative_bias": (mean - truth) / truth if estimates else float("nan"),
        "rmse": rmse,
        "covered": covered,
        "coverage": covered / n if n else float("nan"),
        "qualified": sum(1 for r in records if r.get("uncertainty_qualified")),
    }


def objectives(records):
    return {r["replicate"]: r["objective"] for r in records
            if r.get("converged") and r.get("objective") is not None}


def likelihood_ratios(constrained, untied):
    a, b = objectives(constrained), objectives(untied)
    return [max(0.0, 2.0 * (a[k] - b[k])) for k in sorted(a.keys() & b.keys())]


SC = REPORT["scenarios"]
TOL = REPORT["tolerances"]


def recovery_table(name, parameters, arms, scale=None):
    scenario = SC[name]
    rows = []
    for arm in arms:
        for parameter in parameters:
            unit_scale = (scale or {}).get(arm, 1.0)
            truth = scenario["truth"][parameter]
            s = arm_summary(scenario["arms"][arm], parameter, truth, unit_scale)
            rows.append([ARM_LABEL.get(arm, arm), f"`{parameter}`", fmt(truth),
                         share(s["converged"], s["n"]), fmt(s["iterations"], 3), fmt(s["mean"]),
                         f"{100 * s['relative_bias']:+.1f}%" if not math.isnan(s["relative_bias"])
                         else "–",
                         fmt(s["rmse"], 3), share(s["covered"], s["n"])])
    return table(["Arm", "Parameter", "Truth", "Converged", "Mean iterations", "Mean estimate",
                  "Bias", "RMSE", "95% Wald covered"],
                 ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"], rows)


def flipflop_section():
    scenario = SC["flipflop"]
    minute_scale = {arm: 60.0 for arm in scenario["arms"] if arm.endswith("_min")}
    recovery = recovery_table("flipflop", ["Ka", "KEL"], scenario["arms"], minute_scale)
    flips = []
    for arm in scenario["arms"]:
        records = scenario["arms"][arm]
        flipped = sum(1 for r in records if r.get("converged")
                      and r["estimates"]["Ka"] < r["estimates"]["KEL"])
        flips.append([ARM_LABEL[arm], share(flipped, len(records))])
    gate = []
    for form in ("ratio", "difference", "untied"):
        hours, minutes = scenario["arms"][f"{form}_h"], scenario["arms"][f"{form}_min"]
        same_iterations = sum(1 for a, b in zip(hours, minutes)
                              if a.get("iterations") == b.get("iterations"))
        largest = 0.0
        for a, b in zip(hours, minutes):
            if a.get("converged") and b.get("converged"):
                ka_h, ka_m = a["estimates"]["Ka"], b["estimates"]["Ka"] * 60.0
                largest = max(largest, abs(ka_h - ka_m) / abs(ka_h))
        gate.append([form, share(same_iterations, len(hours)), f"{largest:.2e}"])
    return "\n\n".join([
        recovery,
        "How often a converged fit lands on the flip-flop side (`Ka < KEL`):",
        table(["Arm", "`Ka < KEL`"], ["---", "---:"], flips),
        "The ratio-or-difference gate: the same replicates in hours and in minutes (every rate "
        "divided by 60). A form whose fit depended on the unit would take a different path in "
        "the two:",
        table(["Form", "Same iteration count in h and min", "Largest relative change of Ka"],
              ["---", "---:", "---:"], gate),
    ])


def sigma_equal_section():
    scenario = SC["sigma_equal"]
    rows = []
    for arm in scenario["arms"]:
        s = arm_summary(scenario["arms"][arm], "S2", scenario["truth"]["S2"])
        rows.append([ARM_LABEL[arm], share(s["converged"], s["n"]), fmt(s["iterations"], 3),
                     fmt(s["mean"]), share(s["qualified"], s["n"])])
    boundary = []
    for arm in ("ge", "gt"):
        records = [r for r in scenario["arms"][arm] if r.get("converged")]
        at = sum(1 for r in records if r["estimates"]["D"] < 1e-4)
        exact = sum(1 for r in records if r["estimates"]["S2"] == r["estimates"]["S1"])
        boundary.append([ARM_LABEL[arm], share(at, len(scenario["arms"][arm])),
                         share(exact, len(scenario["arms"][arm])),
                         fmt(min((r["estimates"]["D"] for r in records), default=None), 3)])
    lr_same = likelihood_ratios(scenario["arms"]["same"], scenario["arms"]["untied"])
    lr_ge = likelihood_ratios(scenario["arms"]["ge"], scenario["arms"]["untied"])
    lr = table(
        ["Test", "Reference law", "Replicates", "Share at 0", "Share above the 0.95 quantile"],
        ["---", "---", "---:", "---:", "---:"],
        [["`same` vs untied", "chi²(1), 0.95 quantile 3.841", str(len(lr_same)),
          share(sum(1 for x in lr_same if x < 1e-6), len(lr_same)),
          share(sum(1 for x in lr_same if x > CHI2_95), len(lr_same))],
         ["`ge` vs untied", "50:50 mixture of 0 and chi²(1), 0.95 quantile 2.706",
          str(len(lr_ge)), share(sum(1 for x in lr_ge if x < 1e-6), len(lr_ge)),
          share(sum(1 for x in lr_ge if x > MIXTURE_95), len(lr_ge))]])
    return "\n\n".join([
        table(["Arm", "Converged", "Mean iterations", "Mean `S2`", "Uncertainty qualified"],
              ["---", "---:", "---:", "---:", "---:"], rows),
        "Where the gap lands (`D < 1e-4`), and how often `S2` equals `S1` to the bit:",
        table(["Arm", "Gap below 1e-4", "`S2 == S1` exactly", "Smallest gap"],
              ["---", "---:", "---:", "---:"], boundary),
        "The likelihood ratio `2 (NLL_relation - NLL_untied)` over the replicates both fits "
        "converged on:",
        lr,
    ])


def theta_factor_section():
    scenario = SC["theta_factor"]
    lr = likelihood_ratios(scenario["arms"]["factor"], scenario["arms"]["untied"])
    return "\n\n".join([
        recovery_table("theta_factor", ["CL_B", "V_B", "CL_A"], ["untied", "factor"]),
        table(["Test", "Reference law", "Replicates", "Share above 3.841"],
              ["---", "---", "---:", "---:"],
              [["`factor` vs untied", "chi²(1)", str(len(lr)),
                share(sum(1 for x in lr if x > CHI2_95), len(lr))]]),
    ])


DEPENDENTS = {
    ("flipflop", "ratio_h"): ("Ka", "derived"), ("flipflop", "difference_h"): ("Ka", "derived"),
    ("flipflop", "ratio_min"): ("Ka", "derived"),
    ("flipflop", "difference_min"): ("Ka", "derived"),
    ("sigma_equal", "same"): ("S2", "tied_to"), ("sigma_equal", "ge"): ("S2", "derived"),
    ("sigma_equal", "gt"): ("S2", "derived"), ("sigma_factor", "factor"): ("S2", "derived"),
    ("theta_factor", "factor"): ("CL_B", "derived"),
    ("omega_factor", "factor"): ("omega_variance[ETA_KA]", "derived"),
}

# The flip-flop scenario's absolute tolerances are stated, not gating: its first full run (at
# 8dadc154) missed them in the untied control exactly as in the relation arms (the sparse design's
# convergence and Wald coverage), so they measure the design, not the relation. What the relation
# is held to there instead is reproducing the control (`flipflop_matches_control`). Recorded with
# the owner's decision on issue #98; the tolerances themselves are unchanged.
STATED_ONLY = {"flipflop"}


def verdicts():
    """Every declared check of the full tier: `(name, value, bound, met, gating)`."""
    out = []

    def add(name, value, bound, met, scenario):
        out.append((name, value, bound, met, scenario not in STATED_ONLY))
    for (name, arm), (parameter, _) in DEPENDENTS.items():
        s = arm_summary(SC[name]["arms"][arm], parameter, SC[name]["truth"][parameter],
                        60.0 if arm.endswith("_min") else 1.0)
        rate = s["converged"] / s["n"]
        add(f"{name}/{arm} converged", f"{s['converged']}/{s['n']}",
            f">= {TOL['relation_convergence_min']}", rate >= TOL["relation_convergence_min"], name)
        if name == "sigma_equal":
            continue
        low, high = TOL["coverage_band"]
        add(f"{name}/{arm} coverage of {parameter}", f"{s['covered']}/{s['n']}",
            f"[{low}, {high}]", low <= s["coverage"] <= high, name)
        add(f"{name}/{arm} relative bias of {parameter}", f"{100 * s['relative_bias']:+.1f}%",
            f"<= {100 * TOL['relative_bias_max']:.0f}%",
            abs(s["relative_bias"]) <= TOL["relative_bias_max"], name)
    low, high = TOL["lr_exceedance_band"]
    for constrained, scenario, quantile in [("same", "sigma_equal", CHI2_95),
                                            ("factor", "theta_factor", CHI2_95),
                                            ("ge", "sigma_equal", MIXTURE_95)]:
        lr = likelihood_ratios(SC[scenario]["arms"][constrained], SC[scenario]["arms"]["untied"])
        exceed = sum(1 for x in lr if x > quantile)
        add(f"{scenario}/{constrained} likelihood ratio above its 0.95 quantile",
            f"{exceed}/{len(lr)}", f"[{low}, {high}]",
            low <= exceed / max(1, len(lr)) <= high, scenario)
    ge = SC["sigma_equal"]["arms"]["ge"]
    at = sum(1 for r in ge if r.get("converged") and r["estimates"]["D"] < 1e-4)
    low, high = TOL["ge_boundary_share_band"]
    add("sigma_equal/ge gap at the boundary", f"{at}/{len(ge)}", f"[{low}, {high}]",
        low <= at / len(ge) <= high, "sigma_equal")
    # The relation arms of the flip-flop scenario against its untied control: the same fits.
    for form in ("ratio", "difference"):
        for unit in ("h", "min"):
            relation = SC["flipflop"]["arms"][f"{form}_{unit}"]
            control = SC["flipflop"]["arms"][f"untied_{unit}"]
            same_verdict = sum(1 for a, b in zip(relation, control)
                               if bool(a.get("converged")) == bool(b.get("converged")))
            largest = 0.0
            for a, b in zip(relation, control):
                if a.get("converged") and b.get("converged"):
                    largest = max(largest, abs(a["estimates"]["Ka"] - b["estimates"]["Ka"])
                                  / b["estimates"]["Ka"])
            out.append((f"flipflop/{form}_{unit} matches the untied control",
                        f"verdict agrees on {same_verdict}/{len(relation)}, Ka within "
                        f"{largest:.1e}", ">= 95% agree, Ka within 1e-3",
                        same_verdict >= 0.95 * len(relation) and largest <= 1e-3, True))
    return out


def verdicts_table():
    rows = [[name, value, bound, "met" if met else "**not met**",
             "gating" if gating else "stated"] for name, value, bound, met, gating in verdicts()]
    return table(["Check", "Value", "Declared", "Verdict", "Kind"],
                 ["---", "---:", "---", "---", "---"], rows)


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import dashboard_style as style
    style.use()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    # (a) Ka estimates per flip-flop arm, hours.
    ax = axes[0]
    arms = ["untied_h", "ratio_h", "difference_h"]
    for i, arm in enumerate(arms):
        values = [r["estimates"]["Ka"] for r in SC["flipflop"]["arms"][arm] if r.get("converged")]
        ax.scatter([i + 0.08 * ((k % 7) - 3) for k in range(len(values))], values, s=10,
                   color=style.SERIES[i], alpha=0.8)
    ax.axhline(SC["flipflop"]["truth"]["Ka"], color=style.TEXT_MUTED, lw=1, ls="--")
    ax.set_xticks(range(len(arms)), ["untied", "ratio", "difference"])
    ax.set_ylabel("Ka estimate (1/h)")
    ax.set_title("flip-flop: Ka (truth dashed)")
    # (b) LR QQ against chi^2(1) and the mixture.
    ax = axes[1]
    for color, label, values, mixture in [
        (style.TEAL, "same vs untied", likelihood_ratios(SC["sigma_equal"]["arms"]["same"],
                                                          SC["sigma_equal"]["arms"]["untied"]),
         False),
        (style.ORANGE, "ge vs untied", likelihood_ratios(SC["sigma_equal"]["arms"]["ge"],
                                                         SC["sigma_equal"]["arms"]["untied"]),
         True),
        (style.PURPLE, "theta factor vs untied",
         likelihood_ratios(SC["theta_factor"]["arms"]["factor"],
                           SC["theta_factor"]["arms"]["untied"]), False)]:
        values = sorted(values)
        n = len(values)
        if not n:
            continue
        reference = []
        for k in range(n):
            p = (k + 0.5) / n
            if mixture:
                q = 0.0 if p <= 0.5 else chi2_quantile(2 * p - 1)
            else:
                q = chi2_quantile(p)
            reference.append(q)
        ax.plot(reference, values, "o", ms=3, color=color, label=label)
    top = max(1.0, ax.get_xlim()[1])
    ax.plot([0, top], [0, top], color=style.TEXT_MUTED, lw=1, ls="--")
    ax.set_xlabel("reference quantile")
    ax.set_ylabel("likelihood ratio")
    ax.set_title("likelihood ratios against their laws")
    ax.legend(fontsize=8)
    # (c) coverage of each relation's dependent.
    ax = axes[2]
    entries = [("flipflop", "untied_h", "Ka"), ("flipflop", "ratio_h", "Ka"),
               ("flipflop", "difference_h", "Ka"), ("sigma_factor", "factor", "S2"),
               ("theta_factor", "factor", "CL_B"),
               ("omega_factor", "factor", "omega_variance[ETA_KA]")]
    names, coverage, colors = [], [], []
    for name, arm, parameter in entries:
        s = arm_summary(SC[name]["arms"][arm], parameter, SC[name]["truth"][parameter])
        label = name if arm == "factor" else f"{name} {arm.removesuffix('_h')}"
        names.append(f"{label}\n{parameter.replace('omega_variance', 'w2')}")
        coverage.append(s["coverage"])
        colors.append(style.TEXT_MUTED if arm.startswith("untied") else style.BLUE)
    ax.barh(range(len(names)), coverage, color=colors)
    ax.axvline(0.95, color=style.TEXT_MUTED, lw=1, ls="--")
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("95% Wald coverage of the dependent")
    ax.set_title("coverage of derived standard errors")
    fig.tight_layout()
    path = evidence_tier.asset_path(LAYER / "assets", "parameter_relations", "png", args.mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, metadata={"Software": None})
    plt.close(fig)


def chi2_quantile(p):
    """chi^2(1) quantile: the square of the standard normal's (1 + p) / 2 quantile."""
    from statistics import NormalDist
    if p <= 0:
        return 0.0
    return NormalDist().inv_cdf((1 + p) / 2) ** 2


def page():
    mode = args.mode
    full = mode == "full"
    asset = evidence_tier.asset_name("parameter_relations", "png", mode)
    lines = [
        "# Parameter relations (issue #98)",
        "",
        evidence_tier.STAMP.format(mode=mode),
        "",
    ]
    if not full:
        lines += [evidence_tier.smoke_notice("parameter-relations"), ""]
    lines += [
        "## Question",
        "",
        "Does a declared parameter relation (`same`, `factor`, `lt`/`le`/`gt`/`ge`; "
        "`docs/model-ir.md` \"Parameter relations\") fit what it declares, and report its "
        "dependents honestly? Each scenario fits the same simulated replicates under the relation "
        "and under the untied model that is its naive control, every fit `mantra fit` with the "
        "default `Rtr` and its default uncertainty. The data are simulated by NumPy from the "
        "closed-form one-compartment oral model "
        "(`validation/scripts/parameter_relations_evidence.py`); no MANTRA code computes a datum. "
        "The exactness of the lowering and the folds (objective, gradient and Hessian against "
        "the model written by hand or against differences of the objective) is held by "
        "`crates/mantra-information/tests/parameter_relations.rs`; this page is what the "
        "relations do to a fit.",
        "",
        f"Replicates per arm: **{REPORT['replicates']}**"
        + (" (overridden: a pilot)" if REPORT.get("replicates_overridden") else "")
        + f". Revision: `{REPORT.get('head')}`"
        + (" (working tree dirty)" if REPORT.get("working_tree_dirty") else "") + ".",
        "",
        f"![Ka estimates, likelihood ratios and coverage]({'assets/' + asset})",
        "",
        "## Thetas: an ordering (`flipflop`)",
        "",
        "`Ka gt KEL` with `CL = KEL V`, 60 subjects sampled at 1, 3, 6, 12 and 24 h (truth "
        "`KEL = 0.15`, `Ka = 0.5`). The ratio form writes `Ka = KEL (1 + D)`, the difference "
        "form `Ka = KEL + D`; both start inside the relation. Minute arms report rates per hour "
        "here (times 60).",
        "",
        flipflop_section(),
        "",
        "## Sigmas at the boundary (`sigma_equal`)",
        "",
        "Two endpoints on one prediction, each a proportional error of `0.12` in truth, fitted "
        "`S2 same S1`, `S2 ge S1`, `S2 gt S1` and untied: the truth is the boundary. `ge` writes the gap `D` on the square chart "
        "(`nonnegative`), which reaches `D = 0` at a finite coordinate; `gt` writes it on the "
        "log chart (`positive`), whose coordinate runs off where the data put the boundary. "
        "Where the boundary is the optimum, the metric has no rank along the gap there, and the "
        "uncertainty report is unqualified, by name, rather than given a ridge's covariance.",
        "",
        sigma_equal_section(),
        "",
        "## Sigmas: a factor (`sigma_factor`)",
        "",
        "The second endpoint's scale is `1.6` times the first's (`0.1`, `0.16`).",
        "",
        recovery_table("sigma_factor", ["S2", "S1"], ["untied", "factor"]),
        "",
        "## Thetas: a vector factor (`theta_factor`)",
        "",
        "Two groups of 30 subjects, `[CL_B, V_B] = F [CL_A, V_A]` with `F = 1.5` (`CL_A = 4`, "
        "`V_A = 20`): one fitted scalar for two parameters, so the relation saves one, and its "
        "likelihood ratio against the untied fit is chi²(1) in law.",
        "",
        theta_factor_section(),
        "",
        "## Omega: a factor (`omega_factor`)",
        "",
        "`Omega_KA = F Omega_CL` on the variance form, `F = 2` (`omega²_CL = 0.09`), 80 "
        "subjects; the untied control fits the full Omega. The relation is lowered to a scaled "
        "replica (a latent copy of `ETA_CL` read as `sqrt(F) eta'`), and the auxiliary, a "
        "covariance scale, takes the random-effect information on the fixed-effect metric.",
        "",
        recovery_table("omega_factor", ["omega_variance[ETA_KA]", "omega_variance[ETA_CL]"],
                       ["untied", "factor"]),
        "",
        "## Tolerances",
        "",
        "Declared in the driver before the first full run:",
        "",
        "```json",
        json.dumps(TOL, indent=1, sort_keys=True),
        "```",
        "",
    ]
    if full:
        lines += [
            "Every check, as the full run measured it. A **gating** check fails "
            "`verify_parameter_relations.py`; a **stated** one is reported here only. The "
            "flip-flop scenario's absolute checks are stated: its first full run missed them in "
            "the untied control as in the relation arms (the sparse design's convergence and "
            "Wald coverage, not the relation's), so the relation arms are held instead to "
            "reproducing that control. The tolerances themselves were not changed.",
            "",
            verdicts_table(),
            "",
        ]
    lines += [
        "## Regenerating",
        "",
        "`just parameter-relations-smoke` (every commit, through `just validation`) writes the "
        "smoke slice; `just parameter-relations` writes the full study (on demand: run it on a "
        "clean committed tree with `just on-demand parameter-relations`, then commit the report "
        "and this page).",
        "",
    ]
    return "\n".join(lines)


def main():
    text = page()
    path = evidence_tier.readme_path(LAYER, args.mode)
    if args.check:
        if not path.exists() or path.read_text() != text:
            raise SystemExit(f"{path} is out of date with its report; run "
                             f"python3 validation/scripts/render_parameter_relations.py . "
                             f"--mode {args.mode}")
        return
    path.write_bytes(text.encode())
    if not args.no_figure:
        figure()


if __name__ == "__main__":
    main()
