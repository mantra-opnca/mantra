#!/usr/bin/env python3
"""Evidence for importance-sampling EM and the evaluation's diagnostics (issue #304).

`python3 validation/scripts/importance_em_evidence.py .` runs the release example
`importance_em_evidence`, which writes `validation/importance_em/reports/evidence.json`, then draws
one figure per layer from it; `render_importance_em.py` renders the README's tables from the same
report. `python3 validation/scripts/importance_em_evidence.py . recovery` draws the on-demand
recovery study's figure from `reports/recovery.json` without running anything.
"""
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = ROOT / "validation/importance_em"
REP, ASSETS = DIR / "reports", DIR / "assets"
POLICIES = ["mode_curvature", "moment_adaptation", "hybrid"]


def short(name):
    return name.replace("omega_log_cholesky", "omega")


LEGEND = 9  # every legend and tick label at this size or larger


def below(axis, ncol=1, handles=None):
    """A legend under its panel, outside the data, so it covers no point."""
    axis.legend(handles=handles, frameon=False, fontsize=LEGEND, loc="upper center",
                bbox_to_anchor=(0.5, -0.2), ncol=ncol)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(ASSETS / name, dpi=110, bbox_inches="tight")
    plt.close(fig)


def exact_em(report):
    """Layer 1: the path's distance from exact EM by iterate, and its rms against the sample."""
    data = report["exact_em"]
    fig, (path, scaling) = plt.subplots(1, 2, figsize=(11, 4.8))
    for k, case in enumerate(data["by_sample"]):
        distances = case["distance_from_exact_em"][1:]
        path.plot(range(1, len(distances) + 1), [max(d, 1e-7) for d in distances], "o-",
                  color=style.SERIES[k], linewidth=1.2, markersize=4,
                  label=f"S = {case['draws']} draws per subject")
    path.set_yscale("log")
    path.set_xticks(range(1, max(len(c["distance_from_exact_em"]) for c in data["by_sample"])))
    path.set_xlabel("iterate")
    path.set_ylabel("distance from exact EM (chart units)")
    path.set_title("importance-EM path against the exact EM path", fontsize=10)
    below(path)
    draws = [case["draws"] for case in data["by_sample"]]
    rms = [case["rms_distance_from_exact_em"] for case in data["by_sample"]]
    scaling.loglog(draws, rms, "o", color=style.SERIES[0], markersize=7, label="rms distance")
    anchor = rms[0] * draws[0] ** 0.5
    scaling.loglog(draws, [anchor / d ** 0.5 for d in draws], "--", color=style.TEXT_MUTED, linewidth=1.0,
                   label="slope -1/2 (Monte Carlo error alone)")
    scaling.set_xlabel("draws per subject")
    scaling.set_ylabel("rms distance from exact EM (chart units)")
    scaling.set_title(f"distance against sample size: slope {data['log_log_slope']:.2f}", fontsize=10)
    below(scaling)
    save(fig, "exact_em.png")


def ascent(report):
    """Layer 2: every ascent's change in Q with its bounds, and the sample it was taken at."""
    data = report["ascent"]
    fig, (bounds, sample) = plt.subplots(1, 2, figsize=(11, 4.2))
    x, xs_draws, draws, accepted = 0, [], [], []
    # A refused step whose upper bound is under the tolerance stops the run, stationary at the last
    # accepted iterate (ea458ea3): no draws are appended after it.
    stopped_at = None
    for iteration in data["iterations"]:
        stops = "stationary at the last accepted iterate" in (iteration.get("refusal") or "")
        for k, ascent in enumerate(iteration["ascents"]):
            stopping = stops and k == len(iteration["ascents"]) - 1
            colour = style.SERIES[0] if ascent["accepted"] else style.SERIES[3] if stopping else style.SERIES[1]
            bounds.errorbar([x], [ascent["delta_q"]],
                            yerr=[[ascent["delta_q"] - ascent["lower_bound"]], [ascent["upper_bound"] - ascent["delta_q"]]],
                            fmt="D" if stopping else "o", color=colour, markersize=5 if stopping else 4, capsize=2,
                            linewidth=1.0)
            if stopping:
                stopped_at = (x, ascent["draws_per_subject"])
            xs_draws.append(x)
            draws.append(ascent["draws_per_subject"])
            accepted.append(ascent["accepted"] or stopping)
            x += 1
    bounds.axhline(0.0, color=style.TEXT_MUTED, linewidth=0.8)
    highest = max(a["upper_bound"] for i in data["iterations"] for a in i["ascents"])
    lowest = min(a["lower_bound"] for i in data["iterations"] for a in i["ascents"])
    bounds.set_ylim(min(lowest * 3, -1e-3), highest * 3)
    bounds.set_yscale("symlog", linthresh=1e-3)
    bounds.set_xlabel("ascent evaluation, in order")
    from matplotlib.lines import Line2D
    handles = [
        Line2D([], [], marker="o", color=style.SERIES[0], linestyle="-", label="accepted: lower bound above 0"),
        Line2D([], [], marker="o", color=style.SERIES[1], linestyle="-", label="refused: draws appended"),
    ]
    if stopped_at is not None:
        handles.append(Line2D([], [], marker="D", color=style.SERIES[3], linestyle="",
                              label="refused, upper bound under the tolerance: stopped"))
    handles.append(Line2D([], [], color=style.SERIES[2], linewidth=1.4, label="draws per subject at each ascent"))
    bounds.set_ylabel("change in Q, lower to upper bound")
    bounds.set_title("the ascent rule at each step", fontsize=10)
    sample.step(xs_draws, draws, where="post", color=style.SERIES[2], linewidth=1.4)
    sample.plot([x for x, a in zip(xs_draws, accepted) if not a],
                [d for d, a in zip(draws, accepted) if not a], "o", color=style.SERIES[1], markersize=4)
    if stopped_at is not None:
        sample.plot([stopped_at[0]], [stopped_at[1]], "D", color=style.SERIES[3], markersize=5)
    sample.set_yscale("log")
    sample.set_xlabel("ascent evaluation, in order")
    sample.set_ylabel("draws per subject")
    sample.set_title(f"the sample grows where steps are small (stop: {data['stop']})", fontsize=10)
    # One legend for both panels, under them: every mark either panel uses.
    fig.legend(handles=handles, frameon=False, fontsize=LEGEND, loc="upper center",
               bbox_to_anchor=(0.5, 0.02), ncol=2)
    save(fig, "ascent.png")


def nonlinear(report):
    """Layer 3: each coordinate's distance from the quadrature fit, the stage and Laplace."""
    cases = report["nonlinear"]
    fig, axes = plt.subplots(1, len(cases), figsize=(5.6 * len(cases), 4.4))
    for axis, case in zip(axes, cases):
        shown = case["shown"]["parameters"]
        ys = range(len(shown))
        laplace = [row["laplace_minus_agq_in_standard_errors"] for row in shown]
        stage = [row["importance_em_minus_agq_in_standard_errors"] for row in shown]
        axis.axvline(0.0, color=style.TEXT_MUTED, linewidth=0.8)
        axis.plot(laplace, list(ys), "s", color=style.SERIES[1], markersize=6, label="Laplace fit")
        axis.plot(stage, list(ys), "o", color=style.SERIES[0], markersize=6,
                  label=f"importance EM ({case['shown']['policy']})")
        axis.set_yticks(list(ys))
        axis.set_yticklabels([short(row["parameter"]) for row in shown], fontsize=LEGEND)
        axis.set_xscale("symlog", linthresh=0.1)
        reach = max(abs(v) for v in laplace + stage)
        axis.set_xlim(-3 * max(reach, 0.1), 3 * max(reach, 0.1))
        unit = "standard errors" if case["distance_scale"].startswith("the Laplace") else "chart units"
        axis.set_xlabel(f"distance from the AGQ-{case['quadrature_nodes']} fit ({unit})")
        axis.set_title(case["case"], fontsize=10)
        below(axis, ncol=2)
    save(fig, "nonlinear.png")


def diagnostics(report):
    """Layer 4: Pareto k and effective sample size by subject, and the coverage z-scores."""
    data = report["diagnostics"]
    fig, (pareto, ess, coverage) = plt.subplots(1, 3, figsize=(14, 4.2))
    for k, case in enumerate(data["cases"]):
        rows = case["by_subject"]
        label = "covering proposal" if case["qualified"] else "too narrow (designed to fail)"
        pareto.plot(range(len(rows)), [row["pareto_k"] if row["pareto_k"] is not None else float("nan") for row in rows],
                    "o", color=style.SERIES[k], markersize=6, label=label)
        ess.plot(range(len(rows)), [row["effective_sample_size"] for row in rows], "o", color=style.SERIES[k],
                 markersize=6, label=label)
    threshold = data["cases"][0]["pareto_k_threshold"]
    pareto.axhline(threshold, color=style.TEXT_MUTED, linestyle="--", linewidth=1.0, label=f"threshold {threshold:.2f}")
    pareto.set_xlabel("subject")
    pareto.set_ylabel("Pareto k of the weights")
    pareto.set_title("tail of each subject's weights", fontsize=10)
    below(pareto)
    ess.set_yscale("log")
    ess.set_xlabel("subject")
    ess.set_ylabel("effective sample size (of 1000 draws)")
    ess.set_title("effective sample size", fontsize=10)
    below(ess)
    z = data["coverage"]["z"]
    coverage.hist(z, bins=12, color=style.SERIES[0], alpha=0.7)
    coverage.hist([], color=style.SERIES[0], alpha=0.7, label="seeds")
    for k, edge in enumerate((-1.96, 1.96)):
        coverage.axvline(edge, color=style.TEXT_MUTED, linestyle="--", linewidth=1.0,
                         label="the 95% interval, ±1.96" if k == 0 else None)
    below(coverage, ncol=2)
    coverage.set_xlabel("(estimate - AGQ-15) / reported standard error")
    coverage.set_ylabel("seeds")
    cover = data["coverage"]
    coverage.set_title(f"{cover['within_95_percent_interval']} of {cover['seeds']} seeds within 95%", fontsize=10)
    save(fig, "diagnostics.png")


def recovery():
    """The on-demand study: each run's distance from the quadrature fit, by policy and seed."""
    data = json.loads((REP / "recovery.json").read_text())
    cases = data["cases"]
    fig, axes = plt.subplots(1, len(cases), figsize=(5.6 * len(cases), 4.2))
    for axis, case in zip(axes, cases):
        for k, policy in enumerate(POLICIES):
            runs = [run for run in case["runs"] if run["policy"] == policy and "failed" not in run]
            axis.plot([k + 0.08 * (i - len(runs) / 2) for i in range(len(runs))],
                      [run["rms_from_agq_in_standard_errors"] for run in runs], "o",
                      color=style.SERIES[k], markersize=5, label=f"{policy}, one point per seed")
        axis.axhline(case["laplace_rms_from_agq_in_standard_errors"], color=style.SERIES[3], linestyle="--",
                     linewidth=1.0, label="Laplace fit")
        axis.set_xticks(range(len(POLICIES)))
        axis.set_xticklabels(POLICIES, fontsize=LEGEND)
        axis.set_yscale("log")
        unit = "SE" if case["distance_scale"].startswith("the Laplace") else "chart units"
        axis.set_ylabel(f"rms distance from the AGQ fit ({unit})")
        axis.set_title(case["case"], fontsize=10)
        below(axis, ncol=2)
    save(fig, "recovery.png")


def nlmixr2():
    """The on-demand comparison: each seed's distance from the quadrature fit, by method."""
    data = json.loads((REP / "nlmixr2.json").read_text())
    fig, axis = plt.subplots(1, 1, figsize=(9.5, 4.8))
    policies = sorted({run["policy"] for run in data["mantra"]["importance_em"]})
    groups = [(f"MANTRA {policy}", [run for run in data["mantra"]["importance_em"] if run["policy"] == policy])
              for policy in policies]
    groups += [(f"nlmixr2 {method}", [fit for fit in data["nlmixr2"]["fits"] if fit["method"] == method and "failed" not in fit])
               for method in data["nlmixr2"]["methods"]]
    for k, (label, runs) in enumerate(groups):
        axis.plot([k + 0.08 * (i - len(runs) / 2) for i in range(len(runs))],
                  [run["rms_from_agq_in_standard_errors"] for run in runs], "o", color=style.SERIES[k],
                  markersize=6, label=f"{label}, one point per seed")
    axis.axhline(data["mantra"]["laplace_rms_from_agq_in_standard_errors"], color=style.TEXT_MUTED, linestyle="--",
                 linewidth=1.0, label="MANTRA Laplace fit")
    axis.set_xticks(range(len(groups)))
    axis.set_xticklabels([label.replace(" ", "\n", 1) for label, _ in groups], fontsize=LEGEND)
    axis.set_yscale("log")
    axis.set_ylabel("distance from AGQ-7 (rms, Laplace SE)")
    axis.set_title(data["case"], fontsize=10)
    below(axis, ncol=2)
    save(fig, "nlmixr2.png")


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    style.use()
    if len(sys.argv) > 2 and sys.argv[2] == "recovery":
        recovery()
        return
    if len(sys.argv) > 2 and sys.argv[2] == "nlmixr2":
        nlmixr2()
        return
    # `figures` redraws from the committed report without running the example.
    if not (len(sys.argv) > 2 and sys.argv[2] == "figures"):
        subprocess.run([str(ROOT / "target/release/examples/importance_em_evidence")], cwd=ROOT, check=True)
    report = json.loads((REP / "evidence.json").read_text())
    exact_em(report)
    ascent(report)
    nonlinear(report)
    diagnostics(report)


if __name__ == "__main__":
    main()
