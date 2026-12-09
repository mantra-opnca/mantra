#!/usr/bin/env python3
"""Figures and README tables of the Bayesian covariate search study (issues #379 and #368), from
`validation/covariates_bayesian/reports/` alone.

Figures (after Pourzanjani and Davis's Figures 3 and 5):
- `posteriors`: for the focus relationships of each cell's first replicate, what each arm says of
  the coefficient against the truth: a posterior's draws as a density with its 95% interval, an
  estimator's normal sampling law, a selection arm's estimate with its conditional interval (or a
  point at zero where it left the relationship out).
- `metrics`: bias, mean-square error, Type 1 and Type 2 error, Type S and Type M error and the
  held-out density's gain over the base model, by arm and cell.

Tables: the same metrics, interval coverage by effect size, the paired comparison of the bank's
posterior with the direct ones, sampler diagnostics, the catalog group LASSO beside the path it
was read from, and every failure. `--check` fails when the page differs from its reports.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_tier  # noqa: E402
from covariates_bayesian_common import read_json  # noqa: E402

LAYER = "validation/covariates_bayesian"
TITLE = "Bayesian covariate search, and the group LASSO as an optimizer (issues #379, #368)"
RECIPE = "on-demand covariates-bayesian"
LABEL = {
    "direct_rhs": "horseshoe, direct (NUTS)", "direct_bgl": "group LASSO prior, direct (NUTS)",
    "direct_rhs_gibbs": "horseshoe, direct (Gibbs)", "direct_bgl_gibbs": "group LASSO prior, direct (Gibbs)",
    "bank_rhs": "horseshoe, draw bank",
    "bank_bgl": "group LASSO prior, draw bank", "direct_rhs_matched": "horseshoe, direct, held as the bank",
    "exact_ffem": "full model (FFEM)", "bank_ffem": "full model, draw bank", "bank_frem": "FREM, draw bank",
    "native_frem": "FREM", "scm_plus": "SCM+, draw bank", "scm_plus_exact": "SCM+, exact refits",
    "cossac": "COSSAC", "lasso": "group LASSO, then refit",
}


def number(value, digits=3):
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return f"{value:.{digits}f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def metric_tables(report):
    out = []
    for cell in report["cells"]:
        nonzero = sum(1 for t in cell["truth"].values() if t["effect"] != 0.0)
        out.append(f"**{cell['subjects']} subjects, {nonzero} of {len(cell['truth'])} relationships non-zero{scaled(cell)}.**\n")
        rows = []
        for m in cell["metrics"]:
            if m["skipped"] == m["planned"]:
                continue
            gain = m["lpd_gain_over_null"]
            rows.append([LABEL[m["arm"]], f"{m['planned'] - m['failed'] - m['skipped']} of {m['planned']}",
                         number(m["bias"]), number(m["mse"], 4), number(m["type_1"], 2), number(m["type_2"], 2),
                         number(m["type_s"], 2), number(m["type_m"], 2),
                         number(gain["mean"], 1) if gain["replicates"] else "n/a",
                         number(m["median_seconds"], 1)])
        out.append(table(["arm", "ran", "bias", "MSE", "Type 1", "Type 2", "Type S", "Type M",
                          "held-out gain (nats)", "seconds"], rows))
        failures = cell["failures"]
        if failures:
            out.append("\nFailures, each counted in its arm's denominator:\n")
            out += [f"- `{f[:300]}`" for f in failures]
        out.append("")
    return "\n".join(out)


def coverage_table(report):
    sizes = ["0", *(str(s) for s in report["design"]["sizes"])]
    rows = []
    for cell in report["cells"]:
        for m in cell["metrics"]:
            if m["bias"] is None:
                continue
            cells = []
            for size in sizes:
                c = m["coverage"][size]
                cells.append(f"{c['covered']} of {c['intervals']}" if c["intervals"] else "n/a")
            rows.append([cell["cell"], LABEL[m["arm"]], m["kind"].replace("_", " "), *cells])
    return table(["cell", "arm", "interval of", *(f"effect {s}" for s in sizes)], rows)


def paired_table(report):
    rows = [[p["cell"], p["replicate"], LABEL[p["arm"]], LABEL[p["against"]], p["relationships"],
             number(p["median_abs_z"], 2), number(p["largest_abs_z"], 2), number(p["median_sd_ratio"], 2),
             f"{p['same_selection']} of {p['relationships']}", number(p["both_qualified"])]
            for p in report["paired"]]
    return table(["cell", "replicate", "posterior", "beside", "relationships", "median abs z", "largest abs z",
                  "median SD ratio", "same selection", "both qualified"], rows)


def bank_table(report):
    rows = []
    for cell in report["cells"]:
        mine = [r for r in report["replicates"] if r["cell"] == cell["cell"] and "bank" in r]
        built = [r["bank"] for r in mine if r["bank"]["built"]]
        passed = [b for b in built if b["passed"]]
        rows.append([cell["cell"], f"{len(built)} of {cell['replicates']}", f"{len(passed)} of {cell['replicates']}",
                     number(float(np.median([b["smallest_effective_sample_size"] for b in built])), 1)
                     if built else "n/a",
                     number(max((b["largest_pareto_k"] for b in built), default=None), 2),
                     number(float(np.median([b["base_estimate_minus_laplace"] for b in built])), 2)
                     if built else "n/a"])
    return table(["cell", "base fits a bank accepted", "banks passing their check at the base fit",
                  "smallest ESS (median)", "largest Pareto k",
                  "importance estimate less Laplace at the base (median, nats)"], rows)


def sampler_table(report):
    rows = []
    for r in report["replicates"]:
        for name, arm in r["arms"].items():
            if arm.get("kind") != "posterior":
                continue
            tau = arm["hyperparameters"].get("ln_tau") or arm["hyperparameters"].get("ln_lambda2") or {}
            rows.append([r["cell"], r["replicate"], LABEL[name], arm["draws"], number(arm["qualified"]),
                         arm["divergences"], number(arm["largest_r_hat"], 2), number(arm["smallest_bulk_ess"], 0),
                         number(tau.get("mean"), 2), arm.get("redraw_rounds", "n/a")])
    return table(["cell", "replicate", "arm", "draws", "qualified", "divergences", "largest R-hat",
                  "smallest bulk ESS", "ln tau or ln lambda^2 (mean)", "redraw rounds"], rows)


def lasso_table(report):
    rows = []
    for r in report["replicates"]:
        arm = r["arms"].get("lasso")
        if not arm:
            continue
        c = arm["catalog"]
        rows.append([r["cell"], r["replicate"], number(arm["lambda"], 3), arm["path_failures"],
                     number(c["converged"]), f"`{c['objective']}`", number(c["likelihood"], 4),
                     number(c["path_likelihood"], 4), number(c["penalty"], 4), number(c["path_penalty"], 4),
                     f"{c['largest_coefficient_difference']:.1e}", f"{c['kkt_residual']:.1e}",
                     number(c["selected"] == c["path_selected"]), number(c["uncertainty_unavailable"]),
                     f"{c['likelihood'] + c['penalty'] - c['path_likelihood'] - c['path_penalty']:+.1e}"])
    return table(["cell", "replicate", "lambda", "path penalties with no fit", "converged", "objective",
                  "likelihood", "path's", "penalty", "path's", "largest coefficient difference", "KKT residual",
                  "same groups", "uncertainty refused", "objective less the path's"], rows)


def scaled(cell, short=False):
    """What a cell's name adds where its effects are not the design's sizes."""
    scale = cell.get("effect_scale", 1.0)
    if scale == 1.0:
        return ""
    return f", x{scale:g}" if short else f", every effect at {scale:g} of its size"


def design_text(report, mode):
    d = report["design"]
    chains = d["chains"]
    cells = "; ".join(f"{c['subjects']} subjects at {int(round(100 * c['share_nonzero']))}% non-zero"
                      f"{scaled(c)} ({c['replicates']})" for c in report["cells"])
    return (
        f"Two-compartment infusion ({d['dose']:g} mg over {d['infusion_hours']:g} h, samples at "
        f"{', '.join(f'{t:g}' for t in d['times'])} h), simulated by NumPy alone; {', '.join(d['parameters'])} by "
        f"{d['covariates']} standardized covariates ({len(d['parameters']) * d['covariates']} relationships), "
        f"non-zero effects of {', '.join(f'{s:g}' for s in d['sizes'])} on the log scale. Cells (replicates): {cells}; "
        f"a test set of {d['test_subjects']} subjects per cell. "
        f"Samplers: {chains['chains']} chains of {chains['warmup']} warm-up and {chains['kept']} kept transitions "
        f"(Metropolis-within-Gibbs four times as long); draw banks of {d['bank_draws']} draws per subject.\n\n"
        f"Priors: regularized horseshoe `{report['priors']['regularized_horseshoe']}`; Bayesian group LASSO "
        f"`{report['priors']['bayesian_group_lasso']}` (the rate from the prior predictive grid below).\n\n"
        "A posterior arm selects a relationship where its central 95% interval excludes zero; an estimator arm "
        "where its normal 95% interval does; a selection arm reports its selected set, refitted without penalty, "
        "so its intervals are conditional on the selection and a relationship it left out is an effect of zero "
        "with no interval. Type S and Type M errors are over the non-zero relationships an arm selected. The "
        "held-out gain is the test set's log predictive density over the base model's: posterior predictive for "
        "a sample, plug-in for a fit, by one estimator (`mantra held-out-density`).\n\n"
        f"![What each arm says of four relationships against the truth]"
        f"(assets/{evidence_tier.asset_name('posteriors', 'png', mode)})\n\n"
        f"![Metrics by arm and cell](assets/{evidence_tier.asset_name('metrics', 'png', mode)})\n\n"
        "![Prior predictive sparsity over each prior's hyperparameter](assets/prior_grid.png)"
    )


def sbc_table(layer, mode):
    path = evidence_tier.report_path(layer / "reports", "sbc", mode)
    if not path.exists():
        return "Not run."
    sbc = read_json(path)
    rows = []
    for name, arm in sbc["arms"].items():
        outside = [q for q, u in arm["uniformity"].items() if not u["passes"]]
        tested = sbc["mode"] == "full"
        rows.append([name, arm["family"], arm["optimizer"], f"{arm['ranked']} of {arm['replicates']}",
                     arm["unqualified"], arm["divergences"], arm["failed_transitions_or_proposals"],
                     (", ".join(f"`{q}`" for q in outside) or "none") if tested else "not tested at this size"])
    figures = "\n\n".join(
        f"![Calibration, {family}](assets/{evidence_tier.asset_name('sbc_' + family, 'png', mode)})"
        for family in ("rhs", "bgl") if any(a["family"] == family for a in sbc["arms"].values()))
    return table(["arm", "prior", "sampler", "ranked", "unqualified", "divergences",
                  "failed transitions or proposals", "quantities outside the band"], rows) + "\n\n" + figures


STAN_PRIORS = [("as exported: variances flat", "stan", ["gibbs_base", "gibbs_truth"], ["nuts_base", "nuts_truth"]),
               ("inverse-gamma on each variance", "stan_variance", ["gibbs_base_variance", "gibbs_truth_variance"], [])]


def stan_rows(stan):
    """One row per dataset and prior of `reports/stan.json`: what each sampler says of the effects
    of size one, and the largest difference between Stan and MANTRA over every coefficient."""
    out = []
    for dataset in stan["datasets"]:
        arms, truth = dataset["arms"], dataset["truth"]
        large = [pair for pair, effect in truth.items() if abs(abs(effect) - 1.0) < 1e-9]

        def mean_large(arm):
            return float(np.mean([arms[arm]["quantities"][p]["mean"] * np.sign(truth[p]) for p in large]))

        def selected(arm):
            return sum(arms[arm]["quantities"][p]["selected"] for p in large)

        for prior, reference, gibbs, nuts in STAN_PRIORS:
            ours = [a for a in gibbs + nuts if a in arms]
            difference = max(abs(arms[reference]["quantities"][p]["mean"] - arms[a]["quantities"][p]["mean"])
                             / arms[reference]["quantities"][p]["sd"] for a in ours for p in truth)
            out.append({
                "design": "sizes balanced over parameters" if dataset["cell"].endswith("_balanced") else "as the study generates",
                "replicate": dataset["replicate"], "prior": prior, "large": len(large),
                "stan": mean_large(reference), "gibbs": [mean_large(a) for a in gibbs],
                "nuts": [mean_large(a) for a in nuts if a in arms],
                "stan_selected": selected(reference), "gibbs_selected": selected(gibbs[0]),
                "difference": float(difference),
                "omega_cl": [arms[reference]["quantities"]["omega_CL"]["mean"], arms[gibbs[0]]["quantities"]["omega_CL"]["mean"]],
                "stan_divergences": arms[reference]["divergences"],
                "stan_r_hat": max(q["r_hat"] for q in arms[reference]["quantities"].values()),
                "pairs": [(arms[reference]["quantities"][p]["mean"], arms[gibbs[0]]["quantities"][p]["mean"],
                           arms[gibbs[1]]["quantities"][p]["mean"]) for p in truth]})
    return out


def stan_table(layer):
    stan = read_json(layer / "reports" / "stan.json")
    rows = [[r["design"], r["replicate"], r["prior"], number(r["stan"], 2),
             " / ".join(number(v, 2) for v in r["gibbs"]),
             " / ".join(number(v, 2) for v in r["nuts"]) or "not run",
             f"{r['stan_selected']} / {r['gibbs_selected']} of {r['large']}",
             f"{number(r['omega_cl'][0], 2)} / {number(r['omega_cl'][1], 2)}", number(r["difference"], 2),
             f"{r['stan_divergences']}, {number(r['stan_r_hat'], 3)}"] for r in stan_rows(stan)]
    versions = stan["versions"]
    return (f"CmdStan {versions['cmdstan']} through cmdstanpy {versions['cmdstanpy']}.\n\n"
            + table(["design", "dataset", "prior on the variances", "Stan: mean of the size-1 effects",
                     "Gibbs, from the base fit / from the truth", "NUTS, from the base fit / from the truth",
                     "selected, Stan / Gibbs", "clearance variance, Stan / Gibbs",
                     "largest difference over the 40 coefficients, in Stan's posterior SDs",
                     "Stan divergences, largest R-hat"], rows)
            + "\n\n![Stan against MANTRA](assets/stan.png)")


def stan_figure(layer, path):
    """Every coefficient's posterior mean, MANTRA's Gibbs sampler against Stan, a panel per design and prior."""
    import matplotlib.pyplot as plt
    import dashboard_style as style
    style.use()
    rows = stan_rows(read_json(layer / "reports" / "stan.json"))
    panels = sorted({(r["design"], r["prior"]) for r in rows}, key=lambda k: (k[0] != "as the study generates", k[1] != STAN_PRIORS[0][0]))
    figure, axes = plt.subplots(1, len(panels), figsize=(4.0 * len(panels), 4.2), squeeze=False, sharex=True, sharey=True)
    for axis, panel in zip(axes[0], panels):
        axis.plot([-1.3, 1.3], [-1.3, 1.3], color=style.TEXT_MUTED, linewidth=0.8)
        for r in rows:
            if (r["design"], r["prior"]) != panel:
                continue
            pairs = np.array(r["pairs"])
            axis.plot(pairs[:, 0], pairs[:, 1], marker="o", linestyle="", markersize=4, color=style.SERIES[0],
                      alpha=0.7, label="Gibbs from the base fit" if r["replicate"] == 0 else None)
            axis.plot(pairs[:, 0], pairs[:, 2], marker="x", linestyle="", markersize=4, color=style.SERIES[1],
                      alpha=0.7, label="Gibbs from the truth" if r["replicate"] == 0 else None)
        axis.set_title(f"{panel[0]}\n{panel[1]}", fontsize=9)
        axis.set_xlabel("Stan: posterior mean of a coefficient")
    axes[0][0].set_ylabel("MANTRA: posterior mean of the same coefficient")
    axes[0][0].legend(loc="upper left", fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def blocks(report, layer, mode):
    out = {"design": design_text(report, mode), "metrics": metric_tables(report),
           "coverage": coverage_table(report), "paired": paired_table(report),
           "bank": bank_table(report), "samplers": sampler_table(report), "lasso": lasso_table(report),
           "sbc": sbc_table(layer, mode)}
    if mode == "full":
        # The comparison with Stan is on demand only: it has no smoke tier.
        out["stan"] = stan_table(layer)
    return out


def gaussian_kde(draws, grid):
    draws = np.asarray(draws)
    sd = np.std(draws, ddof=1)
    iqr = np.subtract(*np.quantile(draws, [0.75, 0.25]))
    h = 0.9 * min(sd, iqr / 1.34 if iqr > 0 else sd) * len(draws) ** -0.2 or 1e-3
    z = (grid[:, None] - draws[None, :]) / h
    return np.exp(-0.5 * z * z).sum(axis=1) / (len(draws) * h * np.sqrt(2 * np.pi))


def posteriors_figure(report, path):
    import matplotlib.pyplot as plt
    import dashboard_style as style
    style.use()
    firsts = [r for r in report["replicates"] if r["replicate"] == 0 and "direct_rhs_gibbs" in r["arms"]]
    if not firsts:
        return
    if len(firsts) > 4:
        # The whole grid is the tables'; the figure shows the cells where half the effects are real.
        firsts = [r for r in firsts if abs(r["share"] - 0.5) < 1e-9]
    arms = [a for a in LABEL if any(a in r["arms"] for r in firsts)]
    pairs = sorted({p for r in firsts for p in r["arms"]["direct_rhs_gibbs"]["focus_draws"]})
    colour = {"posterior": style.SERIES[0], "sampling_law": style.SERIES[1], "post_selection": style.SERIES[2]}
    fig, axes = plt.subplots(len(firsts), len(pairs), figsize=(3.6 * len(pairs), 0.42 * len(arms) * len(firsts) + 1.8),
                             squeeze=False, sharey=True)
    truth_of = {c["cell"]: c["truth"] for c in report["cells"]}
    for row, r in enumerate(firsts):
        for col, pair in enumerate(pairs):
            axis = axes[row][col]
            truth = truth_of[r["cell"]][pair]["effect"]
            axis.axvline(truth, color=style.TEXT_LIGHT, linewidth=1.0, linestyle="--")
            axis.axvline(0.0, color=style.GRID_COLOR, linewidth=0.8)
            for k, name in enumerate(arms):
                arm = r["arms"].get(name)
                y = len(arms) - 1 - k
                if not arm or pair not in arm.get("estimates", {}):
                    continue
                e = arm["estimates"][pair]
                c = colour[arm["kind"]]
                draws = arm.get("focus_draws", {}).get(pair)
                if draws:
                    grid = np.linspace(min(draws), max(draws), 120)
                    density = gaussian_kde(draws, grid)
                    axis.fill_between(grid, y, y + 0.8 * density / density.max(), color=c, alpha=0.35, linewidth=0)
                if e.get("lower") is not None:
                    axis.plot([e["lower"], e["upper"]], [y, y], color=c, linewidth=1.6)
                axis.plot([e["estimate"]], [y], marker="o" if e.get("selected") else "o", markersize=4.5,
                          color=c, markerfacecolor=c if e.get("selected") else style.BG_CARD)
            axis.set_title(f"{pair.replace('_i~', ' by ')}, truth {truth:g}" + (f"\n{r['cell']}" if col == 0 else "\n"),
                           fontsize=9)
            axis.set_yticks(range(len(arms)))
            axis.set_yticklabels([LABEL[a] for a in reversed(arms)], fontsize=8)
            axis.tick_params(axis="x", labelsize=8)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Patch(color=colour["posterior"], alpha=0.5, label="posterior (density, 95% interval)"),
               Line2D([], [], color=colour["sampling_law"], linewidth=1.6, label="estimate and its normal 95% interval"),
               Line2D([], [], color=colour["post_selection"], linewidth=1.6,
                      label="estimate after selection (interval conditional on it)"),
               Line2D([], [], color=style.TEXT_MUTED, marker="o", linestyle="", label="selected"),
               Line2D([], [], color=style.TEXT_MUTED, marker="o", markerfacecolor=style.BG_CARD, linestyle="",
                      label="not selected"),
               Line2D([], [], color=style.TEXT_LIGHT, linestyle="--", linewidth=1.0, label="truth")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.09 if len(firsts) == 1 else 0.05, 1, 1))
    fig.savefig(path, dpi=110)
    plt.close(fig)


LPD_FLOOR = -1000.0
GRID_ARMS = ["direct_rhs_gibbs", "direct_bgl_gibbs", "exact_ffem", "native_frem", "scm_plus", "cossac", "lasso"]


def metrics_grid_figure(report, path):
    """The full tier's figure: a column per sparsity (and the reduced grid), sample size along x."""
    import matplotlib.pyplot as plt
    import dashboard_style as style
    style.use()
    cells, kinds = report["cells"], report["arms"]
    colour = {"posterior": style.SERIES[0], "sampling_law": style.SERIES[1], "post_selection": style.SERIES[2]}
    marker = dict(zip(GRID_ARMS, ["o", "s", "X", "*", "D", "^", "v"]))
    line = dict(zip(GRID_ARMS, ["-", "--", "-", "--", "-", "--", ":"]))
    columns = sorted({(c.get("effect_scale", 1.0), c["share_nonzero"]) for c in cells}, key=lambda k: (-k[0], k[1]))
    rows = [("mse", "mean-square error", "log"), ("type_1", "Type 1 error", None), ("type_2", "Type 2 error", None),
            ("lpd", f"held-out gain over base (nats)\nvalues below {LPD_FLOOR:g} drawn at {LPD_FLOOR:g}", "symlog")]
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(3.4 * len(columns), 12), sharex=True, sharey="row",
                             squeeze=False)
    for j, (scale, share) in enumerate(columns):
        mine = sorted((c for c in cells if c.get("effect_scale", 1.0) == scale and c["share_nonzero"] == share),
                      key=lambda c: c["subjects"])
        for i, (key, title, axis_scale) in enumerate(rows):
            axis = axes[i][j]
            for k, arm in enumerate(GRID_ARMS):
                values = []
                for c in mine:
                    m = next((m for m in c["metrics"] if m["arm"] == arm), None)
                    v = None if m is None else (m["lpd_gain_over_null"]["mean"] if key == "lpd" else m[key])
                    if key == "lpd" and v is not None:
                        v = max(v, LPD_FLOOR)
                    values.append(np.nan if v is None else v)
                axis.plot(np.arange(len(mine)) + (k - 3) * 0.04, values, marker=marker[arm], linestyle=line[arm],
                          color=colour[kinds[arm]], markersize=6, linewidth=1.0, label=LABEL[arm])
            if axis_scale == "log":
                axis.set_yscale("log")
            elif axis_scale == "symlog":
                axis.set_yscale("symlog", linthresh=10.0)
                axis.axhline(0.0, color=style.TEXT_MUTED, linewidth=0.8)
            axis.set_xticks(range(len(mine)))
            axis.set_xticklabels([f"n={c['subjects']}" for c in mine])
            if j == 0:
                axis.set_ylabel(title, fontsize=9)
            if i == 0:
                axis.set_title(f"{int(round(100 * share))}% non-zero" + ("" if scale == 1.0 else f", effects x{scale:g}"),
                               fontsize=10)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(GRID_ARMS), frameon=False, fontsize=9,
               title="teal posterior, orange estimator, purple selection; a missing point is an arm with no "
                     "successful run in the cell (the tables count them)", title_fontsize=8.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def metrics_figure(report, path):
    if len(report["cells"]) > 1:
        return metrics_grid_figure(report, path)
    import matplotlib.pyplot as plt
    import dashboard_style as style
    style.use()
    panels = [("bias", "bias"), ("mse", "mean-square error"), ("type_1", "Type 1 error"), ("type_2", "Type 2 error"),
              ("type_s", "Type S error"), ("type_m", "Type M (exaggeration)"), ("lpd", "held-out gain over base (nats)")]
    cells = report["cells"]
    arms = [a for a in LABEL if any(m["arm"] == a and m["bias"] is not None for c in cells for m in c["metrics"])]
    kinds = report["arms"]
    colour = {"posterior": style.SERIES[0], "sampling_law": style.SERIES[1], "post_selection": style.SERIES[2]}
    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "p"]
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.2), squeeze=False)
    x = np.arange(len(cells))
    for axis, (key, title) in zip(axes.flat, panels):
        for k, arm in enumerate(arms):
            values = []
            for c in cells:
                m = next(m for m in c["metrics"] if m["arm"] == arm)
                values.append(m["lpd_gain_over_null"]["mean"] if key == "lpd" else m[key])
            if all(v is None for v in values):
                continue
            axis.plot(x + (k - len(arms) / 2) * 0.05, [np.nan if v is None else v for v in values],
                      marker=markers[k % len(markers)], markersize=5, linewidth=0.9, color=colour[kinds[arm]],
                      alpha=0.9, label=LABEL[arm])
        axis.set_xticks(x)
        axis.set_xticklabels([f"n={c['subjects']}\n{int(round(100 * c['share_nonzero']))}%{scaled(c, True)}" for c in cells], fontsize=8)
        axis.set_title(title, fontsize=10)
        if key == "type_m":
            axis.axhline(1.0, color=style.TEXT_MUTED, linewidth=0.8)
        elif key in ("bias", "lpd"):
            axis.axhline(0.0, color=style.TEXT_MUTED, linewidth=0.8)
    legend_axis = axes.flat[-1]
    legend_axis.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    legend_axis.legend(handles, labels, loc="center", frameon=False, fontsize=9,
                       title="cells: subjects, share non-zero\nteal posterior, orange estimator, purple selection",
                       title_fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    layer = root / LAYER
    report = read_json(evidence_tier.report_path(layer / "reports", "study", args.mode))
    rendered = blocks(report, layer, args.mode)
    if args.check:
        evidence_tier.check_readme_blocks(layer, args.mode, rendered, TITLE, RECIPE,
                                          f"render_covariates_bayesian.py . --mode {args.mode}")
        return
    (layer / "assets").mkdir(exist_ok=True)
    posteriors_figure(report, evidence_tier.asset_path(layer / "assets", "posteriors", "png", args.mode))
    metrics_figure(report, evidence_tier.asset_path(layer / "assets", "metrics", "png", args.mode))
    if args.mode == "full":
        stan_figure(layer, layer / "assets" / "stan.png")
    path = evidence_tier.splice_readme_blocks(layer, args.mode, rendered, TITLE, RECIPE)
    print(f"wrote {path.relative_to(root)}")


if __name__ == "__main__":
    main()
