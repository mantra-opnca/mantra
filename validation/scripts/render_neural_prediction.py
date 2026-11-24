#!/usr/bin/env python3
"""Render `validation/neural_prediction/README.md`'s tables and figures from
`reports/neural_prediction.json` (issue #103). `--check` writes nothing and fails when the page is
out of date. `--report PATH --assets DIR` draws a preview's figures (no page).

    python3 validation/scripts/render_neural_prediction.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from network_eval import evaluate  # noqa: E402
from readme_blocks import render, table  # noqa: E402

COVARIATES = (("WT", "kg", 45.0, 115.0), ("AGE", "a", 20.0, 85.0),
              ("CRCL", "mL/min", 15.0, 150.0), ("ALB", "g/L", 28.0, 50.0))
REFERENCE = {"WT": 70.0, "AGE": 52.5, "CRCL": 90.0, "ALB": 39.0}
SLICES = (("CRCL", "mL/min", 2.0, 185.0), ("WT", "kg", 30.0, 130.0), ("AGE", "a", 4.0, 101.0))
CV = {"cv30": "30%", "cv10": "10%", "cv3": "3%"}


def ok(entries):
    return [e for e in entries if e["status"] == "ok"]


def true_cl(wt, crcl):
    return 4.0 * (wt / 70.0) ** 0.75 * (0.3 + 0.7 * crcl ** 2 / (55.0 ** 2 + crcl ** 2))


def typical_cl(entry, grid):
    """Typical CL (every random effect zero) of a fitted covariate model on `grid`."""
    p = entry["parameters"]
    if "networks" in entry:
        model = {"parameters": [{"id": k, "value": v} for k, v in p.items()],
                 "networks": entry["networks"]}
        x = np.stack([grid[name] for name, *_ in COVARIATES], axis=1)
        return p["CL"] * evaluate(model, "EFF", x)[:, 0]
    if "F0" in p:
        return p["CL"] * (grid["WT"] / 70) ** p["THETA_WT"] * (
            p["F0"] + (1 - p["F0"]) * grid["CRCL"] ** 2 / (p["C50"] ** 2 + grid["CRCL"] ** 2))
    return p["CL"] * (grid["WT"] / 70) ** p["THETA_WT"] * (grid["CRCL"] / 90) ** p["THETA_CRCL"]


def slice_grid(name, lo, hi):
    x = np.linspace(lo, hi, 300)
    grid = {n: np.full_like(x, REFERENCE[n]) for n in REFERENCE}
    grid[name] = x
    return x, grid


def held_grid(report):
    rows = np.array(report["covariate"]["held_out_covariates"])
    return {name: rows[:, i] for i, (name, *_) in enumerate(COVARIATES)}


def rms_error(report, entry):
    grid = held_grid(report)
    truth = true_cl(grid["WT"], grid["CRCL"])
    return float(np.sqrt(np.mean((typical_cl(entry, grid) / truth - 1) ** 2)))


def spread(report, entries):
    grid = held_grid(report)
    truth = true_cl(grid["WT"], grid["CRCL"])
    if len(entries) < 2:
        return None
    curves = np.array([typical_cl(e, grid) for e in entries])
    return float(np.mean(np.std(curves, axis=0) / truth))


def elimination_rate(entry, truth, amounts, renal):
    """Typical elimination rate per amount in central (1/h), the central-peripheral exchange
    aside."""
    p = entry["parameters"] if entry else truth
    rate = p["CL"] / p["V1"] * amounts
    if entry and "networks" in entry:
        model = {"parameters": [{"id": k, "value": v} for k, v in p.items()],
                 "networks": entry["networks"]}
        x = np.stack([amounts, np.full_like(amounts, renal)], axis=1)
        rate = rate - evaluate(model, "FLUX", x)[:, 0]
    elif "VMAX" in p:
        rate = rate + p["VMAX"] * np.sqrt(renal / 60) * amounts / (p["KMA"] + amounts)
    return rate / amounts


# ---------------------------------------------------------------------------------------------- figures


def figure_learned(report, path, plt, style):
    arms = report["covariate"]["arms"]
    columns = [("seeds", "penalty sd 1, five seeds"),
               ("validated_penalty",
                f"penalty sd {report['covariate']['validation']['chosen_sd']:g} (chosen on held-out "
                "subjects), five seeds"),
               ("n1000", "1000 subjects, penalty sd 1, five seeds")]
    training = np.array(report["covariate"]["training_covariates"])
    fig, axes = plt.subplots(len(SLICES), len(columns), figsize=(15, 10.5), sharey="row")
    for j, (arm, title) in enumerate(columns):
        for i, (name, unit, lo, hi) in enumerate(SLICES):
            ax = axes[i, j]
            x, grid = slice_grid(name, lo, hi)
            column = [n for n, *_ in COVARIATES].index(name)
            seen = training[:, column]
            ax.axvspan(seen.min(), seen.max(), color=style.TEXT_MUTED, alpha=0.08, lw=0)
            ax.plot(x, true_cl(grid["WT"], grid["CRCL"]), color=style.TEXT_LIGHT, lw=2.4,
                    label="truth", zorder=5)
            for k, entry in enumerate(ok(arms[arm])):
                ax.plot(x, typical_cl(entry, grid), color=style.TEAL, lw=1.1,
                        label="network fits" if k == 0 else None)
            if j == 0:
                for arm_name, label, color, dash in (("mechanistic", "mechanistic form",
                                                      style.ORANGE, "--"),
                                                     ("power_law", "power law", style.PURPLE, ":")):
                    for entry in ok(arms[arm_name]):
                        ax.plot(x, typical_cl(entry, grid), color=color, lw=1.6, ls=dash,
                                label=label)
            ax.set_xlabel(f"{name} ({unit})")
            ax.grid(True)
            if i == 0:
                ax.set_title(title, fontsize=10)
        for i in range(len(SLICES)):
            axes[i, 0].set_ylabel("typical CL (L/h)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Typical clearance on slices through each covariate, the others at their reference "
                 "(shaded: the training data's range; AGE has no true effect)", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    save(fig, path, plt)


def figure_ladder(report, path, plt, style):
    ladder = report["covariate"]["ladder"]
    fig, axes = plt.subplots(len(SLICES), len(ladder), figsize=(14, 10), sharey="row")
    for j, (level, data) in enumerate(ladder.items()):
        for i, (name, unit, lo, hi) in enumerate(SLICES):
            ax = axes[i, j]
            x, grid = slice_grid(name, lo, hi)
            ax.plot(x, true_cl(grid["WT"], grid["CRCL"]), color=style.TEXT_LIGHT, lw=2.4,
                    label="truth")
            for k, entry in enumerate(ok(data["fits"])):
                ax.plot(x, typical_cl(entry, grid), color=style.TEAL, lw=1.2,
                        label="network fits" if k == 0 else None)
            ax.set_xlabel(f"{name} ({unit})")
            ax.grid(True)
            if i == 0:
                ax.set_title(f"clearance variability {CV[level]} CV", fontsize=10)
        for i in range(len(SLICES)):
            axes[i, 0].set_ylabel("typical CL (L/h)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Same 200-subject design, network, penalty and optimizer: only the clearance "
                 "variability changes", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    save(fig, path, plt)


def figure_held_out(report, path, plt, style):
    cov = report["covariate"]
    truth = np.array(cov["truth"]["typical"])
    arms = [("mechanistic", "mechanistic form", style.ORANGE),
            ("power_law", "power law", style.PURPLE),
            ("seeds", "network, sd 1", style.TEAL),
            ("validated_penalty", "network, validated sd", style.BLUE)]
    short = {"mechanistic": "mechanistic", "power_law": "power law", "seeds": "sd 1 seed",
             "validated_penalty": "validated seed"}
    fig, axes = plt.subplots(1, 5, figsize=(19, 4.4))
    limit = [0, truth.max() * 1.1]
    for ax, (arm, title, color) in zip(axes[:4], arms):
        for entry in ok(cov["arms"][arm]):
            ax.scatter(truth, entry["typical"], s=4, alpha=0.35, color=color)
        ax.plot(limit, limit, color=style.TEXT_MUTED, lw=1)
        ax.set_xlim(limit)
        ax.set_ylim(limit)
        ax.set_xlabel("true typical prediction (mg/L)")
        ax.set_title(title, fontsize=10)
        ax.grid(True)
    axes[0].set_ylabel("fitted typical prediction (mg/L)")
    ax = axes[4]
    labels, values, colors = [], [], []
    for arm, title, color in arms:
        for k, entry in enumerate(ok(cov["arms"][arm])):
            labels.append(f"{short[arm]} {k + 1}" if len(cov["arms"][arm]) > 1 else short[arm])
            values.append(entry["held_out_nll"] - cov["truth"]["held_out_nll"])
            colors.append(color)
    ax.bar(range(len(values)), values, color=colors)
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(labels, rotation=60, fontsize=8)
    ax.set_title("held-out -log L minus the truth's", fontsize=10)
    ax.grid(True, axis="y")
    fig.suptitle("100 held-out subjects: each record's typical prediction against the truth's",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, path, plt)


def figure_rate(report, path, plt, style):
    dyn = report["dynamics"]
    truth = dyn["truth"]["parameters"]
    amounts = np.geomspace(0.3, 1000, 400)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, renal in zip(axes, (40.0, 100.0)):
        ax.axvspan(0.3, 450, color=style.TEXT_MUTED, alpha=0.08, lw=0)
        ax.plot(amounts, elimination_rate(None, truth, amounts, renal), color=style.TEXT_LIGHT,
                lw=2.4, label="truth (linear + saturable)")
        for k, entry in enumerate(ok(dyn["arms"]["network"])):
            ax.plot(amounts, elimination_rate(entry, truth, amounts, renal), color=style.TEAL,
                    lw=1.2, label="linear + network fits" if k == 0 else None)
        for arm, label, color, dash in (("mechanistic", "mechanistic form", style.ORANGE, "--"),
                                        ("linear", "linear only", style.PURPLE, ":")):
            for entry in ok(dyn["arms"][arm]):
                ax.plot(amounts, elimination_rate(entry, truth, amounts, renal), color=color,
                        lw=1.6, ls=dash, label=label)
        ax.set_xscale("log")
        ax.set_title(f"renal function {renal:.0f} mL/min", fontsize=10)
        ax.set_xlabel("central amount (mg); shaded: amounts the training doses reach")
        ax.grid(True)
    axes[0].set_ylabel("elimination rate per amount in central (1/h)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, path, plt)


def figure_dynamics_prediction(report, path, plt, style):
    dyn = report["dynamics"]
    grid = np.arange(0, 24.0001, 0.25)
    panels = [("held_out", 30.0), ("held_out", 120.0), ("held_out", 400.0),
              ("extrapolation", 1000.0)]
    fig = plt.figure(figsize=(16, 8))
    spec = fig.add_gridspec(2, 4)
    arms = [("network", "linear + network", style.TEAL, "-"),
            ("mechanistic", "mechanistic form", style.ORANGE, "--"),
            ("linear", "linear only", style.PURPLE, ":")]
    for k, (name, dose) in enumerate(panels):
        ax = fig.add_subplot(spec[0, k])
        subjects = sorted(dyn["truth"][name]["curves"])
        chosen = [s for s, d in zip(subjects, dyn["doses"][name]) if d == dose]
        for arm, label, color, dash in arms:
            for e, entry in enumerate(ok(dyn["arms"][arm])):
                for i, subject in enumerate(chosen):
                    true = np.array(dyn["truth"][name]["curves"][subject])
                    fitted = np.array(entry[name]["curves"][subject])
                    keep = grid > 0.1
                    ax.plot(grid[keep], 100 * (fitted[keep] / true[keep] - 1), color=color,
                            ls=dash, lw=0.9, alpha=0.8,
                            label=label if k == 0 and e == 0 and i == 0 else None)
        ax.axhline(0, color=style.TEXT_LIGHT, lw=1)
        ax.set_ylim(-60, 60)
        ax.set_title(("held out" if name == "held_out" else "beyond training")
                     + f", {dose:.0f} mg ({len(chosen)} subjects)", fontsize=10)
        ax.set_xlabel("time (h)")
        ax.grid(True)
    fig.axes[0].set_ylabel("typical prediction error vs the truth's (%)")
    for k, name in enumerate(("held_out", "extrapolation")):
        ax = fig.add_subplot(spec[1, 2 * k:2 * k + 2])
        labels, values, colors = [], [], []
        for arm, label, color, _ in arms:
            for e, entry in enumerate(ok(dyn["arms"][arm])):
                labels.append(f"{label} {e + 1}" if arm == "network" else label)
                values.append(entry[name]["nll"] - dyn["truth"][name]["nll"])
                colors.append(color)
        ax.barh(range(len(values)), values, color=colors)
        ax.set_yticks(range(len(values)))
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xscale("symlog", linthresh=10)
        ax.set_title(("held-out subjects" if name == "held_out" else "1000 mg subjects")
                     + ": -log L minus the truth's", fontsize=10)
        ax.grid(True, axis="x")
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, path, plt)


def save(fig, path, plt):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Date": None} if str(path).endswith(".svg") else None,
                dpi=None if str(path).endswith(".svg") else 100)
    plt.close(fig)


FIGURES = (("neural_learned_effect", figure_learned), ("neural_variability_ladder", figure_ladder),
           ("neural_held_out_covariate", figure_held_out), ("neural_dynamics_rate", figure_rate),
           ("neural_dynamics_prediction", figure_dynamics_prediction))


def figures(report, assets, extension):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import dashboard_style as style

    style.use()
    for stem, draw in FIGURES:
        draw(report, assets / f"{stem}.{extension}", plt, style)


# ---------------------------------------------------------------------------------------------- tables


def expectations(report):
    cov, dyn = report["covariate"], report["dynamics"]
    cv3 = ok(cov["ladder"]["cv3"]["fits"])
    e1 = [rms_error(report, e) for e in cv3]
    e2 = spread(report, ok(cov["arms"]["validated_penalty"]))
    e3 = [e["held_out"]["nll"] - dyn["truth"]["held_out"]["nll"] for e in ok(dyn["arms"]["network"])]
    rows = [
        ["E1 smooth given signal", "RMS error of typical CL at 3% IIV: "
         + ", ".join(f"{v:.1%}" for v in e1),
         "met" if e1 and len(e1) == len(cov["ladder"]["cv3"]["fits"]) and max(e1) <= 0.05
         else "missed"],
        ["E2 validated penalty", f"between-seed spread {e2:.2%}" if e2 is not None else "-",
         "met" if e2 is not None and e2 < 0.01 else "missed"],
        ["E3 dynamics in range", "held-out NLL above the truth's: "
         + ", ".join(f"{v:.1f}" for v in e3),
         "met" if e3 and len(e3) == len(dyn["arms"]["network"]) and max(e3) <= 5 else "missed"],
    ]
    return table(["expectation", "measured", "verdict"], [":---", ":---", ":---"], rows)


def fits_table(report):
    rows = []
    cov, dyn = report["covariate"], report["dynamics"]
    groups = [(f"covariate {arm}", entries) for arm, entries in cov["arms"].items()]
    groups += [(f"covariate IIV {CV[level]}", data["fits"]) for level, data in cov["ladder"].items()]
    groups += [(f"dynamics {arm}", entries) for arm, entries in dyn["arms"].items()]
    for name, entries in groups:
        for k, entry in enumerate(entries):
            if entry["status"] != "ok":
                rows.append([name, k + 1, entry["status"], "-", "-", entry["seconds"], "-", "-"])
                continue
            if name.startswith("dynamics"):
                nll = entry["held_out"]["nll"] - dyn["truth"]["held_out"]["nll"]
                error = "-"
            elif "IIV" in name:
                # Scored on the 30% held-out subjects, a lower-variability fit's NLL says nothing.
                nll, error = None, f"{rms_error(report, entry):.1%}"
            else:
                nll = (entry["held_out_nll"] - cov["truth"]["held_out_nll"]
                       if "held_out_nll" in entry else None)
                error = f"{rms_error(report, entry):.1%}"
            rows.append([name, k + 1, entry["stop"], entry["iterations"], entry["seconds"],
                         f"{nll:.1f}" if nll is not None else "-", error, entry["uncertainty"]])
    return table(["arm", "fit", "stop", "iterations", "seconds", "held-out NLL minus truth's",
                  "RMS error of typical CL", "uncertainty"],
                 [":---", "---:", ":---", "---:", "---:", "---:", "---:", ":---"], rows)


def optima(entries, tolerance=1e-7):
    """The fits grouped by objective (relative `tolerance`), lowest first: a group is one optimum
    reached from several seeds, its networks equal up to a relabelling of hidden units."""
    groups = []
    for k, entry in enumerate(entries):
        for group in groups:
            if abs(entry["objective"] - group[0][1]["objective"]) <= tolerance * abs(entry["objective"]):
                group.append((k + 1, entry))
                break
        else:
            groups.append([(k + 1, entry)])
    return sorted(groups, key=lambda g: g[0][1]["objective"])


def largest_weight_difference(group):
    """Largest difference between the same-named weights of two fits in a group: nonzero where
    one optimum was reached as different weight vectors."""
    names = [k for k in group[0][1]["parameters"] if k.startswith("EFF_")]
    return max((abs(a["parameters"][n] - b["parameters"][n])
                for (_, a) in group for (_, b) in group for n in names), default=0.0)


def findings(report):
    """The page's measured statements, computed here so the prose cannot outlive the run."""
    cov, dyn = report["covariate"], report["dynamics"]
    truth_nll = cov["truth"]["held_out_nll"]
    lines = []

    network = [e for arm in ("seeds", "data_replicates", "validated_penalty", "n1000")
               for e in ok(cov["arms"][arm])]
    network += [e for data in cov["ladder"].values() for e in ok(data["fits"])]
    stops = {}
    for entry in network:
        stops[entry["stop"]] = stops.get(entry["stop"], 0) + 1
    lines.append("- **Stops.** Of the covariate network fits, "
                 + ", ".join(f"{n} stopped `{s}`" for s, n in sorted(stops.items(), key=lambda x: -x[1]))
                 + ".")

    for arm, label in (("seeds", "penalty sd 1"), ("validated_penalty", "penalty sd 0.3"),
                       ("n1000", "1000 subjects")):
        groups = optima(ok(cov["arms"][arm]))
        parts = []
        for group in groups:
            seeds = ", ".join(str(k) for k, _ in group)
            entry = group[0][1]
            parts.append(f"seed{'s' if len(group) > 1 else ''} {seeds} at {entry['objective']:.3f} "
                         f"(held-out NLL {entry['held_out_nll'] - truth_nll:+.1f}, "
                         f"RMS {rms_error(report, entry):.1%})")
        shared = [g for g in groups if len(g) > 1]
        weights = max((largest_weight_difference(g) for g in shared), default=0.0)
        lines.append(f"- **{label}: {len(groups)} distinct optima from five seeds**, lowest objective "
                     f"first: " + "; ".join(parts) + "."
                     + (f" Fits sharing an optimum agree in objective to 1e-7 while their weights "
                        f"differ by up to {weights:.2f}." if shared else ""))

    grid = held_grid(report)
    t = true_cl(grid["WT"], grid["CRCL"])
    worst = None
    for entry in ok(cov["arms"]["seeds"]):
        rel = typical_cl(entry, grid) / t - 1.0
        j = int(np.argmax(np.abs(rel)))
        if worst is None or abs(rel[j]) > abs(worst[0]):
            worst = (rel[j], j)
    rel, j = worst
    corner = ", ".join(f"{name} {grid[name][j]:.0f} {unit}" for name, unit, *_ in COVARIATES)
    inside = all(lo <= grid[name][j] <= hi for name, _, lo, hi in COVARIATES)

    def there(arm):
        errors = [typical_cl(e, grid)[j] / t[j] - 1.0 for e in ok(cov["arms"][arm])]
        return (f"{errors[0]:+.0%}" if len(errors) == 1
                else f"{min(errors):+.0%} to {max(errors):+.0%}")

    lines.append(f"- **The worst held-out subject under penalty sd 1** ({corner}) has its typical CL "
                 f"off by {rel:+.0%} at worst across the five seeds; each of its covariates is "
                 f"{'inside' if inside else 'outside'} the training design's range. There the "
                 f"mechanistic fit is off by {there('mechanistic')}, the power law by "
                 f"{there('power_law')}, the penalty sd 0.3 fits by {there('validated_penalty')} and "
                 f"the 1000-subject fits by {there('n1000')}.")

    truth = dyn["truth"]["parameters"]
    amounts = np.geomspace(0.3, 1000.0, 400)
    low, high = [], []
    for renal in (40.0, 100.0):
        true_rate = elimination_rate(None, truth, amounts, renal)
        for entry in ok(dyn["arms"]["network"]):
            ratio = elimination_rate(entry, truth, amounts, renal) / true_rate
            low.append(ratio[0])
            high.append(np.abs(ratio[amounts >= 5.0] - 1.0).max())
    lines.append(f"- **The learned elimination rate** is within {max(high):.0%} of the truth's from "
                 f"5 mg to 1000 mg in central at renal function 40 and 100 mL/min, and "
                 f"{min(low):.1f} to {max(low):.1f} times it at 0.3 mg.")

    def excess(arm, split):
        return [e[split]["nll"] - dyn["truth"][split]["nll"] for e in ok(dyn["arms"][arm])]

    for split, label in (("held_out", "held-out subjects at the training doses"),
                         ("extrapolation", "subjects at 1000 mg")):
        net = excess("network", split)
        lines.append(f"- **NLL above the truth's, {label}:** mechanistic "
                     f"{excess('mechanistic', split)[0]:.1f}, network {min(net):.1f} to {max(net):.1f}, "
                     f"linear {excess('linear', split)[0]:.1f}.")
    return "\n".join(lines)


def validation_table(report):
    scores = report["covariate"]["validation"]["scores"]
    best = min(v for v in scores.values() if v is not None)
    rows = [[k, f"{v:.2f}" if v is not None else "-",
             f"{v - best:+.2f}" if v is not None else "-"] for k, v in scores.items()]
    return table(["penalty sd", "mean validation NLL (50 subjects)", "relative to the best"],
                 ["---:", "---:", "---:"], rows)


# ---------------------------------------------------------------------------------------------- optimizers

OPTIMIZERS = (("lbfgs", "L-BFGS (recorded)"), ("rtr", "RTR"),
              ("joint-simultaneous", "joint-simultaneous"), ("bfgs", "BFGS"), ("rbfgs", "RBFGS"))
OPTIMIZER_ARMS = (("seeds", "penalty sd 1"), ("validated_penalty", "validated penalty"))


def optimizer_entries(comparison, reference, arm):
    """{optimizer: entries by seed} for a covariate arm, L-BFGS's from the recorded study and cut
    to the seeds the comparison ran."""
    found = comparison["covariate"]["arms"].get(arm, {})
    seeds = max((len(v) for v in found.values()), default=0)
    return {"lbfgs": reference["covariate"]["arms"][arm][:seeds], **found}


def ode_entries(comparison, reference):
    return {"lbfgs": reference["dynamics"]["arms"]["network"][:1], **comparison["dynamics"]["arms"]}


def gradient_stop(entry):
    return entry["status"] == "ok" and entry["stop"] in ("converged", "noise_floor")


def arm_lowest(entries):
    """The lowest objective any optimizer's fit of an arm reached."""
    return min(e["objective"] for group in entries.values() for e in ok(group))


def figure_optimizers(comparison, reference, path, plt, style):
    colors = dict(zip([o for o, _ in OPTIMIZERS],
                      (style.TEAL, style.ORANGE, style.PURPLE, style.BLUE, style.PINK)))
    fig = plt.figure(figsize=(16, 11))
    grid = fig.add_gridspec(3, len(OPTIMIZERS))
    x, slice_ = slice_grid("CRCL", 2.0, 185.0)
    for i, (arm, arm_title) in enumerate(OPTIMIZER_ARMS):
        entries = optimizer_entries(comparison, reference, arm)
        for j, (optimizer, title) in enumerate(OPTIMIZERS):
            ax = fig.add_subplot(grid[i, j])
            ax.plot(x, true_cl(slice_["WT"], slice_["CRCL"]), color=style.TEXT_LIGHT, lw=2.4,
                    label="truth", zorder=5)
            fits = entries.get(optimizer, [])
            for entry in ok(fits):
                ax.plot(x, typical_cl(entry, slice_), color=colors[optimizer], lw=1.1)
            missing = len(fits) - len(ok(fits))
            if missing or not fits:
                ax.text(0.97, 0.05, f"{missing} of {len(fits)} not fitted" if fits else "not run",
                        transform=ax.transAxes, ha="right", fontsize=9, color=style.TEXT_MUTED)
            ax.set_ylim(0, 7)
            ax.grid(True)
            ax.set_title(f"{title}, {arm_title}", fontsize=10)
            if j == 0:
                ax.set_ylabel("typical CL (L/h)")
            if i == 1:
                ax.set_xlabel("CRCL (mL/min)")
    # Objective above the lowest any fit of the arm reached.
    ax = fig.add_subplot(grid[2, 0:2])
    for a, (arm, arm_title) in enumerate(OPTIMIZER_ARMS):
        entries = optimizer_entries(comparison, reference, arm)
        lowest = arm_lowest(entries)
        for j, (optimizer, title) in enumerate(OPTIMIZERS):
            for entry in ok(entries.get(optimizer, [])):
                ax.scatter(j + (a - 0.5) * 0.3, entry["objective"] - lowest,
                           color=colors[optimizer], marker="o" if a == 0 else "s",
                           edgecolor="none" if gradient_stop(entry) else style.TEXT_LIGHT,
                           s=36, zorder=3)
    ax.axhline(0, color=style.TEXT_MUTED, lw=1)
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_ylim(-1e-4, None)
    ax.margins(y=0.2)
    ax.set_xticks(range(len(OPTIMIZERS)), ["L-BFGS", "RTR", "joint-simultaneous", "BFGS", "RBFGS"],
                  fontsize=9)
    ax.set_ylabel("objective above the arm's lowest")
    ax.set_title("circles: penalty sd 1; squares: validated penalty; outlined: no gradient stop",
                 fontsize=9)
    ax.grid(True)
    # Wall time per fit.
    ax = fig.add_subplot(grid[2, 2])
    for j, (optimizer, title) in enumerate(OPTIMIZERS):
        times = [e["seconds"] for arm, _ in OPTIMIZER_ARMS
                 for e in ok(optimizer_entries(comparison, reference, arm).get(optimizer, []))]
        ode = [e["seconds"] for e in ok(ode_entries(comparison, reference).get(optimizer, []))]
        ax.scatter([j] * len(times), times, color=colors[optimizer], s=20, marker="o")
        ax.scatter([j] * len(ode), ode, color=colors[optimizer], s=60, marker="^")
    ax.set_yscale("log")
    ax.set_xticks(range(len(OPTIMIZERS)), ["L-BFGS", "RTR", "joint", "BFGS", "RBFGS"], fontsize=9)
    ax.set_ylabel("seconds per fit")
    ax.set_title("fitted only; dots: covariate, triangles: dynamics", fontsize=9)
    ax.grid(True)
    # The dynamics fit's learned elimination rate.
    ax = fig.add_subplot(grid[2, 3:5])
    truth = reference["dynamics"]["truth"]["parameters"]
    amounts = np.geomspace(0.3, 1000, 400)
    ax.plot(amounts, elimination_rate(None, truth, amounts, 40.0), color=style.TEXT_LIGHT,
            lw=2.4, label="truth")
    for optimizer, title in OPTIMIZERS:
        for entry in ok(ode_entries(comparison, reference).get(optimizer, [])):
            if "networks" in entry:
                ax.plot(amounts, elimination_rate(entry, truth, amounts, 40.0),
                        color=colors[optimizer], lw=1.3, label=title)
    ax.set_xscale("log")
    ax.set_xlabel("central amount (mg), renal function 40 mL/min")
    ax.set_ylabel("elimination rate per amount (1/h)")
    ax.set_title("network in the dynamics, seed 1", fontsize=10)
    ax.legend(fontsize=9, frameon=False)
    ax.grid(True)
    fig.suptitle("The covariate and dynamics networks refitted by each optimizer (same data, model, "
                 "penalty and seeds as the L-BFGS fits); typical CL with the other covariates at reference; white: the truth", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, path, plt)


def optimizer_fits_table(comparison, reference):
    rows = []
    groups = [(f"covariate {arm}", optimizer_entries(comparison, reference, arm))
              for arm, _ in OPTIMIZER_ARMS] + [("dynamics", ode_entries(comparison, reference))]
    for group, entries in groups:
        for optimizer, title in OPTIMIZERS:
            for k, entry in enumerate(entries.get(optimizer, [])):
                base = entries["lbfgs"][k]
                if entry["status"] != "ok":
                    rows.append([group, title, str(k + 1), entry["status"], "", "", "", "",
                                 f"{entry['seconds']:.1f}"])
                    continue
                delta = entry["objective"] - base["objective"] if base["status"] == "ok" else None
                same = (delta is not None and abs(delta) <= 1e-7 * abs(base["objective"]))
                if group == "dynamics":
                    excess = (entry["held_out"]["nll"]
                              - reference["dynamics"]["truth"]["held_out"]["nll"])
                    measure = f"{excess:+.1f} NLL"
                else:
                    measure = f"{rms_error(reference, entry):.1%}"
                rows.append([group, title, str(k + 1), entry["stop"],
                             "" if optimizer == "lbfgs" else f"{delta:+.3g}",
                             "" if optimizer == "lbfgs" else ("yes" if same else "no"),
                             measure, str(entry["iterations"]), f"{entry['seconds']:.1f}"])
    return table(["arm", "optimizer", "seed", "stop", "objective minus L-BFGS's",
                  "L-BFGS's optimum", "held-out error", "iterations", "seconds"],
                 [":---", ":---", "---:", ":---", "---:", ":---", "---:", "---:", "---:"], rows)


def optimizer_expectations(comparison, reference):
    rtr = [(arm, k, e, optimizer_entries(comparison, reference, arm)["lbfgs"][k])
           for arm, _ in OPTIMIZER_ARMS
           for k, e in enumerate(optimizer_entries(comparison, reference, arm).get("rtr", []))]
    stopped = [r for r in rtr if gradient_stop(r[2])]
    o2 = [r[2]["objective"] - r[3]["objective"] - 1e-6 * abs(r[3]["objective"]) for r in stopped]
    rows = [["O1 gradient stop", f"rtr gradient-tested stops: {len(stopped)} of {len(rtr)}",
             "met" if len(rtr) == 10 and len(stopped) >= 8 else "missed"],
            ["O2 same or lower", "largest rtr objective above L-BFGS's (beyond 1e-6 relative): "
             + (f"{max(o2):+.3g}" if o2 else "no stopped fit"),
             "met" if o2 and max(o2) <= 0 else "missed"]]
    medians = []
    for arm, title in OPTIMIZER_ARMS:
        entries = optimizer_entries(comparison, reference, arm)
        pair = [float(np.median([rms_error(reference, e) for e in ok(entries.get(o, []))]))
                if ok(entries.get(o, [])) else None for o in ("rtr", "lbfgs")]
        medians.append((title, pair))
    rows.append(["O3 prediction", "; ".join(
        f"{title}: rtr {a:.1%}, L-BFGS {b:.1%}" if a is not None else f"{title}: no rtr fit"
        for title, (a, b) in medians),
        "met" if all(a is not None and abs(a - b) <= 0.01 for _, (a, b) in medians)
        else "missed"])
    return table(["expectation", "measured", "verdict"], [":---", ":---", ":---"], rows)


def same_objective(a, b, tolerance=1e-7):
    return abs(a - b) <= tolerance * abs(b)


def optimizer_findings(comparison, reference, joint_stops):
    """The comparison's measured statements, computed here so the prose cannot outlive the run."""
    lines = []
    arms = {arm: optimizer_entries(comparison, reference, arm) for arm, _ in OPTIMIZER_ARMS}
    titles = {o: t.replace(" (recorded)", "") for o, t in OPTIMIZERS}
    parts = []
    for optimizer, title in OPTIMIZERS:
        stops = {}
        for entries in arms.values():
            for e in entries.get(optimizer, []):
                key = e["stop"] if e["status"] == "ok" else e["status"]
                stops[key] = stops.get(key, 0) + 1
        parts.append(f"{titles[optimizer]} " + ", ".join(f"{n} `{s}`" for s, n in
                                             sorted(stops.items(), key=lambda x: -x[1])))
    lines.append("- **Stops over the ten covariate fits per optimizer:** " + "; ".join(parts) + ".")

    # Where a fit with no gradient stop ended, against the optima the gradient-tested fits reached.
    for optimizer in ("lbfgs", "bfgs"):
        short = [(arm, e) for arm, entries in arms.items()
                 for e in ok(entries.get(optimizer, [])) if e["stop"] == "no_step"]
        tested = {arm: [e["objective"] for group in entries.values() for e in group
                        if gradient_stop(e)] for arm, entries in arms.items()}
        at = sum(any(same_objective(e["objective"], t) for t in tested[arm]) for arm, e in short)
        lines.append(f"- **{titles[optimizer]}'s `no_step` stops are at optima:** {at} of "
                     f"{len(short)} end at an objective a gradient-tested fit of the same arm reached "
                     f"(within 1e-7 relative).")

    for (arm, arm_title) in OPTIMIZER_ARMS:
        entries = arms[arm]
        tested = [(o, e) for o, group in entries.items() for e in group if gradient_stop(e)
                  and o != "joint-simultaneous"]
        groups = optima([e for _, e in tested])
        lowest = groups[0][0][1]
        reach = []
        for optimizer, title in OPTIMIZERS:
            group = entries.get(optimizer, [])
            n = sum(e["status"] == "ok" and same_objective(e["objective"], lowest["objective"])
                    for e in group)
            reach.append(f"{titles[optimizer]} {n} of {len(group)}")
        errors = sorted(rms_error(reference, g[0][1]) for g in groups)
        lines.append(f"- **{arm_title}: the gradient-tested fits of RTR, BFGS and RBFGS reach "
                     f"{len(groups)} distinct optima**, spanning {groups[-1][0][1]['objective'] - lowest['objective']:.2f} "
                     f"in objective. The lowest is reached by " + ", ".join(reach)
                     + f"; its held-out RMS error is {rms_error(reference, lowest):.1%}, against "
                     f"{errors[0]:.1%} to {errors[-1]:.1%} over the optima.")

    gaps = []
    for arm, entries in arms.items():
        others = [e["objective"] for o, group in entries.items() if o != "joint-simultaneous"
                  for e in ok(group)]
        for e in entries.get("joint-simultaneous", []):
            if gradient_stop(e):
                gaps.append(min((e["objective"] - t for t in others if t < e["objective"]),
                                default=float("nan")))
    near = [g for g in gaps if g < 0.1]
    lines.append(f"- **joint-simultaneous's gradient stops are not the marginal optima:** {len(near)} "
                 f"of its {len(gaps)} converged covariate fits end {min(near):.4f} to {max(near):.4f} "
                 f"above the nearest objective another optimizer reached in the same arm"
                 + (f", the other{'s' if len(gaps) - len(near) > 1 else ''} "
                    + ", ".join(f"{g:.2f}" for g in gaps if g >= 0.1) + " above it" if
                    len(near) < len(gaps) else "") + ".")
    if joint_stops is not None:
        stops = joint_stops["stops"]
        finals = sorted({s["final_rejection"] for s in stops})
        trailing = sorted({r for s in stops for r in s["trailing_rejections"]} - set(finals))
        excess = []
        for s in stops:
            base = arms[s["arm"]]["lbfgs"][s["seed"] - 1]
            excess.append(s["objective"] - base["objective"])
        lines.append(f"- **joint-simultaneous's {len(stops)} short covariate stops** end on "
                     + ", ".join(f"`{f}`" for f in finals) + " after a run of trials refused as "
                     + ", ".join(f"`{r}`" for r in trailing) + f", with the gradient norm "
                     f"{min(s['gradient_norm'] for s in stops):.0f} to "
                     f"{max(s['gradient_norm'] for s in stops):.0f}, and objectives "
                     f"{min(excess):.2f} to {max(excess):.0f} above L-BFGS's at the same seed.")

    medians = []
    for optimizer, title in OPTIMIZERS:
        times = [e["seconds"] for entries in arms.values() for e in ok(entries.get(optimizer, []))]
        medians.append(f"{titles[optimizer]} {np.median(times):.1f} s")
    lines.append("- **Median seconds per covariate fit:** " + ", ".join(medians) + ".")

    dyn = ode_entries(comparison, reference)
    base = dyn["lbfgs"][0]
    truth_nll = comparison["dynamics"]["truth"]["held_out"]["nll"]
    parts = []
    for optimizer, title in OPTIMIZERS:
        e = dyn[optimizer][0]
        if e["status"] != "ok":
            parts.append(f"{titles[optimizer]} `{e['status']}` after {e['seconds'] / 60:.0f} min")
            continue
        delta = "" if optimizer == "lbfgs" else f", objective {e['objective'] - base['objective']:+.3f}"
        parts.append(f"{titles[optimizer]} `{e['stop']}` after {e['iterations']} iterations and "
                     f"{e['seconds'] / 60:.0f} min{delta}, held-out NLL "
                     f"{e['held_out']['nll'] - truth_nll:+.1f} above the truth's")
    lines.append("- **The network in the dynamics, seed 1:** " + "; ".join(parts) + ".")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--report", help="a preview's report; draws its figures and no page")
    parser.add_argument("--assets", help="where a preview's figures go")
    parser.add_argument("--optimizer-report",
                        help="with --report: an optimizer comparison preview's report as well")
    args = parser.parse_args()
    if args.report:
        report = json.loads(Path(args.report).read_text())
        if args.optimizer_report:
            comparison = json.loads(Path(args.optimizer_report).read_text())
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            import dashboard_style as style

            style.use()
            figure_optimizers(comparison, report, Path(args.assets) / "neural_optimizers.png",
                              plt, style)
            print(optimizer_expectations(comparison, report))
            print(optimizer_fits_table(comparison, report))
            return
        figures(report, Path(args.assets), "png")
        print(expectations(report))
        print(fits_table(report))
        print(findings(report))
        return
    layer = Path(args.root) / "validation" / "neural_prediction"
    path = layer / "reports" / "neural_prediction.json"
    if not path.exists():
        print(f"{path} is not written yet; nothing to render")
        return
    report = json.loads(path.read_text())
    blocks = {"expectations": expectations(report), "fits": fits_table(report),
              "validation": validation_table(report), "findings": findings(report)}
    comparison_path = layer / "reports" / "neural_prediction_optimizers.json"
    comparison = (json.loads(comparison_path.read_text()) if comparison_path.exists() else None)
    stops_path = layer / "reports" / "neural_prediction_joint_stops.json"
    joint_stops = json.loads(stops_path.read_text()) if stops_path.exists() else None
    if comparison is not None:
        if joint_stops is not None:
            # The stop record is of this comparison's run.
            assert joint_stops["comparison_provenance"] == comparison["provenance"]
        blocks.update({"optimizer_expectations": optimizer_expectations(comparison, report),
                       "optimizer_fits": optimizer_fits_table(comparison, report),
                       "optimizer_findings": optimizer_findings(comparison, report, joint_stops)})
    if not args.check:
        figures(report, layer / "assets", "svg")
        if comparison is not None:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            import dashboard_style as style

            figure_optimizers(comparison, report, layer / "assets" / "neural_optimizers.svg",
                              plt, style)
    render(layer / "README.md", blocks, args.check,
           "python3 validation/scripts/render_neural_prediction.py .")


if __name__ == "__main__":
    main()
