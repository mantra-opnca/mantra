#!/usr/bin/env python3
"""Render `validation/neural_calibration/README.md`'s tables and figures from
`reports/neural_calibration.json` (issue #103). `--check` writes nothing and fails when the page is
out of date. `--report PATH --assets DIR` draws a preview's figures (no page).

    python3 validation/scripts/render_neural_calibration.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

ARMS = (("network", "network (weights held)"), ("mechanistic", "mechanistic"))
SLICE_UNITS = {"CRCL": "mL/min", "WT": "kg"}


def ok(entries):
    return [e for e in entries if e["status"] == "ok"]


def band(summary, n):
    return summary["band"][str(n)]


def grid_label(point):
    return f"WT {point['WT']:g}, CRCL {point['CRCL']:g}" + (
        f", AGE {point['AGE']:g}, ALB {point['ALB']:g}" if point["AGE"] != 52.5 else "")


# ---------------------------------------------------------------------------------------------- figures


def figure_coverage(report, path, plt, style):
    summary = report["summary"]
    n, nb = len(report["data_sets"]), len(report["bootstrap"])
    parameters = list(summary["parameters"]["mechanistic"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 6.5),
                                      gridspec_kw={"width_ratios": [1, 1]})
    colors = {"network": style.TEAL, "mechanistic": style.ORANGE}
    markers = {"network": "o", "mechanistic": "s"}
    for ax, names, count, getter, title in (
            (left, parameters, n,
             lambda arm, name: summary["parameters"][arm].get(name, {}).get("covered"),
             f"90% Wald intervals of the parameters, {n} data sets"),
            (right, [grid_label(p) for p in report["grid"]], nb,
             lambda arm, k: summary["learned_curve"][arm]["covered"][k],
             f"90% bootstrap intervals of typical CL, {nb} data sets")):
        lo, hi = band(summary, count)
        ax.axvspan(lo / count, hi / count, color=style.TEXT_MUTED, alpha=0.15, lw=0,
                   label="consistent with 0.9 (95% binomial region)")
        ax.axvline(0.9, color=style.TEXT_MUTED, lw=0.8, ls=":")
        y = np.arange(len(names))
        for j, (arm, label) in enumerate(ARMS):
            values = [getter(arm, k if ax is right else name) for k, name in enumerate(names)]
            xs = [v / count for v in values if v is not None]
            ys = [y[k] + (j - 0.5) * 0.28 for k, v in enumerate(values) if v is not None]
            ax.scatter(xs, ys, color=colors[arm], marker=markers[arm], s=36, zorder=3,
                       label=label)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(-0.02, 1.02)
        ax.set_xlabel("share of data sets whose interval covers the truth")
        ax.set_title(title, fontsize=10)
        ax.grid(True, axis="x")
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("How often the intervals cover the truth (the network's parameter intervals "
                 "hold its 31 weights at their estimates)", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    save(fig, path, plt)


def figure_curves(report, path, plt, style):
    with_slices = [item for item in report["bootstrap"]
                   if any("slices" in e for arm, _ in ARMS for e in ok(item[arm]))]
    data_sets = {d["r"]: d for d in report["data_sets"]}
    names = list(report["slices"])
    fig, axes = plt.subplots(len(names), max(len(with_slices), 1), figsize=(15, 8),
                             sharey="row", squeeze=False)
    for j, item in enumerate(with_slices):
        for i, name in enumerate(names):
            ax = axes[i, j]
            x = [p[name] for p in report["slices"][name]]
            for arm, color, label in (("mechanistic", style.ORANGE, "mechanistic"),
                                      ("network", style.TEAL, "network")):
                refits = np.array([e["slices"][name] for e in ok(item[arm]) if "slices" in e])
                if len(refits):
                    lo, hi = np.quantile(refits, [0.05, 0.95], axis=0)
                    ax.fill_between(x, lo, hi, color=color, alpha=0.25 if arm == "network"
                                    else 0.18, lw=0, label=f"{label}: 90% bootstrap band")
                fitted = data_sets[item["r"]][arm]
                if fitted["status"] == "ok" and "slices" in fitted:
                    ax.plot(x, fitted["slices"][name], color=color, lw=1.4,
                            ls="-" if arm == "network" else "--", label=f"{label}: fit")
            ax.plot(x, report["slice_truth"][name], color=style.TEXT_LIGHT, lw=2.0,
                    label="truth", zorder=5)
            ax.set_xlabel(f"{name} ({SLICE_UNITS[name]})")
            ax.grid(True)
            if i == 0:
                ax.set_title(f"data set {item['r']}", fontsize=10)
        for i in range(len(names)):
            axes[i, 0].set_ylabel("typical CL (L/h)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("Typical clearance on two slices (CRCL at WT 70 kg; WT at CRCL 90 mL/min; AGE and "
                 "ALB at their middles), with each data set's subject-bootstrap band", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    save(fig, path, plt)


def figure_pit(report, path, plt, style):
    prediction = report["summary"]["prediction"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
    colors = {"truth": style.TEXT_LIGHT, "network": style.TEAL, "mechanistic": style.ORANGE}
    for ax, arm in zip(axes, ("truth", "network", "mechanistic")):
        counts = np.array(prediction[arm]["histogram"], dtype=float)
        density = counts / counts.sum() * len(counts) if counts.sum() else counts
        edges = np.linspace(0.0, 1.0, len(counts) + 1)
        ax.bar(edges[:-1], density, width=np.diff(edges), align="edge", color=colors[arm],
               alpha=0.6, edgecolor=colors[arm], label="held-out observations")
        ax.axhline(1.0, color=style.TEXT_MUTED, lw=1.0, ls="--", label="uniform")
        ax.set_title(f"{arm}: 90% interval coverage "
                     f"{prediction[arm]['mean_coverage']:.3f}", fontsize=10)
        ax.set_xlabel("PIT of the observation under the model's simulation")
        ax.grid(True, axis="y")
    axes[0].set_ylabel("density")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Held-out observations' probability integral transforms, pooled over the data sets "
                 "(the truth at its own parameters is the reference)", fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    save(fig, path, plt)


def save(fig, path, plt):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Date": None} if str(path).endswith(".svg") else None,
                dpi=None if str(path).endswith(".svg") else 100)
    plt.close(fig)


FIGURES = (("neural_calibration_coverage", figure_coverage),
           ("neural_calibration_curves", figure_curves),
           ("neural_calibration_pit", figure_pit))


def figures(report, assets, extension):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import dashboard_style as style

    style.use()
    for stem, draw in FIGURES:
        draw(report, assets / f"{stem}.{extension}", plt, style)


# ---------------------------------------------------------------------------------------------- tables


def gates_table(report):
    summary, declared = report["summary"], report["predeclared"]["gates"]
    n, nb = len(report["data_sets"]), len(report["bootstrap"])
    lo, hi = band(summary, n)
    prediction = summary["prediction"]

    def outside(arm):
        return [f"{k} {v['covered']}" for k, v in summary["parameters"][arm].items()
                if not lo <= v["covered"] <= hi]

    mech_out = outside("mechanistic")
    net_out = outside("network")
    blo, bhi = band(summary, nb)
    curve = summary["learned_curve"]["network"]["covered"]
    rows = [
        ["K0 harness", f"truth's held-out coverage {prediction['truth']['mean_coverage']:.3f}; "
         + (f"mechanistic outside {lo}-{hi} of {n}: " + ", ".join(mech_out) if mech_out
            else f"every mechanistic interval in {lo}-{hi} of {n}")],
        ["C1 conditional parameters", (f"outside {lo}-{hi} of {n}: " + ", ".join(net_out))
         if net_out else f"every shared parameter in {lo}-{hi} of {n}"],
        ["C2 learned curve", f"network bootstrap coverage {min(curve)} to {max(curve)} of {nb} "
         f"over the grid (region {blo}-{bhi})"],
        ["C3 prediction", f"network {prediction['network']['mean_coverage']:.3f} against the "
         f"truth's {prediction['truth']['mean_coverage']:.3f}"],
    ]
    keys = ("K0_harness", "C1_conditional_parameters", "C2_learned_curve", "C3_prediction")
    for row, key in zip(rows, keys):
        row.insert(1, declared[key])
        row.append("pass" if summary["gates"][key] else "FAIL")
    return table(["gate", "declared", "measured", "verdict"], [":---", ":---", ":---", ":---"],
                 rows)


def parameters_table(report):
    summary = report["summary"]["parameters"]
    rows = []
    for name, mech in summary["mechanistic"].items():
        net = summary["network"].get(name)
        row = [name, f"{mech['truth']:g}"]
        for entry in (net, mech):
            if entry is None:
                row += ["-", "-"]
                continue
            row += [f"{entry['covered']}/{entry['of']}"
                    + (f" ({entry['missing']} missing)" if entry["missing"] else ""),
                    f"{entry['mean_estimate']:.4g}" if entry["mean_estimate"] is not None
                    else "-"]
        row.append(f"{net['interval_below_truth']} / {net['interval_above_truth']}"
                   if net else "-")
        rows.append(row)
    return table(["parameter", "truth", "network covers", "network mean estimate",
                  "mechanistic covers", "mechanistic mean estimate",
                  "network misses: interval below / above the truth"],
                 [":---", "---:", "---:", "---:", "---:", "---:", "---:"], rows)


def curve_table(report):
    curve = report["summary"]["learned_curve"]
    rows = []
    for k, point in enumerate(report["grid"]):
        rows.append([grid_label(point), f"{report['grid_truth'][k]:.3f}",
                     f"{curve['network']['covered'][k]}/{curve['network']['of']}",
                     f"{curve['mechanistic']['covered'][k]}/{curve['mechanistic']['of']}"])
    return table(["grid point", "true typical CL (L/h)", "network covers",
                  "mechanistic covers"], [":---", "---:", "---:", "---:"], rows)


def fits_table(report):
    rows = []
    for arm, label in ARMS:
        fits = [d[arm] for d in report["data_sets"]]
        good = ok(fits)
        stops = {}
        for e in good:
            stops[e["stop"]] = stops.get(e["stop"], 0) + 1
        qualified = sum(1 for e in good if e.get("uncertainty", {}).get("qualified"))
        refits = [e for item in report["bootstrap"] for e in item[arm]]
        refit_stops = {}
        for e in ok(refits):
            refit_stops[e["stop"]] = refit_stops.get(e["stop"], 0) + 1
        rows.append([
            label, f"{len(good)}/{len(fits)}",
            ", ".join(f"{k} {v}" for k, v in sorted(stops.items())),
            f"{qualified}/{len(good)}",
            f"{np.median([e['seconds'] for e in good]):.1f}" if good else "-",
            f"{len(ok(refits))}/{len(refits)}",
            ", ".join(f"{k} {v}" for k, v in sorted(refit_stops.items())),
            f"{np.median([e['seconds'] for e in ok(refits)]):.1f}" if ok(refits) else "-"])
    return table(["arm", "data-set fits", "stops", "uncertainty qualified", "median s",
                  "bootstrap refits", "refit stops", "refit median s"],
                 [":---", "---:", ":---", "---:", "---:", "---:", ":---", "---:"], rows)


def findings(report):
    summary = report["summary"]
    n, nb = len(report["data_sets"]), len(report["bootstrap"])
    lo, hi = band(summary, n)
    prediction = summary["prediction"]
    lines = []
    for arm, label in ARMS:
        entries = summary["parameters"][arm]
        low = sorted(((v["covered"], k) for k, v in entries.items() if v["covered"] < lo))
        high = sorted(((v["covered"], k) for k, v in entries.items() if v["covered"] > hi))
        text = f"- **{label}, parameter intervals:** "
        if not low and not high:
            text += f"every assessed parameter covers in the region ({lo} to {hi} of {n})."
        else:
            parts = []
            if low:
                parts.append("under-cover " + ", ".join(f"{k} {c}/{n}" for c, k in low))
            if high:
                parts.append("over-cover " + ", ".join(f"{k} {c}/{n}" for c, k in high))
            text += "; ".join(parts) + f" (region {lo} to {hi})."
        lines.append(text)
    for arm, label in ARMS:
        curve = summary["learned_curve"][arm]
        worst = int(np.argmin(curve["covered"]))
        failed = sum(curve["failed_refits"])
        lines.append(f"- **{label}, learned curve:** bootstrap intervals cover the true typical "
                     f"CL at {min(curve['covered'])} to {max(curve['covered'])} of {nb} data sets "
                     f"over the grid, least at {grid_label(report['grid'][worst])}; "
                     f"{failed} failed refits.")
    lines.append("- **Held-out 90% prediction intervals** cover "
                 + ", ".join(f"{arm} {prediction[arm]['mean_coverage']:.3f}"
                             for arm in ("truth", "network", "mechanistic"))
                 + " of the observations, averaged over the data sets.")
    nll = [d["network"]["held_out_nll"] - d["mechanistic"]["held_out_nll"]
           for d in report["data_sets"]
           if d["network"]["status"] == "ok" and d["mechanistic"]["status"] == "ok"]
    if nll:
        lines.append(f"- **Held-out marginal NLL, network minus mechanistic:** median "
                     f"{np.median(nll):.1f}, range {min(nll):.1f} to {max(nll):.1f}.")
    return "\n".join(lines)


def bias(report):
    """Per grid point and arm: the data-set fits' mean typical CL against the truth, their spread
    over the bootstrap data sets, the bootstrap's own spread (the 90% band's width over 2 x 1.6449,
    averaged) and the misses by side. A bootstrap reproduces a fit's spread, not its bias."""
    truth = np.array(report["grid_truth"])
    used = {item["r"] for item in report["bootstrap"]}
    out = {}
    for arm, _ in ARMS:
        fits = np.array([d[arm]["grid"] for d in report["data_sets"]
                         if d["r"] in used and d[arm]["status"] == "ok"])
        bands = []
        for item in report["bootstrap"]:
            refits = np.array([e["grid"] for e in ok(item[arm])])
            if len(refits):
                bands.append(np.quantile(refits, [0.05, 0.95], axis=0))
        bands = np.array(bands)
        out[arm] = {"bias": fits.mean(axis=0) / truth - 1, "spread": fits.std(axis=0) / truth,
                    "bootstrap": ((bands[:, 1] - bands[:, 0]) / (2 * 1.6448536269514722)).mean(
                        axis=0) / truth,
                    "below": (bands[:, 1] < truth).sum(axis=0),
                    "above": (bands[:, 0] > truth).sum(axis=0)}
    return out


def bias_table(report):
    values = bias(report)
    rows = []
    for k, point in enumerate(report["grid"]):
        row = [grid_label(point)]
        for arm, _ in ARMS:
            v = values[arm]
            row += [f"{100 * v['bias'][k]:+.1f}%", f"{100 * v['spread'][k]:.1f}%",
                    f"{100 * v['bootstrap'][k]:.1f}%", f"{v['below'][k]} / {v['above'][k]}"]
        rows.append(row)
    head = []
    for arm, label in ARMS:
        head += [f"{label}: mean fit vs truth", f"{label}: SD over data sets",
                 f"{label}: bootstrap SD", f"{label}: band below / above truth"]
    return table(["grid point"] + head, [":---"] + ["---:"] * len(head), rows)


def carried(report):
    """The checkpoint carried from an earlier revision, when it was."""
    carry = report.get("checkpoint_carried_from")
    if not carry:
        return "Every fit ran at the report's revision."
    return (f"The run's checkpoint was carried from revision `{carry['head'][:8]}`, where all "
            f"but {len(carry['computed_at_head'])} of its fits ran; between the two revisions "
            f"only {', '.join(f'`{c}`' for c in carry['changed'])} changed. The "
            f"{len(carry['computed_at_head'])} fits computed at the report's revision "
            f"(`{report['provenance']['head'][:8]}`) are "
            + ", ".join(f"`{k}`" for k in carry["computed_at_head"]) + ".")


def check_reading(report):
    """What the page's reading states, held against the report it reads."""
    values, curve = bias(report), report["summary"]["learned_curve"]
    network, mechanistic = values["network"], values["mechanistic"]
    ratio = network["bootstrap"] / network["spread"]
    assert ((0.9 <= ratio) & (ratio <= 1.4)).all(), ratio
    worst = np.array(curve["network"]["covered"]) < 25
    assert worst.any() and (np.abs(network["bias"][worst]) > network["bootstrap"][worst]).all()
    standard_error = mechanistic["spread"] / np.sqrt(len(report["bootstrap"]))
    assert (np.abs(mechanistic["bias"]) < 2.5 * standard_error).all(), mechanistic["bias"]
    assert (np.abs(mechanistic["bias"]) < 0.02).all(), mechanistic["bias"]
    crcl = np.array([p["CRCL"] for p in report["grid"]])
    assert (network["bias"][crcl == 60] < 0).all() and (network["bias"][crcl <= 20] > 0.1).all()
    covered = curve["mechanistic"]["covered"]
    assert sum(not (32 <= c <= 39) for c in covered) == 2 and min(covered) >= 29, covered
    ratio = mechanistic["bootstrap"] / mechanistic["spread"]
    assert ((0.8 <= ratio) & (ratio < 1.05)).all(), ratio


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--report", help="a preview's report; draws its figures and no page")
    parser.add_argument("--assets", help="where a preview's figures go")
    args = parser.parse_args()
    if args.report:
        report = json.loads(Path(args.report).read_text())
        figures(report, Path(args.assets), "png")
        for block in (gates_table, parameters_table, curve_table, bias_table, fits_table,
                      findings):
            print(block(report))
        return
    layer = Path(args.root) / "validation" / "neural_calibration"
    path = layer / "reports" / "neural_calibration.json"
    if not path.exists():
        print(f"{path} is not written yet; nothing to render")
        return
    report = json.loads(path.read_text())
    assert report["provenance"]["working_tree_dirty"] is False and not report["preview"]
    check_reading(report)
    blocks = {"gates": gates_table(report), "parameters": parameters_table(report),
              "curve": curve_table(report), "bias": bias_table(report),
              "fits": fits_table(report), "carried": carried(report),
              "findings": findings(report)}
    if not args.check:
        figures(report, layer / "assets", "svg")
    render(layer / "README.md", blocks, args.check,
           "python3 validation/scripts/render_neural_calibration.py .")


if __name__ == "__main__":
    main()
