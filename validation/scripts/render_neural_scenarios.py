#!/usr/bin/env python3
"""Render `validation/neural_scenarios/README.md`'s tables and figures from
`reports/neural_scenarios.json` (issue #103). `--check` writes nothing and fails when the page is
out of date. `--report PATH --assets DIR` draws a preview's figures and prints its tables (no page).

    python3 validation/scripts/render_neural_scenarios.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

GATES = (
    ("hand_written", "H1", "objective of the hand-written network equals the network's, at the start and at the network fit's estimates, within 1e-12 relative"),
    ("hand_written", "H2", "held-out NLL of the hand-written fit within 1% of the network fit's"),
    ("poor_start", "P1", "at least 4 of 5 poor-start fits stop on their own test"),
    ("poor_start", "P2", "at least 4 of 5 poor-start fits end no more than 1e-6 above the highest good-start optimum"),
    ("near_singular_omega", "N1", "every fit ends with a finite objective"),
    ("near_singular_omega", "N2", "Omega(ETA_V) below 0.01 in at least 4 of 5 fits"),
    ("near_singular_omega", "N3", "every fit's uncertainty step reports or names why it is unavailable"),
    ("crcl_extrapolation", "X1", "expectation: the network's held-out NLL excess exceeds the mechanistic model's on at least 4 of 5"),
    ("crcl_extrapolation", "X2", "expectation: the network's typical CL at CRCL 130 is further from the truth than the mechanistic model's on at least 4 of 5"),
    ("ode_bottleneck_fit", "O1", "the fit records gradient_realization network_reverse"),
    ("ode_bottleneck_fit", "O2", "the fit stops on its own test within 3600 s"),
)
OWN = ("converged", "noise_floor", "no_step")


def sd_label(sd):
    return "none" if sd is None else f"{sd:g}"


def verdict(name, passed):
    if name.startswith("X"):
        return "met" if passed else "missed"
    return "pass" if passed else "FAIL"


# ---------------------------------------------------------------------------------------------- figures


def stage_curves(report):
    """Mean learned CRCL slice per Stage A arm."""
    out = {}
    for entry in report["penalty_and_size"]:
        if entry["status"] == "ok":
            out.setdefault((entry["width"], entry["penalty_sd"]), []).append(entry["crcl_slice"])
    return {k: np.array(v) for k, v in out.items()}


def figure_stage(report, path, plt, style):
    curves = stage_curves(report)
    crcl = [p["CRCL"] for p in report["predeclared_slice"]]
    truth = np.array(report["truth_crcl_slice"])
    top = 2.5 * float(truth.max())
    widths = sorted({w for w, _ in curves if w != "mechanistic"})
    sds = sorted({sd for w, sd in curves if w != "mechanistic"}, key=lambda s: (s is None, s or 0))
    fig, axes = plt.subplots(len(widths), len(sds), figsize=(max(3.0 * len(sds) + 1, 9.0), 2.6 * len(widths) + 1),
                             sharex=True, sharey=True, squeeze=False)
    mech = curves.get(("mechanistic", None))
    for i, w in enumerate(widths):
        for j, sd in enumerate(sds):
            ax = axes[i, j]
            ax.plot(crcl, truth, color=style.TEXT_LIGHT, lw=2.0, label="truth", zorder=5)
            if mech is not None:
                ax.plot(crcl, np.median(mech, axis=0), color=style.ORANGE, lw=1.2, ls="--",
                        label="mechanistic: median fit")
            c = curves.get((w, sd))
            if c is not None:
                lo, hi = np.quantile(c, [0.05, 0.95], axis=0)
                ax.fill_between(crcl, np.minimum(lo, top), np.minimum(hi, top), color=style.TEAL,
                                alpha=0.22, lw=0, label="network: 5-95% of fits")
                ax.plot(crcl, np.median(c, axis=0), color=style.TEAL, lw=1.5,
                        label="network: median fit")
                if np.any(c > top):
                    ax.text(0.97, 0.95, f"{int(np.any(c > top, axis=1).sum())} fit(s) above the axis",
                            transform=ax.transAxes, ha="right", va="top", fontsize=8,
                            color=style.TEXT_MUTED)
            ax.set_ylim(0.0, top)
            ax.grid(True)
            if i == 0:
                ax.set_title(f"penalty sd {sd_label(sd)}", fontsize=10)
            if j == 0:
                ax.set_ylabel(f"width {w}\ntypical CL (L/h)")
            if i == len(widths) - 1:
                ax.set_xlabel("CRCL (mL/min)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Stage A: learned typical CL against CRCL (WT 70 kg), by width and penalty, "
                 f"20 data sets each (axis cut at {top:.1f} L/h)", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    save(fig, path, plt)


def figure_bias(report, path, plt, style):
    CAP = 1000.0  # percent; a larger value is drawn at the cap and labelled
    rows = [r for r in report["gates"]["stage_a"] if r["width"] != "mechanistic"]
    mech = next((r for r in report["gates"]["stage_a"] if r["width"] == "mechanistic"), None)
    sds = sorted({r["penalty_sd"] for r in rows}, key=lambda s: (s is None, s or 0))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True)
    panels = (("largest_bias", 5.0, "5% (the declared bias bound)",
               "largest |mean bias| over the grid (%)", "bias"),
              ("largest_sd", 10.0, "10% (the declared SD bound)",
               "largest SD over data sets (%)", "spread"))
    for ax, (key, bound, bound_label, ylabel, title) in zip(axes, panels):
        for k, w in enumerate(sorted({r["width"] for r in rows})):
            ys = [next((r[key] for r in rows if r["width"] == w and r["penalty_sd"] == sd),
                       np.nan) for sd in sds]
            ys = np.array(ys) * 100
            ax.plot(range(len(sds)), np.minimum(ys, CAP), marker="o", color=style.SERIES[k % 5],
                    lw=1.5, label=f"network, width {w}")
            for x, y in enumerate(ys):
                if y > CAP:
                    ax.annotate(f"{y:.1e}%", (x, CAP), xytext=(-4, -14), textcoords="offset points",
                                ha="right", fontsize=8, color=style.SERIES[k % 5])
        if mech is not None:
            ax.axhline(mech[key] * 100, color=style.ORANGE, ls="--", lw=1.2,
                       label="mechanistic (truth's form)")
        ax.axhline(bound, color=style.TEXT_MUTED, ls=":", lw=1.0, label=bound_label)
        ax.set_yscale("log")
        ax.set_ylim(top=CAP * 1.6)
        ax.set_xticks(range(len(sds)), [sd_label(s) for s in sds])
        ax.set_xlabel("weight penalty sd (normal(0, sd) on every weight's chart)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"worst {title} over the calibration grid", fontsize=10)
        ax.grid(True)
        ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.text(0.5, 0.005, f"Points above {CAP:.0f}% are drawn at it and labelled with their value.",
             ha="center", fontsize=8, color=style.TEXT_MUTED)
    fig.suptitle("Stage A: a tighter penalty trades spread for bias at every width", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    save(fig, path, plt)


def figure_extrapolation(report, path, plt, style):
    rows = report["arms"]["crcl_extrapolation"]
    crcl = [p["CRCL"] for p in report["predeclared_slice"]]
    truth = np.array(report["truth_crcl_slice"])
    fig, axes = plt.subplots(1, len(rows), figsize=(max(3.2 * len(rows) + 1, 8.0), 3.8),
                             sharey=True, squeeze=False)
    for ax, row in zip(axes[0], rows):
        ax.axvspan(30.0, 100.0, color=style.TEXT_MUTED, alpha=0.12, lw=0,
                   label="training CRCL range")
        ax.plot(crcl, truth, color=style.TEXT_LIGHT, lw=2.0, label="truth", zorder=5)
        for arm, color, ls in (("mechanistic", style.ORANGE, "--"), ("network", style.TEAL, "-")):
            if row[arm]["status"] == "ok":
                ax.plot(crcl, row[arm]["crcl_slice"], color=color, ls=ls, lw=1.5, label=arm)
        ax.set_title(f"data set {row['data_set']}", fontsize=10)
        ax.set_xlabel("CRCL (mL/min)")
        ax.grid(True)
    axes[0, 0].set_ylabel("typical CL (L/h)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Trained on CRCL 30-100 mL/min (shaded), scored at 100-150 (WT 70 kg)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.1, 1, 0.92))
    save(fig, path, plt)


def save(fig, path, plt):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Date": None} if str(path).endswith(".svg") else None,
                dpi=None if str(path).endswith(".svg") else 100)
    plt.close(fig)


FIGURES = (("neural_scenarios_stage_a", figure_stage),
           ("neural_scenarios_bias", figure_bias),
           ("neural_scenarios_extrapolation", figure_extrapolation))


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
    g = report["gates"]
    rows = [[name, arm.replace("_", " "), text, verdict(name, g[name])] for arm, name, text in GATES]
    unbiased = [r for r in g["stage_a"] if r["width"] != "mechanistic" and r["answers"]]
    rows.append(["A", "penalty and size",
                 "a network arm unbiased (|mean bias| <= 2 SE or <= 5%) and steady (SD over data "
                 "sets <= 10%) at every grid point",
                 ", ".join(f"width {r['width']}, sd {sd_label(r['penalty_sd'])}" for r in unbiased)
                 or "none"])
    return table(["gate", "arm", "declared", "verdict"], [":---", ":---", ":---", ":---"], rows)


def fit_cell(e):
    if e["status"] != "ok":
        return e["status"]
    return f"{e['objective']:.4f} ({e['stop']}, {e['iterations']} its, {e['seconds']:.0f} s)"


def hand_table(report):
    rows = []
    for row in report["arms"]["hand_written"]:
        rows.append([row["data_set"], f"{row['start_gap']:.1e}",
                     f"{row['estimate_gap']:.1e}" if "estimate_gap" in row else "-",
                     fit_cell(row["network"]), fit_cell(row["hand"]),
                     f"{row.get('network_held_out', float('nan')):.2f}",
                     f"{row.get('hand_held_out', float('nan')):.2f}"])
    return table(["data set", "objective gap at start", "objective gap at the network's estimates",
                  "network fit (MAP)", "hand-written fit (MAP)", "network held-out NLL",
                  "hand-written held-out NLL"], [":---"] + ["---:"] * 6, rows)


def poor_table(report):
    arm = report["arms"]["poor_start"]
    rows = [[s, fit_cell(arm["good"][s]), fit_cell(arm["poor"][s])] for s in sorted(arm["good"])]
    return table(["network seed", "good start", "poor start (weights x3, CL 12)"],
                 [":---", "---:", "---:"], rows)


def singular_table(report):
    rows = []
    for r, e in sorted(report["arms"]["near_singular_omega"].items(), key=lambda kv: int(kv[0])):
        rows.append([r, fit_cell(e),
                     f"{e['omega'][1][1]:.2e}" if e["status"] == "ok" else "-",
                     (e["uncertainty"]["status"] + ("" if e["uncertainty"]["status"] != "ok" else
                                                    (", qualified" if e["uncertainty"]["qualified"]
                                                     else ", unqualified")))
                     if e["status"] == "ok" else "-"])
    return table(["data set", "fit (MAP)", "estimated Omega(ETA_V) (truth 4e-4)", "uncertainty"],
                 [":---", "---:", "---:", ":---"], rows)


def extrapolation_table(report):
    rows = []
    for row in report["arms"]["crcl_extrapolation"]:
        cells = [row["data_set"]]
        for arm in ("network", "mechanistic"):
            e = row[arm]
            cells.append(f"{e['held_out'] - row['truth_held_out']:+.1f}" if e["status"] == "ok"
                         else e["status"])
        rows.append(cells)
    return table(["data set", "network held-out NLL above the truth's",
                  "mechanistic held-out NLL above the truth's"], [":---", "---:", "---:"], rows)


def ode_line(report):
    e = report["arms"]["ode_bottleneck_fit"]
    if e["status"] != "ok":
        return f"The ODE-bottleneck fit ended `{e['status']}` after {e['seconds']:.0f} s."
    return (f"The ODE-bottleneck fit took {e['seconds']:.0f} s and {e['iterations']} iterations, "
            f"stopped `{e['stop']}` at objective {e['objective']:.4f}, with gradient realization "
            f"`{e['gradient_realization']}`.")


def stage_table(report):
    rows = []
    for r in report["gates"]["stage_a"]:
        rows.append([r["width"], sd_label(r["penalty_sd"]), f"{r['ok']} of {r['fits']}",
                     r["own_stops"], f"{r['largest_bias'] * 100:.1f}%",
                     f"{r['largest_sd'] * 100:.1f}%", "yes" if r["unbiased"] else "no",
                     "yes" if r["steady"] else "no"])
    return table(["arm (width)", "penalty sd", "fits ok", "own stops", "largest |mean bias|",
                  "largest SD over data sets", "unbiased", "steady"],
                 [":---", ":---", "---:", "---:", "---:", "---:", ":---", ":---"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--report", help="a preview's report; draws its figures and no page")
    parser.add_argument("--assets", help="where a preview's figures go")
    args = parser.parse_args()
    blocks_of = {"gates": gates_table, "hand": hand_table, "poor": poor_table,
                 "singular": singular_table, "extrapolation": extrapolation_table, "ode": ode_line,
                 "stage": stage_table}
    if args.report:
        report = json.loads(Path(args.report).read_text())
        figures(report, Path(args.assets), "png")
        for block in blocks_of.values():
            print(block(report), "\n")
        return
    layer = Path(args.root) / "validation" / "neural_scenarios"
    path = layer / "reports" / "neural_scenarios.json"
    if not path.exists():
        print(f"{path} is not written yet; nothing to render")
        return
    report = json.loads(path.read_text())
    assert report["provenance"]["working_tree_dirty"] is False and not report["preview"]
    blocks = {name: block(report) for name, block in blocks_of.items()}
    if not args.check:
        figures(report, layer / "assets", "svg")
    render(layer / "README.md", blocks, args.check,
           "python3 validation/scripts/render_neural_scenarios.py .")


if __name__ == "__main__":
    main()
