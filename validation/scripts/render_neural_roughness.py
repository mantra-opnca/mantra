#!/usr/bin/env python3
"""Render `validation/neural_roughness/README.md`'s tables and figures from
`reports/neural_roughness.json` (issue #103). `--check` writes nothing and fails when the page is
out of date. `--report PATH --assets DIR` draws a preview's figures and prints its tables (no page).

    python3 validation/scripts/render_neural_roughness.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

CAP = 1000.0  # percent; a larger value is drawn at the cap and labelled


def tau_label(tau):
    return "weight penalty only" if tau is None else f"tau {tau:g}"


def columns(report):
    """The arms of a width in drawing order: the weight penalty (tau infinite), then tau
    descending toward the strongest roughness."""
    taus = sorted({a["tau"] for a in report["arms"] if a["arm"] == "roughness"}, reverse=True)
    return [("weight_penalty", None)] + [("roughness", t) for t in taus]


def arm(report, kind, width, tau):
    return next((a for a in report["arms"]
                 if a["arm"] == kind and a["width"] == width and a["tau"] == tau), None)


# ---------------------------------------------------------------------------------------------- figures


def curves(report):
    out = {}
    for e in report["fits"]:
        if e["status"] == "ok":
            out.setdefault((e["arm"], e["width"], e["tau"]), []).append(e["crcl_slice"])
    return {k: np.array(v) for k, v in out.items()}


def save(fig, path, plt):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Date": None} if str(path).endswith(".svg") else None,
                dpi=None if str(path).endswith(".svg") else 100)
    plt.close(fig)


def figure_curves(report, path, plt, style):
    c = curves(report)
    crcl = [p["CRCL"] for p in report["predeclared_slice"]]
    truth = np.array(report["truth_crcl_slice"])
    top = 2.5 * float(truth.max())
    widths = sorted({a["width"] for a in report["arms"] if a["width"] is not None})
    cols = columns(report)
    fig, axes = plt.subplots(len(widths), len(cols),
                             figsize=(max(3.0 * len(cols) + 1, 9.0), 2.6 * len(widths) + 1),
                             sharex=True, sharey=True, squeeze=False)
    mech = c.get(("mechanistic", None, None))
    for i, w in enumerate(widths):
        for j, (kind, tau) in enumerate(cols):
            ax = axes[i, j]
            ax.plot(crcl, truth, color=style.TEXT_LIGHT, lw=2.0, label="truth", zorder=5)
            if mech is not None:
                ax.plot(crcl, np.median(mech, axis=0), color=style.ORANGE, lw=1.2, ls="--",
                        label="mechanistic: median fit")
            fits = c.get((kind, w, tau))
            if fits is not None:
                lo, hi = np.quantile(fits, [0.05, 0.95], axis=0)
                ax.fill_between(crcl, np.minimum(lo, top), np.minimum(hi, top), color=style.TEAL,
                                alpha=0.22, lw=0, label="network: 5-95% of fits")
                ax.plot(crcl, np.median(fits, axis=0), color=style.TEAL, lw=1.5,
                        label="network: median fit")
                above = int(np.any(fits > top, axis=1).sum())
                if above:
                    ax.text(0.97, 0.95, f"{above} fit(s) above the axis", transform=ax.transAxes,
                            ha="right", va="top", fontsize=8, color=style.TEXT_MUTED)
            ax.set_ylim(0.0, top)
            ax.grid(True)
            if i == 0:
                ax.set_title(tau_label(tau), fontsize=10)
            if j == 0:
                ax.set_ylabel(f"width {w}\ntypical CL (L/h)")
            if i == len(widths) - 1:
                ax.set_xlabel("CRCL (mL/min)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Stage B: learned typical CL against CRCL (WT 70 kg) under a roughness penalty\n"
                 f"(weight_sd 3 throughout), by width; axis cut at {top:.1f} L/h", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    save(fig, path, plt)


def figure_tradeoff(report, path, plt, style):
    widths = sorted({a["width"] for a in report["arms"] if a["width"] is not None})
    cols = columns(report)
    mech = arm(report, "mechanistic", None, None)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True)
    panels = (("largest_bias", 5.0, "5% (the bias bound)", "largest |mean bias| over the grid (%)",
               "bias"),
              ("largest_sd", None, None, "largest SD over data sets (%)", "spread"))
    for ax, (key, bound, bound_label, ylabel, title) in zip(axes, panels):
        for k, w in enumerate(widths):
            ys = np.array([(arm(report, kind, w, tau) or {}).get(key, np.nan)
                           for kind, tau in cols]) * 100
            ax.plot(range(len(cols)), np.minimum(ys, CAP), marker="o",
                    color=style.SERIES[k % 5], lw=1.5, label=f"network, width {w}")
            for x, y in enumerate(ys):
                if y > CAP:
                    ax.annotate(f"{y:.1e}%", (x, CAP), xytext=(-4, -14),
                                textcoords="offset points", ha="right", fontsize=8,
                                color=style.SERIES[k % 5])
        if mech is not None:
            ax.axhline(mech[key] * 100, color=style.ORANGE, ls="--", lw=1.2,
                       label="mechanistic (truth's form)")
        if bound is not None:
            ax.axhline(bound, color=style.TEXT_MUTED, ls=":", lw=1.0, label=bound_label)
        elif mech is not None:
            ax.axhline(1.5 * mech[key] * 100, color=style.TEXT_MUTED, ls=":", lw=1.0,
                       label="1.5 x the mechanistic model's worst SD")
        ax.set_yscale("log")
        ax.set_ylim(top=CAP * 1.6)
        ax.set_xticks(range(len(cols)), ["L2 only" if t is None else f"{t:g}" for _, t in cols])
        ax.set_xlabel("roughness tau (smaller is smoother; weight_sd 3 in every arm)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"worst {title} over the calibration grid", fontsize=10)
        ax.grid(True)
        ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.text(0.5, 0.005, "The steadiness rule compares each grid point's SD with the mechanistic "
             f"model's at that point; the dotted line is only its worst point. Points above "
             f"{CAP:.0f}% are drawn at it and labelled.", ha="center", fontsize=8,
             color=style.TEXT_MUTED)
    fig.suptitle("Stage B: bias and spread against the roughness penalty", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    save(fig, path, plt)


FIGURES = (("neural_roughness_curves", figure_curves),
           ("neural_roughness_tradeoff", figure_tradeoff))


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
    answers = ", ".join(f"width {a['width']}, tau {a['tau']:g}" for a in g["answers"]) or "none"
    rows = [["R0", "the factor's value at fitted weights equals an independent NumPy "
             "computation within 1e-5 relative", "pass" if g["R0"] else "FAIL"],
            ["R1", "every fit ends with a finite objective", "pass" if g["R1"] else "FAIL"],
            ["B", "a roughness arm unbiased (|mean bias| <= 2 SE or <= 5%) and steady (SD at most "
             "1.5 times the mechanistic model's) at every grid point", answers]]
    return table(["gate", "declared", "verdict"], [":---", ":---", ":---"], rows)


def arms_table(report):
    rows = []
    order = ([("mechanistic", None, None)]
             + [(kind, w, tau) for w in sorted({a["width"] for a in report["arms"]
                                                if a["width"] is not None})
                for kind, tau in columns(report)])
    for kind, w, tau in order:
        a = arm(report, kind, w, tau)
        if a is None:
            continue
        rows.append(["mechanistic" if kind == "mechanistic" else w,
                     "-" if kind == "mechanistic" else tau_label(tau),
                     f"{a['ok']} of {a['fits']}", a["own_stops"],
                     f"{a['largest_bias'] * 100:.1f}%", f"{a['largest_sd'] * 100:.1f}%",
                     f"{a['largest_sd_ratio']:.2f}", "yes" if a["unbiased"] else "no",
                     "yes" if a["steady"] else "no"])
    return table(["width", "penalty", "fits ok", "own stops", "largest \\|mean bias\\|",
                  "largest SD", "largest SD / mechanistic's", "unbiased", "steady"],
                 [":---", ":---", "---:", "---:", "---:", "---:", "---:", ":---", ":---"], rows)


def check_table(report):
    rows = [[c["width"], f"{c['tau']:g}", f"{c['mantra']:.6g}", f"{c['numpy']:.6g}",
             f"{c['relative']:.1e}"] for c in report["value_check"]]
    return table(["width", "tau", "mantra prior check", "NumPy", "relative difference"],
                 [":---", ":---", "---:", "---:", "---:"], rows)


BLOCKS = {"gates": gates_table, "arms": arms_table, "check": check_table}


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
        for block in BLOCKS.values():
            print(block(report), "\n")
        return
    layer = Path(args.root) / "validation" / "neural_roughness"
    path = layer / "reports" / "neural_roughness.json"
    if not path.exists():
        print(f"{path} is not written yet; nothing to render")
        return
    report = json.loads(path.read_text())
    assert report["provenance"]["working_tree_dirty"] is False and not report["preview"]
    blocks = {name: block(report) for name, block in BLOCKS.items()}
    if not args.check:
        figures(report, layer / "assets", "svg")
    render(layer / "README.md", blocks, args.check,
           "python3 validation/scripts/render_neural_roughness.py .")


if __name__ == "__main__":
    main()
