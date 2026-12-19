"""The figure of validation/composite_scores/README.md (issue #422), from its report.

    MPLBACKEND=Agg python3 validation/scripts/plot_composite_scores.py [ROOT]
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_style as style  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "composite_scores"
    report = json.loads((layer / "reports" / "composite_scores.json").read_text())
    total, nonlinear = report["total"], report["nonlinear"]
    style.use()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    ax = axes[0]
    for t, colour, offset, label in (("0.0", style.TEAL, -0.2, "baseline"), ("3.0", style.ORANGE, 0.2, "year 3")):
        values = [v for v, _ in total["laws"][t]]
        probs = [p for _, p in total["laws"][t]]
        ax.bar([v + offset for v in values], probs, width=0.4, color=colour, label=f"{label}: law of the total")
        mean = next(r["oracle"] for r in total["rows"] if r["time"] == float(t))
        ax.axvline(mean, color=colour, linestyle="--", linewidth=1.2, label=f"{label}: expected total {mean:.2f}")
    ax.set_xlabel("reduced total (points)")
    ax.set_ylabel("probability")
    ax.set_title("The typical subject's total, exact law")
    ax.set_ylim(0, 0.36)
    ax.legend(fontsize=8, loc="upper left", ncol=2)

    ax = axes[1]
    values = [v for v, _ in total["change_law"]]
    probs = [p for _, p in total["change_law"]]
    below = [(v, p) for v, p in zip(values, probs) if v < 3]
    above = [(v, p) for v, p in zip(values, probs) if v >= 3]
    ax.bar([v for v, _ in below], [p for _, p in below], width=0.8, color=style.BLUE,
           label="change below 3")
    ax.bar([v for v, _ in above], [p for _, p in above], width=0.8, color=style.PINK,
           label=f"worsening by 3 or more: P = {total['worse_by_3']:.3f}")
    expected = total["rows"][-1]["oracle_change"]
    ax.axvline(expected, color=style.TEXT_LIGHT, linestyle="--", linewidth=1.2,
               label=f"expected change {expected:.2f}: its plug-in reads P = 0")
    ax.set_ylim(0, 0.24)
    ax.set_xlabel("change from baseline to year 3 (points)")
    ax.set_ylabel("probability")
    ax.set_title("Responder probability from the joint law")
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[2]
    times = [r["time"] for r in nonlinear["rows"]]
    ax.plot(times, [r["oracle"] for r in nonlinear["rows"]], color=style.TEAL, marker="o",
            label="E[g(items)], exact enumeration (MANTRA = oracle)")
    ax.plot(times, [r["plug_in"] for r in nonlinear["rows"]], color=style.ORANGE, marker="s", linestyle="--",
            label="g(E[items]), the plug-in: another quantity")
    ax.errorbar(times, [r["monte_carlo"] for r in nonlinear["rows"]],
                yerr=[2 * r["monte_carlo_se"] for r in nonlinear["rows"]], color=style.PURPLE, fmt="x",
                capsize=3, label=f"declared Monte Carlo ({nonlinear['monte_carlo_draws']} draws), ±2 SE")
    ax.set_xlabel("time (years)")
    ax.set_ylabel("binary subscale × total")
    ax.set_title("A nonlinear score: expectation vs plug-in")
    ax.legend(fontsize=8)

    for ax in axes:
        ax.grid(True)
    fig.tight_layout()
    (layer / "assets").mkdir(parents=True, exist_ok=True)
    fig.savefig(layer / "assets" / "composite_scores.png", dpi=110)


if __name__ == "__main__":
    main()
