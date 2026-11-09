#!/usr/bin/env python3
"""Draw the held-out tuning sweep's candidates (issue #176) from
`validation/tuning/reports/tuning.json` into `validation/tuning/assets/tuning-sweep.svg`.

Left: each candidate's full-data objective. Right: its held-out score, summed over the three folds.
A point's colour is the candidate's status. A candidate with no value for a panel (a failed fit,
an unscored held-out metric) gets no point there, never an invented one; its label says why.

    plot_tuning.py ROOT
"""

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dashboard_style as style  # noqa: E402

STATUS = {
    "selected": style.TEAL,
    "eligible_not_selected": style.BLUE,
    "ineligible": style.ORANGE,
    "failed": style.PINK,
}


def main():
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    layer = root / "validation" / "tuning"
    report = json.loads((layer / "reports" / "tuning.json").read_text())
    sweep = next(s for s in report["scenarios"] if s["key"] == "sweep")
    candidates = sweep["facts"]["candidates"]
    style.use()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    labels = [c["label"] for c in candidates]
    for ax, (key, title) in zip(axes, [("objective", "Full-data objective (nats)"),
                                       ("held_out_objective", "Held-out score, 3 folds (nats)")]):
        for row, c in enumerate(candidates):
            colour = STATUS.get(c["status"], style.TEXT_MUTED)
            value = c["metrics"].get(key)
            if value is None:
                why = "failed" if c["status"] == "failed" else "unscored"
                ax.text(0.02, row, why, transform=ax.get_yaxis_transform(), va="center",
                        color=colour, fontsize=8)
                continue
            marker = "*" if c["status"] == "selected" else "o"
            ax.plot(value["value"], row, marker, color=colour, markersize=11 if marker == "*" else 7)
        ax.set_title(title, fontsize=10)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.grid(True, axis="x")
    axes[0].set_yticks(range(len(labels)))
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    handles = [Line2D([], [], marker="o", linestyle="", color=colour, label=status.replace("_", " "))
               for status, colour in STATUS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = layer / "assets" / "tuning-sweep.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print(f"wrote {out.relative_to(root)}")


if __name__ == "__main__":
    main()
