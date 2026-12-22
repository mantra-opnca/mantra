"""The figures of validation/adppk_binding/README.md (issue #428), from its reports.

    MPLBACKEND=Agg python3 validation/scripts/plot_adppk_binding.py [ROOT]
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_style as style  # noqa: E402

YELLOW = "#facc15"
STATES = {
    "dose": ("dose", style.PURPLE, "s"),
    "observation": ("observed", style.TEAL, "o"),
    "left_censored_observation": ("left-censored (below limit)", style.BLUE, "v"),
    "right_censored_observation": ("right-censored (above limit)", style.ORANGE, "^"),
    "missing_observation": ("missing", style.TEXT_MUTED, "D"),
    "excluded_observation": ("excluded", style.PINK, "X"),
}
REFUSED = "#3b1d2b"


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def reconciliation(cohort, path):
    """Every source row of the pooled table on the left, every canonical record on the right."""
    rows, records = cohort["rows"], cohort["records"]
    left = {r["row"]: i * (len(records) - 1) / (len(rows) - 1) for i, r in enumerate(rows)}
    fig, ax = plt.subplots(figsize=(11, 10))
    by_row = {r["row"]: r for r in rows}
    for record in records:
        y, row = record["canonical_index"], by_row[record["row"]]
        _, colour, marker = STATES[row["state"]]
        origin = record["origin"]
        shown = colour if origin != "declared_value" else style.TEXT_MUTED
        ax.plot([0, 1], [left[record["row"]], y], color=shown, lw=1.4 if origin == "row" else 0.9,
                ls={"row": "-", "additional_dose": "--", "declared_value": ":"}[origin],
                alpha=0.9 if origin != "declared_value" else 0.6, zorder=1)
        ax.scatter([1], [y], marker="|" if origin == "declared_value" else marker, s=60, color=shown, zorder=2)
        label = record["state"].replace("_", " ") if origin == "declared_value" else ""
        ax.text(1.03, y, label, va="center", fontsize=7.5, color=style.TEXT_MUTED)
    for r in rows:
        _, colour, marker = STATES[r["state"]]
        ax.scatter([0], [left[r["row"]]], marker=marker, s=70, color=colour, zorder=2)
        ax.text(-0.03, left[r["row"]], f"{r['subject']}   row {r['row']}", ha="right", va="center", fontsize=8)
    ax.set_xlim(-0.42, 1.28)
    ax.set_ylim(len(records), -1)
    ax.axis("off")
    ax.text(0, -1.4, f"{len(rows)} source rows", ha="center", weight="bold")
    ax.text(1, -1.4, f"{len(records)} canonical records", ha="center", weight="bold")
    present = [s for s in STATES if any(r["state"] == s for r in rows)]
    handles = [Line2D([], [], marker=STATES[s][2], ls="", color=STATES[s][1], markersize=8, label=STATES[s][0])
               for s in present]
    handles += [Line2D([], [], color=style.TEXT_LIGHT, label="the row's own record"),
                Line2D([], [], color=style.PURPLE, ls="--", label="additional dose (ADDL)"),
                Line2D([], [], color=style.TEXT_MUTED, ls=":", marker="|", label="covariate or series value")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=9)
    ax.set_title("Every row of the pooled table to its records", pad=22)
    save(fig, path)


VALUES = [("missing", "none"), ("number", "number"), ("number_outside_limits", "number outside\nits limits"),
          ("placeholder", "declared\nplaceholder")]
FLAGS = [("none", "no flag"), ("below", "below limit"), ("above", "above limit"), ("both", "both flags")]


def state_grid(states, path):
    """The rule of every combination of facts on an observation row, under the pooled request's policy."""
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.6), sharey=True)
    for ax, (exclusion, title) in zip(axes, (("none", "not excluded"), ("flagged", "excluded with a reason"))):
        for x, (value, _) in enumerate(VALUES):
            for m, missing in enumerate(("observed", "missing")):
                for y, (flag, _) in enumerate(FLAGS):
                    cell = states["grid"][f"observation|{exclusion}|{flag}|{value}|{missing}"]
                    colour = STATES[cell["state"]][1] if cell["state"] else REFUSED
                    column = 2 * x + m
                    ax.add_patch(plt.Rectangle((column, y), 1, 1, facecolor=colour, edgecolor=style.BG_DARK, lw=2))
                    if not cell["state"]:
                        words = cell["rule"].split("_")
                        lines, line = [], ""
                        for word in words:
                            if line and len(line) + len(word) > 11:
                                lines.append(line)
                                line = ""
                            line = f"{line} {word}".strip()
                        ax.text(column + 0.5, y + 0.5, "\n".join([*lines, line]), ha="center", va="center",
                                fontsize=7, color=style.TEXT_LIGHT)
        ax.set_xlim(0, 8)
        ax.set_ylim(4, 0)
        ax.set_xticks([i + 0.5 for i in range(8)], ["MDV 0", "MDV 1"] * 4, fontsize=8)
        for x, (_, label) in enumerate(VALUES):
            ax.text(2 * x + 1, 4.2, label, ha="center", va="top", fontsize=9)
            if x:
                ax.axvline(2 * x, color=style.TEXT_MUTED, lw=1)
        ax.set_yticks([i + 0.5 for i in range(4)], [label for _, label in FLAGS])
        ax.tick_params(length=0)
        ax.set_title(title)
        ax.text(4, 4.52, "value column", ha="center", va="top", color=style.TEXT_MUTED)
    axes[0].set_ylabel("quantification flag (its limit valid)")
    present = {c["state"] for k, c in states["grid"].items() if k.startswith("observation")}
    handles = [Patch(color=STATES[s][1], label=STATES[s][0]) for s in STATES if s in present]
    handles.append(Patch(facecolor=REFUSED, label="refused, by the rule written in the cell"))
    fig.legend(handles=handles, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.1), fontsize=9.5)
    fig.suptitle("What an observation row becomes when censoring is declared, also over a raised missing flag")
    save(fig, path)


def profiles(events, path):
    """The bound pooled concentrations, every record state marked."""
    by_subject = {}
    for r in events["records"]:
        by_subject.setdefault(r["subject"], []).append(r)
    endpoints = {"PARENT": (style.TEAL, "parent"), "METABOLITE": (YELLOW, "metabolite")}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True)
    for ax, (subject, records) in zip(axes.flat, by_subject.items()):
        for endpoint, (colour, _) in endpoints.items():
            own = [r for r in records if r.get("endpoint") == endpoint]
            seen = [r for r in own if r["kind"] == "observation"]
            ax.plot([r["time"] for r in seen], [r["value"] for r in seen], color=colour, marker="o", ls="")
            for r in own:
                if r["kind"] == "censored_observation":
                    right = r.get("direction") == "right"
                    ax.scatter(r["time"], r["uloq"] if right else r["lloq"], marker="^" if right else "v", s=80,
                               facecolor="none", edgecolor=colour, linewidth=1.6, zorder=3)
                elif r["kind"] == "excluded_observation":
                    ax.scatter(r["time"], r["value"], marker="X", s=90, color=colour, edgecolor=style.TEXT_LIGHT,
                               zorder=3)
                elif r["kind"] == "missing_observation":
                    ax.axvline(r["time"], ymax=0.05, color=colour, lw=3)
        for r in records:
            if r["kind"] == "dose":
                # A dose given at once is a line, an infusion the span it ran.
                duration = r.get("duration") or (r["amount"] / r["rate"] if r.get("rate") else 0)
                if duration:
                    ax.axvspan(r["time"], r["time"] + duration, color=style.PURPLE, alpha=0.25, lw=0, zorder=0)
                else:
                    ax.axvline(r["time"], color=style.PURPLE, lw=1.2, ls="--", zorder=0)
        ax.set_yscale("log")
        ax.set_ylim(8e-4, 4)
        ax.set_title(subject)
        ax.grid(True, alpha=0.6)
    for ax in axes[1]:
        ax.set_xlabel("time from first exposure (h)")
    for ax in axes[:, 0]:
        ax.set_ylabel("concentration (mg/L)")
    light = style.TEXT_LIGHT
    handles = [Line2D([], [], ls="", color=c, marker="o", label=f"{name}, observed") for c, name in endpoints.values()]
    handles += [
        Line2D([], [], ls="", marker="v", mfc="none", mec=light, markersize=9, label="below limit, drawn at its limit"),
        Line2D([], [], ls="", marker="^", mfc="none", mec=light, markersize=9, label="above limit, drawn at its limit"),
        Line2D([], [], ls="", marker="X", color=light, markersize=9, label="excluded, at its value"),
        Line2D([], [], ls="", marker="|", mew=3, color=light, markersize=10, label="missing (tick on the time axis)"),
        Line2D([], [], color=style.PURPLE, ls="--", label="dose given at once"),
        Patch(color=style.PURPLE, alpha=0.35, label="infusion (its span)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06), fontsize=9.5)
    fig.suptitle("Pooled import: four subjects of two studies, colour by analyte")
    fig.tight_layout()
    save(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    layer = Path(parser.parse_args().root) / "validation" / "adppk_binding"
    report = json.loads((layer / "reports" / "adppk_binding.json").read_text())
    events = json.loads((layer / "reports" / "pooled.events.json").read_text())
    style.use()
    reconciliation(report["cohorts"]["pooled"], layer / "assets" / "row-reconciliation.png")
    state_grid(report["states"], layer / "assets" / "state-resolution.png")
    profiles(events, layer / "assets" / "pooled-profiles.png")


if __name__ == "__main__":
    main()
