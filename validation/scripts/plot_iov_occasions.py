#!/usr/bin/env python3
"""Occasion-schedule figures for issue #52.

Reads validation/iov/reports/occasion_gallery.json and occasion_oracle_comparison.json.

Outputs:
- validation/iov/assets/occasion-timeline-gallery.png (.svg)
- validation/iov/assets/occasion-oracle-sensitivity.png (.svg)
"""

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
IOV = ROOT / "validation" / "iov"
REPORTS = IOV / "reports"
ASSETS = IOV / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

gallery = json.loads((REPORTS / "occasion_gallery.json").read_text())
comparison = json.loads((REPORTS / "occasion_oracle_comparison.json").read_text())

BG_PAGE = "#0b1020"
BG_CARD = "#111827"
GRID = "#243047"
TEXT = "#e5e7eb"
MUTED = "#9ca3af"
# Categorical slots (dark-surface steps), assigned in fixed order to pooled keys.
CATEGORICAL = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"]
# Independent occasions carry no shared identity, so adjacent bands alternate two neutrals.
NEUTRAL_BANDS = ["#334155", "#1f2937"]

plt.rcParams.update({
    "figure.facecolor": BG_PAGE,
    "axes.facecolor": BG_CARD,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "font.size": 10,
})

MARKERS = {
    "dose": dict(marker="^", s=90, facecolor=TEXT, edgecolor=BG_CARD),
    "observation": dict(marker="o", s=60, facecolor=TEXT, edgecolor=BG_CARD),
    "censored_observation": dict(marker="X", s=70, facecolor=TEXT, edgecolor=BG_CARD),
    "missing_observation": dict(marker="o", s=60, facecolor="none", edgecolor=TEXT),
    "excluded_observation": dict(marker="o", s=60, facecolor="none", edgecolor=MUTED),
    "series_event": dict(marker="D", s=55, facecolor=MUTED, edgecolor=BG_CARD),
}
HATCH = {
    "directly_observed": None,
    "carry_over_only": "..",
    "structurally_non_informative": "////",
}


def positions(records):
    """Time with a small, ordered offset for tied timestamps so tie order is visible."""
    times = [r["time"] for r in records]
    span = max(times) - min(times) or 1.0
    offset = 0.012 * span
    xs, previous, rank = [], None, 0
    for time in times:
        rank = rank + 1 if time == previous else 0
        previous = time
        xs.append(time + rank * offset)
    return xs


def draw_case(ax, case):
    records = case["records"]
    xs = positions(records)
    schedule = case["schedule"]
    pooled = case["rule"]["sharing"]["mode"] == "pooled_by_key"
    span = (max(xs) - min(xs)) or 1.0
    left, right = min(xs) - 0.03 * span, max(xs) + 0.05 * span
    ax.set_xlim(left, right)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.set_title(case["name"], loc="left", fontsize=10.5, color=TEXT, pad=4)

    if "error" in schedule:
        ax.text(0.5, 0.72, "explicit rejection", ha="center", va="center", color=TEXT, fontsize=10,
                transform=ax.transAxes, weight="bold")
        ax.text(0.5, 0.52, schedule["error"], ha="center", va="center", color=MUTED, fontsize=8.5,
                transform=ax.transAxes, wrap=True)
    else:
        record_occasion = schedule["record_occasion"]
        groups = schedule["groups"]
        # One band per run of records sharing an occasion, from its first record to the next run.
        runs = []
        for index, occasion in enumerate(record_occasion):
            if runs and runs[-1][0] == occasion:
                runs[-1][2] = index
            else:
                runs.append([occasion, index, index])
        row_ends = [left, left]  # label lanes above the bands; a colliding label drops a lane
        for run_index, (occasion, first, last) in enumerate(runs):
            group = groups[schedule["occasions"][occasion]["group"]]
            start = xs[first] - 0.01 * span
            end = xs[runs[run_index + 1][1]] - 0.01 * span if run_index + 1 < len(runs) else right
            is_pre = group["label"] == "<before_first_boundary>"
            if pooled and not is_pre:
                # Slot by the key's first appearance, not the group index, so a pre-boundary group
                # never shifts the key colors.
                keyed = [g["index"] for g in groups if g["label"] != "<before_first_boundary>"]
                color = CATEGORICAL[keyed.index(group["index"]) % len(CATEGORICAL)]
                alpha = 0.55
            else:
                color = NEUTRAL_BANDS[occasion % 2]
                alpha = 1.0
            ax.add_patch(plt.Rectangle((start, 0.08), end - start, 0.66, facecolor=color, alpha=alpha,
                                       edgecolor=BG_CARD, linewidth=2, hatch=HATCH[group["informativeness"]]))
            label = "g%d %s" % (group["index"], "pre-boundary" if is_pre else group["label"])
            x = start + 0.004 * span
            lane = 0 if x >= row_ends[0] else 1
            row_ends[lane] = x + 0.0062 * (right - left) * (len(label) + 1)
            ax.text(x, (1.08, 0.91)[lane], label, ha="left", va="top", fontsize=7.5, color=TEXT, clip_on=False)
    for x, record in zip(xs, records):
        ax.scatter([x], [0.3], zorder=3, linewidths=1.2, **MARKERS[record["kind"]])
    ax.text(1.0, 1.02, case["category"], transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=MUTED)


cases = gallery["cases"]
fig, axes = plt.subplots(len(cases), 1, figsize=(12, 1.55 * len(cases) + 1.2))
for ax, case in zip(axes, cases):
    draw_case(ax, case)
axes[-1].set_xlabel("time (h); records tied at one timestamp are offset in their explicit order")
legend = [
    Line2D([], [], linestyle="none", marker="^", markersize=9, markerfacecolor=TEXT, markeredgecolor=BG_CARD, label="dose"),
    Line2D([], [], linestyle="none", marker="o", markersize=8, markerfacecolor=TEXT, markeredgecolor=BG_CARD, label="observed"),
    Line2D([], [], linestyle="none", marker="X", markersize=8, markerfacecolor=TEXT, markeredgecolor=BG_CARD, label="censored"),
    Line2D([], [], linestyle="none", marker="o", markersize=8, markerfacecolor="none", markeredgecolor=TEXT, label="missing (not included)"),
    Line2D([], [], linestyle="none", marker="D", markersize=7, markerfacecolor=MUTED, markeredgecolor=BG_CARD, label="series event"),
    Patch(facecolor=NEUTRAL_BANDS[0], edgecolor=BG_CARD, label="directly observed group"),
    Patch(facecolor=NEUTRAL_BANDS[0], edgecolor=MUTED, hatch="..", label="carry-over only"),
    Patch(facecolor=NEUTRAL_BANDS[0], edgecolor=MUTED, hatch="////", label="structurally non-informative"),
]
fig.legend(handles=legend, loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
fig.suptitle("Occasion schedules: bands are occasions (colored by pooled key; alternating neutrals when independent)",
             y=0.962, fontsize=11.5, color=TEXT)
fig.tight_layout(rect=(0, 0, 1, 0.955))
for extension in ("png", "svg"):
    fig.savefig(ASSETS / ("occasion-timeline-gallery." + extension), dpi=160, facecolor=BG_PAGE)
plt.close(fig)

sensitivity = comparison["mutation_sensitivity"]
total = comparison["total_cases"]
fig, ax = plt.subplots(figsize=(9, 3.4))
names = [entry["mutation"].replace("_", " ") for entry in sensitivity]
values = [entry["disagreeing_cases"] for entry in sensitivity]
bars = ax.barh(names, values, color=CATEGORICAL[0], height=0.55, edgecolor=BG_CARD, linewidth=2)
ax.invert_yaxis()
ax.set_xlim(0, total)
ax.grid(axis="x", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for bar, value in zip(bars, values):
    ax.text(bar.get_width() + total * 0.01, bar.get_y() + bar.get_height() / 2, "%d" % value,
            va="center", fontsize=9, color=TEXT)
ax.set_xlabel("cases (of %d) where the mutated oracle disagrees with production" % total)
ax.set_title("Oracle sensitivity: unmutated oracle agrees on %d/%d cases" % (comparison["agreeing_cases"], total),
             loc="left", color=TEXT, fontsize=11)
for spine in ax.spines.values():
    spine.set_color(GRID)
fig.tight_layout()
for extension in ("png", "svg"):
    fig.savefig(ASSETS / ("occasion-oracle-sensitivity." + extension), dpi=160, facecolor=BG_PAGE)
plt.close(fig)
print("wrote occasion figures to %s" % ASSETS)
