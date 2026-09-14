#!/usr/bin/env python3
"""Issue #136 decision-gate profiling chart: self-time and allocation breakdown for
validation/generic_ode_tape_evaluator/.

Reads the two reports `just generic-ode-tape-evaluator-profile` produces
(`generic_ode_tape_evaluator_profile.json`, `generic_ode_tape_evaluator_allocations.json`) and
renders a two-panel dashboard: pprof self-time share by category (left) and allocations/bytes per
RHS-or-Jacobian-call upper bound (right). Purely diagnostic, not a correctness gate.
"""

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
TAPE_DIR = ROOT / "validation" / "generic_ode_tape_evaluator"
REPORTS_DIR = TAPE_DIR / "reports"
ASSETS_DIR = TAPE_DIR / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

PROFILE_PATH = REPORTS_DIR / "generic_ode_tape_evaluator_profile.json"
ALLOCATIONS_PATH = REPORTS_DIR / "generic_ode_tape_evaluator_allocations.json"
if not PROFILE_PATH.exists() or not ALLOCATIONS_PATH.exists():
    print(
        "Reports not found. Run `just generic-ode-tape-evaluator-profile`'s cargo steps first."
    )
    sys.exit(1)

profile = json.loads(PROFILE_PATH.read_text())
allocations = json.loads(ALLOCATIONS_PATH.read_text())

frames = profile["top_self_time_frames"]
total_samples = profile["pprof_total_samples"]


def share(predicate):
    return sum(f["samples"] for f in frames if predicate(f["function"])) / total_samples


categories = [
    (
        "generic_ode map/tree-walk\n(issue #136 target)",
        lambda name: any(
            needle in name
            for needle in (
                "ode_derivative_forward",
                "evaluate_expression_forward",
                "evaluate_expression",
                "evaluate_individual_forward",
                "evaluate_individual",
                "BTreeMap",
                "btree",
            )
        ),
    ),
    (
        "Graded-jet tensor offset\n(issue #123, separate)",
        lambda name: any(needle in name for needle in ("Grading", "leibniz_sum", "Tensor")),
    ),
    (
        "Generic allocator\n(alloc::alloc, unattributed)",
        lambda name: "alloc::alloc" in name or "dealloc" in name,
    ),
    (
        "diffsol stepping/\nlinear algebra",
        lambda name: "diffsol" in name,
    ),
]

# Categories are evaluated on disjoint substring sets except the generic-allocator one, which can
# double count against the other named-frame categories only if a frame matched both, which does
# not happen here (BTreeMap/tree-walk/diffsol/Grading frames are all named, non-"alloc::alloc"
# leaves) -- so "other" is simply the remainder.
category_shares = [(label, share(predicate)) for label, predicate in categories]
named_share = sum(s for _, s in category_shares)
category_shares.append(("Other named frames", max(0.0, 1.0 - named_share)))

plt.style.use("dark_background")
BG_PAGE = "#0b1020"
BG_CARD = "#111827"
BORDER_CARD = "#243047"
TEAL = "#2dd4bf"
ORANGE = "#fb923c"
PURPLE = "#a78bfa"
CYAN = "#38bdf8"
TEXT_LIGHT = "#f8fafc"
TEXT_MUTED = "#94a3b8"
GRID_COLOR = "#1e293b"

CATEGORY_COLORS = [TEAL, PURPLE, ORANGE, CYAN, "#475569"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), facecolor=BG_PAGE)
fig.suptitle(
    "Issue #136 decision-gate profiling: Tier 6 (tier6_mm_oral_sparse) Rtr fit,\n"
    "single-threaded, 10 iterations, pprof @ 1000 Hz",
    fontsize=13,
    fontweight="bold",
    color=TEXT_LIGHT,
    y=1.02,
)

for ax in (ax1, ax2):
    ax.set_facecolor(BG_CARD)
    for spine in ax.spines.values():
        spine.set_color(BORDER_CARD)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)

# Panel 1: self-time share by category (horizontal bars, descending)
category_shares.sort(key=lambda item: item[1], reverse=True)
labels = [label for label, _ in category_shares]
shares = [s * 100.0 for _, s in category_shares]
y_pos = range(len(labels))
bars = ax1.barh(
    list(y_pos),
    shares,
    color=CATEGORY_COLORS[: len(labels)],
    height=0.6,
)
ax1.set_yticks(list(y_pos))
ax1.set_yticklabels(labels, color=TEXT_LIGHT, fontsize=10)
ax1.invert_yaxis()
ax1.set_xlabel("Share of pprof leaf-frame samples (%)", color=TEXT_MUTED)
ax1.set_title(
    f"Where wall time goes ({total_samples} samples)", color=TEXT_LIGHT, fontsize=11
)
ax1.grid(True, axis="x", linestyle="--", alpha=0.3, color=GRID_COLOR)
for bar, value in zip(bars, shares):
    ax1.text(
        bar.get_width() + 0.5,
        bar.get_y() + bar.get_height() / 2,
        f"{value:.1f}%",
        va="center",
        color=TEXT_LIGHT,
        fontsize=9,
    )
ax1.set_xlim(0, max(shares) * 1.25)

# Panel 2: per-call cost (ns and allocations), two bars on a shared normalized axis is misleading
# (different units) -- render as two side-by-side stat-style bars instead, each with its own
# annotated value, avoiding a dual-axis chart per the repo's dataviz convention.
ns_per_call = profile["ns_per_rhs_or_jacobian_call_upper_bound"]
allocations_per_call = allocations["allocations_per_call_upper_bound"]
bytes_per_call = allocations["bytes_per_call_upper_bound"]

stat_labels = [
    "ns/call\n(map+tree-walk\nshare, upper bound)",
    "allocations/call\n(whole-fit average,\nupper bound)",
]
stat_values = [ns_per_call, allocations_per_call]
stat_colors = [TEAL, ORANGE]
x_pos = range(len(stat_labels))
stat_bars = ax2.bar(list(x_pos), stat_values, color=stat_colors, width=0.5)
ax2.set_xticks(list(x_pos))
ax2.set_xticklabels(stat_labels, color=TEXT_LIGHT, fontsize=9)
ax2.set_title(
    f"Per-RHS/Jacobian-call cost (~{bytes_per_call:.0f} bytes/call)",
    color=TEXT_LIGHT,
    fontsize=11,
)
ax2.grid(True, axis="y", linestyle="--", alpha=0.3, color=GRID_COLOR)
for bar, value in zip(stat_bars, stat_values):
    ax2.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() * 1.02,
        f"{value:.0f}",
        ha="center",
        color=TEXT_LIGHT,
        fontsize=10,
        fontweight="bold",
    )

fig.text(
    0.5,
    -0.03,
    "Upper bounds: call-count denominator (Newton iterations + linear-solver setups) is a lower "
    "bound on true RHS/Jacobian call volume, and allocations/call is averaged across the whole "
    "fit (optimizer + Laplace bookkeeping included), not isolated to ode_derivative_forward alone.",
    ha="center",
    color=TEXT_MUTED,
    fontsize=8,
)

fig.tight_layout()
svg_path = ASSETS_DIR / "generic_ode_tape_evaluator_decision_gate.svg"
png_path = ASSETS_DIR / "generic_ode_tape_evaluator_decision_gate.png"
fig.savefig(svg_path, facecolor=BG_PAGE, bbox_inches="tight")
fig.savefig(png_path, facecolor=BG_PAGE, dpi=150, bbox_inches="tight")
print(f"Wrote {svg_path}")
print(f"Wrote {png_path}")
