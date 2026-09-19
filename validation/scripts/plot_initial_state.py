#!/usr/bin/env python3
"""Trajectory and sensitivity figures for issue #105.

Reads validation/initial_state/reports/kernel_trajectories.json (written by the
`initial_state_error_table` test when MANTRA_INITIAL_STATE_TABLE_DIR is set): for every kernel, the
engine's prediction and its first derivatives with respect to `log A0` and `eta_2` on a dense time
grid, next to an independent Jet3 oracle. Draws

- assets/initial-state-trajectories.{png,svg}: prediction, oracle line vs engine points, with a
  residual strip under each panel; dose / full reset / partial reset marked;
- assets/initial-state-sensitivities.{png,svg}: d prediction / d log A0 and d prediction / d eta_2.

Exits nonzero if any residual exceeds its stated tolerance, so the figures are evidence, not decoration.
"""

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
BASE = ROOT / "validation" / "initial_state"
ASSETS = BASE / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
data = json.loads((BASE / "reports" / "kernel_trajectories.json").read_text())

# Categorical slots 1 and 2 of the reference palette (adjacent pair passes the CVD gate).
ORACLE, ENGINE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
MARKERS = {"dose": ("-", 0.9, "dose"), "full_reset": ("--", 1.0, "reset (all)"),
           "partial_reset": ("-.", 1.0, "reset (partial)")}
# Scaled residual limits: diffsol-backed kernels agree to solver tolerance, the rest to rounding.
LIMIT = {"generic_ode": 1e-6}
DEFAULT_LIMIT = 1e-9

plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
failures = []


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def markers(ax, panel):
    for m in panel["markers"]:
        linestyle, width, _ = MARKERS[m["kind"]]
        ax.axvline(m["time"], color=MUTED, linestyle=linestyle, linewidth=width * 0.7, alpha=0.7)


def figure(path_stem, series, ylabel, title):
    """`series`: list of (key, label) drawn per panel; residual strip below each panel."""
    panels = data["panels"]
    columns = 4
    rows = -(-len(panels) // columns)
    fig = plt.figure(figsize=(15, 3.6 * rows), dpi=130, facecolor="white")
    grid = fig.add_gridspec(rows, columns, hspace=0.5, wspace=0.28)
    for index, panel in enumerate(panels):
        r, c = divmod(index, columns)
        cell = grid[r, c].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.1)
        main = fig.add_subplot(cell[0])
        resid = fig.add_subplot(cell[1], sharex=main)
        t = panel["times"]
        worst = 0.0
        for k, (key, label) in enumerate(series):
            oracle, engine = panel["oracle"][key], panel["engine"][key]
            main.plot(t, oracle, color=ORACLE, linewidth=1.6, linestyle=(0, ()) if k == 0 else (0, (5, 2)),
                      label=f"{label} — oracle" if index == 0 else None)
            main.plot(t, engine, linestyle="none", marker="o" if k == 0 else "s", markersize=2.6,
                      markerfacecolor=ENGINE, markeredgecolor="none", alpha=0.9,
                      label=f"{label} — engine" if index == 0 else None)
            scaled = [abs(e - o) / (1 + abs(o)) for e, o in zip(engine, oracle)]
            worst = max(worst, max(scaled))
            resid.plot(t, [e - o for e, o in zip(engine, oracle)], color=ENGINE if k == 0 else MUTED,
                       linewidth=0.9, marker=".", markersize=2)
        limit = LIMIT.get(panel["kernel"], DEFAULT_LIMIT)
        if worst > limit:
            failures.append(f"{path_stem} {panel['kernel']} [{panel['scenario']}]: {worst:.2e} > {limit:.0e}")
        markers(main, panel)
        markers(resid, panel)
        style(main)
        style(resid)
        main.set_title(f"{panel['kernel']}\n{panel['scenario']}", fontsize=8.5, loc="left", color=INK)
        main.tick_params(labelbottom=False)
        resid.set_xlabel("time (h)")
        if c == 0:
            main.set_ylabel(ylabel)
            resid.set_ylabel("engine − oracle")
        resid.text(0.99, 0.08, f"max scaled {worst:.1e}", transform=resid.transAxes, ha="right",
                   va="bottom", fontsize=7, color=MUTED)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    for kind, (linestyle, width, name) in MARKERS.items():
        handles.append(plt.Line2D([], [], color=MUTED, linestyle=linestyle, linewidth=width * 0.7))
        labels.append(name)
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(title, x=0.01, y=0.985, ha="left", fontsize=11, color=INK)
    fig.subplots_adjust(top=0.90, bottom=0.09, left=0.05, right=0.99)
    for ext in ("png", "svg"):
        fig.savefig(ASSETS / f"{path_stem}.{ext}")
    plt.close(fig)


figure("initial-state-trajectories", [("value", "prediction")], "prediction",
       "Baseline, dose and reset trajectories: engine points on the independent oracle curve")
figure("initial-state-sensitivities", [("d_log_a0", "∂/∂ log A0"), ("d_eta_2", "∂/∂ η₂")],
       "sensitivity of prediction",
       "Sensitivity of the prediction to the baseline (∂/∂ log A0, solid) and to η₂ (dashed): "
       "engine points on the oracle curves")

if failures:
    print("initial_state plots FAILED:")
    for failure in failures:
        print("  -", failure)
    sys.exit(1)
print(f"initial_state plots ok: {len(data['panels'])} panels")
