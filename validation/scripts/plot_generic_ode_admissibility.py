#!/usr/bin/env python3
"""Figures of validation/generic_ode_admissibility (issue #14), from its report only.

- `admissibility-frontier`: per fixture, the base scenario's prediction error against wall time, the
  production steppers (value-only, one point per rtol) beside the positivity-preserving prototypes.
- `admissibility-min-amount`: the smallest accepted or written-out amount over the fixture's scale,
  by stepper and rtol, over every fixture and scenario, at the tolerances every scenario ran at
  (symmetric log scale: below zero is the admissible set's outside).
- `admissibility-orders`: the prototypes' fixed-step error against step size, with the slope of
  each scheme's nominal order.

Usage: plot_generic_ode_admissibility.py [ROOT]
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_style as style  # noqa: E402

LAYER = Path("validation/generic_ode_admissibility")
REPORT = LAYER / "reports" / "generic_ode_admissibility.json"
PRODUCTION = {"bdf": (style.TEAL, "-"), "auto": (style.BLUE, "-"), "rodas4": (style.ORANGE, "-"),
              "tsit45": (style.TEXT_MUTED, ":"), "esdirk34": (style.TEXT_MUTED, "-.")}
PROTOTYPES = {"mprk22": (style.PURPLE, "--"), "mpdec3": (style.PINK, "--"), "mpdec4": (style.TEXT_LIGHT, "--"),
              "mpe": (style.TEXT_MUTED, (0, (1, 3))), "nsfd": (style.TEXT_MUTED, (0, (5, 3)))}
NOMINAL = {"mpe": 1, "mprk22": 2, "mpdec3": 3, "mpdec4": 4, "nsfd": 1}


def save(fig, root, stem):
    assets = root / LAYER / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(assets / f"{stem}.{ext}", dpi=140, bbox_inches="tight", metadata={"Date": None} if ext == "svg" else None)
    plt.close(fig)


def frontier(report, root):
    fixtures = [f["name"] for f in report["declarations"]["fixtures"]]
    columns = 4
    rows = (len(fixtures) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 3.3 * rows), squeeze=False)
    for ax, fixture in zip(axes.flat, fixtures):
        for method, (color, line) in PRODUCTION.items():
            points = sorted((r["wall_ms"], r["prediction_error"]) for r in report["solve"]
                            if r.get("fixture") == fixture and r.get("variant") == "base" and r.get("method") == method
                            and r.get("order") == "value_only" and r.get("ok") and r.get("prediction_error"))
            if points:
                ax.plot(*zip(*points), color=color, linestyle=line, marker="o", markersize=3, linewidth=1.2, label=method)
        for scheme, (color, line) in PROTOTYPES.items():
            points = sorted((r["wall_ms"], r["prediction_error"]) for r in report["prototype"]
                            if r.get("fixture") == fixture and r.get("variant") == "base" and r.get("scheme") == scheme
                            and r.get("ok") and r.get("prediction_error") and r.get("fixed_dt") is None)
            if points:
                ax.plot(*zip(*points), color=color, linestyle=line, marker="s", markersize=3, linewidth=1.2, label=scheme)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(fixture, fontsize=9)
        ax.grid(True, which="major")
        ax.set_xlabel("wall time (ms)", fontsize=8)
        ax.set_ylabel("max relative prediction error", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(fixtures):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=True)
    fig.suptitle("Accuracy against cost, base scenario: production steppers (solid) and prototypes (dashed)", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    save(fig, root, "admissibility-frontier")


def min_amount(report, root):
    scale = {f["name"]: f["scale"] for f in report["declarations"]["fixtures"]}
    lows = defaultdict(lambda: float("inf"))
    every_scenario = set(report["declarations"]["variant_rtols"])
    for r in report["solve"]:
        if r.get("min_amount") is not None and r["rtol"] in every_scenario:
            key = (r["method"], r["rtol"])
            lows[key] = min(lows[key], r["min_amount"] / scale[r["fixture"]])
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for method, (color, line) in dict(PRODUCTION, rodas4_jet=(style.PINK, "--")).items():
        points = sorted((rtol, low) for (m, rtol), low in lows.items() if m == method)
        if points:
            ax.plot(*zip(*points), color=color, linestyle=line, marker="o", markersize=4, label=method)
    ax.axhline(0.0, color=style.TEXT_MUTED, linewidth=0.8)
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=1e-12)
    ax.set_xlabel("rtol")
    ax.set_ylabel("smallest accepted or written-out amount / scale")
    ax.set_title("How far below zero each stepper's trajectory went (every fixture and scenario)")
    ax.grid(True)
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, root, "admissibility-min-amount")


def orders(report, root):
    chosen = [f for f in ("linear2", "mm_vmax_over_km_100", "tmdd_kon_10", "hill_h_1_5")
              if any(r.get("fixture") == f for r in report["prototype"])]
    fig, axes = plt.subplots(1, len(chosen), figsize=(4.0 * len(chosen), 3.6), squeeze=False)
    for ax, fixture in zip(axes.flat, chosen):
        for scheme, (color, line) in PROTOTYPES.items():
            points = sorted((r["fixed_dt"], r["state_error_over_scale"]) for r in report["prototype"]
                            if r.get("fixture") == fixture and r.get("variant") == "order" and r.get("scheme") == scheme
                            and r.get("ok") and r.get("state_error_over_scale"))
            if points:
                ax.plot(*zip(*points), color=color, linestyle=line, marker="s", markersize=3,
                        label=f"{scheme} (nominal {NOMINAL[scheme]})")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("fixed step (h)")
        ax.set_ylabel("max state error / scale")
        ax.set_title(fixture, fontsize=10)
        ax.grid(True)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle("Prototype order under fixed-step refinement", fontsize=11)
    fig.tight_layout()
    save(fig, root, "admissibility-orders")


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    report = json.loads((root / REPORT).read_text())
    style.use()
    frontier(report, root)
    min_amount(report, root)
    orders(report, root)


if __name__ == "__main__":
    main()
