#!/usr/bin/env python3
"""Figures of the differential-classes spike (issue #22) from its reports.

One SVG per class in `validation/differential_classes/assets/`, drawn from the committed reports
alone: the DAE error against tolerance by integrator and route, the PDE spatial convergence and the
cost of the sparse and dense Jacobians, the DDE error against tolerance by breakpoint policy and
the error after a bolus, and the SDE strong and weak orders and the confounding of process and
measurement noise as the sampling gap grows. `--png DIR` also writes PNG copies for review.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import dashboard_style as style  # noqa: E402

LAYER = Path("validation/differential_classes")
FAILED = "#ef4444"
LEGEND = {"loc": "upper center", "bbox_to_anchor": (0.5, -0.17), "fontsize": 9, "frameon": False}


def save(fig, root, name, png):
    assets = root / LAYER / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    fig.savefig(assets / f"{name}.svg", bbox_inches="tight")
    if png:
        fig.savefig(Path(png) / f"{name}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def tolerance_axis(ax, tolerances):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(tolerances)
    ax.invert_xaxis()
    ax.grid(True, which="major")
    ax.tick_params(labelsize=9)


# --- DAE ---------------------------------------------------------------------------------------


def dae(report, root, png):
    """Value error against tolerance: route (a), nested elimination, on each integrator, and route
    (b), diffsol's mass-matrix BDF, beside it; a run that did not solve is a cross on the top edge."""
    problems = [p["name"] for p in report["problems"]]
    tolerances = report["tolerances"]
    fig, axes = plt.subplots(1, len(problems), figsize=(4.4 * len(problems), 4.0), sharey=True)
    series = [
        ("a_nested_elimination", "bdf", style.TEAL, "-", "(a) nested elimination, BDF"),
        ("a_nested_elimination", "esdirk34", style.ORANGE, "-", "(a) nested elimination, ESDIRK34"),
        ("a_nested_elimination", "tsit45", style.PURPLE, "-", "(a) nested elimination, Tsit5(4)"),
        ("b_mass_matrix", "bdf", style.BLUE, "--", "(b) mass-matrix BDF (diffsol)"),
    ]
    top = max(r["value_relative_error"] for r in report["runs"] if r.get("value_relative_error")) * 5
    # A run that did not solve is a cross in a band above the data, one row per series, so no cross
    # hides another's.
    rows = [top * 4 ** (i + 1) for i in range(len(series))]
    for ax, problem in zip(axes, problems):
        ax.axhspan(top * 2, rows[-1] * 2, color=style.BORDER_CARD, alpha=0.35, lw=0)
        for (route, method, colour, line, label), row in zip(series, rows):
            runs = {}
            for r in report["runs"]:
                if (r["problem"], r["route"], r["method"], r["order"]) == (problem, route, method, 0):
                    runs.setdefault(r["rtol"], r)  # the first run at each tolerance
            solved = [(t, r["value_relative_error"]) for t, r in sorted(runs.items()) if r["outcome"] == "solved"]
            failed = [t for t, r in runs.items() if r["outcome"] != "solved"]
            if solved:
                ax.plot(*zip(*solved), line, marker="o", ms=4, color=colour, label=label)
            if failed:
                ax.plot(failed, [row] * len(failed), "x", color=colour, ms=7, mew=2)
        ax.plot(tolerances, tolerances, ":", color=style.TEXT_MUTED, lw=1, label="error = tolerance")
        tolerance_axis(ax, tolerances)
        ax.set_title(problem.replace("_", " "), fontsize=10)
        ax.set_xlabel("relative tolerance")
    axes[0].set_ylabel("largest relative error of the values")
    # No value ticks inside the band: its rows are not errors.
    axes[0].set_yticks([10.0**k for k in range(-10, 1, 2) if 10.0**k < top])
    axes[0].set_ylim(top=rows[-1] * 3)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], ls="none", marker="x", color=style.TEXT_MUTED, ms=8, mew=2))
    labels.append("did not solve (the shaded band, one row per series)")
    fig.legend(handles, labels, ncol=3, **{**LEGEND, "bbox_to_anchor": (0.5, -0.02)})
    fig.suptitle("DAE: the value against the independent oracles, at each tolerance", fontsize=11)
    fig.tight_layout()
    save(fig, root, "dae_accuracy", png)


# --- PDE ---------------------------------------------------------------------------------------


def pde(report, root, png):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    colours = style.SERIES
    for colour, case in zip(colours, report["convergence"]["cases"]):
        rows = case["runs"][0]["rows"]
        cells = [r["cells"] for r in rows]
        for key, line in (("P_0_30", "-"), ("A_0_25_0_50", "--")):
            left.plot(cells, [r["observations"][key]["max_abs_error"] for r in rows], line, marker="o", ms=3,
                      color=colour)
    cells = [r["cells"] for r in report["convergence"]["cases"][0]["runs"][0]["rows"]]
    anchor = report["convergence"]["cases"][0]["runs"][0]["rows"][0]["observations"]["P_0_30"]["max_abs_error"]
    left.plot(cells, [anchor * (cells[0] / n) ** 2 for n in cells], ":", color=style.TEXT_MUTED, lw=1.2)
    left.set_xscale("log", base=2)
    left.set_yscale("log")
    left.set_xticks(cells, [str(n) for n in cells])
    left.set_xlabel("cells")
    left.set_ylabel("largest absolute error against the oracle")
    left.set_title("spatial convergence", fontsize=10)
    left.grid(True)
    handles = [plt.Line2D([], [], color=c, lw=2) for c in colours[: len(report["convergence"]["cases"])]]
    labels = [c["case"].replace("_", " ") for c in report["convergence"]["cases"]]
    handles += [plt.Line2D([], [], color=style.TEXT_MUTED, ls="-"), plt.Line2D([], [], color=style.TEXT_MUTED, ls="--"),
                plt.Line2D([], [], color=style.TEXT_MUTED, ls=":")]
    labels += ["the point at 0.30", "the average over 0.25 to 0.50", "slope 2 (second order in space)"]
    left.legend(handles, labels, ncol=2, **{**LEGEND, "fontsize": 8.5, "bbox_to_anchor": (0.5, -0.17)})

    cost = [r for r in report["cost"]["rows"] if r["fixed_solves"] is None and r["method"] == "bdf"]
    top = max(r["median_seconds"] for r in cost if r["status"] == "ok") * 3
    for solver, colour in (("dense", style.ORANGE), ("sparse", style.TEAL)):
        for order, line in ((0, "-"), (1, "--")):
            rows = sorted((r for r in cost if r["linear_solver"] == solver and r["order"] == order), key=lambda r: r["cells"])
            ok = [(r["cells"], r["median_seconds"]) for r in rows if r["status"] == "ok"]
            right.plot(*zip(*ok), line, marker="o", ms=3, color=colour)
            failed = [r["cells"] for r in rows if r["status"] != "ok"]
            if failed:
                right.plot(failed, [top] * len(failed), "x", color=colour, ms=8, mew=2)
    sizes = sorted({r["cells"] for r in cost})
    right.set_xscale("log", base=2)
    right.set_yscale("log")
    right.set_xticks(sizes, [str(n) for n in sizes])
    right.set_xlabel("cells")
    right.set_ylabel("median seconds per solve (BDF)")
    right.set_title("cost of the Jacobian's linear solve", fontsize=10)
    right.grid(True)
    right.legend([plt.Line2D([], [], color=style.ORANGE, lw=2), plt.Line2D([], [], color=style.TEAL, lw=2),
                  plt.Line2D([], [], color=style.TEXT_MUTED, ls="-"), plt.Line2D([], [], color=style.TEXT_MUTED, ls="--")],
                 ["dense LU", "sparse LU", "values", "values and first order"], ncol=2, **LEGEND)
    fig.suptitle("PDE (1D reaction-diffusion, cell-centred finite volumes)", fontsize=11)
    fig.tight_layout()
    save(fig, root, "pde_convergence_cost", png)


# --- DDE ---------------------------------------------------------------------------------------


def dde(report, root, png):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    every = report["closed_form_convergence"]["rows"]
    # The production store is the quintic one; the cubic store is the compared alternative.
    rows = [r for r in every if r["history"] == "quintic_hermite_dense_midpoint"]
    tolerances = sorted({r["tolerance"] for r in rows}, reverse=True)
    policies = (("none", ":", "no stop at breakpoints"), ("stop", "--", "stop at each breakpoint"),
                ("stop_restart", "-", "stop and restart at each breakpoint"))
    for method, colour in (("tsit45", style.TEAL), ("bdf", style.ORANGE)):
        for policy, line, _ in policies:
            found = sorted(((r["tolerance"], r["max_abs_error"]) for r in rows
                            if r["method"] == method and r["breakpoints"] == policy), reverse=True)
            left.plot(*zip(*found), line, marker="o", ms=3, color=colour)
        cubic = sorted(((r["tolerance"], r["max_abs_error"]) for r in every if r["method"] == method
                        and r["breakpoints"] == "stop_restart" and r["history"] == "cubic_hermite"), reverse=True)
        left.plot(*zip(*cubic), "-", marker="x", ms=4, lw=1, alpha=0.45, color=colour)
    left.plot(tolerances, tolerances, ":", color=style.TEXT_MUTED, lw=1)
    tolerance_axis(left, tolerances)
    left.set_xlabel("tolerance (rtol = atol)")
    left.set_ylabel("largest error against the closed form")
    left.set_title("y' = -y(t - 1), unit history, quintic Hermite store", fontsize=10)
    handles = [plt.Line2D([], [], color=style.TEAL, lw=2), plt.Line2D([], [], color=style.ORANGE, lw=2)]
    labels = ["Tsit5(4)", "BDF"]
    handles += [plt.Line2D([], [], color=style.TEXT_MUTED, ls=line) for _, line, _ in policies]
    labels += [text for _, _, text in policies]
    handles.append(plt.Line2D([], [], color=style.TEXT_MUTED, marker="x", lw=1, alpha=0.6))
    labels.append("cubic store, stop and restart (the alternative)")
    handles.append(plt.Line2D([], [], color=style.TEXT_MUTED, ls=":", lw=1))
    labels.append("error = tolerance")
    left.legend(handles, labels, ncol=2, **{**LEGEND, "fontsize": 8.5})

    block = report["dose_breakpoints"]
    outputs = block["outputs"]
    tolerance = 1e-10
    variants = (("stop_and_restart", style.TEAL, "stop and restart at t_d + k tau"),
                ("stop_only", style.BLUE, "stop at t_d + k tau, no restart"),
                ("without_bolus_propagation", style.ORANGE, "breakpoints from t0 only"),
                ("no_propagated_breakpoints", style.PINK, "no propagated breakpoints"))
    floor = 1e-16
    for variant, colour, label in variants:
        row = next(r for r in block["rows"] if r["method"] == "tsit45" and r["variant"] == variant
                   and r["tolerance"] == tolerance)
        right.plot(outputs, [max(e, floor) for e in row["errors"]], "-", marker="o", ms=3, color=colour, label=label)
    for k in range(6):
        t = 0.7 + k
        if t <= outputs[-1]:
            right.axvline(t, color=style.TEXT_MUTED, lw=0.6, ls=":")
    right.set_yscale("log")
    right.set_xlabel("time")
    right.set_ylabel("error against the closed form")
    right.set_title(f"bolus at t_d = 0.7, lag 1, Tsit5(4) at tolerance {tolerance:g}", fontsize=10)
    right.grid(True)
    handles, labels = right.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=style.TEXT_MUTED, ls=":", lw=0.8))
    labels.append("t_d + k tau, where the bolus's kink propagates")
    right.legend(handles, labels, ncol=2, **{**LEGEND, "fontsize": 8.5})
    fig.suptitle("DDE: method of steps against closed forms", fontsize=11)
    fig.tight_layout()
    save(fig, root, "dde_breakpoints", png)


# --- SDE ---------------------------------------------------------------------------------------


def sde(report, root, png):
    orders = report["simulation"]["orders"]
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(15, 4.4))
    strong = orders["strong"]["rows"]
    h = [r["h"] for r in strong]
    for key, colour, label in (("ou", style.TEAL, "Ornstein-Uhlenbeck (additive noise)"),
                               ("gbm", style.ORANGE, "geometric Brownian motion (multiplicative)")):
        left.errorbar(h, [r[f"{key}_strong_error"] for r in strong], yerr=[2 * r[f"{key}_strong_error_se"] for r in strong],
                      fmt="-o", ms=3, color=colour, capsize=2, label=label)
    reference = strong[2]
    left.plot(h, [reference["ou_strong_error"] * (x / reference["h"]) for x in h], ":", color=style.TEXT_MUTED, label="slope 1")
    left.plot(h, [reference["gbm_strong_error"] * (x / reference["h"]) ** 0.5 for x in h], "--", color=style.TEXT_MUTED,
              lw=1, label="slope 1/2")
    left.set_xscale("log", base=2)
    left.set_yscale("log")
    left.set_xlabel("step h")
    left.set_ylabel("strong error (2 standard errors)")
    left.set_title("Euler-Maruyama: strong order", fontsize=10)
    left.grid(True)
    left.legend(ncol=1, **{**LEGEND, "fontsize": 8.5})

    weak = orders["weak"]["rows"]
    h = [r["h"] for r in weak]
    for key, colour, label in (("ou_weak_error_mean", style.TEAL, "OU mean"),
                               ("ou_weak_error_second_moment", style.BLUE, "OU second moment"),
                               ("gbm_weak_error_mean", style.ORANGE, "GBM mean")):
        middle.plot(h, [abs(r[key]) for r in weak], "-o", ms=3, color=colour, label=label)
    reference = weak[2]
    middle.plot(h, [abs(reference["ou_weak_error_mean"]) * (x / reference["h"]) for x in h], ":", color=style.TEXT_MUTED,
                label="slope 1")
    middle.set_xscale("log", base=2)
    middle.set_yscale("log")
    middle.set_xlabel("step h")
    middle.set_ylabel("weak error")
    middle.set_title("Euler-Maruyama: weak order", fontsize=10)
    middle.grid(True)
    middle.legend(ncol=1, **{**LEGEND, "fontsize": 8.5})

    ou = report["identifiability"]["ou"]["rows"]
    gaps = [r["gap_times_theta"] for r in ou]
    right.plot(gaps, [r["corr_ln_sigma_w_ln_sigma_e_all_estimated"] for r in ou], "-o", ms=4, color=style.TEAL,
               label="every coordinate estimated")
    right.plot(gaps, [r["corr_ln_sigma_w_ln_sigma_e_others_known"] for r in ou], "--o", ms=4, color=style.PURPLE,
               label="the other two known")
    right.axhline(-1, color=style.TEXT_MUTED, lw=0.8, ls=":", label="-1: the two noises not apart")
    right.set_xscale("log")
    right.set_xlabel("sampling gap x theta (24 records)")
    right.set_ylabel("corr(ln sigma_w, ln sigma_e)")
    right.set_title("process vs measurement noise (Kalman information)", fontsize=10)
    right.set_ylim(-1.05, 0)
    right.grid(True)
    right.legend(ncol=1, **{**LEGEND, "fontsize": 8.5})
    fig.suptitle("SDE: simulation orders and the identifiability of the noise", fontsize=11)
    fig.tight_layout()
    save(fig, root, "sde_orders_identifiability", png)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--png", help="also write PNG copies into this directory, for review")
    args = parser.parse_args()
    root = Path(args.root)
    style.use()
    reports = root / LAYER / "reports"
    read = lambda name: json.loads((reports / f"{name}.json").read_text())  # noqa: E731
    dae(read("dae"), root, args.png)
    pde(read("pde"), root, args.png)
    dde(read("dde"), root, args.png)
    sde(read("sde"), root, args.png)


if __name__ == "__main__":
    main()
