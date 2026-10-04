#!/usr/bin/env python3
"""Calibration, multi-start and scaling plots (issue #23). Usage: plot_ferx_calibration_scaling.py REPO_ROOT

Reads reports/calibration_summary.json, reports/multistart_runs.jsonl and reports/scaling.json and writes
assets/calibration.{svg,png}, assets/multistart.{svg,png}, assets/scaling.{svg,png}, in the shared dashboard palette.
A panel is skipped (with a message) when its input is missing.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

root = Path(sys.argv[1])
sys.path.insert(0, str(root / "validation/scripts"))
import dashboard_style as ds  # noqa: E402

ds.use()
ferx = root / "validation/ferx"
out = ferx / "assets"
COLOR = {"mantra": ds.TEAL, "ferx": ds.ORANGE}
MARK = {"mantra": "o", "ferx": "s"}  # generator
LS = {"mantra": "-", "ferx": "--"}


def short(name):
    """A diagonal Omega entry `omega[ETA_CL,ETA_CL]` is labelled `ω[ETA_CL]`, a kappa one `ω_iov[KAPPA_CL]`."""
    if name.startswith(("omega[", "omega_iov[")):
        head, rest = name.split("[", 1)
        a, b = rest.rstrip("]").split(",")
        label = a if a == b else f"{a},{b}"
        return ("ω_iov" if head == "omega_iov" else "ω") + f"[{label}]"
    return name


def save(fig, name):
    for ext in ("svg", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=130)
    print(f"wrote assets/{name}.{{svg,png}}")


# ---------------------------------------------------------------------------------------------------------------------------
# Calibration: relative bias (with MC-SE) and 95% coverage (with Wilson interval) per parameter, by fitter x generator.
# ---------------------------------------------------------------------------------------------------------------------------
cal = ferx / "reports/calibration_summary.json"
if cal.exists():
    summary = json.loads(cal.read_text())["scenarios"]
    order = ["warfarin_laplace", "warfarin_block_omega_laplace", "warfarin_bloq_f25", "warfarin_iov", "mm_oral_ode"]
    scenarios = [n for n in order if n in summary] + [n for n in summary if n not in order]
    CLIP = 30.0  # relative bias axis limit, percent; a point beyond it is drawn on the edge and labelled with its value
    fig, axes = plt.subplots(2, len(scenarios), figsize=(4.6 * len(scenarios), 8.4), squeeze=False)
    for j, name in enumerate(scenarios):
        cells = summary[name]["cells"]
        params = [p for p in cells[0]["parameters"] if not p.startswith(("omega[", "omega_iov["))] + \
                 [p for p in cells[0]["parameters"] if p.startswith(("omega[", "omega_iov[")) and p.split("[")[1].split(",")[0] == p.split(",")[1].rstrip("]")]
        top, bot = axes[0][j], axes[1][j]
        width = 0.18
        combos = [(c["fitter"], c["generator"]) for c in cells]
        for k, cell in enumerate(cells):
            xs, ys, err, cx, cy, clo, chi, off = [], [], [], [], [], [], [], []
            for i, p in enumerate(params):
                s = cell["parameters"][p]["successful_only"]
                x = i + (k - (len(cells) - 1) / 2) * width
                if s.get("n") and s.get("relative_bias_percent") is not None and s.get("bias_mcse") is not None and cell["parameters"][p]["truth"]:
                    value = s["relative_bias_percent"]
                    if abs(value) > CLIP:
                        off.append((x, CLIP if value > 0 else -CLIP, value))
                        continue
                    xs.append(x)
                    ys.append(value)
                    err.append(100 * s["bias_mcse"] / abs(cell["parameters"][p]["truth"]))
                cov = s.get("coverage_95_given_se")
                if cov:
                    cx.append(x)
                    cy.append(cov["rate"])
                    clo.append(cov["rate"] - cov["wilson"][0])
                    chi.append(cov["wilson"][1] - cov["rate"])
            label = f"fit {cell['fitter']}, data {cell['generator']}"
            top.errorbar(xs, ys, yerr=err, fmt=MARK[cell["generator"]], color=COLOR[cell["fitter"]], mfc=COLOR[cell["fitter"]] if cell["generator"] == "mantra" else "none", ms=5, capsize=2, label=label)
            for x, edge, value in off:
                top.plot([x], [edge], marker="^" if value > 0 else "v", color=COLOR[cell["fitter"]], ms=7)
                top.annotate(f"{value:+.0f}%", (x, edge), textcoords="offset points", xytext=(0, -11 if value > 0 else 6), ha="center", fontsize=6, color=COLOR[cell["fitter"]])
            if cx:
                bot.errorbar(cx, cy, yerr=[clo, chi], fmt=MARK[cell["generator"]], color=COLOR[cell["fitter"]], mfc=COLOR[cell["fitter"]] if cell["generator"] == "mantra" else "none", ms=5, capsize=2)
        top.axhline(0, color=ds.TEXT_LIGHT, lw=0.8, ls=":")
        bot.axhline(0.95, color=ds.TEXT_LIGHT, lw=0.8, ls=":")
        top.set_ylim(-CLIP * 1.08, CLIP * 1.08)
        if not any(c["parameters"][p]["successful_only"].get("coverage_95_given_se") for c in cells for p in params):
            bot.text(0.5, 0.5, "no standard errors requested\nfor this scenario", transform=bot.transAxes, ha="center", va="center", color=ds.TEXT_MUTED, fontsize=8)
        for ax in (top, bot):
            ax.set_xticks(range(len(params)))
            ax.set_xticklabels([short(p) for p in params], rotation=60, ha="right", fontsize=7)
            ax.grid(True)
        top.set_title(f"{name}\n{cells[0]['n_total']} replicates per cell", fontsize=9)
        top.set_ylabel("relative bias, % (successful fits, ±1 MC-SE)")
        bot.set_ylabel("95% coverage (Wilson), where a SE exists")
        bot.set_ylim(0, 1.02)
        if j == 0:
            top.legend(fontsize=6.5, loc="best")
    fig.suptitle("Calibration, MANTRA vs FeRx: each dataset fitted by both tools, generated by both (filled = MANTRA data, open = FeRx data)")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "calibration")

    # Outcome mix per cell: every replicate is accounted for.
    fig, axes = plt.subplots(1, len(scenarios), figsize=(4.6 * len(scenarios), 3.8), squeeze=False)
    classes = ["success", "worse_mode", "boundary", "not_converged", "fit_error", "timeout"]
    colors = [ds.TEAL, ds.PURPLE, ds.BLUE, ds.ORANGE, ds.PINK, ds.TEXT_MUTED]
    for j, name in enumerate(scenarios):
        ax = axes[0][j]
        cells = summary[name]["cells"]
        bottoms = [0.0] * len(cells)
        for cls, color in zip(classes, colors):
            vals = [c["outcomes"].get(cls, 0) / c["n_total"] for c in cells]
            ax.bar(range(len(cells)), vals, bottom=bottoms, color=color, label=cls if j == 0 else None)
            bottoms = [b + v for b, v in zip(bottoms, vals)]
        ax.set_xticks(range(len(cells)))
        ax.set_xticklabels([f"fit {c['fitter']}\ndata {c['generator']}" for c in cells], fontsize=7)
        ax.set_title(name, fontsize=9)
        ax.set_ylim(0, 1)
        ax.grid(True, axis="y")
        if j == 0:
            ax.set_ylabel("share of replicates")
            ax.legend(fontsize=6.5)
    fig.suptitle("Calibration outcomes: nothing is filtered out of the denominator")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "calibration_outcomes")
else:
    print("no calibration summary; skipped")

# ---------------------------------------------------------------------------------------------------------------------------
# Multi-start: outcome mix per (case, arm).
# ---------------------------------------------------------------------------------------------------------------------------
ms = ferx / "reports/multistart_runs.jsonl"
if ms.exists():
    rows = [json.loads(l) for l in ms.read_text().splitlines()]
    cases = list(dict.fromkeys(r["case"] for r in rows))
    classes = ["best", "near_best", "worse_mode", "boundary", "not_converged", "failed"]
    colors = [ds.TEAL, ds.BLUE, ds.PURPLE, ds.PINK, ds.ORANGE, ds.TEXT_MUTED]
    fig, axes = plt.subplots(1, len(cases), figsize=(5.2 * len(cases), 4.2), squeeze=False)
    for j, case in enumerate(cases):
        ax = axes[0][j]
        arms = list(dict.fromkeys((r["tool"], r["optimizer"]) for r in rows if r["case"] == case))
        bottoms = [0.0] * len(arms)
        for cls, color in zip(classes, colors):
            vals = []
            for tool, opt in arms:
                sub = [r for r in rows if r["case"] == case and r["tool"] == tool and r["optimizer"] == opt]
                vals.append(sum(r["outcome"] == cls for r in sub) / len(sub))
            ax.bar(range(len(arms)), vals, bottom=bottoms, color=color, label=cls if j == 0 else None)
            bottoms = [b + v for b, v in zip(bottoms, vals)]
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([f"{t}\n{o.replace('+native_n_starts_', '+n_starts=')}" for t, o in arms], fontsize=7)
        ax.set_title(case, fontsize=9)
        ax.set_ylim(0, 1)
        ax.grid(True, axis="y")
        if j == 0:
            ax.set_ylabel("share of starts")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(classes), fontsize=7)
    fig.suptitle("Multi-start: outcome of every start, against the best terminal objective seen for the case (MANTRA's objective)")
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    save(fig, "multistart")
else:
    print("no multistart rows; skipped")

# ---------------------------------------------------------------------------------------------------------------------------
# Scaling: wall and peak RSS against each axis, and the thread axis speed-up / efficiency.
# ---------------------------------------------------------------------------------------------------------------------------
sc = ferx / "reports/scaling.json"
if sc.exists():
    rows = json.loads(sc.read_text())["rows"]
    axes_spec = [("subjects", "n_subjects", "subjects N"), ("observations", "n_obs", "observations per subject"), ("doses", "n_doses", "dose records per subject")]
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.2))
    for j, (axis, key, label) in enumerate(axes_spec):
        for tool in ("mantra", "ferx"):
            pts = sorted((r[key], r) for r in rows if r["axis"] == axis and r["tool"] == tool and not r["failed"])
            if not pts:
                continue
            axes[0][j].plot([p[0] for p in pts], [p[1]["wall_seconds"] for p in pts], marker="o" if tool == "mantra" else "s", color=COLOR[tool], ls=LS[tool], label=tool)
            rss = [(p[0], p[1]["peak_rss_bytes"] / 1e6) for p in pts if p[1].get("peak_rss_bytes")]
            if rss:
                axes[1][j].plot([a for a, _ in rss], [b for _, b in rss], marker="o" if tool == "mantra" else "s", color=COLOR[tool], ls=LS[tool], label=tool)
            for p in pts:  # a configuration outside the headline rule (not converged, or objectives apart) is marked
                if not p[1]["headline"]:
                    axes[0][j].plot([p[0]], [p[1]["wall_seconds"]], marker="x", color=ds.PINK, ms=10)
        for ax, yl in ((axes[0][j], "process wall, s (median)"), (axes[1][j], "peak resident set size, MB")):
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel(label)
            ax.set_ylabel(yl)
            ax.grid(True)
        axes[0][j].set_title(f"axis: {axis}" + (" (x = outside the headline rule)" if j == 0 else ""), fontsize=9)
        axes[0][j].legend(fontsize=7)
    for tool in ("mantra", "ferx"):
        pts = sorted((r["threads"], r) for r in rows if r["axis"] == "threads" and r["tool"] == tool and not r["failed"] and "speedup" in r)
        if pts:
            axes[0][3].plot([p[0] for p in pts], [p[1]["speedup"] for p in pts], marker="o" if tool == "mantra" else "s", color=COLOR[tool], ls=LS[tool], label=tool)
            axes[1][3].plot([p[0] for p in pts], [p[1]["efficiency"] for p in pts], marker="o" if tool == "mantra" else "s", color=COLOR[tool], ls=LS[tool], label=tool)
    ts = sorted({r["threads"] for r in rows if r["axis"] == "threads"})
    if ts:
        axes[0][3].plot(ts, ts, color=ds.TEXT_LIGHT, ls=":", lw=1, label="ideal")
        axes[1][3].axhline(1, color=ds.TEXT_LIGHT, ls=":", lw=1)
        axes[0][3].set_title("axis: threads (N = 300)", fontsize=9)
        axes[0][3].set_ylabel("speed-up vs 1 thread")
        axes[1][3].set_ylabel("parallel efficiency")
        for ax in (axes[0][3], axes[1][3]):
            ax.set_xlabel("threads")
            ax.set_xticks(ts)
            ax.grid(True)
        axes[0][3].legend(fontsize=7)
    fig.suptitle("Scaling, MANTRA rtr vs FeRx nlopt_lbfgs (one thread unless the axis is threads; same data for both tools)")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "scaling")
else:
    print("no scaling report; skipped")


# ---------------------------------------------------------------------------------------------------------------------------
# Efficiency breakdown: in-process objective (cold / warm), setup, and MANTRA's derivatives.
# ---------------------------------------------------------------------------------------------------------------------------
eff = ferx / "reports/efficiency.json"
if eff.exists():
    rows = [r for r in json.loads(eff.read_text())["rows"] if r["measure"] == "objective"]
    cases = list(dict.fromkeys(r["case"] for r in rows))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    width = 0.2
    for ax, (title, series) in zip(axes[:2], (("objective call (all conditional modes + log-determinants), ms", [("objective_cold_seconds", "cold"), ("objective_warm_seconds", "warm")]),
                                              ("setup (parse + compile), ms", [("setup_seconds", "setup")]))):
        for t, tool in enumerate(("mantra", "ferx")):
            for k, (key, label) in enumerate(series):
                xs = [i + (t * len(series) + k - (2 * len(series) - 1) / 2) * width for i in range(len(cases))]
                vals = [1000 * next(r[key] for r in rows if r["case"] == c and r["tool"] == tool) for c in cases]
                ax.bar(xs, vals, width, color=COLOR[tool], alpha=1.0 if label != "warm" else 0.55, label=f"{tool} {label}")
        ax.set_xticks(range(len(cases)))
        ax.set_xticklabels(cases, fontsize=8)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=9)
        ax.grid(True, axis="y")
        ax.legend(fontsize=7)
    ax = axes[2]
    for k, (key, label, colour) in enumerate((("objective_warm_seconds", "objective (warm)", ds.TEAL), ("gradient_seconds", "exact gradient", ds.PURPLE), ("observed_hessian_seconds", "observed Hessian", ds.BLUE))):
        vals = [1000 * next(r[key] for r in rows if r["case"] == c and r["tool"] == "mantra") for c in cases]
        ax.bar([i + (k - 1) * 0.25 for i in range(len(cases))], vals, 0.25, color=colour, label=label)
    ax.set_xticks(range(len(cases)))
    ax.set_xticklabels(cases, fontsize=8)
    ax.set_yscale("log")
    ax.set_title("MANTRA derivatives (FeRx exposes none), ms", fontsize=9)
    ax.grid(True, axis="y")
    ax.legend(fontsize=7)
    fig.suptitle("Efficiency breakdown at the case's init_eta0 point (one thread)")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "efficiency")
