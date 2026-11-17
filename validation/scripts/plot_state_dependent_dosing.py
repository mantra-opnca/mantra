#!/usr/bin/env python3
"""Evidence figures and tables for issues #99 and #197 (model-sourced dose values, event-scoped
parameters, dose timing under occasions, likelihoods that read the state).

Reads validation/state_dependent_dosing/reports/<scenario>.json, written by
`cargo test -p mantra-engine --test state_dependent_dosing_kernels` when
MANTRA_STATE_DEPENDENT_TABLE_DIR is set: for each kernel, the engine's prediction on a dense grid
next to an independent oracle (fixed-step RK4 of the kernel's ODE with hand-applied dose events, or
an exact clamped depletion), and the automatic-versus-finite-difference deviation of the first-order
eta sensitivities. Draws

- assets/state-dependent-dosing-trajectories.{png,svg}: engine vs oracle per kernel, dose times
  marked, residual strip under each panel;
- assets/state-dependent-dosing-mechanism.{png,svg}: the IV-bolus scenario against a naive control
  (F = 1, lag = 0), with the resolved bioavailability and lag of each dose;
- assets/state-dependent-dosing-absorption.{png,svg} and assets/state-dependent-dosing-stages.{png,svg}:
  the absorption-history kernels (`mammillary_linear` absorption models, `transit_absorption_linear`),
  every prediction and every readable absorption stage against an independent ODE chain or quadrature;
- assets/state-dependent-dosing-occasion.{png,svg}: the occasion-level and `iov_lumped` scenarios
  (a dose resolved under its own occasion's parameters) against a control that seeds one dose
  context for the whole subject, with the bioavailability each dose resolved;

and rewrites the tables between the `evidence:begin/end` markers of the directory's README.md, including
the occasion-timing scenarios (`state_dependent_dosing_occasion_timing`) and the recovery of a likelihood
that reads the state (`mantra-fit`'s `state_reading_likelihood_recovery`, `--ignored`).
Exits nonzero if any residual exceeds its stated tolerance, so the figures are evidence, not
decoration.
"""

import json
import pathlib
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
BASE = ROOT / "validation" / "state_dependent_dosing"
REPORTS, ASSETS = BASE / "reports", BASE / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

ORDER = ["one_compartment_bolus", "iv_infusion", "mammillary_depot", "depot_dose_fraction",
         "michaelis_menten", "zero_order", "matrix_exponential", "generic_ode"]
OCCASION = ["occasion_one_compartment", "occasion_generic_ode", "iov_lumped"]
scenarios = [json.loads((REPORTS / f"{name}.json").read_text()) for name in ORDER]
occasion_scenarios = [json.loads((REPORTS / f"{name}.json").read_text()) for name in OCCASION]
ABSORPTION = ["absorption_first_order", "absorption_zero_order", "absorption_parallel",
              "absorption_k0ka", "absorption_k0ka_star", "transit_integer_n",
              "transit_continuous_n", "transit_savic"]
absorption_scenarios = [json.loads((REPORTS / f"{name}.json").read_text()) for name in ABSORPTION]
# Issue #197: model-sourced dose timing under occasion-level effects, against the closed form.
TIMING = [f"occasion_timing_{q}_{k}" for q in ("lag", "duration")
          for k in ("analytical", "matrix_exponential", "generic_ode")]
timing_scenarios = [json.loads((REPORTS / f"{name}.json").read_text()) for name in TIMING]
recovery = json.loads((REPORTS / "state_reading_recovery.json").read_text())

ORACLE, ENGINE, CONTROL = "#2a78d6", "#eb6834", "#8a8984"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
failures = []


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def residual(s):
    return [a - b for a, b in zip(s["engine"], s["oracle"])]


def check(s):
    worst = max(abs(r) / (1 + abs(o)) for r, o in zip(residual(s), s["oracle"]))
    if worst > s["tolerance"]:
        failures.append(f"{s['name']}: scaled residual {worst:.3e} > {s['tolerance']:.1e}")
    return worst


def trajectories():
    rows = (len(scenarios) + 1) // 2
    fig = plt.figure(figsize=(10.2, 3.0 * rows))
    outer = fig.add_gridspec(rows, 2, hspace=0.6, wspace=0.34)
    for i, s in enumerate(scenarios):
        inner = outer[i // 2, i % 2].subgridspec(2, 1, height_ratios=[4, 1], hspace=0.08)
        ax, rs = fig.add_subplot(inner[0]), fig.add_subplot(inner[1], sharex=None)
        t = s["times"]
        for d in s["dose_times"]:
            ax.axvline(d, color=MUTED, linewidth=0.7, alpha=0.6)
            rs.axvline(d, color=MUTED, linewidth=0.7, alpha=0.6)
        ax.plot(t, s["oracle"], color=ORACLE, linewidth=1.6, label="independent oracle")
        ax.plot(t[::3], s["engine"][::3], "o", color=ENGINE, markersize=3.2, label="MANTRA")
        res = residual(s)
        peak = max(abs(r) for r in res)
        unit = 10 ** (int(f"{peak:.0e}".split("e")[1]) if peak > 0 else 0)
        rs.plot(t, [r / unit for r in res], color=ENGINE, linewidth=0.9)
        rs.axhline(0, color=MUTED, linewidth=0.5)
        rs.set_ylim(-1.3, 1.3) if peak == 0 else rs.set_ylim(min(-0.2, min(res) / unit * 1.2),
                                                             max(0.2, max(res) / unit * 1.2))
        ax.set_title(s["kernel"], fontsize=8.5, loc="left", color=INK)
        ax.set_ylabel("amount (mg)" if s["name"] in ("matrix_exponential", "generic_ode")
                      else "conc. (mg/L)")
        rs.set_ylabel(f"resid. ×{unit:g}" if peak > 0 else "resid. = 0",
                      fontsize=7.5)
        rs.set_xlabel("time (h)")
        ax.tick_params(labelbottom=False)
        rs.set_xlim(ax.get_xlim())
        ax.yaxis.set_label_coords(-0.13, 0.5)
        rs.yaxis.set_label_coords(-0.13, 0.5)
        style(ax), style(rs)
        if i == 0:
            ax.legend(frameon=False, fontsize=7.5, loc="upper right")
        check(s)
    for ext in ("png", "svg"):
        fig.savefig(ASSETS / f"state-dependent-dosing-trajectories.{ext}", dpi=170,
                    bbox_inches="tight")
    plt.close(fig)


def mechanism():
    s = next(x for x in scenarios if x["name"] == "one_compartment_bolus")
    doses = s["resolved_doses"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 3.3), gridspec_kw={"width_ratios": [2.3, 1]})
    ax.plot(s["times"], s["control"], color=CONTROL, linestyle="--", linewidth=1.3,
            label=s["control_label"])
    ax.plot(s["times"], s["oracle"], color=ORACLE, linewidth=1.8, label="state-dependent (oracle)")
    ax.plot(s["times"][::3], s["engine"][::3], "o", color=ENGINE, markersize=3.2, label="MANTRA")
    top = max(s["control"])
    for d in doses:
        ax.annotate("", xy=(d["applied_at_h"], top * 1.04), xytext=(d["time"], top * 1.04),
                    arrowprops={"arrowstyle": "->", "color": MUTED, "linewidth": 0.9})
        ax.plot([d["time"]], [top * 1.04], "|", color=MUTED, markersize=7)
    ax.set_xlabel("time (h)")
    ax.set_ylabel("central concentration (mg/L)")
    ax.set_title("Arrows: nominal dose time → applied time (lag from pre-dose state)",
                 fontsize=8.5, loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right", bbox_to_anchor=(1.0, 0.9))
    style(ax)
    idx = list(range(len(doses)))
    w = 0.38
    bx.bar([i - w / 2 for i in idx], [d["bioavailability"] for d in doses], w, color=ORACLE,
           label="bioavailability F")
    bx.set_ylim(0, 1.15)
    bx.set_ylabel("F")
    bx.set_xticks(idx, [f"dose {i + 1}\nt = {d['time']:g} h" for i, d in enumerate(doses)])
    bx2 = bx.twinx()
    bx2.bar([i + w / 2 for i in idx], [d["lag_h"] for d in doses], w, color=ENGINE, label="lag (h)")
    bx2.set_ylabel("lag (h)")
    bx2.set_ylim(0, max(d["lag_h"] for d in doses) * 1.4)
    for side in ("top",):
        bx.spines[side].set_visible(False)
        bx2.spines[side].set_visible(False)
    bx.set_title("Resolved per dose", fontsize=8.5, loc="left")
    h1, l1 = bx.get_legend_handles_labels()
    h2, l2 = bx2.get_legend_handles_labels()
    bx.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(ASSETS / f"state-dependent-dosing-mechanism.{ext}", dpi=170,
                    bbox_inches="tight")
    plt.close(fig)


def fmt(x):
    return f"{x:.2e}" if x else "0"


def occasion():
    fig = plt.figure(figsize=(11.2, 6.6))
    grid = fig.add_gridspec(2, len(occasion_scenarios), height_ratios=[2.2, 1], hspace=0.62,
                            wspace=0.36)
    for i, s in enumerate(occasion_scenarios):
        ax, bx = fig.add_subplot(grid[0, i]), fig.add_subplot(grid[1, i])
        t = s["times"]
        for d in s["dose_times"]:
            ax.axvline(d, color=MUTED, linewidth=0.7, alpha=0.6)
        ax.plot(t, s["control"], color=CONTROL, linestyle="--", linewidth=1.3,
                label="one context for the subject")
        ax.plot(t, s["oracle"], color=ORACLE, linewidth=1.7, label="independent oracle")
        ax.plot(t[::3], s["engine"][::3], "o", color=ENGINE, markersize=3.2, label="MANTRA")
        ax.set_title(s["kernel"].replace(", ", ",\n"), fontsize=8.5, loc="left", color=INK)
        ax.set_xlabel("time (h); lines: dose opening an occasion", fontsize=7.5)
        ax.set_ylabel("amount (mg)" if s["name"] == "occasion_generic_ode" else "conc. (mg/L)")
        style(ax)
        check(s)
        doses = s["resolved_doses"]
        idx = list(range(len(doses)))
        top = max(d["bioavailability"] for d in doses)
        bx.bar(idx, [d["bioavailability"] for d in doses], 0.5, color=ORACLE)
        for j, d in enumerate(doses):
            bx.text(j, d["bioavailability"] + 0.03 * top, f"F = {d['bioavailability']:.2f}\n"
                    f"A_pre = {d['pre_dose_amount_mg']:.1f} mg", ha="center", va="bottom",
                    fontsize=7, color=MUTED)
        bx.set_xticks(idx, [f"occasion {d['occasion']}\nt = {d['time']:g} h" for d in doses])
        bx.set_xlim(-0.7, len(doses) - 0.3)
        bx.set_ylim(0, top * 1.45)
        bx.set_ylabel("resolved F")
        bx.spines["top"].set_visible(False)
        bx.spines["right"].set_visible(False)
        if i == 0:
            ax.legend(frameon=False, fontsize=7.2, loc="upper right")
    for ext in ("png", "svg"):
        fig.savefig(ASSETS / f"state-dependent-dosing-occasion.{ext}", dpi=170,
                    bbox_inches="tight")
    plt.close(fig)


STAGE_COLORS = ["#2a78d6", "#eb6834", "#3a9e6f", "#8a5cc7", "#0b0b0b"]


def absorption():
    fig = plt.figure(figsize=(10.4, 5.4))
    outer = fig.add_gridspec(2, 4, hspace=0.75, wspace=0.34)
    for i, s in enumerate(absorption_scenarios):
        inner = outer[i // 4, i % 4].subgridspec(2, 1, height_ratios=[4, 1], hspace=0.1)
        ax, rs = fig.add_subplot(inner[0]), fig.add_subplot(inner[1])
        t = s["times"]
        for d in s["dose_times"]:
            ax.axvline(d, color=MUTED, linewidth=0.7, alpha=0.6)
            rs.axvline(d, color=MUTED, linewidth=0.7, alpha=0.6)
        ax.plot(t, s["oracle"], color=ORACLE, linewidth=1.5, label="independent oracle")
        ax.plot(t[::3], s["engine"][::3], "o", color=ENGINE, markersize=2.8, label="MANTRA")
        res = residual(s)
        peak = max(abs(r) for r in res)
        unit = 10 ** (int(f"{peak:.0e}".split("e")[1]) if peak > 0 else 0)
        rs.plot(t, [r / unit for r in res], color=ENGINE, linewidth=0.8)
        rs.axhline(0, color=MUTED, linewidth=0.5)
        ax.set_title(s["name"].replace("absorption_", "mammillary ").replace("_", " "),
                     fontsize=8, loc="left", color=INK)
        ax.set_ylabel("conc. (mg/L)", fontsize=7.5)
        rs.set_ylabel(f"resid. ×{unit:g}" if peak > 0 else "resid. = 0", fontsize=7)
        rs.set_xlabel("time (h)", fontsize=7.5)
        ax.tick_params(labelbottom=False, labelsize=7)
        rs.tick_params(labelsize=7)
        rs.set_xlim(ax.get_xlim())
        style(ax), style(rs)
        if i == 0:
            ax.legend(frameon=False, fontsize=7, loc="upper right")
        check(s)
    for ext in ("png", "svg"):
        fig.savefig(ASSETS / f"state-dependent-dosing-absorption.{ext}", dpi=170,
                    bbox_inches="tight")
    plt.close(fig)


def stages():
    shown = ["absorption_first_order", "absorption_parallel", "absorption_k0ka",
             "transit_integer_n", "transit_continuous_n", "transit_savic"]
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 5.6), sharex=True)
    for ax, name in zip(axes.flat, shown):
        s = next(x for x in absorption_scenarios if x["name"] == name)
        t = s["times"]
        for d in s["dose_times"]:
            ax.axvline(d, color=MUTED, linewidth=0.7, alpha=0.5)
        for k, stage in enumerate(s["stage_reads"]):
            color = STAGE_COLORS[k % len(STAGE_COLORS)]
            ax.plot(t, stage["oracle"], color=color, linewidth=1.5, label=stage["name"])
            ax.plot(t[::3], stage["engine"][::3], "o", markerfacecolor="white",
                    markeredgecolor=color, markersize=3.2)
        ax.set_title(name.replace("_", " "), fontsize=8.5, loc="left", color=INK)
        ax.set_ylabel("amount (mg)", fontsize=8)
        ax.legend(frameon=False, fontsize=7, loc="upper right")
        style(ax)
    for ax in axes[-1]:
        ax.set_xlabel("time (h)")
    fig.suptitle("Readable absorption stages: lines = independent oracle, open dots = MANTRA "
                 "(vertical lines: nominal dose times)", fontsize=8.5, x=0.01, ha="left",
                 color=MUTED)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(ASSETS / f"state-dependent-dosing-stages.{ext}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def tables():
    out = ["**Engine vs independent oracle** (dense grid, 96 observations per scenario; scaled "
           "residual is `|engine − oracle| / (1 + |oracle|)`):", "",
           "| Scenario | Kernel | Oracle | Points | Max abs error | Max scaled error | Gate |",
           "|---|---|---|---:|---:|---:|---:|"]
    oracle = {"absorption_first_order": "explicit ODE chain, RK4 step 1e-3 h",
              "absorption_zero_order": "explicit ODE chain, RK4 step 1e-3 h",
              "absorption_parallel": "explicit ODE chain, RK4 step 1e-3 h",
              "absorption_k0ka": "explicit ODE chain, RK4 step 1e-3 h",
              "absorption_k0ka_star": "explicit ODE chain, RK4 step 1e-3 h",
              "transit_integer_n": "explicit 3-stage ODE chain, RK4 step 1e-3 h",
              "transit_continuous_n": "adaptive Simpson quadrature (Γ density)",
              "transit_savic": "adaptive Simpson quadrature (Γ density)",
              "occasion_one_compartment": "hand-derived closed form (per-occasion mono-exponential)",
              "occasion_generic_ode": "hand-derived closed form (amounts)",
              "iov_lumped": "hand-derived closed form (per-occasion mono-exponential)",
              "generic_ode": "closed-form piecewise solution (amounts)",
              "zero_order": "exact clamped depletion", "michaelis_menten": "RK4, step 1e-3 h",
              "one_compartment_bolus": "RK4, step 1e-3 h", "iv_infusion": "RK4, step 1e-3 h",
              "mammillary_depot": "RK4, step 1e-3 h", "depot_dose_fraction": "RK4, step 1e-3 h",
              "matrix_exponential": "RK4, step 1e-3 h"}
    for name in TIMING:
        oracle[name] = "hand-derived closed form, the moved step under the dose's own occasion"
    for s in scenarios + occasion_scenarios + absorption_scenarios + timing_scenarios:
        r = [abs(x) for x in residual(s)]
        out.append(f"| `{s['name']}` | {s['kernel']} | {oracle[s['name']]} | {len(r)} | "
                   f"{fmt(max(r))} | {fmt(check(s))} | {s['tolerance']:.0e} |")
    out += ["", "**First-order sensitivities vs central finite differences** (automatic derivatives "
            "flow through the state-dependent magnitude *and* the dose timing):", "",
            "| Scenario | Derivative | Points | FD step | Max abs deviation | Max abs derivative |",
            "|---|---|---:|---:|---:|---:|"]
    for s in scenarios + occasion_scenarios + absorption_scenarios + timing_scenarios:
        for row in s["sensitivities"]:
            out.append(f"| `{s['name']}` | {row['label']} | {row['points']} | "
                       f"{row['finite_difference_step']:.0e} | {fmt(row['max_abs_deviation'])} | "
                       f"{row['max_abs_derivative']:.3g} |")
    b = next(x for x in scenarios if x["name"] == "one_compartment_bolus")
    out += ["", "**Resolved doses, IV bolus scenario** (each dose's F and lag come from the "
            "concentration just before it; the control applies F = 1, lag = 0):", "",
            "| Nominal time (h) | Pre-dose C (mg/L) | F | Lag (h) | Applied at (h) | "
            "Absorbed (mg of 100) |", "|---:|---:|---:|---:|---:|---:|"]
    for d in b["resolved_doses"]:
        out.append(f"| {d['time']:g} | {d['pre_dose_concentration_mg_per_l']:.4f} | "
                   f"{d['bioavailability']:.4f} | {d['lag_h']:.4f} | {d['applied_at_h']:.4f} | "
                   f"{d['absorbed_amount_mg']:.3f} |")
    gap = max(abs(a - c) for a, c in zip(b["oracle"], b["control"]))
    out += ["", f"Largest difference from the naive control: {gap:.3f} mg/L "
            f"(peak control concentration {max(b['control']):.2f} mg/L), so the tests would fail "
            "under an implementation that ignored the state.", ""]
    dsc = next(x for x in scenarios if x["name"] == "depot_dose_fraction")
    out += ["**Resolved dose split, two parallel depots** (`FR1 = 0.5 / (1 + depot_1 / D50)`, "
            "`FR2 = 1 − FR1`, both read from depot 1 just before the dose):", "",
            "| Nominal time (h) | Depot 1 before dose (mg) | Fraction to depot 1 | "
            "Fraction to depot 2 |", "|---:|---:|---:|---:|"]
    for d in dsc["resolved_doses"]:
        out.append(f"| {d['time']:g} | {d['pre_dose_depot_1_mg']:.3f} | "
                   f"{d['fraction_depot_1']:.4f} | {d['fraction_depot_2']:.4f} |")
    cg = max(abs(a - c) for a, c in zip(dsc["oracle"], dsc["control"]))
    out += ["", f"Largest difference from a fixed 50/50 split: {cg:.4f} mg/L.", ""]
    o = next(x for x in occasion_scenarios if x["name"] == "occasion_one_compartment")
    out += ["**Resolved doses under occasion-level effects** (`F = F0·exp(κ_F)/(1 + A_pre/D50)`, "
            "`amount = AMT·exp(κ_A)`, each read under the occasion the dose opens):", "",
            "| Occasion | Dose time (h) | κ_F | κ_A | Pre-dose amount (mg) | F | Dose (mg) | "
            "Absorbed (mg) |", "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for d in o["resolved_doses"]:
        out.append(f"| {d['occasion']} | {d['time']:g} | {d['kappa_f']:+.2f} | {d['kappa_a']:+.2f} | "
                   f"{d['pre_dose_amount_mg']:.3f} | {d['bioavailability']:.4f} | "
                   f"{d['dose_amount_mg']:.3f} | {d['absorbed_amount_mg']:.3f} |")
    for x in occasion_scenarios:
        gap = max(abs(a - c) for a, c in zip(x["oracle"], x["control"]))
        peak = max(x["oracle"])
        out.append("")
        out.append(f"`{x['name']}`: largest difference from {x['control_label']}: {gap:.3f} "
                   f"(peak {peak:.2f}), so the tests fail under an implementation that seeds one "
                   "dose context for the whole subject.")
    for x in timing_scenarios:
        gap = max(abs(a - c) for a, c in zip(x["oracle"], x["control"]))
        out.append("")
        out.append(f"`{x['name']}`: largest difference from {x['control_label']}: {gap:.3f} mg "
                   f"(peak {max(x['oracle']):.2f} mg), so the tests fail under an implementation "
                   "that applies a moved dose under the occasion it lands in.")
    out.append("")
    r = recovery
    ids = list(r["truth"])
    out += [f"**Recovery of a likelihood that reads the state** (issue #197; {len(r['runs'])} data "
            f"sets of {r['subjects']} subjects, {r['observations_per_subject']} observations each, "
            "simulated from the truth with `sd = SIGMA (1 + Peripheral / 40)`; each fitted by the "
            "default `rtr` on the Monte Carlo score metric from a start moved off the truth; relative "
            "error of each estimate; the control fits the first data set with `sd = SIGMA`):", "",
            "| Data set (seed) | " + " | ".join(f"`{i}`" for i in ids)
            + " | Objective | At the truth | Iterations |",
            "|---|" + "---:|" * (len(ids) + 3)]
    def row(label, estimates, tail):
        cells = []
        for i in ids:
            err = estimates[i] / r["truth"][i] - 1
            cells.append(f"{err:+.1%}")
        return f"| {label} | " + " | ".join(cells) + f" | {tail} |"
    for run in r["runs"]:
        out.append(row(run["seed"], run["estimates"],
                       f"{run['objective']:.3f} | {run['objective_at_truth']:.3f} | "
                       f"{run['iterations']}"))
        for i in ids:
            err = run["estimates"][i] / r["truth"][i] - 1
            if abs(err) > 0.15:
                failures.append(f"recovery seed {run['seed']}: {i} off by {err:+.1%}")
        if not run["converged"] or run["objective"] > run["objective_at_truth"]:
            failures.append(f"recovery seed {run['seed']}: not at least the truth's objective")
    c = r["control"]
    out.append(row(f"control, `sd = SIGMA` ({c['seed']})", c["estimates"],
                   f"{c['objective']:.3f} | | {c['iterations']}"))
    mean = {i: sum(run["estimates"][i] / r["truth"][i] - 1 for run in r["runs"]) / len(r["runs"])
            for i in ids}
    out += ["", "Mean relative error over the data sets: "
            + ", ".join(f"`{i}` {mean[i]:+.1%}" for i in ids)
            + ". Every fit converged at an objective no higher than the truth's. The control's "
            "`SIGMA` absorbs the variance the state explains.", ""]
    out += ["**Readable absorption stages vs the oracle** (each name a dose can read; the oracle's "
            "chain state or quadrature, at 96 observation times):", "",
            "| Scenario | Read | Peak (mg) | Max abs error (mg) | Max scaled error |",
            "|---|---|---:|---:|---:|"]
    for x in absorption_scenarios:
        for stage in x["stage_reads"]:
            err = [abs(a - b) for a, b in zip(stage["engine"], stage["oracle"])]
            scaled = max(e / (1 + abs(o)) for e, o in zip(err, stage["oracle"]))
            out.append(f"| `{x['name']}` | `{stage['name']}` | {max(stage['oracle']):.2f} | "
                       f"{fmt(max(err))} | {fmt(scaled)} |")
            if scaled > 1e-3:
                failures.append(f"{x['name']}/{stage['name']}: stage read {scaled:.2e} > 1e-3")
    out.append("")
    return "\n".join(out)


def rewrite_readme(block):
    path = BASE / "README.md"
    text = path.read_text()
    begin, end = "<!-- evidence:begin -->", "<!-- evidence:end -->"
    pattern = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.S)
    path.write_bytes(pattern.sub(lambda _: f"{begin}\n{block}\n{end}", text).encode())


trajectories()
mechanism()
occasion()
absorption()
stages()
block = tables()
rewrite_readme(block)
(REPORTS / "tables.md").write_bytes((block + "\n").encode())
if failures:
    print("\n".join(failures), file=sys.stderr)
    sys.exit(1)
print("state-dependent dosing evidence: all residuals within tolerance")
