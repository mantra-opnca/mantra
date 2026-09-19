#!/usr/bin/env python3
"""Evidence figures and tables for issue #99 (model-sourced dose values, event-scoped parameters).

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

and rewrites the tables between the `evidence:begin/end` markers of the directory's README.md.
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
scenarios = [json.loads((REPORTS / f"{name}.json").read_text()) for name in ORDER]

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


def tables():
    out = ["**Engine vs independent oracle** (dense grid, 96 observations per scenario; scaled "
           "residual is `|engine − oracle| / (1 + |oracle|)`):", "",
           "| Scenario | Kernel | Oracle | Points | Max abs error | Max scaled error | Gate |",
           "|---|---|---|---:|---:|---:|---:|"]
    oracle = {"generic_ode": "closed-form piecewise solution (amounts)",
              "zero_order": "exact clamped depletion", "michaelis_menten": "RK4, step 1e-3 h",
              "one_compartment_bolus": "RK4, step 1e-3 h", "iv_infusion": "RK4, step 1e-3 h",
              "mammillary_depot": "RK4, step 1e-3 h", "depot_dose_fraction": "RK4, step 1e-3 h",
              "matrix_exponential": "RK4, step 1e-3 h"}
    for s in scenarios:
        r = [abs(x) for x in residual(s)]
        out.append(f"| `{s['name']}` | {s['kernel']} | {oracle[s['name']]} | {len(r)} | "
                   f"{fmt(max(r))} | {fmt(check(s))} | {s['tolerance']:.0e} |")
    out += ["", "**First-order sensitivities vs central finite differences** (automatic derivatives "
            "flow through the state-dependent magnitude *and* the dose timing):", "",
            "| Scenario | Derivative | Points | FD step | Max abs deviation | Max abs derivative |",
            "|---|---|---:|---:|---:|---:|"]
    for s in scenarios:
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
    return "\n".join(out)


def rewrite_readme(block):
    path = BASE / "README.md"
    text = path.read_text()
    begin, end = "<!-- evidence:begin -->", "<!-- evidence:end -->"
    pattern = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.S)
    path.write_text(pattern.sub(lambda _: f"{begin}\n{block}\n{end}", text))


trajectories()
mechanism()
block = tables()
rewrite_readme(block)
(REPORTS / "tables.md").write_text(block + "\n")
if failures:
    print("\n".join(failures), file=sys.stderr)
    sys.exit(1)
print("state-dependent dosing evidence: all residuals within tolerance")
