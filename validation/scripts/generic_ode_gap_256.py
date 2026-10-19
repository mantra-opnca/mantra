#!/usr/bin/env python3
"""Tables and plots for issue #256 (remaining generic_ode gap to FeRx) from the checked-in reports.

Usage: generic_ode_gap_256.py REPO_ROOT

Reads reports/ferx_instrumented_*.json (FeRx solve and step counts and timed integrations), reports/ferx_profile_*.json,
reports/profile_<case>_post256_lbfgs.json (MANTRA solver telemetry and sampled time shares), reports/derivative_atol_*.json
and ../ferx/reports/optimizer_benchmark.json (gross wall). Writes gap_256.png, derivative_atol_256.png and
reports/gap_256_tables.md (the tables pasted into README section 5).

MANTRA's time per jet order is the sampled share of solve time x the benchmark's gross wall minus the measured load,
compile and finalize cost, so it is good to a few points; FeRx's is the wall time of its own `integrate_resolved_g` calls.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "validation/scripts"))
import dashboard_style as ds  # noqa: E402

out = root / "validation/generic_ode_speed"
rep = out / "reports"
CASES = ["warfarin_ode_laplace", "mm_oral_ode"]
# load + compile + finalize (population re-evaluation and diagnostics) per fit, measured with phase timers (section 5.3)
NON_SOLVE = {"warfarin_ode_laplace": 0.08, "mm_oral_ode": 0.17}
bench = {(r["case"], r["tool"], r["optimizer"]): r for r in json.loads((root / "validation/ferx/reports/optimizer_benchmark.json").read_text())["rows"]}

lines = []
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=False)
for ax, case in zip(axes, CASES):
    fx = json.loads((rep / f"ferx_instrumented_{case}.json").read_text())
    mp = json.loads((rep / f"profile_{case}_post256_lbfgs.json").read_text())
    wall = bench[(case, "mantra", "lbfgs")]["wall_seconds"] - NON_SOLVE[case]
    ferx_wall = bench[(case, "ferx", "nlopt_lbfgs")]["wall_seconds"]
    lines += [f"**{case}** (MANTRA `lbfgs` + adjoint, FeRx `nlopt_lbfgs`; one thread; gross wall {bench[(case, 'mantra', 'lbfgs')]['wall_seconds']:.1f} s vs {ferx_wall:.1f} s)", "",
              "| tool | jet | solves | steps/solve | width | seconds | us/step |", "|---|---|---|---|---|---|---|"]
    bars = []
    for ty, t in sorted(fx["totals_by_jet_type"].items()):
        sec = t["nanos"] / 1e9
        name = {"f64": "value-only (f64)"}.get(ty, "first-order (Dual1, mode gradient)" if ty.startswith("Dual1") else "second-order (DualMixed, outer jets)")
        lines.append(f"| FeRx | {name} | {t['calls']:,} | {t['attempted'] / t['calls']:.0f} | {'1' if ty == 'f64' else ty.split('<')[1].rstrip('>')} | {sec:.2f} | {t['nanos'] / 1e3 / t['attempted']:.2f} |")
        bars.append(("FeRx", name.split(" (")[0], sec))
    for o in mp["by_order"]:
        if o["order"] == "first" and o["solves"] < 100:
            continue
        sec = o["sampled_time_share"] * wall
        lines.append(f"| MANTRA | {'value-only' if o['order'] == 'value' else o['order'] + '-order'} | {o['solves']:,} | {o['mean_steps_per_solve']:.0f} | {o['mean_augmented_state_width']:.0f} | {sec:.2f} | "
                     f"{sec * 1e6 / (o['solves'] * o['mean_steps_per_solve']):.2f} |")
        bars.append(("MANTRA", "value-only" if o["order"] == "value" else f"{o['order']}-order", sec))
    lines.append("")
    colors = {"value-only": ds.SERIES[0], "first-order": ds.SERIES[1], "second-order": ds.SERIES[2], "higher-order": ds.SERIES[3]}
    for k, tool in enumerate(["FeRx", "MANTRA"]):
        bottom = 0.0
        for t, label, sec in bars:
            if t != tool:
                continue
            ax.bar(tool, sec, bottom=bottom, color=colors.get(label, ds.SERIES[3]))
            ax.text(k, bottom + sec / 2, f"{label}\n{sec:.2f} s", ha="center", va="center", fontsize=7)
            bottom += sec
    ax.set_title(f"{case}: ODE seconds by jet order")
    ax.set_ylabel("seconds (gross wall minus load/compile/finalize)")
    ax.grid(axis="y")
fig.tight_layout()
fig.savefig(out / "gap_256.png", dpi=130)

# derivative atol sweep
for case in CASES:
    path = rep / f"derivative_atol_{case}.json"
    if not path.exists():
        continue
    rows = json.loads(path.read_text())["rows"]
    lines += [f"**Derivative-slot absolute tolerance, {case}** (value slots keep atol; baseline = unset)", "",
              "| optimizer | higher-order | deriv. atol | wall (s) | iterations | 2nd steps/solve | higher steps/solve | objective shift | max rel. param dev |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["failed"]:
            lines.append(f"| {r['optimizer']} | {r['higher_order']} | {r['derivative_atol']} | failed | | | | | |")
            continue
        lines.append(f"| {r['optimizer']} | {r['higher_order']} | {r['derivative_atol']} | {r['wall_seconds']:.1f} | {r['iterations']}{'' if r['converged'] else ' (not converged)'} | "
                     f"{r['second_steps_per_solve']:.0f} | {r['higher_steps_per_solve']:.0f} | {r.get('objective_shift_vs_baseline', float('nan')):+.1e} | {r.get('max_rel_param_dev_vs_baseline', float('nan')):.1e} |")
    lines.append("")

have = [c for c in CASES if (rep / f"derivative_atol_{c}.json").exists()]
if have:
    fig, axes = plt.subplots(len(have), 2, figsize=(11, 3.8 * len(have)), squeeze=False)
    for row, case in enumerate(have):
        rows = json.loads((rep / f"derivative_atol_{case}.json").read_text())["rows"]
        for opt, style in (("rtr", "-"), ("lbfgs", "--")):
            for higher, color in (("bdf", ds.SERIES[0]), ("auto", ds.ORANGE)):
                sel = [r for r in rows if r["optimizer"] == opt and r["higher_order"] == higher and not r["failed"]]
                xs = [r["derivative_atol"] if r["derivative_atol"] != "none" else "unset" for r in sel]
                axes[row][0].plot(xs, [r["wall_seconds"] for r in sel], style, marker="o", color=color, label=f"{opt}, higher={higher}")
                axes[row][1].plot(xs, [abs(r["objective_shift_vs_baseline"]) + 1e-12 for r in sel], style, marker="o", color=color)
        axes[row][0].set_title(f"{case}: wall by derivative atol")
        axes[row][0].set_ylabel("seconds")
        axes[row][1].set_yscale("log")
        axes[row][1].axhline(3e-6, color="gray", ls=":")
        axes[row][1].set_title("|objective shift| vs baseline (dotted: 3e-6)")
        for ax in axes[row]:
            ax.set_xlabel("absolute tolerance of derivative slots")
            ax.grid(True)
        axes[row][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "derivative_atol_256.png", dpi=130)


# quasi-Newton mode search (item 2)
qn_rows = []
for f, label in (("qn_mode_warfarin_ode_laplace.json", "default (`bdf` first order)"), ("qn_mode_warfarin_ode_laplace_first_tsit45.json", "first order `tsit45`"),
                 ("qn_mode_mm_oral_ode_first_tsit45.json", "first order `tsit45`")):
    path = rep / f
    if not path.exists():
        continue
    d = json.loads(path.read_text())
    for r in d["rows"]:
        qn_rows.append((d["case"], label, r))
if qn_rows:
    lines += ["**Quasi-Newton conditional-mode search against damped Newton** (one thread, each fit run alone)", "",
              "| case | first-order stepper | optimizer | mode search | wall (s) | outer iterations | value / first / second / higher solves | mode iterations per search | objective shift | max rel. param dev |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for case, label, r in qn_rows:
        sv = r["solves"]
        lines.append(f"| {case} | {label} | {r['optimizer']} | {r['arm'].replace('_', ' ')} | {r['wall_seconds']:.1f} | {r['iterations']}{'' if r['converged'] else ' (not converged)'} | "
                     f"{sv['value']:,} / {sv['first']:,} / {sv['second']:,} / {sv['higher']:,} | {r['mean_conditional_mode_iterations']:.2f} | "
                     f"{r.get('objective_shift_vs_baseline', 0):+.1e} | {r.get('max_rel_param_dev_vs_baseline', 0):.1e} |")
    lines.append("")

(rep / "gap_256_tables.md").write_bytes(("\n".join(lines) + "\n").encode())
print("\n".join(lines))
