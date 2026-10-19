#!/usr/bin/env python3
"""Issue #256, jet right-hand-side micro-wins: tables and plot from the committed reports (runs nothing).

Usage: generic_ode_jet_rhs_256.py REPO_ROOT

Inputs under validation/generic_ode_speed/reports/: first_order_fixed_bench_<case>.json and fixed_jet_tape_bench_indexed_<case>.json (tape-pass
microbenchmarks, `first_order_fixed_bench` and `fixed_jet_tape_bench` examples), jet_rhs_AC_256.json (before/after fits from
`generic_ode_verified_modes_256.py --name jet_rhs_AC_256`), jet_rhs_256_invariance.json (`generic_ode_stage1_invariance.py --tag jet_rhs_256`).
Writes jet_rhs_256_tables.md and ../jet_rhs_256.png.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

root = Path(sys.argv[1]).resolve()
rep = root / "validation/generic_ode_speed/reports"
sys.path.insert(0, str(root / "validation/scripts"))
import dashboard_style as ds  # noqa: E402

CASES = ["warfarin_ode_laplace", "mm_oral_ode"]
load = lambda name: json.loads((rep / name).read_text())
first = {c: load(f"first_order_fixed_bench_{c}.json") for c in CASES}
second = {c: load(f"fixed_jet_tape_bench_indexed_{c}.json") for c in CASES}
fits = load("jet_rhs_AC_256.json")["rows"]
inv = load("jet_rhs_256_invariance.json")

lines = ["### One tape pass, ns (best of 5, one thread)", "",
         "| case | pass | today (id-keyed maps) | indexed leaves | stack carrier + indexed leaves | total |", "|---|---|---|---|---|---|"]
for c in CASES:
    for w in first[c]["widths"]:
        lines.append(f"| {c} | first order, width {w['width']} (`ForwardValue`) | {w['forward_value_map_ns']:.0f} | {w['forward_value_indexed_ns']:.0f} | "
                     f"{w['fixed_indexed_ns']:.0f} | {w['forward_value_map_ns'] / w['fixed_indexed_ns']:.2f}x |")
    s = second[c]
    lines.append(f"| {c} | second order, width {s['width']} (`SecondOrderFixed`, already the carrier) | {s['fixed_ns_per_evaluation']:.0f} | {s['indexed_fixed_ns_per_evaluation']:.0f} | "
                 f"(not applicable) | {s['fixed_ns_per_evaluation'] / s['indexed_fixed_ns_per_evaluation']:.2f}x |")
lines += ["", "### Fits, before and after (`rtr`, one thread, median of 3)", "",
          "| case | start | arm | before s | after s | change | trace and model bit-equal | solves per order equal |", "|---|---|---|---|---|---|---|---|"]
ode = [r for r in fits if r["case"] in CASES and "error" not in r]
for r in ode:
    lines.append(f"| {r['case']} | {r['point']} | {r['arm']} | {r['before_wall_s']:.2f} | {r['after_wall_s']:.2f} | {100 * (r['after_wall_s'] / r['before_wall_s'] - 1):+.0f}% | "
                 f"{r['trace_bit_equal'] and r['model_bit_equal']} | {r['before_solves'] == r['after_solves']} |")
fitted = [r for r in fits if "error" not in r]
lines += ["", f"Bit-identical objective trace and fitted model on {sum(1 for r in fitted if r['trace_bit_equal'] and r['model_bit_equal'])} of {len(fitted)} fitted case / start / arm combinations."]
for arm in ("exact", "adaptive"):
    sub = [r for r in ode if r["arm"] == arm]
    b, a = sum(r["before_wall_s"] for r in sub), sum(r["after_wall_s"] for r in sub)
    lines.append(f"`generic_ode` cases, `{arm}` arm: {b:.1f} s to {a:.1f} s ({100 * (a / b - 1):+.0f}%) over {len(sub)} fits.")
lines += ["", "### `lbfgs` and `rtr` from the start point, objective and gradient traces, fitted model and solver counts compared bit for bit", ""]
lines += ["| case | optimizer | iterations | trace, model, counts bit-equal | median s before | after | change |", "|---|---|---|---|---|---|---|"]
for r in inv["rows"]:
    lines.append(f"| {r['case']} | {r['optimizer']} | {r['iterations']} | {r['bitwise_identical']} | {r['baseline_median_s']} | {r['new_median_s']} | {r['change_percent']:+.1f}% |")
(rep / "jet_rhs_256_tables.md").write_bytes(("\n".join(lines) + "\n").encode())
print("\n".join(lines[:40]))

ds.use()
fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
labels, today, now = [], [], []
for c in CASES:
    for w in first[c]["widths"]:
        labels.append(f"{c[:8]} first w{w['width']}")
        today.append(w["forward_value_map_ns"])
        now.append(w["fixed_indexed_ns"])
    labels.append(f"{c[:8]} second w{second[c]['width']}")
    today.append(second[c]["fixed_ns_per_evaluation"])
    now.append(second[c]["indexed_fixed_ns_per_evaluation"])
x = range(len(labels))
axes[0].bar([i - 0.2 for i in x], today, 0.4, color=ds.SERIES[0], label="before")
axes[0].bar([i + 0.2 for i in x], now, 0.4, color=ds.SERIES[1], label="after")
axes[0].set_xticks(list(x), labels, rotation=30, ha="right", fontsize=8)
axes[0].set_ylabel("ns per tape pass")
axes[0].set_title("one tape pass", fontsize=10)
axes[0].legend(fontsize=8)
names = [f"{r['case'][:8]} s{r['point']} {r['arm'][:3]}" for r in ode]
axes[1].bar(range(len(ode)), [100 * (r["after_wall_s"] / r["before_wall_s"] - 1) for r in ode], color=[ds.SERIES[2] if r["arm"] == "exact" else ds.SERIES[3] for r in ode])
axes[1].set_xticks(range(len(ode)), names, rotation=30, ha="right", fontsize=8)
axes[1].set_ylabel("wall change, %")
axes[1].set_title("whole fits, bit-identical (exact and adaptive arms)", fontsize=10)
fig.tight_layout()
fig.savefig(root / "validation/generic_ode_speed/jet_rhs_256.png", dpi=130)
print("wrote", rep / "jet_rhs_256_tables.md")
