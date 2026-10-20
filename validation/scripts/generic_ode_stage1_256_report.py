#!/usr/bin/env python3
"""Tables and a plot for issue #256 gate D, stage 1, from the checked-in reports.

Usage: generic_ode_stage1_256_report.py REPO_ROOT [--stage 1|2|3|4]  (3 = stage 2c, 4 = stage 3)

Reads reports/stage1_256_invariance.json (baseline vs new wall, bitwise comparison, solve counts),
reports/profile_<case>_stage1_256_<optimizer>.json and the pre-stage reports/profile_<case>_post256_<optimizer>.json
(sampled self-time families and time shares by jet order), and reports/ferx_instrumented_<case>.json. Writes
stage<N>_256.png and reports/stage<N>_256_tables.md (pasted into README sections 5.7 to 5.10).

MANTRA's second-order microseconds per step is the sampled share of solve time x (median wall minus the measured load,
compile and finalize cost) / steps, the same estimate as reports/gap_256_tables.md, so it is good to a few points. The
baseline column of that estimate uses the `lbfgs` + adjoint benchmark wall of 5.1; here both columns use this script's own
median walls, so the two baselines differ by a few percent.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--stage", type=int, choices=(1, 2, 3, 4), default=1)
args = ap.parse_args()
root = Path(args.root).resolve()
# stage 1 compares the pre-stage profile (`post256`) with `stage1_256`; stage 2 compares `stage1_256` with `stage2_256`
TAGS = {1: ("post256", "stage1_256"), 2: ("stage1_256", "stage2_256"), 3: ("stage2_256", "stage2c_256"), 4: ("stage2c_256", "stage3_256")}
BEFORE, AFTER = TAGS[args.stage]
STAGE = {1: "1", 2: "2", 3: "2c", 4: "3"}[args.stage]  # `--stage 3` is gate D stage 2c, `--stage 4` stage 3
NAME = {1: "stage1_256", 2: "stage2_256", 3: "stage2c_256", 4: "stage3_256"}[args.stage]
sys.path.insert(0, str(root / "validation/scripts"))
import dashboard_style as ds  # noqa: E402

out = root / "validation/generic_ode_speed"
rep = out / "reports"
NON_SOLVE = {"warfarin_ode_laplace": 0.08, "mm_oral_ode": 0.17}
FERX_SECOND = {"warfarin_ode_laplace": 1.07, "mm_oral_ode": 1.33}  # us/step, reports/gap_256_tables.md (section 5.1)
inv = json.loads((rep / f"{NAME}_invariance.json").read_text())

lines = ["| case | optimizer | iterations | final objective | bitwise identical | baseline s | now s | change |",
         "|---|---|---|---|---|---|---|---|"]
for r in inv["rows"]:
    lines.append(f"| {r['case']} | {r['optimizer']} | {r['iterations']} | {r['final_objective']} | "
                 f"{'yes' if r['bitwise_identical'] else '**NO**'} | {r['baseline_median_s']:.2f} | {r['new_median_s']:.2f} | "
                 f"{r['change_percent']:+.1f}% |")
lines.append("")

FAMILIES = ["jet tensor indexing/products", "tape execution", "allocation", "solver / linear algebra", "other"]
lines += ["| case | optimizer | build | " + " | ".join(FAMILIES) + " | value / first / second / higher share of solve time |",
          "|---|---|---|" + "---|" * len(FAMILIES) + "---|"]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
labels, before, after, per_step = [], [], [], []
for r in inv["rows"]:
    case, opt = r["case"], r["optimizer"]
    rows = {}
    for build, tag in (("before", f"{BEFORE}_{opt}"), ("after", f"{AFTER}_{opt}")):
        p = json.loads((rep / f"profile_{case}_{tag}.json").read_text())
        fam = p["self_time_by_family"]
        shares = {x["order"]: x["sampled_time_share"] for x in p["by_order"]}
        rows[build] = (fam, shares)
        lines.append(f"| {case} | {opt} | {build} | " + " | ".join(f"{100 * fam.get(f, 0):.0f}%" for f in FAMILIES) + " | " +
                     " / ".join(f"{100 * shares.get(o, 0):.0f}" for o in ("value", "first", "second", "higher")) + " |")
    steps = r["solve_counts"]["second"][1]
    solve_wall = r["new_median_s"] - NON_SOLVE[case]
    us = 1e6 * rows["after"][1]["second"] * solve_wall / steps
    labels.append(f"{case.split('_')[0]}\n{opt}")
    before.append(r["baseline_median_s"])
    after.append(r["new_median_s"])
    per_step.append((case, opt, us))
lines.append("")
lines += ["| case | optimizer | second-order us/step now | FeRx second-order us/step | ratio |", "|---|---|---|---|---|"]
for case, opt, us in per_step:
    lines.append(f"| {case} | {opt} | {us:.2f} | {FERX_SECOND[case]:.2f} | {us / FERX_SECOND[case]:.1f}x |")

x = range(len(labels))
axes[0].bar([i - 0.2 for i in x], before, 0.4, color=ds.SERIES[0], label=f"before stage {STAGE}")
axes[0].bar([i + 0.2 for i in x], after, 0.4, color=ds.SERIES[1], label=f"after stage {STAGE}")
axes[0].set_xticks(list(x), labels)
axes[0].set_ylabel("fit wall, one thread (s)")
axes[0].set_title("wall time (median of 3, bitwise-identical fits)")
axes[0].legend()
bottoms = {"before": [0] * len(labels), "after": [0] * len(labels)}
for k, fam in enumerate(FAMILIES):
    for j, build in enumerate(("before", "after")):
        vals = []
        for r in inv["rows"]:
            tag = f"{BEFORE}_{r['optimizer']}" if build == "before" else f"{AFTER}_{r['optimizer']}"
            p = json.loads((rep / f"profile_{r['case']}_{tag}.json").read_text())
            vals.append(100 * p["self_time_by_family"].get(fam, 0))
        axes[1].bar([i + (j - 0.5) * 0.4 for i in x], vals, 0.38, bottom=bottoms[build], color=ds.SERIES[k % len(ds.SERIES)],
                    label=fam if j == 0 else None)
        bottoms[build] = [a + b for a, b in zip(bottoms[build], vals)]
axes[1].set_xticks(list(x), labels)
axes[1].set_title("self-time families (left bar before, right after), %")
axes[1].legend(fontsize=7)
axes[2].bar([f"{c.split('_')[0]}\n{o}" for c, o, _ in per_step], [u for _, _, u in per_step], color=ds.SERIES[2], label="MANTRA now")
axes[2].plot([f"{c.split('_')[0]}\n{o}" for c, o, _ in per_step], [FERX_SECOND[c] for c, _, _ in per_step], "k_", markersize=26,
             label="FeRx second order")
axes[2].set_title("second-order us per step")
axes[2].legend()
fig.tight_layout()
fig.savefig(out / f"{NAME}.png", dpi=130)
if args.stage == 4:
    # Which closure the first-order solve's tape passes come from, before and after (generic_ode_first_order_closures.py).
    CLOSURES = ["rhs", "jac", "sens (one call per coordinate)", "sens (batched columns)"]
    before_c = json.loads((rep / f"first_order_closures_{BEFORE}.json").read_text())["cases"]
    after_c = json.loads((rep / f"first_order_closures_{AFTER}.json").read_text())["cases"]
    lines += ["", "| case | build | tape share of first-order solve | " + " | ".join(CLOSURES) + " |",
              "|---|---|---|" + "---|" * len(CLOSURES)]
    fig2, ax2 = plt.subplots(figsize=(7.5, 4.2))
    cases = list(after_c)
    for k, (build, data) in enumerate((("before", before_c), ("after", after_c))):
        bottoms = [0.0] * len(cases)
        for ci, closure in enumerate(CLOSURES):
            vals = [100 * data[c]["tape_share_by_closure"].get(closure, 0.0) * data[c]["tape_share_of_first_order_solve"]
                    for c in cases]
            ax2.bar([i + (k - 0.5) * 0.4 for i in range(len(cases))], vals, 0.38, bottom=bottoms, color=ds.SERIES[ci % len(ds.SERIES)],
                    label=closure if k == 0 else None)
            bottoms = [a + b for a, b in zip(bottoms, vals)]
        for c in cases:
            d = data[c]
            lines.append(f"| {c} | {build} | {100 * d['tape_share_of_first_order_solve']:.0f}% | " + " | ".join(
                f"{100 * d['tape_share_by_closure'].get(closure, 0.0):.0f}%" for closure in CLOSURES) + " |")
    ax2.set_xticks(range(len(cases)), [c.split("_")[0] for c in cases])
    ax2.set_ylabel("% of first-order solve samples (rtr)")
    ax2.set_title("first-order tape passes by closure (left bar before, right after)")
    ax2.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig2.tight_layout()
    fig2.savefig(out / f"{NAME}_closures.png", dpi=130)
(rep / f"{NAME}_tables.md").write_bytes(("\n".join(lines) + "\n").encode())
print("\n".join(lines))
