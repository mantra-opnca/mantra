#!/usr/bin/env python3
"""Issue #256, gate B: a finite-difference (and an exact directional) replacement for the third-order term of the Laplace log-determinant gradient.

Usage: generic_ode_fd_third_order_256.py REPO_ROOT [--fd-bench BIN] [--directional-bench BIN] [--repeats 5]

With no bench binary it rebuilds `fd_third_order_256_tables.md` and `fd_third_order_256.png` from the committed reports and runs nothing.
--fd-bench is `target/release/examples/fd_third_order_bench` (HEAD). --directional-bench is `directional_jet_price_bench`, which exists only in
`experiments/gate_b_directional_jet.patch` (applies to a6087aa2) and needs the engine and model changes in it.
Both run on the two `generic_ode` FeRx cases at start point 0, one thread, at each subject's converged mode, and write
validation/generic_ode_speed/reports/{fd_third_order,directional_jet_price}_<case>.json.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--fd-bench")
ap.add_argument("--directional-bench")
ap.add_argument("--repeats", type=int, default=5)
args = ap.parse_args()
root = Path(args.root).resolve()
rep = root / "validation/generic_ode_speed/reports"
sys.path.insert(0, str(root / "validation/scripts"))
import dashboard_style as ds  # noqa: E402

CASES = ["warfarin_ode_laplace", "mm_oral_ode"]
ONE_THREAD = {**os.environ, "RAYON_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}


def prepare(case, tmp):
    case_dir = root / "validation/ferx/cases" / case
    template = json.loads((case_dir / "mantra/model.template.json").read_text())
    pt = json.loads((case_dir / "points.json").read_text())[0]
    sm = template["scientific_model"]
    for p in sm["parameters"]:
        if p["id"] in pt["mantra"]["parameters"]:
            p["value"] = pt["mantra"]["parameters"][p["id"]]
    sm["random_effects"][0]["covariance"] = pt["mantra"]["covariance"]
    path = tmp / f"{case}.model.json"
    path.write_bytes(json.dumps(template).encode())
    return path, case_dir / "mantra/events.json"


if args.fd_bench or args.directional_bench:
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        for case in CASES:
            model, events = prepare(case, tmp)
            for binary, stem in ((args.fd_bench, "fd_third_order"), (args.directional_bench, "directional_jet_price")):
                if binary:
                    subprocess.run([binary, str(model), str(events), "--repeats", str(args.repeats), "--output", str(rep / f"{stem}_{case}.json")],
                                   check=True, env=ONE_THREAD)

fd = {c: json.loads((rep / f"fd_third_order_{c}.json").read_text()) for c in CASES}
di = {c: json.loads((rep / f"directional_jet_price_{c}.json").read_text()) for c in CASES}


def ratios(c):
    d, j = fd[c], fd[c]["total_jet_ms"]
    return {
        "jet_ms_per_subject": j / d["subjects"],
        "second_order_ms_per_subject": d["total_single_eta_only_second_order_ms"] / d["subjects"],
        "central": (d["total_fd_central_plan_rebuild_ms"] + d["total_fd_central_solve_ms"]) / j,
        "central_solve_only": d["total_fd_central_solve_ms"] / j,
        "forward": (d["total_fd_forward_plan_rebuild_ms"] + d["total_fd_forward_solve_ms"]) / j,
        "forward_solve_only": d["total_fd_forward_solve_ms"] / j,
        "directional": di[c]["narrow_over_full"],
    }


lines = ["### Cost of the third-order term, relative to the Gradient-graded jet the closure uses (1.00 = the jet)", "",
         "| case | subjects | free theta | jet ms/subject | eta-only 2nd-order solve ms | central FD | central, solves only | forward FD | forward, solves only | exact directional jets |",
         "|---|---|---|---|---|---|---|---|---|---|"]
for c in CASES:
    r = ratios(c)
    lines.append(f"| {c} | {fd[c]['subjects']} | {fd[c]['free_theta_len']} | {r['jet_ms_per_subject']:.2f} | {r['second_order_ms_per_subject']:.2f} | {r['central']:.2f} | "
                 f"{r['central_solve_only']:.2f} | {r['forward']:.2f} | {r['forward_solve_only']:.2f} | {di[c]['narrow_over_full']:.2f} |")
lines += ["", "Plan rebuilds (`with_fixed_coordinates` + `with_covariates`) are included in the FD columns unless marked solves-only. The directional column is the sum of one "
          "narrow `[t; eta]` third-order jet per free coordinate (prediction level), against one `[fixed; eta]` Gradient-graded jet at the same level.", "",
          "### Error of the finite-difference log-determinant gradient against the exact jet (at each subject's mode, benchmark start point)", "",
          "| case | step h | central: worst subject abs | central: population error / closure gradient norm | forward: worst subject abs | forward: population error / closure gradient norm |",
          "|---|---|---|---|---|---|"]
for c in CASES:
    for s in fd[c]["by_step"]:
        ce, fw = s["central"], s["forward"]
        lines.append(f"| {c} | {s['step']:g} | {ce['worst_subject_max_abs_error']:.2e} | {ce['population_error_over_population_closure_gradient_norm']:.2e} | "
                     f"{fw['worst_subject_max_abs_error']:.2e} | {fw['population_error_over_population_closure_gradient_norm']:.2e} |")
lines += ["", f"Narrow directional slots against the full jet's contracted slots: worst relative difference {max(d['worst_slot_error_relative'] for d in di.values()):.1e}.", ""]
(rep / "fd_third_order_256_tables.md").write_bytes(("\n".join(lines) + "\n").encode())
print("\n".join(lines))

ds.use()
fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
schemes = [("central", "central FD"), ("central_solve_only", "central, solves only"), ("forward", "forward FD"), ("forward_solve_only", "forward, solves only"), ("directional", "exact directional jets")]
width = 0.8 / len(schemes)
for k, (key, label) in enumerate(schemes):
    vals = [ratios(c)[key] for c in CASES]
    axes[0].bar([i + (k - 2) * width for i in range(len(CASES))], vals, width * 0.95, color=ds.SERIES[k % len(ds.SERIES)], label=label)
axes[0].axhline(1.0, color="w", linestyle="--", linewidth=1)
axes[0].axhline(0.5, color="w", linestyle=":", linewidth=1)
axes[0].set_xticks(range(len(CASES)), CASES)
axes[0].set_title("time relative to the Gradient-graded jet (dashed 1.0, dotted 0.5 = the go bar)", fontsize=10)
axes[0].legend(fontsize=8)
for ci, c in enumerate(CASES):
    steps = [s["step"] for s in fd[c]["by_step"]]
    for scheme, style in (("central", "-"), ("forward", "--")):
        axes[1].plot(steps, [s[scheme]["population_error_over_population_closure_gradient_norm"] for s in fd[c]["by_step"]], style, marker="o", color=ds.SERIES[ci],
                     label=f"{c}, {scheme}")
axes[1].set_xscale("log")
axes[1].set_yscale("log")
axes[1].set_xlabel("step h (chart coordinates)")
axes[1].set_title("population error of the log-det gradient / closure gradient norm", fontsize=10)
axes[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(root / "validation/generic_ode_speed/fd_third_order_256.png", dpi=130)
print("wrote", rep / "fd_third_order_256_tables.md")
