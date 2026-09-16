#!/usr/bin/env python3
"""Plots for validation/joint_simultaneous_step/ from reports/joint_simultaneous_step_spike.json."""

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
LAYER = ROOT / "validation" / "joint_simultaneous_step"
REPORT = LAYER / "reports" / "joint_simultaneous_step_spike.json"
ASSETS = LAYER / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
report = json.loads(REPORT.read_text())
plt.style.use("dark_background")
BG = "#0b1020"
CARD = "#111827"
COLORS = {"rtr": "#60a5fa", "rtr_cross_blocks_masked": "#a78bfa", "simultaneous/laplace_at_eta/modes": "#34d399", "simultaneous/laplace_at_eta/modes/exact_curvature": "#10b981", "simultaneous/laplace_at_eta/modes/secant_curvature": "#2dd4bf", "simultaneous/laplace_at_eta/modes/secant_curvature/trust_region": "#22d3ee", "simultaneous/laplace_at_eta/zero": "#fbbf24", "simultaneous/laplace_at_eta/zero/secant_curvature/trust_region": "#f59e0b", "simultaneous/joint_penalized/modes": "#f472b6"}
SHORT = {"rtr": "RTR", "rtr_cross_blocks_masked": "RTR masked", "simultaneous/laplace_at_eta/modes": "sim. Laplace@eta (modes)", "simultaneous/laplace_at_eta/modes/exact_curvature": "sim. Laplace@eta (modes, exact log-det curvature)", "simultaneous/laplace_at_eta/modes/secant_curvature": "sim. Laplace@eta (modes, SR1 log-det curvature)", "simultaneous/laplace_at_eta/modes/secant_curvature/trust_region": "sim. Laplace@eta (modes, SR1, trust region)", "simultaneous/laplace_at_eta/zero": "sim. Laplace@eta (zero)", "simultaneous/laplace_at_eta/zero/secant_curvature/trust_region": "sim. Laplace@eta (zero, SR1, trust region)", "simultaneous/joint_penalized/modes": "sim. joint MAP"}


def style(ax, title, xlabel, ylabel):
    ax.set_facecolor(CARD)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)


fixtures = [f for f in report["fixtures"] if "rtr_error" not in f]

# 1. outer iterations and wall time per arm per fixture
fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)
arm_order = list(COLORS)
width = 0.8 / len(arm_order)
for ai, arm_name in enumerate(arm_order):
    iters, walls = [], []
    for fixture in fixtures:
        arms = {a["arm"]: a for a in fixture["arms"]}
        arm = arms.get(arm_name, {})
        iters.append(arm.get("outer_iterations", 0) if arm.get("converged") else 0)
        walls.append(arm.get("wall_ms", 0) if arm.get("converged") else 0)
    offs = [i + (ai - (len(arm_order) - 1) / 2) * width for i in range(len(fixtures))]
    axes[0].bar(offs, iters, width=width, color=COLORS[arm_name], label=SHORT[arm_name])
    axes[1].bar(offs, walls, width=width, color=COLORS[arm_name], label=SHORT[arm_name])
for ax, title, ylabel in [(axes[0], "Outer iterations to convergence (0 = did not converge)", "iterations"), (axes[1], "Wall time per fit", "ms")]:
    ax.set_xticks(range(len(fixtures)))
    ax.set_xticklabels([f["fixture"] for f in fixtures], rotation=15, fontsize=8)
    style(ax, title, "", ylabel)
    ax.legend(fontsize=7)
axes[1].set_yscale("log")
fig.tight_layout()
fig.savefig(ASSETS / "arms_iterations_wall.png", dpi=130, facecolor=BG)

# 2. marginal-objective gap and estimate distance to RTR for the simultaneous arms
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), facecolor=BG)
sim_arms = [a for a in arm_order if a.startswith("simultaneous")]
width = 0.8 / len(sim_arms)
for ai, arm_name in enumerate(sim_arms):
    gaps, dists = [], []
    for fixture in fixtures:
        arms = {a["arm"]: a for a in fixture["arms"]}
        arm = arms.get(arm_name, {})
        gaps.append(arm.get("marginal_objective_gap_to_rtr", 0) if arm.get("converged") else 0)
        dists.append(arm.get("final_eta_distance_to_modes", 0) if arm.get("converged") else 0)
    offs = [i + (ai - (len(sim_arms) - 1) / 2) * width for i in range(len(fixtures))]
    axes[0].bar(offs, gaps, width=width, color=COLORS[arm_name], label=SHORT[arm_name])
    axes[1].bar(offs, [max(d, 1e-12) for d in dists], width=width, color=COLORS[arm_name], label=SHORT[arm_name])
for ax, title, ylabel in [(axes[0], "Marginal objective at re-converged modes minus RTR's (nats)", "nats"), (axes[1], "Final distance of the carried eta from the conditional modes", "max |eta - eta_hat|")]:
    ax.set_xticks(range(len(fixtures)))
    ax.set_xticklabels([f["fixture"] for f in fixtures], rotation=15, fontsize=8)
    style(ax, title, "", ylabel)
    ax.legend(fontsize=7)
axes[0].set_yscale("symlog", linthresh=1e-4)
axes[1].set_yscale("log")
fig.tight_layout()
fig.savefig(ASSETS / "simultaneous_gap_and_eta_distance.png", dpi=130, facecolor=BG)

# 3. traces on the nonlinear fixture: merit above its final value, and the eta residual
target = next((f for f in fixtures if f["fixture"] == "tier6_generic_ode_nonlinear"), fixtures[-1])
arms = {a["arm"]: a for a in target["arms"]}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), facecolor=BG)
for arm_name in arm_order:
    arm = arms.get(arm_name)
    if not arm or "trace" not in arm:
        continue
    values = [step["objective"] for step in arm["trace"]]
    final = values[-1]
    axes[0].semilogy([max(v - final, 1e-12) for v in values], color=COLORS[arm_name], marker="o", ms=2, label=f"{SHORT[arm_name]} ({'conv' if arm['converged'] else 'not conv'})")
    if "eta_gradient_norms" in arm:
        axes[1].semilogy([max(v, 1e-16) for v in arm["eta_gradient_norms"]], color=COLORS[arm_name], marker="o", ms=2, label=SHORT[arm_name])
style(axes[0], f"{target['fixture']}: each arm's own merit above its final value", "outer iteration", "merit - final (log)")
style(axes[1], f"{target['fixture']}: carried-eta residual max_i |d merit / d eta_i|", "outer iteration", "gradient norm (log)")
axes[0].legend(fontsize=7)
axes[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(ASSETS / "nonlinear_fixture_traces.png", dpi=130, facecolor=BG)

# 4. cross-block coupling on issue #21's fixture
six = next((f for f in fixtures if f.get("coupling")), None)
if six:
    c = six["coupling"]
    fig, ax = plt.subplots(figsize=(6, 4.2), facecolor=BG)
    labels = ["start", "RTR optimum"]
    ratios = [c["at_start"]["off_diagonal_to_block_diagonal_frobenius_ratio"], c["at_rtr_optimum"]["off_diagonal_to_block_diagonal_frobenius_ratio"]]
    cosines = [c["at_start"]["newton_direction_cosine_full_vs_block_diagonal"], c["at_rtr_optimum"]["newton_direction_cosine_full_vs_block_diagonal"]]
    x = range(2)
    ax.bar([i - 0.2 for i in x], ratios, width=0.4, color=COLORS["rtr"], label="||H_off|| / ||H_blockdiag||")
    ax.bar([i + 0.2 for i in x], cosines, width=0.4, color=COLORS["simultaneous/laplace_at_eta/modes"], label="cos(full, block-diag Newton dir)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    style(ax, "Cross-block coupling of the exact IFT Hessian (issue #21 fixture)", "", "")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / "cross_block_coupling.png", dpi=130, facecolor=BG)
print(f"wrote plots to {ASSETS}")
