#!/usr/bin/env python3
"""Plots for validation/joint_simultaneous_step/ from a spike report.

By default the committed current report, into the layer's `assets/`. Another report (the September
one, a scratch run) needs `--assets-dir` as well, so that plotting history cannot replace the
current figures.

Usage: plot_joint_simultaneous_step.py [ROOT] [--report PATH --assets-dir DIR]
"""

import argparse
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dashboard_style  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("root", nargs="?", default=".")
parser.add_argument("--report")
parser.add_argument("--assets-dir")
args = parser.parse_args()
if args.report and not args.assets_dir:
    parser.error("--report needs --assets-dir: only the current report is plotted into the layer's assets")
ROOT = pathlib.Path(args.root).resolve()
LAYER = ROOT / "validation" / "joint_simultaneous_step"
REPORT = pathlib.Path(args.report).resolve() if args.report else LAYER / "reports" / "joint_simultaneous_step_spike.json"
SEPTEMBER = LAYER / "reports" / "joint_simultaneous_step_spike_b264b1da.json"
# The run before issue #282 changed what the simultaneous step stops on: what section 3b sets
# against September's, and what section 3c sets the current run against.
BEFORE_282 = LAYER / "reports" / "joint_simultaneous_step_spike_360e4956.json"
ASSETS = pathlib.Path(args.assets_dir).resolve() if args.assets_dir else LAYER / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
report = json.loads(REPORT.read_text())
dashboard_style.use()
COLORS = {"rtr": "#60a5fa", "rtr_cross_blocks_masked": "#a78bfa", "simultaneous/laplace_at_eta/modes": "#34d399", "simultaneous/laplace_at_eta/modes/exact_curvature": "#10b981", "simultaneous/laplace_at_eta/modes/secant_curvature": "#2dd4bf", "simultaneous/laplace_at_eta/modes/secant_curvature/trust_region": "#22d3ee", "simultaneous/laplace_at_eta/zero": "#fbbf24", "simultaneous/laplace_at_eta/zero/secant_curvature/trust_region": "#f59e0b", "simultaneous/joint_penalized/modes": "#f472b6"}
SHORT = {"rtr": "RTR", "rtr_cross_blocks_masked": "RTR masked", "simultaneous/laplace_at_eta/modes": "sim. Laplace@eta (modes)", "simultaneous/laplace_at_eta/modes/exact_curvature": "sim. Laplace@eta (modes, exact log-det curvature)", "simultaneous/laplace_at_eta/modes/secant_curvature": "sim. Laplace@eta (modes, SR1 log-det curvature)", "simultaneous/laplace_at_eta/modes/secant_curvature/trust_region": "sim. Laplace@eta (modes, SR1, trust region)", "simultaneous/laplace_at_eta/zero": "sim. Laplace@eta (zero)", "simultaneous/laplace_at_eta/zero/secant_curvature/trust_region": "sim. Laplace@eta (zero, SR1, trust region)", "simultaneous/joint_penalized/modes": "sim. joint MAP"}
FIXTURE_COLORS = dict(zip(["issue21_six_subject_iv", "tier1_well_conditioned", "tier4_moderate", "mixed_domain_chart", "near_singular_omega", "tier6_generic_ode_nonlinear"], dashboard_style.SERIES + ["#fbbf24"]))


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.6)


def arms_of(fixture):
    return {arm["arm"]: arm for arm in fixture["arms"]}


fixtures = [f for f in report["fixtures"] if "rtr_error" not in f]

# 1. outer iterations and wall time per arm per fixture; an arm that did not converge is hatched
fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
arm_order = list(COLORS)
width = 0.8 / len(arm_order)
for ai, arm_name in enumerate(arm_order):
    for fi, fixture in enumerate(fixtures):
        arm = arms_of(fixture).get(arm_name, {})
        if "outer_iterations" not in arm:
            continue
        x = fi + (ai - (len(arm_order) - 1) / 2) * width
        look = {"color": COLORS[arm_name]} if arm["converged"] else {"color": "none", "edgecolor": COLORS[arm_name], "hatch": "////", "linewidth": 0.6}
        axes[0].bar(x, arm["outer_iterations"], width=width, label=SHORT[arm_name] if fi == 0 else None, **look)
        axes[1].bar(x, arm["wall_ms"], width=width, **look)
for ax, title, ylabel in [(axes[0], "Outer iterations (hatched: did not converge)", "iterations"), (axes[1], "Wall time per fit (hatched: did not converge)", "ms")]:
    ax.set_xticks(range(len(fixtures)))
    ax.set_xticklabels([f["fixture"] for f in fixtures], rotation=15, fontsize=8)
    style(ax, title, "", ylabel)
    ax.set_yscale("log")
handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[name]) for name in arm_order]
fig.legend(handles, [SHORT[name] for name in arm_order], fontsize=8, ncol=3, loc="lower center")
fig.tight_layout(rect=(0, 0.12, 1, 1))
fig.savefig(ASSETS / "arms_iterations_wall.png", dpi=130)

# 2. marginal-objective gap and estimate distance to RTR for the simultaneous arms
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
sim_arms = [a for a in arm_order if a.startswith("simultaneous")]
width = 0.8 / len(sim_arms)
for ai, arm_name in enumerate(sim_arms):
    gaps, dists = [], []
    for fixture in fixtures:
        arm = arms_of(fixture).get(arm_name, {})
        gaps.append(arm.get("marginal_objective_gap_to_rtr", 0) if arm.get("converged") else 0)
        dists.append(arm.get("final_eta_distance_to_modes", 0) if arm.get("converged") else 0)
    offs = [i + (ai - (len(sim_arms) - 1) / 2) * width for i in range(len(fixtures))]
    axes[0].bar(offs, gaps, width=width, color=COLORS[arm_name], label=SHORT[arm_name])
    axes[1].bar(offs, [max(d, 1e-12) for d in dists], width=width, color=COLORS[arm_name], label=SHORT[arm_name])
for ax, title, ylabel in [(axes[0], "Marginal objective at re-converged modes minus RTR's (nats; converged arms)", "nats"), (axes[1], "Final distance of the carried eta from the conditional modes (converged arms)", "max |eta - eta_hat|")]:
    ax.set_xticks(range(len(fixtures)))
    ax.set_xticklabels([f["fixture"] for f in fixtures], rotation=15, fontsize=8)
    style(ax, title, "", ylabel)
    ax.legend(fontsize=7)
axes[0].set_yscale("symlog", linthresh=1e-7)
axes[1].set_yscale("log")
fig.tight_layout()
fig.savefig(ASSETS / "simultaneous_gap_and_eta_distance.png", dpi=130)

# 3. traces on the nonlinear fixture: merit above its final value, and the eta residual
target = next((f for f in fixtures if f["fixture"] == "tier6_generic_ode_nonlinear"), fixtures[-1])
arms = arms_of(target)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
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
fig.savefig(ASSETS / "nonlinear_fixture_traces.png", dpi=130)

# 4. cross-block coupling on issue #21's fixture
six = next((f for f in fixtures if f.get("coupling")), None)
if six:
    c = six["coupling"]
    fig, ax = plt.subplots(figsize=(6, 4.2))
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
    fig.savefig(ASSETS / "cross_block_coupling.png", dpi=130)

# 5. issue #279: every arm in September against the October run that issue was resolved on. On
# the diagonal nothing moved. Both are history, so this figure changes only if they do.
if not args.report and SEPTEMBER.exists() and BEFORE_282.exists():
    september = {f["fixture"]: arms_of(f) for f in json.loads(SEPTEMBER.read_text())["fixtures"]}
    october = json.loads(BEFORE_282.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    for fixture in october["fixtures"]:
        color = FIXTURE_COLORS.get(fixture["fixture"], dashboard_style.TEXT_MUTED)
        for name, arm in arms_of(fixture).items():
            then = september.get(fixture["fixture"], {}).get(name, {})
            if "outer_iterations" not in arm or "outer_iterations" not in then:
                continue
            same = arm["converged"] == then["converged"]
            marker = "o" if same else ("^" if arm["converged"] else "v")
            look = {"color": color, "marker": marker, "s": 26 if same else 70, "alpha": 0.85, "edgecolors": dashboard_style.TEXT_LIGHT if not same else "none", "linewidths": 0.8}
            axes[0].scatter(then["outer_iterations"], arm["outer_iterations"], **look)
            axes[1].scatter(then["wall_ms"], arm["wall_ms"], **look)
    for ax, title, unit in [(axes[0], "Outer iterations", "iterations"), (axes[1], "Wall time per fit", "ms")]:
        low, high = min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.set_xscale("log")
        ax.set_yscale("log")
        low = max(low, 1.0)
        ax.plot([low, high], [low, high], color=dashboard_style.TEXT_MUTED, linewidth=0.8, linestyle="--")
        style(ax, f"{title}: September (b264b1da) against October ({october['head'][:8]})", f"September, {unit}", f"October, {unit}")
    handles = [plt.Line2D([], [], color=color, marker="o", linestyle="") for color in FIXTURE_COLORS.values()]
    handles += [plt.Line2D([], [], color=dashboard_style.TEXT_LIGHT, marker=m, linestyle="") for m in ("^", "v")]
    axes[0].legend(handles, [*FIXTURE_COLORS, "converges in October, did not in September", "converged in September, does not in October"], fontsize=7)
    fig.tight_layout()
    fig.savefig(ASSETS / "drift_september_vs_360e4956.png", dpi=130)

# 6. issue #279: the named results at every commit the drift bisect visited
BISECT = LAYER / "reports" / "drift_bisect.json"
if not args.report and BISECT.exists():
    bisect = json.loads(BISECT.read_text())
    commits = bisect["commits"]
    positions = [commit["position"] for commit in commits]
    panels = [
        ("tier4_moderate/rtr", "Tier 4 `rtr`", "tier4_rtr"),
        ("tier6_generic_ode_nonlinear/rtr", "Tier 6 `rtr`", "tier6_rtr"),
        ("tier4_moderate/simultaneous/laplace_at_eta/modes/exact_curvature", "Tier 4, simultaneous, exact curvature", "tier4_exact_curvature"),
        ("tier4_moderate/simultaneous/joint_penalized/modes", "Tier 4, simultaneous, joint-penalized merit", "tier4_joint_penalized"),
    ]
    boundaries = {move["id"]: move["boundaries"] for move in bisect["moves"]}
    position_of = {commit["commit"]: commit["position"] for commit in commits}
    fig, axes = plt.subplots(1, 4, figsize=(18, 5.0), sharex=True)
    looks = (("converged", "o", dashboard_style.TEAL, "converged"), ("not_converged", "x", dashboard_style.ORANGE, "did not converge"), ("error", "s", dashboard_style.PINK, "error (drawn at 1)"))
    for ax, (arm_key, title, move) in zip(axes, panels):
        rows = [commit["arms"].get(arm_key, {"status": "absent"}) for commit in commits]
        for status, marker, color, _ in looks:
            points = [(x, row.get("outer_iterations") or 1.0) for x, row in zip(positions, rows) if row["status"] == status]
            if points:
                ax.scatter(*zip(*points), marker=marker, color=color, s=34, zorder=3)
        named = []
        for boundary in boundaries.get(move, []):
            x = position_of[boundary["first_new"]["commit"]]
            ax.axvline(x - 0.5, color=dashboard_style.TEXT_MUTED, linewidth=0.8, linestyle="--" if boundary["resolved"] else ":")
            named.append(boundary["first_new"]["commit"][:8])
        ax.set_yscale("log")
        # The boundaries crowd at the right-hand end, so they are named in order under the title.
        style(ax, f"{title}\nmoved at " + ", ".join(named), "candidate commit, oldest to newest", "outer iterations" if ax is axes[0] else "")
        ax.title.set_fontsize(9)
    handles = [plt.Line2D([], [], color=color, marker=marker, linestyle="") for _, marker, color, _ in looks]
    fig.legend(handles, [name for *_, name in looks], fontsize=8, ncol=3, loc="lower center")
    fig.suptitle(f"The study at the {len(commits)} commits the drift bisect visited, {bisect['range']['good'][:8]} to {bisect['range']['bad'][:8]} (dashed: a commit at which the result moved)", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(ASSETS / "drift_bisect.png", dpi=130)

# 7. issue #282: the state the step carries. Left, each arm from the conditional modes with the
# random effects carried as eta (centered) against the same arm carrying w (non-centered). Right,
# Tier 4's exact-curvature arm: the gradient the fit stopped on before the issue, and the two
# gradients of the current run where only the gradient tolerance can end the fit.
FROM_MODES = {
    "simultaneous/laplace_at_eta/modes": ("curvature excluded, LM", "o"),
    "simultaneous/laplace_at_eta/modes/exact_curvature": ("exact curvature, LM", "s"),
    "simultaneous/laplace_at_eta/modes/secant_curvature": ("secant, LM", "D"),
    "simultaneous/laplace_at_eta/modes/secant_curvature/trust_region": ("secant, trust region", "^"),
}
if any(f"{name}/non_centered" in arms_of(fixture) for fixture in fixtures for name in FROM_MODES):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    cap = report["max_iterations"]
    for fixture in fixtures:
        color = FIXTURE_COLORS.get(fixture["fixture"], dashboard_style.TEXT_MUTED)
        for name, (_, marker) in FROM_MODES.items():
            centered, moving = arms_of(fixture).get(name, {}), arms_of(fixture).get(f"{name}/non_centered", {})
            if "outer_iterations" not in centered or "outer_iterations" not in moving:
                continue
            both = centered["converged"] and moving["converged"]
            axes[0].scatter(centered["outer_iterations"], moving["outer_iterations"], marker=marker, s=62, color=color if both else "none", edgecolors=color, linewidths=1.4, alpha=0.9)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].plot([2, cap * 1.2], [2, cap * 1.2], color=dashboard_style.TEXT_MUTED, linewidth=0.8, linestyle="--")
    style(axes[0], "Outer iterations from the conditional modes, by the state carried\n(open: one of the two did not converge in the budget)", "centered (state eta)", "non-centered (state w)")
    handles = [plt.Line2D([], [], color=color, marker="o", linestyle="") for color in FIXTURE_COLORS.values()]
    handles += [plt.Line2D([], [], color=dashboard_style.TEXT_LIGHT, marker=marker, linestyle="") for _, marker in FROM_MODES.values()]
    axes[0].legend(handles, [*FIXTURE_COLORS, *(label for label, _ in FROM_MODES.values())], fontsize=7)

    exact = "simultaneous/laplace_at_eta/modes/exact_curvature"
    tier4 = arms_of(next(f for f in fixtures if f["fixture"] == "tier4_moderate"))
    if not args.report and BEFORE_282.exists():
        october = json.loads(BEFORE_282.read_text())
        was = arms_of(next(f for f in october["fixtures"] if f["fixture"] == "tier4_moderate"))[exact]
        axes[1].semilogy([step["gradient_norm"] for step in was["trace"]], color=dashboard_style.ORANGE, linewidth=1.2, label=f"{october['head'][:8]}: gradient over (theta, eta), which it stopped on ({'converged' if was['converged'] else 'not converged'} at {was['outer_iterations']})")
    for arm_name, color, state in ((f"{exact}/gradient_test_only", dashboard_style.TEAL, "centered"), (f"{exact}/non_centered/gradient_test_only", dashboard_style.BLUE, "non-centered")):
        arm = tier4.get(arm_name)
        if not arm or "trace" not in arm:
            continue
        ended = f"{'converged' if arm['converged'] else 'not converged'} at {arm['outer_iterations']}"
        axes[1].semilogy([step["gradient_norm"] for step in arm["trace"]], color=color, marker="o", ms=3, label=f"{state}: gradient over (theta, w), which the fit stops on ({ended})")
        axes[1].semilogy([max(v, 1e-16) for v in arm["eta_gradient_norms"]], color=color, linestyle=":" if state == "centered" else "-.", linewidth=1.6, zorder=4, label=f"{state}: largest subject gradient in eta")
    axes[1].axhline(1e-4, color=dashboard_style.TEXT_MUTED, linewidth=0.8, linestyle="--")
    style(axes[1], "tier4_moderate, exact curvature, LM, to the gradient tolerance alone\n(dashed: the tolerance, 1e-4)", "outer iteration", "gradient norm (log)")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ASSETS / "latent_coordinates.png", dpi=130)
print(f"wrote plots to {ASSETS}")
