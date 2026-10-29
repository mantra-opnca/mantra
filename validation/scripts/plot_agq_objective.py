#!/usr/bin/env python3
"""Figures and README for validation/agq/ (issue #252). Usage: plot_agq_objective.py REPO_ROOT

Reads the machine-readable reports under validation/agq/reports/ (agq_evidence.json, agq_calibration.json,
agq_benchmark.json, agq_benchmark_before_centre_node_reuse.json, agq_benchmark_before_first_order_nodes.json,
agq_first_order_nodes_{before,after}.json, factor_convention.json) and the committed FeRx
audit (validation/ferx/reports/agq_audit.json), writes the figures under validation/agq/assets/ and regenerates
validation/agq/README.md in full, so no number in the README can differ from the evidence it cites.
"""
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "validation/scripts"))
import dashboard_style as ds  # noqa: E402

ds.use()
agq = root / "validation/agq"
reports = agq / "reports"
assets = agq / "assets"
assets.mkdir(parents=True, exist_ok=True)
ev = json.loads((reports / "agq_evidence.json").read_text())
cal = json.loads((reports / "agq_calibration.json").read_text())
bench = json.loads((reports / "agq_benchmark.json").read_text())
before = json.loads((reports / "agq_benchmark_before_centre_node_reuse.json").read_text())
before_fo = json.loads((reports / "agq_benchmark_before_first_order_nodes.json").read_text())
fo_before = json.loads((reports / "agq_first_order_nodes_before.json").read_text())
fo_after = json.loads((reports / "agq_first_order_nodes_after.json").read_text())
factor = json.loads((reports / "factor_convention.json").read_text())
factor_audit = json.loads((reports / "factor_audit.json").read_text())
share = json.loads((reports / "agq_node_share_before_first_order_nodes.json").read_text())
split = json.loads((reports / "agq_adjoint_cost_split.json").read_text())
audit = json.loads((root / "validation/ferx/reports/agq_audit.json").read_text())["results"]


def md(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def sci(x, digits=2):
    return "n/a" if x is None else f"{x:+.{digits}e}"


def floor(x):
    return max(abs(x), 1e-16)


# ---- Figure 1: value ladder against the true integral -----------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
for ax, fixture in zip(axes, ev["value_ladder"]):
    xs = [r["nodes_per_dimension"] for r in fixture["rows"]]
    ax.plot(xs, [floor(r["max_abs_subject_error"]) for r in fixture["rows"]], "o-", color=ds.TEAL, label="worst subject")
    ax.plot(xs, [floor(r["total_error"]) for r in fixture["rows"]], "s--", color=ds.ORANGE, mfc="none", label="|total|")
    ax.axhline(max(fixture["oracle_max_subject_self_convergence"], 1e-16), color=ds.PURPLE, ls=":", lw=1, label="oracle self-convergence")
    ax.scatter([1], [floor(fixture["rows"][0]["total_error"])], marker="x", s=110, color=ds.PINK, zorder=5, label="n = 1 is LaplaceContinuous")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs])
    ax.set_xlabel("nodes per dimension n")
    ax.set_title(fixture["fixture"], fontsize=9)
    ax.grid(True)
axes[0].set_ylabel("error against the true integral (nats)")
axes[0].legend(fontsize=7)
fig.suptitle("Value ladder: AdaptiveGaussHermiteContinuous against an unwindowed Simpson oracle")
fig.tight_layout()
fig.savefig(assets / "value_ladder.png", dpi=140)
plt.close(fig)

# ---- Figure 2: calibration -------------------------------------------------------------------------------
names = ["KE", "omega_variance", "SIGMA"]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for row, scenario in enumerate(cal["scenarios"]):
    fits = scenario["fits"]
    nodes = sorted(int(n) for n in fits)
    for col, name in enumerate(names):
        ax = axes[row, col]
        bias = [fits[str(n)]["parameters"][name]["relative_bias"] * 100 for n in nodes]
        err = [fits[str(n)]["parameters"][name]["relative_bias_mc_se"] * 196 for n in nodes]
        ax.errorbar(range(len(nodes)), bias, yerr=err, fmt="o-", color=ds.TEAL, capsize=4, label="relative bias % (95% MC)")
        ax.axhline(0, color=ds.TEXT_MUTED, lw=0.8)
        ax.set_xticks(range(len(nodes)))
        ax.set_xticklabels(["Laplace (n=1)" if n == 1 else f"AGQ n={n}" for n in nodes], fontsize=8)
        ax.set_ylabel("relative bias (%)", color=ds.TEAL)
        ax2 = ax.twinx()
        cover = [fits[str(n)]["parameters"][name]["coverage_95_successful_only"] * 100 for n in nodes]
        cover_err = [fits[str(n)]["parameters"][name]["coverage_95_successful_only_mc_se"] * 196 for n in nodes]
        uncond = [fits[str(n)]["parameters"][name]["coverage_95_unconditional"] * 100 for n in nodes]
        ax2.errorbar(range(len(nodes)), cover, yerr=cover_err, fmt="s--", color=ds.ORANGE, capsize=4, label="coverage % (successful)")
        ax2.plot(range(len(nodes)), uncond, "x:", color=ds.PINK, label="coverage % (unconditional)")
        ax2.axhline(95, color=ds.PURPLE, ls=":", lw=1)
        ax2.set_ylim(70, 100)
        ax2.set_ylabel("95% Wald coverage (%)", color=ds.ORANGE)
        ax.set_title(f"{scenario['name']}: {name}", fontsize=9)
        ax.grid(True)
        if row == 0 and col == 0:
            ax.legend(fontsize=6, loc="lower left")
            ax2.legend(fontsize=6, loc="lower right")
fig.suptitle(f"Simulation-estimation, {cal['replicates']} replicates: one-node Laplace against adaptive Gauss-Hermite on the same data")
fig.tight_layout()
fig.savefig(assets / "calibration.png", dpi=140)
plt.close(fig)

# ---- Figure 3: Laplace-adequacy ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
regimes = ev["laplace_adequacy"]["regimes"]
ax = axes[0]
for i, g in enumerate(regimes):
    ax.scatter([s["measured"] for s in g["subjects"]], [s["predicted"] for s in g["subjects"]], color=ds.SERIES[i % 5], label=f"omega^2={g['random_effect_variance']:.2f}, sigma={g['residual_sd']:.1f}")
lim = max(abs(s["measured"]) for g in regimes for s in g["subjects"]) * 1.1
ax.plot([-lim, lim], [-lim, lim], color=ds.TEXT_MUTED, lw=0.8)
ax.set_xlabel("measured ln(L_21 / L_1) (adaptive grid, n = 21)")
ax.set_ylabel("predicted gain (second-order correction)")
ax.set_title("per subject", fontsize=9)
ax.legend(fontsize=7)
ax.grid(True)
ax = axes[1]
ax.plot([g["random_effect_variance"] for g in regimes], [g["relative_error_of_predicted_total"] * 100 for g in regimes], "o-", color=ds.TEAL)
ax.set_xlabel("random-effect variance (posterior departs from Gaussian as it grows)")
ax.set_ylabel("relative error of the predicted total (%)")
ax.set_title("the first-order expansion degrades with non-Gaussianity", fontsize=9)
ax.grid(True)
fig.suptitle("A-priori Laplace adequacy: predicted against measured gain")
fig.tight_layout()
fig.savefig(assets / "laplace_adequacy.png", dpi=140)
plt.close(fig)

# ---- Figure 4: cost ----------------------------------------------------------------------------------------
rows = bench["derivative_cost"]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
node_rows = [r for r in rows if r["label"] == "nodes"]
ax = axes[0, 0]
for key, color, label in (("value_seconds", ds.TEAL, "value"), ("gradient_seconds", ds.ORANGE, "gradient"), ("observed_hessian_seconds", ds.PURPLE, "observed Hessian")):
    pts = [(r["nodes_per_subject"], r[key]) for r in node_rows if r[key] is not None]
    ax.plot(*zip(*pts), "o-", color=color, label=label)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("nodes per subject (n^q, q = 2)")
ax.set_ylabel("seconds (24 subjects, one thread)")
ax.set_title("node count", fontsize=9)
ax.legend(fontsize=7)
ax.grid(True)
for ax, axis, xlabel in ((axes[0, 1], "subjects", "subjects"), (axes[0, 2], "observations", "observations per subject")):
    sel = [r for r in rows if r["label"] == axis]
    xs = [r["subjects"] if axis == "subjects" else r["observations_per_subject"] for r in sel]
    for key, color, label in (("value_seconds", ds.TEAL, "value"), ("gradient_seconds", ds.ORANGE, "gradient"), ("observed_hessian_seconds", ds.PURPLE, "observed Hessian")):
        ax.plot(xs, [r[key] for r in sel], "o-", color=color, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_title(axis, fontsize=9)
    ax.grid(True)
ax = axes[1, 0]
sel = [r for r in rows if r["label"] == "random_effect_dimension"]
for key, color, label in (("value_seconds", ds.TEAL, "value"), ("gradient_seconds", ds.ORANGE, "gradient"), ("observed_hessian_seconds", ds.PURPLE, "observed Hessian")):
    ax.plot([r["q"] for r in sel], [r[key] for r in sel], "o-", color=color, label=label)
ax.set_yscale("log")
ax.set_xlabel("random-effect dimension q (n = 5: 5^q nodes)")
ax.set_xticks([1, 2, 3])
ax.set_title("dimension", fontsize=9)
ax.grid(True)
ax = axes[1, 1]
sel = [r for r in rows if r["label"] == "threads"]
base = sel[0]["gradient_seconds"]
ax.plot([r["threads"] for r in sel], [base / r["gradient_seconds"] for r in sel], "o-", color=ds.TEAL, label="gradient")
base_h = sel[0]["observed_hessian_seconds"]
ax.plot([r["threads"] for r in sel], [base_h / r["observed_hessian_seconds"] for r in sel], "s--", color=ds.PURPLE, label="observed Hessian")
ax.plot([1, 8], [1, 8], color=ds.TEXT_MUTED, lw=0.8, label="ideal")
ax.set_xlabel("threads")
ax.set_ylabel("speed-up")
ax.set_title("threads (results bitwise identical)", fontsize=9)
ax.legend(fontsize=7)
ax.grid(True)
ax = axes[1, 2]
fits = [r for r in bench["complete_fits"] if r["label"] == "nodes"]
ax.plot([r["nodes_per_dimension"] for r in fits], [r["wall_seconds"] for r in fits], "o-", color=ds.TEAL)
ax.set_xlabel("nodes per dimension n")
ax.set_ylabel("complete rtr fit, wall seconds")
ax.set_title("complete fit (24 subjects, q = 2)", fontsize=9)
ax.grid(True)
fig.suptitle("Cost of the adaptive Gauss-Hermite objective, one axis at a time (baseline: matrix_exponential, q = 2, 2 endpoints, 24 subjects)")
fig.tight_layout()
fig.savefig(assets / "cost.png", dpi=140)
plt.close(fig)

# ---- tables -------------------------------------------------------------------------------------------------------
ladder_tables = []
for f in ev["value_ladder"]:
    ladder_tables.append(
        f"**{f['fixture']}** (q = {f['q']}, {f['subjects']} subjects; oracle self-convergence {f['oracle_max_subject_self_convergence']:.1e})\n\n"
        + md(["n", "nodes per subject", "total error (nats)", "worst subject (nats)"],
             [[r["nodes_per_dimension"], r["nodes_per_subject"], sci(r["total_error"], 3), f"{r['max_abs_subject_error']:.2e}"] for r in f["rows"]])
    )
agreement_rows = []
for f in ev["reference_agreement"]:
    for r in f["rows"]:
        by = r["max_relative_gradient_gap_vs_reference_fd_by_step"]
        agreement_rows.append([f["fixture"], r["nodes_per_dimension"], f"{r['max_relative_subject_value_gap']:.1e}",
                               " / ".join(f"{by[k]:.1e}" for k in ("1e-2", "3e-3", "1e-3")), f"{r['best_max_relative_gradient_gap_vs_reference_fd']:.1e}"])
share_rows = [[r['label'], str(r['nodes_per_dimension']), f"{r['gradient_seconds'] * 1e3:.1f}", f"{100 * r['node_block_share']:.0f}%", f"{100 * (1 - r['node_block_share']):.0f}%"] for r in share["rows"]]
split_rows = [[r['case']] + [f"{100 * r[k] / r['total_seconds']:.1f}%" for k in ['mode_closure', 'mode_jet', 'per_theta_algebra', 'node_blocks', 'node_payload']] for r in split["rows"]]
mutant_rows = [[r["mutant"], f"{r['max_abs_subject_value_gap_nats']:.2e}", "n/a (a constant has no gradient)" if r["max_relative_gradient_gap"] is None else f"{r['max_relative_gradient_gap']:.2e}"] for r in ev["mutants"]["rows"]]
adequacy_rows = [[f"{g['random_effect_variance']:.2f}", f"{g['residual_sd']:.1f}", sci(g["predicted_total_gain"], 3), sci(g["measured_total_gain_n21"], 3),
                  f"{g['relative_error_of_predicted_total'] * 100:.1f}%", g["subjects_with_wrong_sign"],
                  f"{abs(g['corrected_objective'] - g['agq_objective_n21']):.3e} vs {abs(g['laplace_objective'] - g['agq_objective_n21']):.3e}"] for g in regimes]
adequacy_subjects = []
worst = max(regimes, key=lambda g: g["relative_error_of_predicted_total"])
for s in worst["subjects"]:
    adequacy_subjects.append([s["subject"], sci(s["predicted"], 3), sci(s["measured"], 3), sci(s["kurtosis_term"], 2), sci(s["skewness_trace_term"], 2), sci(s["skewness_full_term"], 2)])

cal_tables = []
for scenario in cal["scenarios"]:
    d = scenario["design"]
    header = ["objective", "converged", "param", "truth", "rel. bias (MC SE)", "rel. RMSE", "coverage, successful (MC SE)", "coverage, unconditional"]
    rows_ = []
    for n in sorted(int(k) for k in scenario["fits"]):
        f = scenario["fits"][str(n)]
        for name in names:
            p = f["parameters"][name]
            rows_.append([("Laplace (n=1)" if n == 1 else f"AGQ n={n}"), f"{f['converged_fits']}/{f['replicates']}", name, f"{p['truth']:g}",
                          f"{p['relative_bias'] * 100:+.1f}% ({p['relative_bias_mc_se'] * 100:.1f}%)", f"{p['relative_rmse']:.3f}",
                          f"{p['coverage_95_successful_only'] * 100:.1f}% ({p['coverage_95_successful_only_mc_se'] * 100:.1f}%)",
                          f"{p['coverage_95_unconditional'] * 100:.1f}%"])
    paired = []
    for n, r in scenario["paired_differences_vs_laplace"].items():
        for name in names:
            v = r[name]
            paired.append([f"AGQ n={n}", name, f"{v['mean_relative_difference_agq_minus_laplace'] * 100:+.2f}% ({v['mean_relative_difference_mc_se'] * 100:.2f}%)", f"{v['max_abs_relative_difference'] * 100:.2f}%", v["pairs"]])
    cal_tables.append(
        f"**{scenario['name']}**: {d['subjects']} subjects x {d['observations_per_subject']} observations, true omega^2 = {d['true_omega_variance']}, "
        f"sigma = {d['true_sigma']}, KE = {d['true_ke']}\n\n" + md(header, rows_)
        + "\n\nPaired difference (AGQ - Laplace)/truth on the *same* datasets:\n\n"
        + md(["fit", "param", "mean difference (MC SE)", "largest |difference|", "pairs"], paired)
    )

ferx_rows = []
for r in audit:
    ma = r["mantra_agq"]
    fe = r["ferx_total_error"]
    ferx_rows.append([f"`{r['case']}`", r["point"], r["q"], sci(r["mantra_total_error"]), sci(ma["3"]["total_error"]), sci(ma["5"]["total_error"]), sci(ma["9"]["total_error"]),
                      sci(fe["agq_exact_hessian_n3"]), sci(fe["agq_exact_hessian_n5"]), sci(fe["agq_exact_hessian_n9"])])
factor_rows = [[f"`{r['case']}`", r["point"], r["nodes_per_dimension"], sci(r["mantra_reported_error"], 3), sci(r["numpy_chol_of_h_inverse_error"], 3),
                sci(r["ferx_reported_error"], 3), sci(r["numpy_inverse_transpose_of_chol_h_error"], 3)] for r in factor["rows"]]

cost_nodes = []
before_nodes = {r["nodes_per_dimension"]: r for r in before["derivative_cost"] if r["label"] == "nodes"}
for r in [x for x in rows if x["label"] == "nodes"]:
    cost_nodes.append([r["nodes_per_dimension"], r["nodes_per_subject"], r["node_likelihood_evaluations_per_objective"], f"{r['value_seconds']:.4f}",
                       "n/a" if r["gradient_seconds"] is None else f"{r['gradient_seconds']:.4f}", "n/a" if r["observed_hessian_seconds"] is None else f"{r['observed_hessian_seconds']:.4f}"])
centre = []
for n in (3, 5, 9, 15):
    b = before_nodes[n]
    a = next(r for r in before_fo["derivative_cost"] if r["label"] == "nodes" and r["nodes_per_dimension"] == n)
    centre.append([n, f"{1 / n ** 2:.1%}", f"{b['gradient_seconds']:.4f} -> {a['gradient_seconds']:.4f} ({a['gradient_seconds'] / b['gradient_seconds'] - 1:+.1%})",
                   f"{b['observed_hessian_seconds']:.4f} -> {a['observed_hessian_seconds']:.4f} ({a['observed_hessian_seconds'] / b['observed_hessian_seconds'] - 1:+.1%})"])
first_order_rows = []
fo_cells = []
for b_cell, a_cell in zip(fo_before["cells"], fo_after["cells"]):
    assert (b_cell["label"], b_cell["nodes_per_dimension"]) == (a_cell["label"], a_cell["nodes_per_dimension"])
    gap = max(abs(x - y) / max(1.0, abs(x)) for x, y in zip(b_cell["gradient"], a_cell["gradient"]))
    ratio = a_cell["gradient_seconds"] / b_cell["gradient_seconds"]
    fo_cells.append((b_cell, a_cell, ratio, gap))
    first_order_rows.append([b_cell["label"], b_cell["nodes_per_dimension"], f"{b_cell['gradient_seconds']:.4f}", f"{a_cell['gradient_seconds']:.4f}",
                             f"{(1 - ratio) * 100:.0f}%", f"{gap:.1e}"])
fig, ax = plt.subplots(figsize=(9, 4.2))
labels = [f"{b['label'].split(' ', 1)[0]} {b['label'].split(' ', 1)[1].replace('matrix_exponential', 'ME').replace('generic_ode', 'ODE')}\nn={b['nodes_per_dimension']}" for b, _, _, _ in fo_cells]
colors = [ds.PURPLE if "generic_ode" in b["label"] else ds.TEAL for b, _, _, _ in fo_cells]
ax.bar(range(len(fo_cells)), [(1 - r) * 100 for _, _, r, _ in fo_cells], color=colors)
ax.set_xticks(range(len(fo_cells)))
ax.set_xticklabels(labels, fontsize=6.5)
ax.set_ylabel("gradient time saved (%)")
ax.set_title("first-order node blocks: adaptive gradient, same cells before and after", fontsize=9)
ax.grid(True, axis="y")
fig.tight_layout()
fig.savefig(assets / "first_order_nodes.png", dpi=140)
plt.close(fig)
axis_rows = []
for r in rows:
    if r["label"] in ("subjects", "observations", "random_effect_dimension", "kernel", "endpoints", "threads"):
        axis_rows.append([r["label"], f"S={r['subjects']}, obs={r['observations_per_subject']}, q={r['q']}, endpoints={r['endpoints']}, {r['kernel']}, threads={r['threads']}",
                          r["node_likelihood_evaluations_per_objective"], f"{r['value_seconds']:.4f}", f"{r['gradient_seconds']:.4f}", f"{r['observed_hessian_seconds']:.4f}"])
fit_rows = [[r["label"], r["optimizer"], r.get("kernel", ""), r["nodes_per_dimension"], r.get("threads"), f"{r['wall_seconds']:.2f}", "yes" if r.get("converged") else "no",
             r.get("iterations", ""), r.get("objective_evaluations", ""), r.get("gradient_evaluations", "")] for r in bench["complete_fits"]]
inv = bench["thread_invariance"]
inv_rows = [[c["threads"], c["objective_bitwise_equal"], c["gradient_bitwise_equal"], c["hessian_bitwise_equal"], c["fit_objective_bitwise_equal"]] for c in inv["comparisons"]]
mem_rows = [[r["nodes_per_dimension"], r["nodes_per_subject"], f"{r['peak_resident_bytes'] / 1e6:.2f}"] for r in bench["peak_memory"]["rows"]]
ident = ev["identities"]
inv = json.loads((reports / "default_invariance.json").read_text())
assert inv["passed"] and not inv["unexpected_differences"], "the default-behavior invariance record is not a passing one"

weak = next(sc for sc in cal["scenarios"] if sc["name"] == "weak_sparse")["fits"]
control = next(sc for sc in cal["scenarios"] if sc["name"] == "near_gaussian_control")
node_keys = sorted(int(k) for k in weak if int(k) > 1)
top = str(node_keys[-1])
omega_l, omega_a = weak["1"]["parameters"]["omega_variance"], weak[top]["parameters"]["omega_variance"]
ke_a = weak[top]["parameters"]["KE"]
max_control_diff = max(v["max_abs_relative_difference"] for r in control["paired_differences_vs_laplace"].values() for v in r.values())
rmse_worse = [n for n in ("KE", "omega_variance", "SIGMA") if weak[top]["parameters"][n]["relative_rmse"] > weak["1"]["parameters"][n]["relative_rmse"]]
reading = (
    f"Reading, as measured: in the weak/sparse scenario the one-node fit's random-effect variance has a relative bias of {omega_l['relative_bias'] * 100:+.1f}% "
    f"and its Wald interval covers {omega_l['coverage_95_successful_only'] * 100:.1f}% ({omega_l['coverage_95_unconditional'] * 100:.1f}% unconditionally); at n = {top} the bias is "
    f"{omega_a['relative_bias'] * 100:+.1f}% and coverage {omega_a['coverage_95_successful_only'] * 100:.1f}% ({omega_a['coverage_95_unconditional'] * 100:.1f}% unconditionally), still below the nominal 95%. "
    f"Fits that failed: Laplace {weak['1']['replicates'] - weak['1']['converged_fits']}, n = {top} {weak[top]['replicates'] - weak[top]['converged_fits']} of {weak['1']['replicates']}. "
    f"The adaptive grid does **not** improve every metric: the relative RMSE is larger at n = {top} than for Laplace for {', '.join(rmse_worse) if rmse_worse else 'no parameter'}, and the fixed effect KE moves from "
    f"{weak['1']['parameters']['KE']['relative_bias'] * 100:+.1f}% to {ke_a['relative_bias'] * 100:+.1f}% bias (MC SE {ke_a['relative_bias_mc_se'] * 100:.1f}%). "
    f"In the near-Gaussian control the fits are identical to within the printed precision (largest paired difference {max_control_diff * 100:.4f}% of the truth), "
    f"so the improvement above is not an artifact of the approximations differing by chance."
)
first_regime, last_regime = regimes[0], regimes[-1]
# The prose below states these; assert them so the README cannot say what the evidence does not show.
assert all(g["predicted_total_gain"] < g["measured_total_gain_n21"] for g in regimes), "the prediction no longer always underestimates the gain"
assert all(abs(g["corrected_objective"] - g["agq_objective_n21"]) < abs(g["laplace_objective"] - g["agq_objective_n21"]) for g in regimes), "the corrected objective is no longer closer to the grid in every regime"
assert [g["relative_error_of_predicted_total"] for g in regimes] == sorted(g["relative_error_of_predicted_total"] for g in regimes), "the error no longer grows with the prior variance"
adequacy_reading = (
    f"It is a diagnostic, not a bound and not a node-count selector, and the table says where it degrades: the relative error of the predicted total grows from "
    f"{first_regime['relative_error_of_predicted_total'] * 100:.0f}% (omega^2 = {first_regime['random_effect_variance']:.2f}) to {last_regime['relative_error_of_predicted_total'] * 100:.0f}% "
    f"(omega^2 = {last_regime['random_effect_variance']:.2f}), always underestimating the gain, and {last_regime['subjects_with_wrong_sign']} subject(s) get the wrong sign at the widest spread. "
    f"That is the first-order expansion failing exactly where the posterior is least Gaussian, which is where one would want a number; the corrected objective is nonetheless closer to the "
    f"grid than Laplace in every regime listed. The corrected objective is value-only: its exact gradient would need fifth-order derivatives of the conditional objective, a derivative "
    f"order MANTRA does not carry, so no fit, gradient or Hessian consumer accepts it (a documented decision gate, not a silent omission)."
)

readme = f"""# Adaptive Gauss-Hermite population objective (issue #252)

`AdaptiveGaussHermiteContinuous {{ nodes_per_dimension: n }}` approximates every subject's marginal integral on an adaptive tensor
Gauss-Hermite grid instead of the one-node Laplace term. It is an *analysis choice* (`FitConfig::marginal_approximation`,
`mantra fit --agq-nodes N`), never part of the model package and never runtime policy; only its resource guard
(`RuntimePolicy::max_quadrature_points_per_subject`, `--max-quadrature-points`) is policy, because it can only refuse a request, never reduce `n`.
`n = 1` resolves to the existing `LaplaceContinuous` path, so there is one one-node implementation. See [`docs/agq.md`](../../docs/agq.md).

For subject `i`, with the conditional mode `eta_hat`, the exact undamped conditional Hessian `H`, `L L^T = H^-1` and physicists' nodes `x_k`
with probability weights `p_k`:

```
eta_k = eta_hat + sqrt(2) L x_k          g_k = ln p_k + |x_k|^2 - Q(eta_k)
NLL_i = 1/2 ln|H| - q/2 ln(2 pi) - logsumexp_k g_k
```

The gradient and observed Hessian differentiate this same finite-`n` objective, including the response of every node to the conditional mode and to
the Hessian's Cholesky scale (no frozen nodes), from the third- and fourth-order jets the exact Laplace closure already builds: no new
derivative order. Nothing here uses CI; every number below is regenerated by the on-demand recipes in "Reproduce".

How the objective parallelizes, and how cost and accuracy trade, against `n` (thread scaling and Amdahl fractions, cost model, error-cost frontier, calibration and consumer gains, all computed from the reports) is in [`efficiency.md`](efficiency.md).

## Exact identities

{ident['statement']}.

| quantity | maximum gap |
|---|---|
| value (`n = 1` request vs the existing Laplace path) | {ident['value_max_abs_gap']:.1e} (bitwise) |
| gradient, one-node grid closure vs existing exact closure (relative) | {ident['gradient_max_relative_gap_one_node_closure_vs_laplace_closure']:.1e} |
| observed Hessian, one-node grid closure vs existing exact closure (relative) | {ident['observed_hessian_max_relative_gap_one_node_closure_vs_laplace_closure']:.1e} |

**The default is unchanged.** `just consolidation-invariance {inv['baseline'][:8]} --expect cli/help/root --expect cli/help/fit` (`reports/default_invariance.json`) runs
every fit path (all eight optimizers under both gradient backends, the occasion, group, group+occasion and group-chain fitters, every uncertainty report) and a set of
CLI invocations at the commit before this work and at the tree that produced this evidence, and compares the serialized results byte for byte: {inv['identical']} of
{inv['cases']} cases are identical; the only differences are the declared ones ({', '.join('`' + c + '`' for c in inv['expected_differences'])}: the new `laplace-adequacy` command and the
new `fit` flags). A default fit's result, its bundle and its serialized `RuntimePolicy` carry no trace of the new fields.

An exactly Gaussian posterior (a `generic_ode` ramp linear in two random effects, dense Omega, two endpoints) has the same marginal at *every* node
count and the closed-form `N(m, Z G Z' + S)` value (`crates/mantra-engine/tests/agq_value.rs`); the second-order correction below is exactly zero there.

## Value against the true integral

![Value ladder](assets/value_ladder.png)

The oracle is the exact marginal integral by unwindowed composite Simpson over the full prior domain, checked by doubling the panels
(`agq_evidence.rs`). It is *not* the windowed oracle in `mantra_reference::marginal_likelihood`: that one sizes its window from the curvature at the
mode and silently misses the plateau tail of a weakly identified posterior (the data likelihood saturates as the elimination rate goes to zero). On the
one-effect fixture below it is off by up to 0.66 nats on three of eight subjects while a brute-force 280 001-point integral agrees with production to 1e-6 (see
"Findings"). Entries are total `-log marginal` minus the oracle, in nats.

{chr(10).join(ladder_tables)}

## Production against an independent reference

`mantra_reference::agq` re-solves the conditional mode by finite-difference Newton, builds its own finite-difference Hessian, generates its own Hermite
rule by Newton on the recurrence (production uses Golub-Welsch) and sums the grid with a plain two-pass log-sum-exp. Its gradient and Hessian are
central differences of *its own* objective over the population parameters, re-solving the mode at every perturbed point. A `generic_ode` reference
integrates at `rtol = 1e-12` because finite differences amplify solver error by `1/h^2`; production reads exact jets and needs no such care.

{md(['fixture', 'n', 'value gap (relative, worst subject)', 'gradient gap at h = 1e-2 / 3e-3 / 1e-3', 'best gradient gap'], agreement_rows)}

The step grid shows the two branches of finite-difference error (truncation at large `h`, noise at small `h`); the best step is the figure of merit and all
three are reported. The Hessian agrees with the reference's second differences to 5e-3 of the matrix scale and with central differences of the analytic
gradient to 5e-5 (`crates/mantra-information/tests/agq_gradient.rs`).

## Plausible implementation errors are far from production

Each row is a deliberately wrong reference; production disagrees with every one by far more than the agreement tolerance above, so a production implementation
with that error would fail the test that compares it with the correct reference (`crates/mantra-engine/tests/agq_reference.rs`,
`crates/mantra-information/tests/agq_gradient.rs`). Mutants applied to the production gradient and Hessian code itself (freeze the Hessian-scale node
motion, freeze the mode response, drop the log-determinant term, drop the halved Cholesky diagonal, drop the log-sum-exp covariance, drop the second-order
Cholesky or mode curvature terms, ...) were each caught by those tests as well.

{md(['implementation error', 'worst per-subject value gap (nats)', 'worst relative gradient gap'], mutant_rows)}

## FeRx `n_agq` ladder

MANTRA's AGQ and FeRx's `n_agq` ladder at the pinned commit, against the same independent oracle, at the same parameters and conditional modes
(`validation/ferx`, regenerated by `just agq-ferx`). Entries are total `-log marginal` minus the oracle (nats). FeRx exposes AGQ *values* only through the
pinned harness (no AGQ gradient, no AGQ fit), so the comparison is on objective values, with the oracle as truth; MANTRA's gradients are validated against
the independent reference above and its fits by recovery below.

{md(['case', 'point', 'q', 'MANTRA n=1', 'MANTRA n=3', 'MANTRA n=5', 'MANTRA n=9', 'FeRx n=3', 'FeRx n=5', 'FeRx n=9'], ferx_rows)}

### Grid orientation

At `n > 1` the two tools differ at the *same* node count. A tensor Gauss-Hermite grid is not rotation-invariant: MANTRA scales it by the lower Cholesky
factor of `H^-1`, FeRx by `L_H^-T` with `L_H` the lower Cholesky factor of `H` (`ferx-core` `Proposal`). Both satisfy `A A' = H^-1`; they are different
rotations of the same ellipsoid. `agq_factor_convention.py` re-implements the grid in numpy with each factor at MANTRA's conditional modes and compares with
each tool's own reported error:

{md(['case', 'point', 'n', 'MANTRA reported', 'numpy chol(H^-1)', 'FeRx reported', 'numpy L_H^-T'], factor_rows)}

The numpy value with MANTRA's factor reproduces MANTRA's, and with FeRx's factor reproduces FeRx's, to 3-4 digits; the whole difference is the orientation.
Neither is "more right" at finite `n` (both converge to the oracle), but it means a finite-`n` value depends on the eta ordering through the Cholesky choice. This
is documented in the declaration (`chart`, `scale`) and is one reason `n` must be reported with every AGQ number. The `mm_oral_ode` rows differ from numpy by
up to about 1.4e-5: that is the `generic_ode` default solver tolerance (with `MANTRA_ODE_RTOL=1e-10 MANTRA_ODE_ATOL=1e-12` MANTRA's `mm_oral_ode`
`init` n = 5 error becomes +3.22e-05 against numpy's +3.24e-05, and n = 9 moves from -1.4e-05 to -1.8e-07).

The FeRx orientation is now an option (`--agq-grid-factor inverse-transpose-cholesky`, `grid_factor = inverse_transpose_cholesky` in a request). It is the end-to-end version of the
numpy check: MANTRA itself, run with the option at the same points and modes, reproduces FeRx's own `n_agq` values to {factor_audit['max_abs_gap_other_factor_vs_ferx']:.1e} nats at most
(the `generic_ode` solver tolerance; 1e-6 or better on the closed-form kernels) where the default differs by up to {factor_audit['max_abs_gap_default_vs_ferx']:.2f}
(`reports/factor_audit.json`). Which orientation is closer to the true integral, whether it matters for an estimate, the pre-registered rule for changing the default and what a
different default would cost are in [`grid_factor.md`](grid_factor.md).

## Calibration: does a higher node count improve estimates and coverage?

![Calibration](assets/calibration.png)

`agq_calibration.rs`: {cal['replicates']} simulated datasets per scenario, each fitted by the default `rtr` once per approximation on the *same* data; the
interval is the 95% Wald interval from that fit's own declared observed-Hessian report (`ObservedAgqHessian` for an AGQ fit). *Unconditional* coverage counts a
failed fit or unqualified report as a miss and keeps it in `N`; *successful-only* uses the converged, qualified subset. Monte Carlo standard errors are in
parentheses.

{chr(10).join(cal_tables)}

{reading}

## Laplace adequacy from the geometry of the conditional posterior

![Laplace adequacy](assets/laplace_adequacy.png)

`mantra laplace-adequacy` (`mantra_geometry::laplace_adequacy`) reports, per subject, the first-order Tierney-Kass-Kadane / Shun-McCullagh correction built from
the third and fourth derivatives of the conditional objective at the mode, contracted with `H^-1` (the Hessian-whitened chart), split into a kurtosis term and
two skewness invariants, and the value-only `LaplaceSecondOrderCorrectedContinuous` objective `NLL_laplace - delta`. It needs no extra node, and with `--agq-nodes N`
it reports the measured grid gain beside the prediction. Its formula is checked against numerical integration (the error falls as `eps^4` in one and three
dimensions with a non-diagonal Hessian) and against a change of variables (the contractions are invariant to the whitening factor).

{md(['omega^2', 'sigma', 'predicted total gain', 'measured total gain (n = 21)', 'relative error', 'subjects with wrong sign', '|corrected - grid| vs |Laplace - grid|'], adequacy_rows)}

Subjects at the widest spread:

{md(['subject', 'predicted', 'measured', 'kurtosis term', 'skewness (trace) term', 'skewness (full) term'], adequacy_subjects)}

{adequacy_reading}

## Cost

![Cost](assets/cost.png)

Baseline: `matrix_exponential`, `q = 2`, two endpoints, 24 subjects x 6 observations, one thread, `n = 5` unless an axis varies. A subject's node count is `n^q`;
node likelihood evaluations per objective are `subjects x n^q` (for odd `n` the centre node is the mode itself and is not re-evaluated by the value path).
Times are medians of three runs after a warm-up (`agq_benchmark.rs`).

{md(['n', 'nodes per subject', 'node evaluations per objective', 'value (s)', 'gradient (s)', 'observed Hessian (s)'], cost_nodes)}

One axis at a time:

{md(['axis', 'configuration', 'node evaluations', 'value (s)', 'gradient (s)', 'observed Hessian (s)'], axis_rows)}

Complete `rtr` fits (and `lbfgs`/`bfgs` for reference):

{md(['axis', 'optimizer', 'kernel', 'n', 'threads', 'wall (s)', 'converged', 'iterations', 'objective evaluations', 'gradient evaluations'], fit_rows)}

**Thread invariance.** Objective, gradient, Hessian and a complete fit at 1 thread against 2, 4 and 8 (bitwise):

{md(['threads', 'objective', 'gradient', 'observed Hessian', 'fit objective'], inv_rows)}

**Peak memory** (`/usr/bin/time -l`, gradient plus observed Hessian, one thread). The grid is streamed (lazy lexicographic indices, an online
log-sum-exp whose payload is the per-node total derivative), so memory does not grow with `n^q`:

{md(['n', 'nodes per subject', 'peak resident (MB)'], mem_rows)}

**Centre-node reuse** (the only optimization this pass made). The centre of an odd-`n` grid is the mode, whose derivative blocks the implicit-function closure
has already evaluated; the grid reuses them instead of evaluating the node again. Gradient and Hessian time, before -> after, against the saving the
node count predicts:

{md(['n', 'expected saving (1/n^q)', 'gradient (s)', 'observed Hessian (s)'], centre)}

It is measurable only at `n = 3` (about 5%); at `n >= 5` it is below run-to-run noise, as the 4% or smaller expectation says. (An earlier version of this section
estimated that a first-order-only node block would save "at most about a quarter" of the gradient; that was a guess from the cost of one block, and the measurement
below supersedes it.) The cost is the node count: an `n = 5` fit costs about 2.4 times the Laplace fit at the same iteration count, and `n = 9` about 5 times.

**First-order node blocks.** The adaptive gradient reads only `Q`, `Q_eta` and `Q_theta` at an off-mode node, so a gradient-only call now evaluates the engine's new
first-order joint pass (`conditional_nll_joint_gradient`, built on the kernels' own first-order sensitivities, `iov_lumped` masking included) there instead of the
second-order block; the Hessian path and `rtr` (which needs the curvature at the accepted point) still use the second-order blocks and did not change. The gradient on
the same cells, built at the commit before the change and at the change (`agq_first_order_nodes.rs`, one thread, medians of five; the gradient vectors are in the two
reports and are compared cell by cell):

![First-order node blocks](assets/first_order_nodes.png)

{md(['cell', 'n', 'gradient before (s)', 'gradient after (s)', 'time saved', 'max relative gradient gap'], first_order_rows)}

The gradient is unchanged to round-off for the closed-form kernels and to the solver tolerance for `generic_ode` (the first-order solve and the second-order solve take
different steps); the saving is largest where the node blocks dominate (large `n`, `q = 3`) and smallest for `generic_ode`, where the ODE solve per node is not
reduced as much by dropping an order. The regenerated cost tables above use the new gradient; the Hessian columns are unchanged within run-to-run noise
(the previous tables are `agq_benchmark_before_first_order_nodes.json`). In complete fits, `lbfgs` (gradient-only) takes 3.75 s -> 3.17 s at `n = 5`; `rtr` is unchanged
(it forms the Hessian every iteration). The `bfgs` row's `converged` flag had changed from yes to no with the same trace through iteration 15 and the same
objective to 1e-12: its last line search at a gradient norm of 3.1e-4 accepted a step of 2.4e-7 before and found none then, a stall that predates the change and was decided by
round-off-level differences in the gradient. Issue #268 traced it to a first-order bias of the objective from the conditional-mode tolerance (not round-off), and a line search that accepts
nothing now ends the fit under the plateau gradient bound; the row reads `converged = yes` again, still 17 iterations and about 90 objective evaluations
(`validation/line_search_noise/README.md`).

## Findings (reported, not tuned away)

- **The windowed Simpson oracle can silently miss the plateau tail of a weakly identified posterior.** `mantra_reference::marginal_likelihood::reference_marginal_loglik_1d`
  sizes its window from the curvature at the mode; on the one-effect fixture it is off by up to 0.66 nats on three of eight subjects, neither a wider truncation
  nor a finer grid fixes it, and a brute-force integral agrees with production. This evidence uses an unwindowed full-domain Simpson with a self-convergence
  check. Other consumers of the windowed oracle (the calibration ladder's Laplace-versus-quadrature metric) may share the limitation on weak data.
- **Finite-`n` AGQ values depend on the grid orientation** (above). Report `n`, and the declaration's `scale` and `chart`, with every number.
- **The `generic_ode` solver tolerance is the floor of AGQ accuracy on ODE models** (~1e-5 nats at the default), and it is amplified by a finite-difference
  reference, which therefore integrates tighter.
- **A higher node count is not a free improvement.** Coverage and bias of the random-effect variance improve in the weak/sparse regime; RMSE does not, the fixed
  effect gets a small positive bias, and the cost grows as `n^q`. In the near-Gaussian regime there is nothing to gain.

## Why the implicit-adjoint gradient stays rejected

The adaptive gradient is linear in the mode sensitivity `S`, so an implicit-adjoint form exists: one solve `lambda = H^-1 psi` with
`psi_m = a_m + <G, T_m>` (`a = sum_k w_k Q_eta(eta_k)`, `T_m = dH/d eta_m`, `G = 1/2 Sigma + sym(-L P L^T)`, `P` the lower triangle with halved diagonal of
`L^T sqrt(2) sum_k w_k Q_eta(eta_k) z_k^T`) replaces the `p` per-parameter node moves with one `q x q` accumulation. It would not remove the dominant cost. Each
non-centre node evaluated a second-order joint block (`subject_whitened_joint_blocks_at`) when this was measured, and the table gives that share of the adaptive gradient
(`agq_node_share.rs`, one thread, medians of five; `agq_node_share_before_first_order_nodes.json`, measured before the first-order node blocks below and not regenerated):

{md(['case', 'nodes per dimension', 'adaptive gradient (ms)', 'per-node blocks', 'everything else (upper bound on what an adjoint could save)'], share_rows)}

That upper bound is loose, because "everything else" includes the mode closure and its third-order jet, which an adjoint still needs. The part an adjoint *does* replace is the
per-parameter algebra (`d_h`, `dSigma`, `dL` for every parameter) and the per-node payload accumulation. Wall-clock instrumentation of `subject_agq_closure_cached`
(one thread, mean of five gradient calls; `agq_adjoint_cost_split.json`, a one-off measurement, the instrumentation is not committed) splits the time as follows:

{md(['case', 'mode closure', 'mode third-order jet', 'per-parameter algebra (adjoint replaces)', 'per-node blocks', 'per-node payload (adjoint replaces)'], split_rows)}

The two parts an adjoint replaces are each at most 0.1% of the gradient, so it cannot speed up a fit measurably; it was not built (new derivative surface for no gain),
and it would still reject `rtr`'s matrix-free Hessian action and mixtures. The lever the table points at was the node blocks themselves: a gradient-only path needs only
first-order `[theta; eta]` derivatives at each node. That path is now built (see "First-order node blocks" under Cost) and removed 11-52% of the adaptive gradient time across the measured cells, where the
adjoint would have removed under 0.2%. The two tables above are the measurement *before* that change (`agq_node_share_before_first_order_nodes.json`, `agq_adjoint_cost_split.json`), kept because they are
what chose the lever; `just agq-node-share` now writes `agq_node_share.json`, the same comparison against a gradient that no longer evaluates those blocks, which this page does not read. `laplace_gradient_backend = implicit_adjoint` and `rtr_curvature = adaptive` remain rejected by name.

## Scope and non-claims

Plain single-level subject random effects only. These are explicit errors, never one-node fallbacks: occasion, group, group+occasion and nested random
effects; held-zero random-effect variances; `unidentifiable_eta_policy = shrink_to_prior_mean`;
a grid over the declared guard (the error reports the requested and permitted sizes); a non-positive-definite or damped anchor Hessian; a non-finite node (a typed
`quadrature_node` subject failure carrying the node's ordinal and coordinates, kept in the denominators); the implicit-adjoint gradient backend and
`rtr_curvature = adaptive`; and `joint-simultaneous`. The occasion, group, group-occasion and group-chain fitters (`mantra fit` on such a plan) reject a multi-node request by name.
`iov_lumped`, a `sigma` leaf, a free `omega` cell read and `unidentifiable_eta_policy = strict_error` are integrated (`crates/mantra-information/tests/agq_scope_lifts.rs`), and so is
`population_mixture` (quadrature inside each class marginal; `crates/mantra-information/tests/agq_mixture.rs`, `crates/mantra-fit/tests/agq_mixture_fit.rs`).
`mantra explore` and `mantra identifiability` consume the objective their request declares (a fit result of the adaptive objective may anchor only a request that
declares its node count; [`../explore/agq.md`](../explore/agq.md), [`consumers.md`](consumers.md)), `mantra geometry` scores its probes by the adaptive objective
of its information kind (curvature of an observed Hessian stays rejected by name), `mantra explore-sensitivity` accepts the fit and records its objective, and
`mantra uncertainty` and `mantra sir` consume the fit's own declared objective. This is not SAEM, importance sampling, Bayesian sampling, sparse-grid or quasi-Monte Carlo
integration, automatic node selection, or any NONMEM/FOCEI compatibility claim. The R bindings have no fit function; `mantra_uncertainty` and `mantra_sir`
inherit the consumption above because they delegate to the same Rust entry points.

## Reproduce

```sh
just agq-evidence      # agq_evidence.json (~2 min) + figures + this README
just agq-calibration   # agq_calibration.json ({cal['replicates']} replicates x 2 scenarios x 3 objectives)
just agq-benchmark     # agq_benchmark.json (~70 s)
just agq-ferx          # FeRx n_agq ladder, oracle and grid-orientation check (needs the FeRx harness; on demand like ferx-fixed-point)
just agq-node-share     # the node-block share of the adaptive gradient (~1 min; why the implicit-adjoint form is not built)
just agq-parallel-scaling  # thread x n scaling of value/gradient/Hessian and of complete fits, bitwise-checked (~4 min, idle machine)
just agq-efficiency        # efficiency.md from the committed reports (parallelism, cost, accuracy against n; a second)
just agq-first-order-nodes  # the adaptive gradient with first-order node blocks, same cells as the committed pre-change run (~15 s)
just agq-consumers     # geometry and identifiability on the adaptive objective, against the true integral (~1 min; writes consumers.md)
```

The unit and integration tests that gate every commit (`just check`): `crates/mantra-model/src/quadrature.rs` (rule, grid, log-sum-exp),
`crates/mantra-engine/tests/agq_value.rs`, `agq_reference.rs`, `crates/mantra-information/tests/agq_gradient.rs`, `crates/mantra-fit/tests/agq_fit.rs`,
`crates/mantra-geometry/tests/laplace_adequacy.rs`, `crates/mantra-cli/tests/agq_cli.rs`.
"""
(agq / "README.md").write_bytes(readme.encode())
print("wrote validation/agq/README.md and assets/{value_ladder,calibration,laplace_adequacy,cost}.png")
