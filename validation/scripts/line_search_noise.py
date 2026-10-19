"""Issue #268: what makes a line-search fit's `converged` verdict flip at the objective noise floor.

Reads validation/line_search_noise/reports/*.json (written by the `line_search_noise` example, see
`just line-search-noise`) and writes validation/line_search_noise/README.md and its figures.
"""
import collections
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_style as style  # noqa: E402

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
out = root / "validation" / "line_search_noise"
reports = out / "reports"
style.use()

scan = json.load(open(reports / "noise_scan.json"))
trace = json.load(open(reports / "stall_line_search_trace.json"))
before = json.load(open(reports / "rq2_before.json"))["rows"]
after = json.load(open(reports / "rq2_after.json"))["rows"]
rq4_before = json.load(open(reports / "rq4_before.json"))["rows"]
rq4_after = json.load(open(reports / "rq4_after.json"))["rows"]
ravine = json.load(open(reports / "ravine.json"))

# Figure 1: the stalled search. Predicted and actual change of the objective against the step.
fig, ax = plt.subplots(figsize=(7.5, 4.2))
t = trace["trials"]
alpha = [x["alpha"] for x in t]
ax.loglog(alpha, [-x["pred"] for x in t], color=style.TEAL, label="predicted decrease  -alpha g.p")
ax.loglog(alpha, [abs(x["actual"]) for x in t], "o", ms=3, color=style.ORANGE,
          label="actual change (objective rises, ~ +1.5e-8 alpha below alpha 0.1)")
acc = trace["accurate_modes_eta_tolerance_1e-6_same_search"][0]
ax.plot([acc["alpha"]], [abs(acc["actual"])], "D", color=style.PURPLE,
        label="same step, eta_tolerance 1e-6: accepted at trial 0 (-4.0e-10)")
ax.axhline(2.2e-16 * 902, color=style.TEXT_MUTED, ls=":", lw=1)
ax.text(alpha[-1], 2.2e-16 * 902 * 1.6, "eps x |objective| (round-off)", color=style.TEXT_MUTED, fontsize=8)
ax.set_xlabel("step length alpha (25 trials, 0.5 backtrack)")
ax.set_ylabel("objective change")
ax.set_title("The stalled search: actual and predicted change of the objective", fontsize=10)
ax.legend(fontsize=8)
ax.grid(True, which="both")
fig.tight_layout()
fig.savefig(out / "stall_search.png", dpi=140)
plt.close(fig)

# Figure 2: the warm-started scan along the last accepted step, per eta_tolerance.
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
for ax, anat in zip(axes, scan["anatomy"]):
    for row, colour in zip(anat["rows"], style.SERIES):
        ax.semilogx(row["alphas"], row["slope"], "o-", ms=3, color=colour,
                    label=f"eta_tolerance {row['eta_tolerance']:g}")
    ax.set_xlabel("step fraction alpha along the accurate-mode step")
    ax.set_ylabel("objective change / alpha (slope)")
    ax.set_title(f"n = {anat['nodes_per_dimension']} node(s) per dimension")
    ax.set_yscale("symlog", linthresh=1e-8)
    ax.grid(True, which="both")
    ax.legend(fontsize=7)
fig.suptitle("Slope of the objective along a warm-started step: stopping the mode search early biases it")
fig.tight_layout()
fig.savefig(out / "slope_by_tolerance.png", dpi=140)
plt.close(fig)

# Figure 3: the q = 3 Bfgs ravine. Left: the focus subject's Hessian log-determinant and the objective along the descent.
# Right: the objective on finer grids at the rtr optimum and two Bfgs points.
focus = ravine["focus_subject"]
pts = ravine["points"]
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
labels = [p_["label"].replace("bfgs cap ", "bfgs ").replace("rtr optimum", "rtr") for p_ in pts]
xs = range(len(pts))
axes[0].plot(xs, [p_["focus_log_det_h"] for p_ in pts], "o-", color=style.ORANGE, label=f"subject {focus}")
axes[0].fill_between(xs, [p_["other_subjects_log_det_h"][0] for p_ in pts],
                     [p_["other_subjects_log_det_h"][1] for p_ in pts], color=style.TEAL, alpha=0.25,
                     label="range over the other 23 subjects")
axes[0].set_xticks(list(xs))
axes[0].set_xticklabels(labels, fontsize=8)
axes[0].set_ylabel("ln |H| of the conditional-mode Hessian")
axes[0].set_title("One subject's Hessian goes singular", fontsize=10)
axes[0].legend(fontsize=8)
axes[0].grid(True)
axes[1].plot(xs, [p_["omega_eigenvalues"][0] for p_ in pts], "o-", color=style.PURPLE, label="smallest")
axes[1].plot(xs, [p_["omega_eigenvalues"][1] for p_ in pts], "o-", color=style.TEAL, label="middle")
axes[1].plot(xs, [p_["omega_eigenvalues"][2] for p_ in pts], "o-", color=style.ORANGE, label="largest")
axes[1].set_xticks(list(xs))
axes[1].set_xticklabels(labels, fontsize=8)
axes[1].set_ylabel("eigenvalue of Omega")
axes[1].set_ylim(0, None)
axes[1].set_title("The covariance does not collapse", fontsize=10)
axes[1].legend(fontsize=8)
axes[1].grid(True)
for point, colour in zip(["rtr optimum", "bfgs cap 16", "bfgs cap 32"], [style.TEAL, style.PURPLE, style.ORANGE]):
    g = [x for x in ravine["grid"] if x["point"] == point]
    axes[2].plot([x["nodes"] for x in g], [x["objective"] for x in g], "o-", color=colour, label=point)
axes[2].set_xlabel("nodes per dimension of the adaptive grid")
axes[2].set_ylabel("population objective at the point")
axes[2].set_title("The lower objective survives a finer grid", fontsize=10)
axes[2].legend(fontsize=8)
axes[2].grid(True)
fig.tight_layout()
fig.savefig(out / "ravine.png", dpi=140)
plt.close(fig)


def fmt(x):
    return f"{x:.2e}"


lines = []
w = lines.append
w("# Line-search noise floor and the `converged` verdict (issue #268)")
w("")
w("*Generated by `just line-search-noise` (`validation/scripts/line_search_noise.py`) from `reports/*.json`.*")
w("")
w("A line-search fit on the #252 adaptive objective (`matrix_exponential`, `q = 2`, 24 subjects, `n = 5`) reached a")
w("gradient norm near 3e-4 after 16 iterations and then reported `converged: true` or `converged: false` depending on")
w("round-off-level differences. This study finds what is behind the flip, tests a rule that removes it, and records what")
w("the rule does not do.")
w("")
w("## Findings")
w("")
w("1. **It is not round-off noise.** The residual of a local cubic along random parameter directions is about 1e-13, the")
w("   size of `eps x |objective|` (objective about 902). That is three orders below the 7e-10 decrease the gradient predicts.")
w("2. **It is a bias from the conditional-mode tolerance.** Along the stalled search the objective rises *linearly* in the")
w("   step, `+1.5e-8 alpha`, against a predicted slope of `-7.2e-10`, so no backtracking can accept a step. The same step")
w("   with `eta_tolerance = 1e-6` is accepted at trial 0 (actual change `-4.0e-10`). The mode search stops once each subject's")
w("   gradient is under `eta_tolerance` (default 1e-5); warm-started from the current point, a step shorter than a threshold that")
w("   grows with `eta_tolerance` does not move the mode at all, so the objective is read at a stale mode and carries a first-order")
w("   error in the step (second figure, left panel: the slope sits at +4e-6 until the step is long enough to make the mode search iterate).")
w("3. **The verdict hangs on the plateau test never running.** `converged = true` came from the plateau test applied to an")
w("   accepted step (`objective change <= objective_tolerance (1 + |objective|)` and `gradient norm < gradient_tolerance x")
w("   plateau_gradient_multiplier`). A search that accepted nothing never reached it, although it moved the objective by")
w("   zero. Whether Armijo accepts a step the objective cannot resolve decides the answer.")
w("4. **Not specific to the adaptive grid or to `rtr`.** The Laplace objective (`n = 1`) shows the same mismatch. `rtr` has no")
w("   noise-floor stop; the #254 stop is the line-search family's, shared by `Bfgs`, `Lbfgs`, `Rbfgs` and the descent fitters,")
w("   and its floor is exactly zero off `generic_ode`.")
w("")
w("## Rule applied")
w("")
w("A line search that accepted nothing now ends the fit as converged, with `stopped_at_noise_floor = true` and a boundary")
w("diagnostic, when every trial was a resolved evaluation and the gradient norm is under `gradient_tolerance x")
w("plateau_gradient_multiplier`: the bound an accepted step's plateau test already uses (`LineSearchOutcome::stopped_without_step`,")
w("shared by `bfgs.rs`, `descent.rs` and `rbfgs.rs`). A search whose trials errored or went non-finite, or whose gradient is above")
w("the bound, keeps `converged = false`.")
w("")
w("## RQ1: where the resolution comes from")
w("")
w("![The stalled search](stall_search.png)")
w("")
w("Noise of the objective (residual RMS of a cubic through 41 steps of relative half-width 1e-5, mean of 6 random directions), at")
w("the stall point of each fit:")
w("")
w("| kernel | nodes | eta_tolerance | gradient norm at the stall | noise RMS |")
w("| --- | --- | --- | --- | --- |")
for r in scan["rows"]:
    w(f"| {r['kernel']} | {r['nodes_per_dimension']} | {r['eta_tolerance']:g} | {fmt(r['stall_fit']['gradient_norm'])} | {fmt(r['noise']['noise_rms_mean'])} |")
w("")
w("The scan is gradient-free and cannot see the first-order bias above (it is smooth in the step), which is why the warm-started")
w("anatomy below is needed. Tighter `eta_tolerance` (1e-8, 1e-10) *adds* noise (about 2e-10 and 1e-10): the mode search cannot reach the")
w("tolerance in floating point, so tightening it is not a fix. `generic_ode` carries its solver error, about 1e-8.")
w("")
w("![Slope along a warm-started step](slope_by_tolerance.png)")
w("")
w("Objective change per unit step along the last accepted BFGS step (`x16 - x15` from an `eta_tolerance = 1e-6` run), modes")
w("warm-started from `x15` as a line search evaluates it. For small steps the slope depends on `eta_tolerance` by orders of")
w("magnitude and even in sign (it is the bias, not the derivative); at the full step it approaches the true secant `-1.1e-8`.")
w("The Laplace panel (`n = 1`) has no sign flip but the same dependence on the tolerance.")
w("")
w("## RQ2: does the rule remove the flip, and cost anything?")
w("")
w("`Bfgs` and `Lbfgs` from 8 starts per case that differ by a relative 1e-11, `max_iterations = 300`. *Before* is the build without")
w("the rule (committed `rq2_before.json`, not regenerable from this tree); *after* is this build. The final-objective gap is to an `rtr` fit")
w("of the same data.")
w("")
w("| case | optimizer | converged before | converged after | iterations | objective evaluations | max objective gap to rtr |")
w("| --- | --- | --- | --- | --- | --- | --- |")
groups = collections.OrderedDict()
for b, a in zip(before, after):
    groups.setdefault((b["case"], b["optimizer"]), []).append((b, a))
changed_other = 0
for (case, opt), pairs in groups.items():
    cb = sum(1 for b, _ in pairs if b["converged"])
    ca = sum(1 for _, a in pairs if a["converged"])
    its = sorted({a["iterations"] for _, a in pairs})
    evs = sorted({a["objective_evaluations"] for _, a in pairs})
    gap = max(abs(a["objective"] - a["reference_objective"]) for _, a in pairs)
    for b, a in pairs:
        if b["converged"] and (b["iterations"], b["objective_evaluations"], b["objective"]) != (
                a["iterations"], a["objective_evaluations"], a["objective"]):
            changed_other += 1
    w(f"| {case} | {opt} | {cb}/{len(pairs)} | {ca}/{len(pairs)} | {its[0]}-{its[-1]} | {evs[0]}-{evs[-1]} | {fmt(gap)} |")
w("")
flips = sum(1 for b, a in zip(before, after) if (not b["converged"]) and a["converged"])
w(f"The rule changed the verdict of {flips} of {len(before)} fits, all in the split case (`me q2 s24 n5`, `Bfgs`: 5/8 -> 8/8). Of the fits")
w(f"that already converged, {changed_other} changed in iterations, evaluations or objective. No fit with a large gradient was stopped:")
w("the `q = 3` `Bfgs` rows below stay `converged = false`. The rule saves no evaluations (about 180 for 17 iterations): the 25 trials")
w("of the stalled search are still spent before it ends the fit.")
w("")
w("## RQ3: what `converged` means here")
w("")
w("It reuses the #254 semantics: `converged = true`, `stopped_at_noise_floor = true`, and a boundary diagnostic that says the")
w("gradient norm is above `gradient_tolerance` and why the search stopped. It is never reported as a gradient-tolerance")
w("convergence. The diagnostic text now names both causes (`generic_ode` solver tolerance and the conditional-mode tolerance).")
w("The field name is unchanged (its doc comment now says it covers both).")
w("")
w("## RQ4: the `q = 3` `Lbfgs` iteration-cap claim")
w("")
w("The 300-iteration cap in the issue did **not** reproduce: no fit below ran more than 42 iterations. One related flip did: `Lbfgs`,")
w("`q = 3`, 24 subjects, `n = 5`, default grid factor, stopped at 15 iterations with `converged = false` at gradient norm 9.8e-4 (the same")
w("mechanism; `true` after the rule).")
w("")
w("| subjects | nodes | grid factor | optimizer | converged before | converged after | iterations (after) | gradient norm (after) |")
w("| --- | --- | --- | --- | --- | --- | --- | --- |")
for b, a in zip(rq4_before, rq4_after):
    w(f"| {a['subjects']} | {a['nodes']} | {a['grid_factor']} | {a['optimizer']} | {b['converged']} | {a['converged']} | {a['iterations']} | {fmt(a['gradient_norm'])} |")
w("")
w("### Side finding: `Bfgs` on the `q = 3` model descends a ravine opened by one subject")
w("")
w("`Bfgs` with `q = 3`, 24 subjects, `n = 3` (default factor) ends with a gradient norm of 8.6e7 and an objective (903.96) *below* the converged `rtr`")
w("optimum (907.88, gradient norm 8e-7); `rtr` started from that end point does not converge (200 iterations, gradient norm 1e5). The analytic")
w("gradient is not at fault: it equals a central finite difference through iteration 16 and stays within a few percent at iteration 20, after")
w("which the objective is too rough to difference (`crates/mantra-fit/src/tests/q3_gradient_fd.rs`, heavy, guards the smooth part). What the")
w("descent is following, by `ravine.json`:")
w("")
w("![The q = 3 ravine](ravine.png)")
w("")
w("1. **It is not a covariance collapse.** The eigenvalues of Omega stay at about 0.2, 0.56 and 0.88 from iteration 16 on (middle panel), and no")
w("   fixed or residual parameter is more than 15% from its `rtr` value.")
g3 = {x["point"]: x for x in ravine["grid"] if x["nodes"] == 3}
s_rtr, s_end = g3["rtr optimum"]["focus_subject_nll"], g3["bfgs cap 32"]["focus_subject_nll"]
w(f"2. **One subject carries it.** Subject {focus}'s conditional-mode Hessian has `ln|H|` of {pts[0]['focus_log_det_h']:.2f} at the `rtr` optimum, {pts[1]['focus_log_det_h']:.2f} at iteration 16 and")
w(f"   {pts[-1]['focus_log_det_h']:.2f} at iteration 32; the other 23 subjects stay between {pts[-1]['other_subjects_log_det_h'][0]:.1f} and {pts[-1]['other_subjects_log_det_h'][1]:.1f}. The undamped, observed Hessian is still positive definite")
w("   (no subject fails), but a determinant that small against the others' means at least one of its eigenvalues is small, and the Laplace term `1/2 ln|H|` falls with it.")
w(f"   Re-evaluated cold at `n = 3`, subject {focus}'s term falls from {s_rtr:.2f} to {s_end:.2f} ({s_rtr - s_end:.2f}) while the whole objective falls {pts[0]['objective_cold'] - pts[-1]['objective_cold']:.2f}: the other subjects together get slightly worse.")
early = max(abs(p_["objective_in_fit"] - p_["objective_cold"]) for p_ in pts[1:-1])
w(f"3. **The objective at that point depends on how the modes were found.** At iteration 32 the objective inside the fit (warm-started modes) is {pts[-1]['objective_in_fit']:.2f}; re-evaluated cold at the same parameters it is {pts[-1]['objective_cold']:.2f}; the whole {abs(pts[-1]['warm_cold_gap_focus']):.2f}")
w(f"   difference is subject {focus}. At the earlier caps the two agree to {early:.0e}. A mode search that stops at `eta_tolerance` on a surface this flat is the #268 mechanism with an effect of order one (it was not isolated here),")
w("   and a value that depends on the path is consistent with the finite difference no longer following the gradient.")
w("4. **It is not purely a coarse-grid artifact.** On finer grids the point still scores lower than the `rtr` optimum (right panel; table below):")
w(f"   at `n = 13` {ravine['grid'][-1]['objective']:.2f} against {ravine['grid'][-3]['objective']:.2f}. But subject {focus}'s marginal has not converged in `n` there (it climbs from 32.8 at `n = 1` to 33.8 at `n = 13`),")
w("   so the `n = 3` objective in this region is not a reliable stand-in for the integral, and its optimum is not the optimum of the finer-grid objective.")
w("")
w("The data are thin for the model (24 subjects, 6 observations per endpoint, a full 3 x 3 covariance). The descent exploits one subject whose conditional Hessian is nearly")
w("singular, where the approximate marginal is both low and unreliable. That is a property of the objective for this data set, not a fault of the line search, the")
w("gradient or the stopping rule (the fit reports `converged = false`, and the rule does not stop it), so no production change follows from it. `population_evaluation.subjects[i].hessian_log_determinant`")
w("shows which subject is behind a run like this: a value far below the other subjects'.")
w("")
w("| point | objective n = 1 | n = 3 | n = 5 | n = 7 | n = 9 | n = 13 | subject " + str(focus) + " nll at n = 3 / n = 13 |")
w("| --- | --- | --- | --- | --- | --- | --- | --- |")
for point in ["rtr optimum", "bfgs cap 16", "bfgs cap 32"]:
    g = {x["nodes"]: x for x in ravine["grid"] if x["point"] == point}
    cells = " | ".join(f"{g[n]['objective']:.3f}" for n in [1, 3, 5, 7, 9, 13])
    w(f"| {point} | {cells} | {g[3]['focus_subject_nll']:.2f} / {g[13]['focus_subject_nll']:.2f} |")
w("")
w("| point | converged | iterations | gradient norm | objective in the fit (n = 3) | objective re-evaluated cold | smallest / largest eigenvalue of Omega |")
w("| --- | --- | --- | --- | --- | --- | --- |")
for p_ in pts:
    gn = p_["gradient_norm"]
    w(f"| {p_['label']} | {p_['converged']} | {p_['iterations']} | {fmt(gn) if gn is not None else '-'} | {p_['objective_in_fit']:.3f} | {p_['objective_cold']:.3f} | {p_['omega_eigenvalues'][0]:.3f} / {p_['omega_eigenvalues'][2]:.3f} |")
w("")
w("## Not built, and why")
w("")
w("* **A floor tied to `eta_tolerance` (extending `objective_noise_floor` to every kernel).** The error is a slope bias, `~ residual gradient x")
w("  mode sensitivity along the step`, so its size depends on the step and the subjects. It was 1.5e-8 at this stall and below 1e-10 at")
w("  other iterations of the same fit; no closed-form floor from `eta_tolerance` alone matches that, and a constant one would either")
w("  miss the stall or stop progressing fits. It would also change the zero floor every analytical kernel is bitwise pinned to.")
w("* **Saving the wasted trials.** The rule ends the fit after the 25 trials; stopping the search earlier needs the floor above.")
w("")
w("Reproduce: `just line-search-noise` (about 10 minutes, release).")
w("")
(out / "README.md").write_bytes("\n".join(lines).encode())
print("wrote", out / "README.md")
