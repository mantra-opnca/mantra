#!/usr/bin/env python3
"""Figure and README for validation/omega_conditioning (issue #280).

Reads reports/conditioning.json (the `omega_conditioning_evidence` example at the working tree)
and reports/conditioning_baseline.json (the same example built and run at the commit before the
issue's first change, by `validation/scripts/omega_conditioning_baseline.sh`), enforces the gate
below on the working tree's rows, and regenerates assets/omega-conditioning.{png,svg} and
README.md. Exit status is non-zero when the gate fails.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_style as ds  # noqa: E402

ds.use()

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
OUT = ROOT / "validation" / "omega_conditioning"
(OUT / "assets").mkdir(parents=True, exist_ok=True)
current = json.loads((OUT / "reports" / "conditioning.json").read_text())
baseline = json.loads((OUT / "reports" / "conditioning_baseline.json").read_text())
rows = current["rows"]
before = baseline["rows"]
if [r["pivot"] for r in rows] != [r["pivot"] for r in before]:
    sys.exit("the working tree's rows and the baseline's are not at the same pivots")

occasion = current["occasion"]["rows"]
occasion_before = baseline["occasion"]["rows"]
if [r["pivot"] for r in occasion] != [r["pivot"] for r in occasion_before]:
    sys.exit("the occasion rows of the working tree and the baseline are not at the same pivots")
fits = current["mixture_fit"]
fits_before = baseline["mixture_fit"]
resolution = current["resolution_fit"]
resolution_before = baseline["resolution_fit"]
loose = current["loose_prior"]["rows"]
loose_before = baseline["loose_prior"]["rows"]
if [r["standard_deviation"] for r in loose] != [r["standard_deviation"] for r in loose_before]:
    sys.exit("the loose-prior rows of the working tree and the baseline are not at the same points")

# Declared before the run. A central difference of the objective at step 1e-4 is good to about
# 1e-7 of the gradient's largest component on these fixtures, and one of the gradient at step 1e-3
# to about 3e-5 of the Hessian's largest entry; each bound leaves a small factor above that. The
# joint-step fit has sixty iterations to come within half a nat of the objective the default
# optimizer converges to from the same start.
GRADIENT_BOUND = 2e-6
HESSIAN_BOUND = 1e-4
FIT_GAP_BOUND = 0.5
# The loose-prior sweep is a control, not a repair: the working tree must do there what the
# baseline did. Modes at the default tolerance of 1e-5 agree to about 1e-7 in the objective, and a
# search may take a different path of much the same length.
LOOSE_OBJECTIVE_BOUND = 1e-6
LOOSE_EXTRA_ITERATIONS = 2


def exceeds(error, scale, bound):
    """A measurement that could not be taken fails its bound."""
    return error is None or scale is None or error > bound * scale


def fit_gap(report):
    return report["joint_simultaneous"]["objective"] - report["rtr"]["objective"]


def gate(single, with_occasions, with_fits, at_resolution):
    """Every bound the report's rows miss, named."""
    found = []
    if at_resolution["subject_evaluations_unconverged"] or at_resolution["line_search_exhausted"]:
        found.append((
            "resolution",
            f"{at_resolution['subject_evaluations_unconverged']} subject evaluations of the "
            f"parent-metabolite fit without a converged mode, "
            f"{at_resolution['line_search_exhausted']} line searches exhausted",
        ))
    if not at_resolution["converged"]:
        found.append(("resolution", "the parent-metabolite fit did not converge"))
    for row in single:
        at = f"smallest eigenvalue {row['omega_smallest_eigenvalue']:.1e}"
        for key in ("dense_gradient_error", "adjoint_gradient_error"):
            if row[key] > GRADIENT_BOUND * row["gradient_scale"]:
                found.append(("gradient", f"{key} {row[key]:.1e} at {at}"))
        for key in ("dense_hessian_error", "operator_hessian_error"):
            if row[key] > HESSIAN_BOUND * row["hessian_scale"]:
                found.append(("hessian", f"{key} {row[key]:.1e} at {at}"))
        if exceeds(row["quadrature_gradient_error"], row["quadrature_gradient_scale"], GRADIENT_BOUND):
            found.append(("quadrature", f"adaptive Gauss-Hermite gradient at {at}"))
    for row in with_occasions:
        at = f"smallest eigenvalue {row['omega_smallest_eigenvalue']:.1e}"
        if row["converged_subjects"] != row["subjects"]:
            found.append(("search", f"{row['subjects'] - row['converged_subjects']} unconverged mode searches at {at}"))
        if exceeds(row["gradient_error"], row["gradient_scale"], GRADIENT_BOUND):
            found.append(("occasion", f"occasion-aware gradient at {at}"))
    if not with_fits["rtr"]["converged"]:
        found.append(("fit", "the default optimizer's reference fit did not converge"))
    if fit_gap(with_fits) > FIT_GAP_BOUND:
        found.append(("fit", f"JointSimultaneous ends {fit_gap(with_fits):.2f} above the default optimizer"))
    return found


problems = [message for _, message in gate(rows, occasion, fits, resolution)]
for now, was in zip(loose, loose_before):
    at = f"prior standard deviation {now['standard_deviation']:.0e}"
    if was["failure"] is not None:
        continue
    if now["failure"] is not None or now["converged_subjects"] != now["subjects"]:
        problems.append(f"loose prior, {at}: an evaluation the baseline completes does not converge")
    elif (abs(now["objective"] - was["objective"]) > LOOSE_OBJECTIVE_BOUND * max(1.0, abs(was["objective"]))
          or now["most_mode_iterations"] > was["most_mode_iterations"] + LOOSE_EXTRA_ITERATIONS):
        problems.append(f"loose prior, {at}: objective {now['objective']} in at most "
                        f"{now['most_mode_iterations']} iterations a search, against "
                        f"{was['objective']} in {was['most_mode_iterations']}")
# The study measures nothing if the earlier code would have passed it too: each kind of bound
# must be one the baseline misses.
missed_by_baseline = {
    kind for kind, _ in gate(before, occasion_before, fits_before, resolution_before)
}
for kind in ("gradient", "hessian", "quadrature", "search", "occasion", "fit", "resolution"):
    if kind not in missed_by_baseline:
        problems.append(f"the baseline commit passes every {kind} bound, so they discriminate nothing")

x = [r["omega_smallest_eigenvalue"] for r in rows]
fig, grid = plt.subplots(2, 2, figsize=(11, 8.6))
axes = grid[0]
panels = [
    (
        axes[0],
        "Gradient against a difference of the objective",
        "gradient_scale",
        GRADIENT_BOUND,
        [
            ("dense_gradient_error", before, "Before: dense closure", ds.PINK, "o", "-"),
            ("adjoint_gradient_error", before, "Before: adjoint", ds.ORANGE, "s", "--"),
            ("dense_gradient_error", rows, "Now: dense closure", ds.TEAL, "o", "-"),
            ("adjoint_gradient_error", rows, "Now: adjoint", ds.BLUE, "s", "--"),
        ],
    ),
    (
        axes[1],
        "Hessian against a difference of the gradient",
        "hessian_scale",
        HESSIAN_BOUND,
        [
            ("dense_hessian_error", before, "Before: dense Hessian", ds.PINK, "o", "-"),
            ("operator_hessian_error", before, "Before: matrix-free operator", ds.ORANGE, "s", "--"),
            ("dense_hessian_error", rows, "Now: dense Hessian", ds.TEAL, "o", "-"),
            ("operator_hessian_error", rows, "Now: matrix-free operator", ds.BLUE, "s", "--"),
        ],
    ),
]
for ax, title, scale_key, bound, series in panels:
    for key, source, label, color, marker, style in series:
        ax.plot(
            x,
            [r[key] / r[scale_key] for r in source],
            color=color,
            marker=marker,
            linestyle=style,
            linewidth=1.6,
            markersize=5,
            label=label,
        )
    ax.axhline(bound, color=ds.TEXT_MUTED, linestyle=":", linewidth=1.2, label=f"Declared bound ({bound:g})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("Smallest eigenvalue of Omega")
    ax.set_ylabel("Largest error, relative to the largest entry")
    ax.set_title(title)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, loc="upper left")

def relative(source, error, scale):
    """Error over scale per row; a measurement that could not be taken is left out."""
    return [
        r[error] / r[scale] if r[error] is not None and r[scale] else float("nan") for r in source
    ]


ax = grid[1][0]
occasion_x = [r["omega_smallest_eigenvalue"] for r in occasion]
for source, xs, error, scale, label, color, marker, style in [
    (before, x, "quadrature_gradient_error", "quadrature_gradient_scale", "Before: adaptive Gauss-Hermite", ds.PINK, "o", "-"),
    (occasion_before, occasion_x, "gradient_error", "gradient_scale", "Before: occasion-aware Laplace", ds.ORANGE, "s", "--"),
    (rows, x, "quadrature_gradient_error", "quadrature_gradient_scale", "Now: adaptive Gauss-Hermite", ds.TEAL, "o", "-"),
    (occasion, occasion_x, "gradient_error", "gradient_scale", "Now: occasion-aware Laplace", ds.BLUE, "s", "--"),
]:
    ax.plot(xs, relative(source, error, scale), color=color, marker=marker, linestyle=style,
            linewidth=1.6, markersize=5, label=label)
ax.axhline(GRADIENT_BOUND, color=ds.TEXT_MUTED, linestyle=":", linewidth=1.2, label=f"Declared bound ({GRADIENT_BOUND:g})")
ax.set_xscale("log")
ax.set_yscale("log")
ax.invert_xaxis()
ax.set_xlabel("Smallest eigenvalue of Omega")
ax.set_ylabel("Largest error, relative to the largest entry")
ax.set_title("Two more gradients against a difference of their objective")
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=7, loc="upper right")

ax = grid[1][1]
ax.plot(occasion_x, [r["mode_iterations"] for r in occasion_before], color=ds.PINK, marker="o",
        linewidth=1.6, markersize=5, label="Before")
ax.plot(occasion_x, [r["mode_iterations"] for r in occasion], color=ds.TEAL, marker="o",
        linewidth=1.6, markersize=5, label="Now")
budget = current["occasion"]["mode_iterations"] * occasion[0]["subjects"]
ax.axhline(budget, color=ds.TEXT_MUTED, linestyle=":", linewidth=1.2,
           label=f"Every search at its budget ({budget})")
ax.set_xscale("log")
ax.set_yscale("log")
ax.invert_xaxis()
ax.set_xlabel("Smallest eigenvalue of Omega")
ax.set_ylabel(f"Mode-search iterations, {occasion[0]['subjects']} subjects")
ax.set_title("Conditional-mode searches of the occasion-aware plan")
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=7, loc="center right")

fig.tight_layout()
fig.savefig(OUT / "assets" / "omega-conditioning.png", dpi=150)
fig.savefig(OUT / "assets" / "omega-conditioning.svg")
plt.close(fig)

def number(value, form):
    """A measurement that could not be taken is said so, not printed as a number."""
    return "not evaluable" if value is None else format(value, form)


lines = []
a = lines.append
a("# The Laplace objective and its derivatives as a random-effect covariance goes singular (issue #280)\n")
a("A Laplace block has a Gaussian prior on its random effects, and every quantity the objective needs "
  "from it can be written through the prior's inverse: the conditional Hessian `H = A + Omega^-1`, the "
  "gradient `g + Omega^-1 eta` a mode search stops on, the chart derivatives "
  "`Omega^-1 (dOmega) Omega^-1`. Their entries grow as the inverse and the inverse square of Omega's "
  "smallest eigenvalue while the quantities wanted from them stay of order one, so they are "
  "differences of large numbers once Omega is nearly singular along a direction that is not a "
  "coordinate axis. Three things went wrong, and a fit whose optimum has a variance near zero met all "
  "of them (`validation/population_mixture/README.md`):\n")
a("- **Derivatives.** The analytic gradient in the Omega coordinates lost accuracy as "
  "`1 / lambda_min^2`, in the dense closure, the adjoint backend and the adaptive Gauss-Hermite closure "
  "alike, and the Hessian with it.")
a("- **The mode search.** Its gradient could not be resolved below `eps |Omega^-1| |eta|`, so a search "
  "ran out its iteration budget at a tolerance it had met. Where a search started at a point whose "
  "observation term is not convex, the damping it falls back to (a Gershgorin bound) was the size of "
  "`Omega^-1`'s off-diagonal entries, `1e4` and more, and the search crawled.")
a("- **The value.** The same damping went into the factor the Laplace log-determinant is read from, and "
  "the objective was off by nats.\n")
a("## What changed\n")
a("Everything over the random-effect index of a Laplace block is done in the basis `x = L z` where the "
  "block's prior covariance `L L^T` is the identity, with `L` held at the current point. There the "
  "prior is `0.5 z'z`, the conditional Hessian is `W = I + L^T A L`, the gradient is `L^T g + z`, and the "
  "chart derivatives of `Omega~(theta) = L^-1 Omega(theta) L^-T` are `S_c = L^-1 (dOmega/dtheta_c) "
  "L^-T`: all of order one. It is a change of basis, not of parameterization or of meaning: the "
  "objective and its derivatives with respect to `theta` are the same numbers, the formulas are "
  "unchanged, and no `Omega^-1` is formed.\n")
a("- The single-level closure (`crates/mantra-information/src/whitened_eta.rs`): the dense gradient and "
  "Hessian, the adjoint gradient, the matrix-free Hessian-vector operator, the per-class closures of a "
  "`population_mixture`, and the adaptive Gauss-Hermite closure with its grid. They are given the joint "
  "derivative tensors with each eta slot contracted with `L`.")
a("- Every conditional-mode search and the Laplace term read at its mode "
  "(`crates/mantra-engine/src/prior_whitening.rs`): single-level, occasion-aware and its screened, "
  "block-eliminated and linearized treatments, group, group-occasion and group-chain. The observation "
  "term is evaluated at `x = L z` and the prior added as `0.5 z'z`; `ln|H| = ln|W| - ln|Omega|`.")
a("- The occasion and group closures (`crates/mantra-information/src/latent_elimination.rs`), which "
  "eliminate their latent vector through one shared function. Their log-determinant gradient is a finite "
  "difference, now of `0.5 ln|W|` alone, with `ln|Omega|`'s part in closed form: a perturbed plan's "
  "covariance is factored again from a matrix, and its `ln|Omega|` is then good to "
  "`eps |Omega| / lambda_min` only.")
a("- The conditional-Hessian audit, the diagnostics' posterior variances and leverages, and the "
  "`JointSimultaneous` optimizer: its joint blocks over `(theta, eta_1..N)` are assembled with each "
  "subject's random effects in that basis (`mantra_information::subject_whitened_joint_blocks_at`) and "
  "its step is solved there under either control.\n")
a("A search still stops on, and reports, the norm of the gradient with respect to the random effects "
  "themselves (the whitened gradient mapped back with `L^-T`, whose rounding error grows as the inverse "
  "of `L`'s smallest pivot and not its square), and a step-length bound is still a length in them: "
  "`eta_tolerance` means what it meant, and a search of a well-conditioned problem ends where it did.\n")
a("## Gate\n")
a(f"Declared in the script before the run, at every row of the working tree:\n")
a(f"- the dense, the adjoint and the adaptive Gauss-Hermite gradient within `{GRADIENT_BOUND:g}` of the "
  f"gradient's largest component of a central difference of their objective (step "
  f"`{current['gradient_step']:g}`), and the dense Hessian and the matrix-free operator within "
  f"`{HESSIAN_BOUND:g}` of the Hessian's largest entry of a central difference of the gradient (step "
  f"`{current['hessian_step']:g}`);")
a(f"- every conditional-mode search of the occasion-aware plan converged, and its closure's gradient "
  f"within `{GRADIENT_BOUND:g}` of the largest component of a central difference of its objective;")
a(f"- the `JointSimultaneous` fit within `{FIT_GAP_BOUND:g}` nats of the objective the default optimizer "
  f"converges to from the same start;")
a("- no subject evaluation of the parent-metabolite fit without a converged mode, and no line search "
  "of its mode searches exhausted;")
a("- and the commit before the issue's first change must miss each of these kinds of bound;")
a(f"- as a control at the other end of the scale, where that commit was right: with a loose prior, every "
  f"evaluation it completes converges to its objective within `{LOOSE_OBJECTIVE_BOUND:g}` relative, no "
  f"search taking more than {LOOSE_EXTRA_ITERATIONS} iterations beyond its longest.\n")
a(f"Result: **{'passed' if not problems else 'FAILED'}**" + ("." if not problems else ": " + "; ".join(problems)) + "\n")
a(f"\"Before\" is the same example built and run at `{baseline['commit'][:8]}` "
  f"(`validation/scripts/omega_conditioning_baseline.sh`, recorded in "
  f"`reports/conditioning_baseline.json`); \"now\" is the working tree, regenerated by `just validation`.\n")
a("![derivative error and mode-search iterations against the smallest eigenvalue of Omega, before and now](assets/omega-conditioning.png)\n")
a("## Gradient\n")
a(f"`{current['fixture']}`, {current['subjects']} subjects. Largest error over all coordinates, against "
  f"a central difference of the cold population objective.\n")
a("| Smallest eigenvalue of Omega | Condition number | Largest gradient component | Before, dense | "
  "Before, adjoint | Now, dense | Now, adjoint | Now, Omega coordinates only |")
a("|---:|---:|---:|---:|---:|---:|---:|---:|")
for now, was in zip(rows, before):
    a(f"| {now['omega_smallest_eigenvalue']:.1e} | {now['omega_condition_number']:.1e} | "
      f"{now['gradient_scale']:.1e} | {was['dense_gradient_error']:.1e} | {was['adjoint_gradient_error']:.1e} | "
      f"{now['dense_gradient_error']:.1e} | {now['adjoint_gradient_error']:.1e} | "
      f"{now['dense_omega_gradient_error']:.1e} |")
a("")
a("## Hessian\n")
a("Largest error over all entries, against a central difference of the dense gradient. Before the fix "
  "the gradient being differenced was itself wrong at the last two rows, so those \"before\" entries are "
  "the disagreement of two wrong quantities: either way, the Hessian did not describe the gradient.\n")
a("| Smallest eigenvalue of Omega | Largest Hessian entry | Before, dense | Before, operator | Now, dense | "
  "Now, operator |")
a("|---:|---:|---:|---:|---:|---:|")
for now, was in zip(rows, before):
    a(f"| {now['omega_smallest_eigenvalue']:.1e} | {now['hessian_scale']:.1e} | "
      f"{was['dense_hessian_error']:.1e} | {was['operator_hessian_error']:.1e} | "
      f"{now['dense_hessian_error']:.1e} | {now['operator_hessian_error']:.1e} |")
a("")
a("## Adaptive Gauss-Hermite gradient\n")
a(f"The same fixture under `AdaptiveGaussHermiteContinuous` with {current['quadrature_nodes']} nodes per "
  f"random effect (the default grid factor): the closure's gradient against a central difference of that "
  f"objective. The grid is built on the factor of `W` and is the same grid: the lower Cholesky factor "
  f"of `H^-1` is `L` times that of `W^-1`.\n")
a("| Smallest eigenvalue of Omega | Largest gradient component | Before | Now |")
a("|---:|---:|---:|---:|")
for now, was in zip(rows, before):
    a(f"| {now['omega_smallest_eigenvalue']:.1e} | {number(now['quadrature_gradient_scale'], '.1e')} | "
      f"{number(was['quadrature_gradient_error'], '.1e')} | {number(now['quadrature_gradient_error'], '.1e')} |")
a("")
a("## The value path of an occasion-aware plan\n")
a(f"`{current['occasion']['fixture']}`, {occasion[0]['subjects']} subjects, mode tolerance "
  f"`{current['occasion']['mode_tolerance']:g}` and a budget of {current['occasion']['mode_iterations']} "
  f"iterations a search. Each row is one evaluation of the population objective at that Omega: how many "
  f"mode searches converged, the iterations they took together, the objective, and the closure's gradient "
  f"against a central difference of the objective.\n")
a("| Smallest eigenvalue of Omega | Converged before | Converged now | Iterations before | "
  "Iterations now | Objective before | Objective now | Gradient error before | Gradient error now |")
a("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for now, was in zip(occasion, occasion_before):
    a(f"| {now['omega_smallest_eigenvalue']:.1e} | {was['converged_subjects']} of {was['subjects']} | "
      f"{now['converged_subjects']} of {now['subjects']} | {was['mode_iterations']} | "
      f"{now['mode_iterations']} | {number(was['objective'], '.4f')} | {number(now['objective'], '.4f')} | "
      f"{number(was['gradient_error'], '.1e')} | {number(now['gradient_error'], '.1e')} |")
a("")
worst = max(
    (abs(w["objective"] - n["objective"]) for n, w in zip(occasion, occasion_before)
     if w["objective"] is not None and n["objective"] is not None),
    default=float("nan"),
)
a(f"The marginal likelihood of this plan barely depends on a variance that small, and the objective now "
  f"says so: it changes by "
  f"{abs(occasion[-1]['objective'] - occasion[2]['objective']):.1e} over the last four rows. The earlier "
  f"objective differed from it by up to {worst:.1f} nats. Its first row shows the second defect of that "
  f"search on its own, at an ordinary Omega: at this tolerance its acceptance test refused a last step "
  f"whose decrease the objective cannot resolve, and a search ran to its budget at a point that already "
  f"met the tolerance. A search started cold now uses the acceptance test a warm one already did "
  f"(`MODE_SEARCH_MERIT`).\n")
a("## A fit whose random effects are variables of the step\n")
a(f"`{fits['fixture']}`. `JointSimultaneous` carries every subject's random effects as variables and "
  f"solves a joint step over them and `theta`; its trust-region metric factors each subject's block "
  f"with the same damping fallback. Both fits start with the class clearances "
  f"{fits['start_offset']:g} either side of the classes' midpoint and have {fits['iterations']} "
  f"iterations.\n")
a("| Fit | Objective before | Objective now | CL slow, CL fast before | CL slow, CL fast now | "
  "Iterations before | Iterations now | Converged before | Converged now |")
a("|---|---:|---:|---:|---:|---:|---:|---|---|")
for key, label in (("joint_simultaneous", "`JointSimultaneous`"), ("rtr", "`Rtr` (default)")):
    now, was = fits[key], fits_before[key]
    a(f"| {label} | {was['objective']:.3f} | {now['objective']:.3f} | "
      f"{was['cl_slow']:.3f}, {was['cl_fast']:.3f} | {now['cl_slow']:.3f}, {now['cl_fast']:.3f} | "
      f"{was['iterations']} | {now['iterations']} | {'yes' if was['converged'] else 'no'} | "
      f"{'yes' if now['converged'] else 'no'} |")
a("")
a(f"`JointSimultaneous` ended {fit_gap(fits_before):.2f} nats above the default optimizer's objective and "
  f"ends {fit_gap(fits):.2f} above it now"
  + ("" if fits["joint_simultaneous"]["converged"] else ", still short of its gradient tolerance at its budget")
  + ". Its blocks are assembled and its step solved in the whitened basis. Two things stay where they "
  "were, because they are lengths in eta and not linear algebra: its Levenberg-Marquardt damping is "
  "`lambda L^T L` on a subject's block, which is `lambda I` on its eta (`lambda I` on `z` left that "
  "control creeping on four of its own tests), and its secant model of the log-determinant's curvature "
  "is held over `(theta, eta_i)`, the coordinates that do not move with `theta`, and contracted with "
  "`L` when it is added. The secant update's skip test, which compares `r . s` with `|r| |s|`, measures "
  "those two lengths in the whitened basis, where a tight prior direction does not inflate them.\n")
a("## A step the objective cannot judge\n")
a(f"`{resolution['fixture']}`, {resolution['subjects']} subjects, default `Rtr`. The optimizer's "
  f"path passes through Omega variances near `1e-13`, where a conditional mode is one Newton step "
  f"away and that step's predicted decrease is a few parts in `1e14` of the objective. The single-level "
  f"search asks its objective to confirm a step unless the predicted decrease is under the rounding "
  f"of the objective's final sum, a few ulps. The objective's real error is larger than that and not "
  f"known in advance: a residual standardized by a small sigma carries its prediction's rounding error "
  f"multiplied by `prediction / sigma`. A step inside that error was refused or confirmed by rounding "
  f"luck; a refused one was halved twenty times, the step radius reduced twenty times, and the search "
  f"ended unconverged with the eta gradient far above its tolerance, one step from a point that meets "
  f"it. Every later pass over that subject (the closure, each metric block) searched again from the "
  f"same point, alone, while the other workers waited.\n")
a("A Newton step whose predicted decrease is within `1e-12 * max(1, |objective|)` and which leaves the "
  "objective within that band of where it was is now taken as a noise step, after its one evaluation: "
  "the gradient decides at the next point whether the search goes on, exactly as below the rounding "
  "floor (`mantra_engine::step_is_undecidable`; the damped-Newton and Fisher-scoring line search and "
  "the trust-region search). It is the rule the occasion-aware search already had as its merit "
  "(`ObjectiveValueWithRoundoffSlack`), and the two now read one constant. A step shortened by its "
  "radius or its damping is never one: it predicts a small decrease because it is short.\n")
a("| Parent-metabolite fit | Before | Now |")
a("|---|---:|---:|")
for label, key, form in [
    ("Objective", "objective", ".6f"),
    ("Optimizer iterations", "iterations", "d"),
    ("Subject evaluations", "subject_evaluations", "d"),
    ("Subject evaluations without a converged mode", "subject_evaluations_unconverged", "d"),
    ("Conditional-mode iterations", "conditional_mode_iterations", "d"),
    ("Line searches", "line_searches", "d"),
    ("Line searches exhausted", "line_search_exhausted", "d"),
    ("Objective evaluations in line searches", "line_search_trials", "d"),
]:
    a(f"| {label} | {format(resolution_before[key], form)} | {format(resolution[key], form)} |")
a(f"| Converged | {'yes' if resolution_before['converged'] else 'no'} | "
  f"{'yes' if resolution['converged'] else 'no'} |")
a("")
a("## A loose prior\n")
a(f"`{current['loose_prior']['fixture']}`, {loose[0]['subjects']} subjects. Whitening is the right scale "
  f"where the prior is tight and, by the mirror image of the same argument, the wrong one where it is "
  f"loose: a unit of `z_j` is a prior standard deviation of the latent vector, so `L^T A L` grows as its "
  f"square, the damping a non-convex start falls back to grows with it, and past a standard deviation "
  f"near `1e11` that damping reaches the ceiling at which a search gives up. A search therefore runs in "
  f"`u` with `x = L C u`, `C` diagonal and `C_jj = min(1, 1 / |L e_j|)` "
  f"(`PriorWhitening::for_search`): whitened wherever a column of `L` is at most one latent unit long, "
  f"and at the latent vector's own scale along the columns that are longer. With every prior standard "
  f"deviation at most one, which is every other row of this study, `C` is the identity and the search "
  f"is the whitened one to the bit. What is read at the mode (a closure's elimination, the audit, the "
  f"quadrature grid) stays in the whitened basis proper, a diagonal rescaling of the search's own "
  f"quantities.\n")
a("| Prior standard deviation of the first eta | Objective before | Objective now | "
  "Mode-search iterations before | now | Longest search before | now |")
a("|---:|---:|---:|---:|---:|---:|---:|")
for now, was in zip(loose, loose_before):
    def cell(row, key, form):
        return "failed" if row["failure"] is not None else format(row[key], form)
    a(f"| {now['standard_deviation']:.0e} | {cell(was, 'objective', '.6f')} | {cell(now, 'objective', '.6f')} | "
      f"{cell(was, 'mode_iterations', 'd')} | {cell(now, 'mode_iterations', 'd')} | "
      f"{cell(was, 'most_mode_iterations', 'd')} | {cell(now, 'most_mode_iterations', 'd')} |")
a("")
a("The objective grows by the logarithm of the standard deviation for each subject and by nothing "
  "else: the prior on that eta has stopped mattering, and the mode and its curvature with it. "
  "`crates/mantra-engine/src/lib.rs`, `a_loose_prior_is_searched_at_the_latent_vector_s_own_scale`, holds "
  "this for the three eta optimizers and fails in the whitened coordinates alone (13 iterations at `1e6` "
  "against 10 at `1e3` for one subject, and an evaluation that fails from about `2e11`).\n")
a("## What the differences can and cannot resolve\n")
a("The \"now\" errors are the finite differences' own. The Hessian is differenced at a step of `1e-3` "
  "because the gradient carries the conditional modes' residual at the default tolerance, about `1e-5`, "
  "and a smaller step divides it.\n")
a("The rows stop at a pivot of `1e-6` because that is where the representation runs out, not the "
  "factorization. `mantra_model::cholesky` tests a pivot against its own diagonal entry (issue #278; it "
  "used to refuse any pivot at or below an absolute `1e-14`, which was one decade below the last row) "
  "and accepts this Omega down to a pivot of `1e-8`. But a plan holds Omega as a matrix, and the factor "
  "recovered from `L L^T` has lost its smallest pivot to `eps` over that pivot's share of its diagonal "
  "entry. `validation/positive_definiteness/README.md` tabulates that loss for this factor: by a pivot "
  "of `1e-8` it is larger than the step of `1e-4` in the log-pivot that the differences here take, so "
  "their two points can no longer be told apart. Nothing above depends on that pivot to more than its "
  "square.\n")
a("## Still in the eta basis\n")
a("One thing, named here so that it is not assumed accurate near a singular covariance: the engine's "
  "directional mode sensitivity in the variant that takes a caller's own factor of `H`. The eta-basis "
  "form of the joint blocks at a carried eta (`subject_joint_blocks_at` and its first-order sibling) "
  "was removed once nothing read it. `mantra-geometry`'s "
  "Laplace-adequacy probe and the directional mode sensitivity without a caller's factor read the "
  "posterior `H^-1 = L W^-1 L^T` from the whitened factor like everything else "
  "(`mantra_engine::eta_posterior_covariance`). That was for one factor and not a repair: a solve "
  "through a factor of `H` was not measurably worse where it was checked against a finite difference "
  "of the mode (`the_eta_posterior_holds_as_omega_goes_singular_off_the_axes` in "
  "`crates/mantra-engine/src/lib.rs` holds the formula and records the comparison).\n")
a("## Also gated in the crates\n")
a("- `crates/mantra-fit/src/tests/omega_conditioning.rs`: the gradient, the Hessian action and the "
  "adaptive Gauss-Hermite gradient (both grid factors) on the in-crate two-effect fixture, through the "
  "fitters' own chart.")
a("- `crates/mantra-information/src/occasion_population_closure.rs`, "
  "`objective_and_gradient_agree_as_a_prior_covariance_goes_singular`: every mode search converged and the "
  "gradient a difference of the objective, for Omega's and for Pi's last pivot.")
a("- `crates/mantra-engine/src/lib.rs`, "
  "`a_step_the_objective_cannot_judge_is_taken_and_one_it_can_is_not`: both searches on an objective "
  "that reads `1e-13` high everywhere but at the start, the shortened step that is still refused, and "
  "the rise of `1e-9` that is still believed.")
a("- `crates/mantra-engine/src/prior_whitening.rs`: the basis maps against the dense block-diagonal "
  "factor, and the whitened carrier against the latent-basis objective through `Sigma^-1`.")
a("- `crates/mantra-information/src/whitened_eta.rs`: a jet contracted with `L` equals the jet seeded in "
  "the whitened coordinates, under the dense, Hessian and Gradient gradings.")
a("- `crates/mantra-information/src/agq_closure.rs`, "
  "`node_map_differentials_match_finite_differences_for_both_factors`: both grid factors' first and second "
  "differentials in the eta basis and in another.")
a("- `crates/mantra-information/src/lib.rs`, "
  "`whitened_joint_blocks_at_a_carried_eta_are_the_eta_basis_blocks_and_hold_near_a_singular_omega`: the "
  "joint blocks the simultaneous step is built from, against the eta-basis ones where Omega is well "
  "conditioned and against a difference of the conditional objective as its last pivot goes to `1e-6`.")
a("- `crates/mantra-fit/src/joint_simultaneous.rs`: the merit's gradient and the model's blocks against "
  "finite differences in the basis they are held in, the secant update's skip test, and the step cap as "
  "a length in eta.")
a("- `crates/mantra-fit/tests/population_mixture_recovery.rs` (heavy): the fits that could not converge.")
a("")
(OUT / "README.md").write_text("\n".join(lines))
print(f"wrote {OUT / 'README.md'} and assets/omega-conditioning.png ({len(rows)} rows)")
if problems:
    sys.exit("omega conditioning gate FAILED: " + "; ".join(problems))
