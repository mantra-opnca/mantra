#!/usr/bin/env python3
"""Figure and README for validation/omega_conditioning (issue #280).

Reads reports/conditioning.json (the `omega_conditioning_evidence` example at the working tree)
and reports/conditioning_baseline.json (the same example built and run at the commit before the
fix, by `validation/scripts/omega_conditioning_baseline.sh`), enforces the gate below on the
working tree's rows, and regenerates assets/omega-conditioning.{png,svg} and README.md. Exit
status is non-zero when the gate fails.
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

# Declared before the run. A central difference of the objective at step 1e-4 is good to about
# 1e-7 of the gradient's largest component on this fixture, and one of the gradient at step 1e-3
# to about 3e-5 of the Hessian's largest entry; each bound leaves a small factor above that.
GRADIENT_BOUND = 2e-6
HESSIAN_BOUND = 1e-4

problems = []
for row in rows:
    at = f"smallest eigenvalue {row['omega_smallest_eigenvalue']:.1e}"
    for key in ("dense_gradient_error", "adjoint_gradient_error"):
        if row[key] > GRADIENT_BOUND * row["gradient_scale"]:
            problems.append(f"{key} {row[key]:.1e} at {at}")
    for key in ("dense_hessian_error", "operator_hessian_error"):
        if row[key] > HESSIAN_BOUND * row["hessian_scale"]:
            problems.append(f"{key} {row[key]:.1e} at {at}")
# The study measures nothing if the earlier code would have passed it too.
baseline_fails = any(
    r["dense_gradient_error"] > GRADIENT_BOUND * r["gradient_scale"]
    or r["operator_hessian_error"] > HESSIAN_BOUND * r["hessian_scale"]
    for r in before
)
if not baseline_fails:
    problems.append("the baseline commit passes the same bounds, so they discriminate nothing")

x = [r["omega_smallest_eigenvalue"] for r in rows]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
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
fig.tight_layout()
fig.savefig(OUT / "assets" / "omega-conditioning.png", dpi=150)
fig.savefig(OUT / "assets" / "omega-conditioning.svg")
plt.close(fig)

lines = []
a = lines.append
a("# The Laplace derivatives in the Omega coordinates as Omega goes singular (issue #280)\n")
a("The Laplace closure's gradient and Hessian over `theta = [fixed; residual; omega_log_cholesky]` "
  "were computed through `Omega^-1` and `Omega^-1 (dOmega) Omega^-1`. Their entries grow as the inverse "
  "and the inverse square of Omega's smallest eigenvalue, the conditional Hessian `H_i = A_i + Omega^-1` "
  "grows with them, and the quantities the closure wants are differences of order one. The analytic "
  "gradient in the Omega coordinates lost accuracy as `1 / lambda_min^2`, in the dense closure and in the "
  "adjoint backend alike, and the Hessian with it. A fit whose optimum has a variance near zero was "
  "given steps its objective did not follow (`validation/population_mixture/README.md`).\n")
a("## What changed\n")
a("The closure now eliminates the random effects in the basis `eta = L z`, `Omega = L L^T`, with `L` held "
  "at the current point (`crates/mantra-information/src/whitened_eta.rs`). There the prior is `0.5 z'z`, "
  "the conditional Hessian is `I + L^T A L`, and the chart derivatives of "
  "`Omega~(theta) = L^-1 Omega(theta) L^-T` are `S_c = L^-1 (dOmega/dtheta_c) L^-T`: all of order one. It "
  "is a change of basis, not of parameterization, so the derivatives with respect to `theta` are the same "
  "numbers and the closure's formulas are unchanged. They are given the joint derivative tensors with each "
  "eta slot contracted with `L`, `z` for `eta`, and the whitened chart derivatives, and no `Omega^-1` is "
  "formed. The engine's joint second-order derivative was split into its observation term and its prior so "
  "that the prior can be added in either basis (`observation_nll_joint_gradient_hessian`, "
  "`add_eta_prior_to_joint`).\n")
a("This covers the single-level Laplace closure: the dense gradient and Hessian, the adjoint gradient, "
  "the matrix-free Hessian-vector operator, and through them the per-class closures of a "
  "`population_mixture`.\n")
a("## Gate\n")
a(f"Declared in the script before the run, at every row of the working tree: the dense and the adjoint "
  f"gradient within `{GRADIENT_BOUND:g}` of the gradient's largest component of a central difference of "
  f"the objective (step `{current['gradient_step']:g}`), and the dense Hessian and the matrix-free "
  f"operator within `{HESSIAN_BOUND:g}` of the Hessian's largest entry of a central difference of the "
  f"gradient (step `{current['hessian_step']:g}`); and the commit before the fix must fail the same "
  f"bounds.\n")
a(f"Result: **{'passed' if not problems else 'FAILED'}**" + ("." if not problems else ": " + "; ".join(problems)) + "\n")
a(f"`{current['fixture']}`, {current['subjects']} subjects. \"Before\" is the same example built and run "
  f"at `{baseline['commit'][:8]}` (`validation/scripts/omega_conditioning_baseline.sh`, recorded in "
  f"`reports/conditioning_baseline.json`); \"now\" is the working tree, regenerated by `just validation`.\n")
a("![derivative error against the smallest eigenvalue of Omega, before and now](assets/omega-conditioning.png)\n")
a("## Gradient\n")
a("Largest error over all coordinates, against a central difference of the cold population objective.\n")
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
a("## What the differences can and cannot resolve\n")
a("The \"now\" errors are the finite differences' own. The objective is evaluated at conditional modes "
  "found to the default tolerance, and once Omega is nearly singular the mode search stops at the "
  "objective's rounding resolution (issue #273), which leaves about `1e-5` in the gradient. That is why "
  "the Hessian is differenced at a step of `1e-3`: a smaller step divides that residual by it. The mode "
  "search itself still works in the eta basis.\n")
a("One decade below the last row `mantra_model::cholesky` refuses the matrix: its pivot threshold is an "
  "absolute `1e-14` (issue #278).\n")
a("## Also gated in the crates\n")
a("- `crates/mantra-fit/src/tests/omega_conditioning.rs`: the same two comparisons on the in-crate "
  "two-effect fixture, through the fitters' own chart, for both backends.")
a("- `crates/mantra-information/src/whitened_eta.rs`: a jet contracted with `L` equals the jet seeded in "
  "the whitened coordinates, under the dense, Hessian and Gradient gradings.")
a("- `crates/mantra-fit/tests/population_mixture_recovery.rs` (heavy): the fits that could not converge.")
a("")
(OUT / "README.md").write_text("\n".join(lines))
print(f"wrote {OUT / 'README.md'} and assets/omega-conditioning.png ({len(rows)} rows)")
if problems:
    sys.exit("omega conditioning gate FAILED: " + "; ".join(problems))
