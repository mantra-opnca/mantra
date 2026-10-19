"""Renders the MBMA aggregate-likelihood figures and README tables (issue #206).

Reads `validation/mbma/reports/evidence.json` (written by
`crates/mantra-fit/examples/mbma_evidence.rs`) and
`validation/mbma/fixtures/clt_grid.json` (written by
`validation/scripts/generate_mbma_clt_grid.py`), and writes:

  validation/mbma/assets/mbma-recovery.{png,svg}
  validation/mbma/assets/mbma-truncated-moments.{png,svg}
  validation/mbma/assets/mbma-order-statistics.{png,svg}
  validation/mbma/assets/mbma-clt-approximation.{png,svg}

and splices the generated evidence block into `validation/mbma/README.md`. Nothing in that block is
typed by hand.

Fails if the evidence violates a tolerance, so a stale or regressed report cannot render green.
"""

import json
import pathlib
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dashboard_style as ds  # noqa: E402

ds.use()

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
DIR = ROOT / "validation/mbma"
ASSETS = DIR / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

EVIDENCE = json.loads((DIR / "reports/evidence.json").read_text())
CLT = json.loads((DIR / "fixtures/clt_grid.json").read_text())

# Tolerances. The models must recover; the control must not. The moment grid must agree with direct
# integration, and the order-statistic density must be normalized and match the discrete form.
RECOVERY_TOL = 0.15
CONTROL_MIN_BIAS = 0.30
GRADIENT_TOL = 1e-2
MOMENT_TOL = 5e-4
NORMALIZATION_TOL = 2e-4
DISCRETE_TOL = 1e-6
MONTE_CARLO_SE = 4.0

# The central-limit grid (stage 6). The production expressions must reproduce scipy's numbers for
# the composite exactly; with no censoring the approximation must be *exact*, so every distributional
# distance must sit at the Monte Carlo noise floor and the information equality must hold; the
# approximate score must have mean zero at the truth (which is why the approximation costs no
# consistency); and the error must fall off at the rates the theory gives, or a "measurement" that is
# really noise would pass. A distributional distance goes as `k^-1/2`. The information misstatement
# is a *mixture*: the score's quadratic part couples to the reported mean's skewness at `k^-1/2` and
# to its excess kurtosis at `k^-1`, so the measured rate must sit between the two — and it does,
# tending to `k^-1` under heavy censoring, where the excess kurtosis dominates, and to `k^-1/2` at
# 10% censoring, where it nearly vanishes.
CLT_NLL_TOL = 1e-9
CLT_MOMENT_TOL = 1e-10
CLT_EXACT_KS = 5e-3
CLT_EXACT_RATIO = 0.03
CLT_SCORE_SE = 4.0
CLT_TV_OVER_FLOOR = 3.0
CLT_KS_SLOPE = (-0.7, -0.35)
CLT_RATIO_SLOPE = (-1.15, -0.45)
# The guidance threshold: a standard error misstated by less than this is not what limits an MBMA
# analysis.
CLT_SE_TARGET = 1.05


def pct(value):
    return f"{100.0 * value:+.1f}%"


def sci(value):
    return "0" if value == 0 else f"{value:.1e}"


# ---- checks ------------------------------------------------------------------------------------

recovery = EVIDENCE["recovery"]
for row in recovery:
    label = row["label"]
    assert row["max_final_gradient_norm"] < GRADIENT_TOL, (
        f"{label}: fits ended with gradient norm {row['max_final_gradient_norm']}"
    )
    error = abs(row["sigma_relative_error"])
    if row["control"]:
        assert error > CONTROL_MIN_BIAS, (
            f"{label} is the negative control and must be visibly biased, but recovered sigma to "
            f"{pct(row['sigma_relative_error'])}"
        )
    else:
        assert error < RECOVERY_TOL, (
            f"{label}: sigma recovered to {pct(row['sigma_relative_error'])}, outside {RECOVERY_TOL}"
        )
        assert abs(row["cl_relative_error"]) < 0.2, (
            f"{label}: CL recovered to {pct(row['cl_relative_error'])}"
        )

small_recovery = next(row for row in recovery if "small samples" in row["label"])

moments = EVIDENCE["truncated_moments"]
worst_mean = max(row["mean_relative_error"] for row in moments)
worst_variance = max(row["variance_relative_error"] for row in moments)
assert worst_mean < MOMENT_TOL, f"truncated mean vs integration: {worst_mean}"
assert worst_variance < MOMENT_TOL, f"truncated variance vs integration: {worst_variance}"

order = EVIDENCE["order_statistics"]
worst_normalization = max(row["absolute_error"] for row in order["normalization"])
assert worst_normalization < NORMALIZATION_TOL, (
    f"the order-statistic density must integrate to one, worst error {worst_normalization}"
)
assert any(not row["integer_rank"] for row in order["normalization"]), (
    "normalization must be checked at a non-integer rank: that is the case the continuous-rank "
    "convention exists for"
)
worst_discrete = max(
    abs(row["density"] - row["discrete_density"]) / max(row["discrete_density"], 1e-12)
    for row in order["curve"]
)
assert worst_discrete < DISCRETE_TOL, f"density vs discrete factorial form: {worst_discrete}"
worst_se = max(row["standard_errors"] for row in order["curve"])
assert worst_se < MONTE_CARLO_SE, f"Monte Carlo histogram disagreement: {worst_se} se"

# ---- the central-limit grid ---------------------------------------------------------------------

clt_points = CLT["points"]
FRACTIONS = sorted({row["censored_fraction"] for row in clt_points})
RETAINED = sorted({row["retained"] for row in clt_points})
PARAMETERS = CLT["parameters"]


def clt_cell(fraction, k):
    return next(
        row
        for row in clt_points
        if row["censored_fraction"] == fraction and row["retained"] == k
    )


def se_factor(row):
    """The worst standard-error misstatement over the parameters, at one grid point."""
    return max(row["information"][name]["standard_error_factor"] for name in PARAMETERS)


def score_z(row):
    return max(row["information"][name]["score_mean_in_standard_errors"] for name in PARAMETERS)


agreement = EVIDENCE["clt_grid"]
assert len(agreement["points"]) == len(clt_points), (
    "the evidence report and the grid fixture disagree on the grid: regenerate both"
)
assert agreement["max_nll_absolute_error"] < CLT_NLL_TOL, (
    "the production composite must reproduce scipy's negative log likelihood for every grid point, "
    f"worst {agreement['max_nll_absolute_error']}"
)
assert agreement["max_moment_relative_error"] < CLT_MOMENT_TOL, (
    "the production truncated moments must match scipy's, worst relative error "
    f"{agreement['max_moment_relative_error']}"
)

for row in clt_points:
    assert score_z(row) < CLT_SCORE_SE, (
        f"the approximate score must have mean zero at the truth, but at k={row['retained']}, "
        f"p={row['censored_fraction']} it is {score_z(row):.1f} standard errors from it — the "
        "composite would then be inconsistent, not merely inefficient"
    )

for row in (row for row in clt_points if row["censored_fraction"] == 0.0):
    assert row["ks_distance"] < CLT_EXACT_KS, (
        f"with nothing censored the approximation is exact, but KS = {row['ks_distance']} at "
        f"k={row['retained']}"
    )
    for name in PARAMETERS:
        deviation = abs(row["information"][name]["information_ratio"] - 1.0)
        assert deviation < CLT_EXACT_RATIO, (
            f"with nothing censored the information equality must hold, but B/A - 1 = {deviation} "
            f"for {name} at k={row['retained']}"
        )

clt_slopes = {}
for fraction in (f for f in FRACTIONS if f > 0.0):
    rows = [clt_cell(fraction, k) for k in RETAINED]
    distances = [row["ks_distance"] for row in rows]
    assert all(distances[i] > distances[i + 1] for i in range(len(distances) - 1)), (
        f"the approximation must improve monotonically in k at p={fraction}: {distances}"
    )
    logk = np.log(RETAINED)
    ks_slope = float(np.polyfit(logk, np.log(distances), 1)[0])
    # Only the rows where the misstatement clears the noise are informative about its rate.
    excess = [(k, se_factor(row) ** 2 - 1.0) for k, row in zip(RETAINED, rows)]
    resolved = [(k, value) for k, value in excess if value > 2.0 * CLT_EXACT_RATIO]
    assert len(resolved) >= 3, (
        f"at p={fraction} the information misstatement clears the noise at only "
        f"{len(resolved)} of {len(RETAINED)} sample sizes, too few to measure its rate"
    )
    ratio_slope = float(
        np.polyfit(np.log([k for k, _ in resolved]), np.log([v for _, v in resolved]), 1)[0]
    )
    assert CLT_KS_SLOPE[0] < ks_slope < CLT_KS_SLOPE[1], (
        f"the distributional distance must fall off as k^-1/2 at p={fraction}, measured {ks_slope}"
    )
    assert CLT_RATIO_SLOPE[0] < ratio_slope < CLT_RATIO_SLOPE[1], (
        f"the information misstatement must fall off between k^-1/2 (its skewness term) and k^-1 "
        f"(its kurtosis term) at p={fraction}, measured {ratio_slope}"
    )
    smallest = clt_cell(fraction, RETAINED[0])
    assert smallest["total_variation"] > CLT_TV_OVER_FLOOR * smallest["total_variation_noise_floor"], (
        f"at p={fraction}, k={RETAINED[0]} the measured total variation must stand clear of the "
        "Monte Carlo noise floor, or the grid is measuring its own sampling error"
    )
    clt_slopes[fraction] = (ks_slope, ratio_slope)

# The smallest grid `k` at which the standard-error misstatement is under the guidance threshold.
clt_sufficient = {}
for fraction in FRACTIONS:
    adequate = [k for k in RETAINED if se_factor(clt_cell(fraction, k)) < CLT_SE_TARGET]
    clt_sufficient[fraction] = adequate[0] if adequate else None
clt_worst = max(clt_points, key=se_factor)
clt_worst_ks = max(clt_points, key=lambda row: row["ks_distance"])
clt_score_worst = max(score_z(row) for row in clt_points)
clt_universal = min(
    (k for k in RETAINED if all(se_factor(clt_cell(f, k)) < CLT_SE_TARGET for f in FRACTIONS)),
    default=None,
)

# ---- figure 1: recovery ------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(9.0, 4.2))
truth = EVIDENCE["truth"]["sigma"]
labels = [row["label"] for row in recovery]
positions = range(len(recovery))
for index, row in enumerate(recovery):
    colour = ds.PINK if row["control"] else ds.TEAL
    estimates = row["sigma_estimates"]
    ax.scatter(
        estimates,
        [index] * len(estimates),
        s=42,
        color=colour,
        alpha=0.75,
        zorder=3,
        edgecolors="none",
    )
    ax.scatter(
        [row["sigma_median"]],
        [index],
        s=150,
        marker="|",
        color=colour,
        linewidths=2.4,
        zorder=4,
    )
    ax.annotate(
        pct(row["sigma_relative_error"]),
        (row["sigma_median"], index),
        textcoords="offset points",
        xytext=(0, 13),
        ha="center",
        fontsize=9,
        color=colour,
    )
ax.axvline(truth, color=ds.ORANGE, lw=1.6, ls="--", label=f"truth = {truth:g}")
ax.axvline(
    recovery[0]["sigma_start"],
    color=ds.TEXT_MUTED,
    lw=1.0,
    ls=":",
    label=f"start = {recovery[0]['sigma_start']:g}",
)
ax.set_yticks(list(positions))
ax.set_yticklabels(labels, fontsize=9)
# Headroom above the first row so its relative-error annotation does not collide with the title.
ax.set_ylim(len(recovery) - 0.5, -0.85)
ax.set_xscale("log")
ax.set_xticks([0.4, 0.5, 0.6, 0.8, 1.0, 1.3])
ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda v, _pos: f"{v:g}"))
ax.set_xlabel("estimated per-observation SD  $\\sigma$  (log scale)")
ax.set_title(
    "Recovery of the underlying SD from summaries of independently generated samples\n"
    "(each dot one cohort; the control ignores that part of each sample was censored)",
    fontsize=10,
)
ax.legend(loc="lower right", fontsize=8)
ax.grid(True, axis="x", alpha=0.3)
fig.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(ASSETS / f"mbma-recovery.{ext}", dpi=140)
plt.close(fig)

# ---- figure 2: the truncated moments -----------------------------------------------------------

fig, (top, bottom) = plt.subplots(
    2, 1, figsize=(8.4, 5.4), sharex=True, gridspec_kw={"height_ratios": [2.0, 1.0]}
)
fractions = [row["censored_fraction"] for row in moments]
top.plot(
    fractions,
    [row["mean"] for row in moments],
    "o-",
    color=ds.TEAL,
    label="scored mean $\\mu_T$ (production)",
)
top.plot(
    fractions,
    [row["oracle_mean"] for row in moments],
    "x",
    ms=9,
    color=ds.TEXT_LIGHT,
    label="numerically integrated $\\mu_T$",
)
top.plot(
    fractions,
    [row["naive_mean"] for row in moments],
    "--",
    color=ds.PINK,
    label="naive: the raw prediction",
)
top.set_ylabel("mean of the reported summary")
top.set_title(
    "What the truncated composite scores the reported mean against, vs. direct integration\n"
    "(the naive model's location error grows with the censored fraction)",
    fontsize=10,
)
top.legend(fontsize=8)
top.grid(True, alpha=0.3)

bottom.semilogy(
    fractions,
    [max(row["mean_relative_error"], 1e-17) for row in moments],
    "o-",
    color=ds.TEAL,
    label="mean",
)
bottom.semilogy(
    fractions,
    [max(row["variance_relative_error"], 1e-17) for row in moments],
    "s-",
    color=ds.PURPLE,
    label="variance",
)
bottom.axhline(MOMENT_TOL, color=ds.PINK, lw=1, ls="--", label=f"tolerance {sci(MOMENT_TOL)}")
bottom.set_xlabel("censored fraction of the underlying sample")
bottom.set_ylabel("rel. error vs\nintegration")
bottom.legend(fontsize=8, ncol=3)
bottom.grid(True, alpha=0.3)
fig.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(ASSETS / f"mbma-truncated-moments.{ext}", dpi=140)
plt.close(fig)

# ---- figure 3: the order-statistic density -----------------------------------------------------

fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.0))
curve = order["curve"]
centres = [row["centre"] for row in curve]
width = order["bin_width"]
left.bar(
    centres,
    [row["empirical_probability"] / width for row in curve],
    width=width * 0.92,
    color=ds.BLUE,
    alpha=0.35,
    label=f"Monte Carlo, {order['monte_carlo_draws']:,} draws",
)
left.plot(centres, [row["density"] for row in curve], "-", color=ds.TEAL, lw=2, label="production density")
left.plot(
    centres,
    [row["discrete_density"] for row in curve],
    "x",
    ms=8,
    color=ds.ORANGE,
    label="discrete form (factorials)",
)
left.set_xlabel("reported median")
left.set_ylabel("density")
left.set_title("The 5th of 9 order statistic\n(integer rank: exact, not interpolated)", fontsize=10)
left.legend(fontsize=8)
left.grid(True, alpha=0.3)

normalization = order["normalization"]
integer = [row for row in normalization if row["integer_rank"]]
fractional = [row for row in normalization if not row["integer_rank"]]
for subset, colour, marker, label in (
    (integer, ds.TEAL, "o", "integer rank"),
    (fractional, ds.PURPLE, "D", "non-integer rank"),
):
    if subset:
        right.semilogy(
            [row["n"] for row in subset],
            [max(row["absolute_error"], 1e-17) for row in subset],
            marker,
            ms=8,
            color=colour,
            label=label,
        )
right.axhline(
    NORMALIZATION_TOL, color=ds.PINK, lw=1, ls="--", label=f"tolerance {sci(NORMALIZATION_TOL)}"
)
right.set_xlabel("underlying sample size $n$")
right.set_ylabel("$|\\int f - 1|$")
right.set_title(
    "Continuous ranks keep the density proper\n($r = p(n+1)$; the Dirichlet parameters sum to $n+1$)",
    fontsize=10,
)
right.legend(fontsize=8)
right.grid(True, alpha=0.3)
fig.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(ASSETS / f"mbma-order-statistics.{ext}", dpi=140)
plt.close(fig)

# ---- figure 4: the central-limit approximation -------------------------------------------------

fig, (left, middle, right) = plt.subplots(1, 3, figsize=(14.4, 4.4))
extent = (-0.5, len(RETAINED) - 0.5, len(FRACTIONS) - 0.5, -0.5)
FRACTION_COLOURS = plt.get_cmap("viridis")(np.linspace(0.15, 0.95, len(FRACTIONS)))


def heatmap(axis, values, formatter, title, cmap, norm=None):
    image = axis.imshow(values, cmap=cmap, norm=norm, aspect="auto", extent=extent)
    axis.set_xticks(range(len(RETAINED)))
    axis.set_xticklabels([str(k) for k in RETAINED])
    axis.set_yticks(range(len(FRACTIONS)))
    axis.set_yticklabels([f"{f:.0%}" for f in FRACTIONS])
    axis.set_xlabel("retained observations $k$")
    axis.set_ylabel("censored fraction")
    axis.set_title(title, fontsize=10)
    for row_index in range(len(FRACTIONS)):
        for column_index in range(len(RETAINED)):
            value = values[row_index][column_index]
            # Both colour maps run dark to light, so the annotation has to follow the cell.
            axis.text(
                column_index,
                row_index,
                formatter(value),
                ha="center",
                va="center",
                fontsize=7.5,
                color=ds.BG_DARK if image.norm(value) > 0.55 else ds.TEXT_LIGHT,
            )
    axis.grid(False)
    fig.colorbar(image, ax=axis, fraction=0.045, pad=0.03)


distances = [[clt_cell(f, k)["ks_distance"] for k in RETAINED] for f in FRACTIONS]
heatmap(
    left,
    distances,
    lambda v: f"{v:.3f}",
    "Kolmogorov–Smirnov distance of $\\bar Y$\nto the normal the composite uses",
    "viridis",
    LogNorm(),
)
factors = [[se_factor(clt_cell(f, k)) for k in RETAINED] for f in FRACTIONS]
heatmap(
    middle,
    factors,
    lambda v: f"{v:.2f}",
    "Standard-error misstatement $\\sqrt{B/A}$\n(1.00 = the information equality holds)",
    "magma",
)

for index, fraction in enumerate(FRACTIONS):
    rows = [clt_cell(fraction, k) for k in RETAINED]
    right.plot(
        RETAINED,
        [score_z(row) for row in rows],
        "o-",
        ms=4,
        lw=1.1,
        color=FRACTION_COLOURS[index],
        alpha=0.9,
        label=f"{fraction:.0%}",
    )
right.axhline(2.0, color=ds.TEXT_MUTED, lw=1.0, ls=":", label="2 se")
right.axhline(CLT_SCORE_SE, color=ds.PINK, lw=1.2, ls="--", label=f"{CLT_SCORE_SE:g} se tolerance")
right.set_xscale("log")
right.set_xticks(RETAINED)
right.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda v, _pos: f"{v:g}"))
right.set_ylim(0.0, CLT_SCORE_SE + 0.6)
right.set_xlabel("retained observations $k$")
right.set_ylabel("$|E[\\mathrm{score}]|$ in standard errors")
right.set_title(
    f"The score stays unbiased at the truth ({CLT['draws']:,} draws)\n"
    "so the cost is efficiency, not consistency",
    fontsize=10,
)
right.legend(fontsize=7, ncol=4, title="censored", title_fontsize=7)
right.grid(True, alpha=0.3)
fig.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(ASSETS / f"mbma-clt-approximation.{ext}", dpi=140)
plt.close(fig)

# ---- the README block --------------------------------------------------------------------------

lines = []
lines.append("### Recovery through the default `Rtr`")
lines.append("")
lines.append(
    f"Cohorts are generated independently of the engine — each timepoint's underlying sample drawn, "
    f"censored at the reporting threshold and summarised by the generator's own RNG — then fitted "
    f"from a start {recovery[0]['sigma_start'] / truth:.1f}x off on $\\sigma$ and 1.6x/0.8x off on "
    f"$CL$/$V$. The control is the same likelihood a modeller reaches for by default, fitted to the "
    f"*same* data."
)
lines.append("")
lines.append("| model | $\\sigma$ (truth {:g}) | rel. err | $CL$ (truth {:g}) | rel. err | converged | max ‖grad‖ |".format(truth, EVIDENCE["truth"]["cl"]))
lines.append("|---|--:|--:|--:|--:|:-:|--:|")
for row in recovery:
    name = f"**{row['label']}**" if row["control"] else f"`{row['label']}`"
    lines.append(
        "| {} | {:.4f} | {} | {:.3f} | {} | {}/{} | {} |".format(
            name,
            row["sigma_median"],
            pct(row["sigma_relative_error"]),
            row["cl_median"],
            pct(row["cl_relative_error"]),
            row["converged"],
            row["fits"],
            sci(row["max_final_gradient_norm"]),
        )
    )
lines.append("")
lines.append("![Recovery](assets/mbma-recovery.png)")
lines.append("")
lines.append("### The truncated moments vs. direct integration")
lines.append("")
lines.append(
    f"Over censored fractions from {min(fractions):.0%} to {max(fractions):.0%}, the moments the "
    f"composite scores the reported mean against agree with the same moments obtained by direct "
    f"Simpson integration of the truncated density (not the inverse-Mills closed form they are built "
    f"from) to {sci(worst_mean)} on the mean and {sci(worst_variance)} on the variance."
)
lines.append("")
lines.append("![Truncated moments](assets/mbma-truncated-moments.png)")
lines.append("")
lines.append("### The order-statistic density")
lines.append("")
lines.append(
    f"The continuous-rank convention $r = p(n+1)$ keeps the density **proper**: it integrates to one "
    f"to {sci(worst_normalization)} across $n$, at non-integer ranks as well as integer ones. Where "
    f"the rank is an integer it equals the discrete order-statistic density built from explicit "
    f"factorials (to {sci(worst_discrete)}), and it matches a "
    f"{order['monte_carlo_draws']:,}-draw Monte Carlo histogram within {worst_se:.1f} binomial "
    f"standard errors."
)
lines.append("")
lines.append("![Order statistics](assets/mbma-order-statistics.png)")
lines.append("")
lines.append("### The central-limit approximation of the reported mean")
lines.append("")
lines.append(
    f"`mbma_truncated_summary` scores the reported mean as $\\bar Y \\mid m \\sim "
    f"N(\\mu_T, \\sigma_T^2/k)$. Conditional on $m$ the retained observations are exactly i.i.d. from "
    f"the truncated law, so *both of those moments are exact*; the approximation is only that the "
    f"mean of $k$ skewed draws is treated as normal. At every one of the "
    f"{len(clt_points)} grid points of "
    f"[`fixtures/clt_grid.json`](fixtures/clt_grid.json) the production expression tree reproduces "
    f"`scipy`'s negative log likelihood for the whole record — the exact binomial count factor and "
    f"the approximate mean factor, the latter carrying the $\\ln\\sigma$ Jacobian the former must not "
    f"— to {sci(agreement['max_nll_absolute_error'])}, and the truncated moments to "
    f"{sci(agreement['max_moment_relative_error'])} relative. So what is bounded below is what MANTRA "
    f"ships."
)
lines.append("")
lines.append(
    f"**The approximation costs no consistency.** Because $E[\\bar Y \\mid m] = \\mu_T$ and "
    f"$\\mathrm{{Var}}(\\bar Y \\mid m) = \\sigma_T^2/k$ hold exactly, the composite is a "
    f"moment-matched quasi-likelihood and its score has mean zero at the truth for *any* $k$ and any "
    f"censored fraction. Measured over {CLT['draws']:,} draws per grid point, the largest deviation "
    f"anywhere on the grid is {clt_score_worst:.1f} Monte Carlo standard errors. What is lost is the "
    f"information equality: $B = \\mathrm{{Var}}(\\text{{score}})$ drifts away from "
    f"$A = E[-\\text{{Hessian}}]$, so a standard error read off the composite's own curvature is "
    f"wrong by $\\sqrt{{B/A}}$."
)
lines.append("")
lines.append(
    "| censored fraction | $\\gamma_1(\\bar Y)$ at $k=2$ | KS at $k=2$ | noise floor | "
    "$\\sqrt{B/A}$ at $k=2$ | smallest grid $k$ with $\\sqrt{B/A} < "
    f"{CLT_SE_TARGET:g}$ | KS rate | $B/A - 1$ rate |"
)
lines.append("|--:|--:|--:|--:|--:|:-:|--:|--:|")
for fraction in FRACTIONS:
    smallest = clt_cell(fraction, RETAINED[0])
    slopes = clt_slopes.get(fraction)
    lines.append(
        "| {} | {:.3f} | {:.4f} | {:.4f} | {:.3f} | {} | {} | {} |".format(
            f"{fraction:.0%}",
            smallest["reported_mean_skewness"],
            smallest["ks_distance"],
            smallest["ks_noise_floor"],
            se_factor(smallest),
            clt_sufficient[fraction] if clt_sufficient[fraction] else "—",
            f"$k^{{{slopes[0]:.2f}}}$" if slopes else "exact",
            f"$k^{{{slopes[1]:.2f}}}$" if slopes else "exact",
        )
    )
lines.append("")
lines.append(
    f"With nothing censored the truncated law *is* the normal, and the row measures the grid's own "
    f"Monte Carlo noise floor rather than an error. Elsewhere the distance falls off as "
    f"$k^{{-1/2}}$, and the information misstatement between $k^{{-1/2}}$ and $k^{{-1}}$ — its "
    f"skewness and excess-kurtosis terms — tending to the latter under heavy censoring, where the "
    f"kurtosis dominates. Both rates are asserted, not eyeballed, so a column that had degenerated "
    f"into sampling noise would fail rather than render. The worst case on the grid is "
    f"$k = {clt_worst['retained']}$ at "
    f"{clt_worst['censored_fraction']:.0%} censoring: the 99th percentile of the reported mean is "
    f"misplaced by {clt_worst['tail_quantile_error_in_sd'][1]:.2f} of its own SD and a model-based "
    f"standard error is understated by a factor {se_factor(clt_worst):.2f}. "
    + (
        f"From $k \\ge {clt_universal}$ retained observations the misstatement is under "
        f"{100 * (CLT_SE_TARGET - 1):.0f}% at every censored fraction in the grid."
        if clt_universal
        else "No grid $k$ reaches the guidance threshold at every censored fraction."
    )
)
lines.append("")
lines.append("![Central-limit approximation](assets/mbma-clt-approximation.png)")
lines.append("")
lines.append(
    f"The operational check is the `{small_recovery['label']}` row of the recovery table above: "
    f"{small_recovery['fits']} cohorts whose reported means stand on samples of "
    f"`[4, 6, 3, 8, 5]` before censoring — so several records retain one or two observations, the "
    f"worst corner of this grid — still recover $\\sigma$ to "
    f"{pct(small_recovery['sigma_relative_error'])} and $CL$ to "
    f"{pct(small_recovery['cl_relative_error'])}, which is what the unbiased score predicts."
)

block = "<!-- evidence:start -->\n" + "\n".join(lines) + "\n<!-- evidence:end -->"
readme = DIR / "README.md"
text = readme.read_text()
if "<!-- evidence:start -->" in text:
    text = re.sub(r"<!-- evidence:start -->.*<!-- evidence:end -->", lambda _m: block, text, flags=re.S)
else:
    text = text.rstrip() + "\n\n" + block + "\n"
readme.write_bytes(text.encode())

print(
    f"wrote figures and README evidence ({len(recovery)} recovery rows, "
    f"moments {sci(worst_mean)}/{sci(worst_variance)}, normalization {sci(worst_normalization)}, "
    f"discrete {sci(worst_discrete)}, MC {worst_se:.1f} se)"
)
print(
    f"  CLT grid: {len(clt_points)} points, production vs scipy "
    f"{sci(agreement['max_nll_absolute_error'])}, worst KS {clt_worst_ks['ks_distance']:.4f} "
    f"(k={clt_worst_ks['retained']}, {clt_worst_ks['censored_fraction']:.0%} censored), worst "
    f"SE factor {se_factor(clt_worst):.2f}, score within {clt_score_worst:.1f} se of zero, "
    f"guidance k>={clt_universal}"
)
