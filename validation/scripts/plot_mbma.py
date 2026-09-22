"""Renders the MBMA aggregate-likelihood figures and README tables (issue #206).

Reads `validation/mbma/reports/evidence.json` (written by
`crates/mantra-fit/examples/mbma_evidence.rs`) and writes:

  validation/mbma/assets/mbma-recovery.{png,svg}
  validation/mbma/assets/mbma-truncated-moments.{png,svg}
  validation/mbma/assets/mbma-order-statistics.{png,svg}

and splices the generated evidence block into `validation/mbma/README.md`. Nothing in that block is
typed by hand.

Fails if the evidence violates a tolerance, so a stale or regressed report cannot render green.
"""

import json
import pathlib
import re
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dashboard_style as ds  # noqa: E402

ds.use()

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
DIR = ROOT / "validation/mbma"
ASSETS = DIR / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

EVIDENCE = json.loads((DIR / "reports/evidence.json").read_text())

# Tolerances. The models must recover; the control must not. The moment grid must agree with direct
# integration, and the order-statistic density must be normalized and match the discrete form.
RECOVERY_TOL = 0.15
CONTROL_MIN_BIAS = 0.30
GRADIENT_TOL = 1e-2
MOMENT_TOL = 5e-4
NORMALIZATION_TOL = 2e-4
DISCRETE_TOL = 1e-6
MONTE_CARLO_SE = 4.0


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

block = "<!-- evidence:start -->\n" + "\n".join(lines) + "\n<!-- evidence:end -->"
readme = DIR / "README.md"
text = readme.read_text()
if "<!-- evidence:start -->" in text:
    text = re.sub(r"<!-- evidence:start -->.*<!-- evidence:end -->", lambda _m: block, text, flags=re.S)
else:
    text = text.rstrip() + "\n\n" + block + "\n"
readme.write_text(text)

print(
    f"wrote figures and README evidence ({len(recovery)} recovery rows, "
    f"moments {sci(worst_mean)}/{sci(worst_variance)}, normalization {sci(worst_normalization)}, "
    f"discrete {sci(worst_discrete)}, MC {worst_se:.1f} se)"
)
