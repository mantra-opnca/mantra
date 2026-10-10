#!/usr/bin/env python3
"""Render the likelihood-library evidence figures and README tables (issue #82).

Reads the tier's validation/likelihood_library/reports/evidence[_smoke].json (written by the
`likelihood_library_evidence` example) and regenerates, in validation/likelihood_library/:

  assets/likelihood-library-densities[-smoke].{png,svg}   production density vs scipy, every family
  assets/likelihood-library-errors[-smoke].{png,svg}      log10 error heat map, family x check
  assets/likelihood-library-samplers[-smoke].{png,svg}    sampler histograms vs the production density
  assets/likelihood-library-recovery[-smoke].{png,svg}    parameter-recovery forest plot
  the `evidence:start` / `evidence:end` block (coverage matrix, accuracy table, recovery table):
  spliced into README.md by `--mode full`, written to README.smoke.md by `--mode smoke`.

A smoke run writes only the smoke-marked files, never the full study's (`evidence_tier.py`, issue
#273).

Fails if the evidence violates a tolerance, so a stale or regressed report cannot render green.
"""
import json
import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dashboard_style as ds
import evidence_tier

ds.use()

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("root", nargs="?", default=".")
evidence_tier.add_mode_argument(parser)
args = parser.parse_args()

ROOT = pathlib.Path(args.root)
DIR = ROOT / "validation/likelihood_library"
ASSETS = DIR / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
evidence = json.loads(evidence_tier.report_path(DIR / "reports", "evidence", args.mode).read_text())
if evidence["mode"] != args.mode:
    sys.exit(f"the {args.mode} evidence report says mode {evidence['mode']!r}")
families = evidence["families"]

# ---- tolerances (mirrors the Rust tests) ------------------------------------------------------
TOL = {"nll_vs_scipy": 1e-10, "nll_vs_reference": 1e-9, "censored_vs_scipy": 1e-9,
       "right_vs_scipy": 1e-9, "interval_vs_scipy": 1e-9, "mean_vs_scipy": 1e-10}
AD_TOL = [1e-9, 1e-5, 1e-4, 2e-3, 1e-2]
NORM_TOL = lambda f: 2e-3 if f["family"] == "cauchy" else 2e-5
FISHER_TOL = 3e-4

problems = []
for f in families:
    for key, tol in TOL.items():
        if f[key] is not None and f[key] > tol:
            problems.append(f"{f['family']}: {key} {f[key]:.2e} > {tol:.0e}")
    if f["ad_error"] is not None:
        for order, (e, tol) in enumerate(zip(f["ad_error"], AD_TOL)):
            if e > tol:
                problems.append(f"{f['family']}: AD order {order} error {e:.2e} > {tol:.0e}")
    if f["normalisation"] > NORM_TOL(f):
        problems.append(f"{f['family']}: normalisation {f['normalisation']:.2e}")
    if f["fisher"]["max_relative_error"] is not None and f["fisher"]["max_relative_error"] > FISHER_TOL:
        problems.append(f"{f['family']}: Fisher error {f['fisher']['max_relative_error']:.2e}")
    if f["sampler_statistic"] >= f["sampler_limit"]:
        problems.append(f"{f['family']}: sampler statistic {f['sampler_statistic']:.2f} >= {f['sampler_limit']}")
rel_tol = 0.35 if args.mode == "full" else 2.0
for r in evidence["recovery"]:
    if abs(r["median"] - r["truth"]) / r["truth"] >= rel_tol:
        problems.append(f"{r['scenario']} {r['parameter']}: median {r['median']:.3f} vs truth {r['truth']}")
if problems:
    sys.exit("likelihood-library evidence violates its tolerances:\n  " + "\n  ".join(problems))


def save(fig, stem):
    for ext in ("png", "svg"):
        fig.savefig(evidence_tier.asset_path(ASSETS, stem, ext, args.mode),
                    dpi=130 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


# ---- figure 1: densities ------------------------------------------------------------------------
n = len(families)
cols = 5
rows = math.ceil(n / cols)
fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.3 * rows))
for ax, f in zip(axes.flat, families):
    c = evidence["curves"][f["family"]]
    y = np.array(c["y"], dtype=float)
    p = np.array([np.nan if v is None else v for v in c["production"]], dtype=float)
    if f["family"] in {"poisson", "neg_binomial_2", "binomial", "bernoulli", "beta_binomial", "geometric",
                       "shifted_binomial", "discrete_uniform", "ordered_logistic"}:
        ax.vlines(y, 0, p, color=ds.TEAL, lw=3, label="MANTRA")
    else:
        ax.plot(y, p, color=ds.TEAL, lw=1.6, label="MANTRA")
    ax.plot(c["scipy_y"], c["scipy"], "o", ms=3.5, mfc="none", mec=ds.ORANGE, label="scipy")
    ax.set_title(f["family"], fontsize=9)
    ax.tick_params(labelsize=7)
for ax in list(axes.flat)[n:]:
    ax.axis("off")
axes.flat[0].legend(fontsize=7, loc="best")
fig.suptitle("Production density/mass (exp(-nll)) against the scipy.stats grid", y=1.0)
fig.tight_layout()
save(fig, "likelihood-library-densities")

# ---- figure 2: error heat map -------------------------------------------------------------------
columns = ["nll vs scipy", "nll vs oracle", "AD d0", "AD d1", "AD d2", "AD d3", "AD d4",
           "normalisation", "Fisher vs E[score^2]", "sampler stat"]
matrix = np.full((n, len(columns)), np.nan)
for i, f in enumerate(families):
    matrix[i, 0] = f["nll_vs_scipy"]
    matrix[i, 1] = f["nll_vs_reference"]
    if f["ad_error"] is not None:
        matrix[i, 2:7] = f["ad_error"]
    matrix[i, 7] = f["normalisation"]
    if f["fisher"]["max_relative_error"] is not None:
        matrix[i, 8] = f["fisher"]["max_relative_error"]
    matrix[i, 9] = f["sampler_statistic"] / f["sampler_limit"]
fig, ax = plt.subplots(figsize=(10, 0.28 * n + 1.5))
shown = np.log10(np.maximum(matrix, 1e-17))
shown[np.isnan(matrix)] = np.nan
image = ax.imshow(shown, aspect="auto", cmap="viridis_r")
ax.grid(False)
ax.set_xticks(range(len(columns)), columns, rotation=40, ha="right", fontsize=8)
ax.set_yticks(range(n), [f["family"] for f in families], fontsize=8)
ax.set_title("log10 of the largest error per family (blank: not applicable). Sampler column: statistic / limit (< 1 passes)", fontsize=9)
fig.colorbar(image, ax=ax, label="log10 error")
save(fig, "likelihood-library-errors")

# ---- figure 3: sampler histograms ---------------------------------------------------------------
chosen = ["student_t", "gamma", "weibull", "skew_normal", "beta", "lognormal",
          "poisson", "neg_binomial_2", "binomial", "beta_binomial", "geometric", "ordered_logistic",
          "weibull_ph", "gompertz", "log_logistic"]
fig, axes = plt.subplots(3, 5, figsize=(16, 7.5))
for ax, name in zip(axes.flat, chosen):
    h = evidence["histograms"][name]
    x = np.array(h["x"], dtype=float)
    if h["discrete"]:
        ax.bar(x, h["empirical"], color=ds.BLUE, alpha=0.6, label="100k draws")
        ax.plot(x, h["theory"], "o", ms=3.5, color=ds.ORANGE, label="production pmf")
    else:
        width = x[1] - x[0]
        ax.bar(x, h["empirical"], width=width, color=ds.BLUE, alpha=0.6, label="100k draws")
        ax.plot(x, h["theory"], color=ds.ORANGE, lw=1.4, label="production density")
    ax.set_title(name, fontsize=9)
    ax.tick_params(labelsize=7)
axes.flat[0].legend(fontsize=7)
fig.suptitle("Exact samplers against the density they are named for", y=1.0)
fig.tight_layout()
save(fig, "likelihood-library-samplers")

# ---- figure 4: recovery forest ------------------------------------------------------------------
rec = evidence["recovery"]
fig, ax = plt.subplots(figsize=(8.5, 0.9 * len(rec) + 1.2))
for i, r in enumerate(rec):
    y = len(rec) - 1 - i
    rel = [e / r["truth"] for e in r["estimates"]]
    ax.plot(rel, [y] * len(rel), "o", ms=4, color=ds.BLUE, alpha=0.7)
    ax.plot([r["median"] / r["truth"]], [y], "D", color=ds.TEAL, ms=8, label="median" if i == 0 else None)
    ax.plot([r["start"] / r["truth"]], [y], "x", color=ds.ORANGE, ms=8, mew=2, label="perturbed start" if i == 0 else None)
ax.axvline(1.0, color=ds.TEXT_LIGHT, lw=1, ls="--", label="truth")
ax.axvspan(0.65, 1.35, color=ds.GRID_COLOR, zorder=0)
ax.set_yticks(range(len(rec)), [f"{r['family']}: {r['parameter']}" for r in reversed(rec)], fontsize=8)
ax.set_xlabel(f"estimate / truth over {rec[0]['fits']} simulated datasets (shaded: +-35%)")
ax.legend(fontsize=8, loc="upper right")
ax.set_title("Parameter recovery through the production optimizers", fontsize=10)
save(fig, "likelihood-library-recovery")

# ---- README evidence block ----------------------------------------------------------------------
def sci(v):
    return "n/a" if v is None else ("0" if v == 0 else f"{v:.1e}")

lines = []
lines += ["### Family coverage matrix", "",
          "One row per family, Stan names and parametrisation (`weibull_ph`, `gompertz` and `log_logistic` are "
          "MANTRA additions for time-to-event data). *Censoring* = a closed-form CDF, so left (BLQ), right "
          "and interval-censored records are all scored; families without one reject a censored record of "
          "any direction explicitly. "
          "*Fisher weight* lists the prediction-bound parameters with a closed-form weight (any other "
          "parameter is declared `Unsupported`, never given a default).", "",
          "| family | parameters | support | censoring (L/R/I) | mean | Fisher weight for | sampler |",
          "|---|---|---|:-:|:-:|---|---|"]
for f in families:
    fisher = ", ".join(f["fisher"]["closed_form"]) or "none"
    lines.append(
        f"| `{f['family']}` | {', '.join(f['parameters'])} | {f['support']} | "
        f"{'all three' if f['has_censoring'] else 'rejected'} | {'yes' if f['has_mean'] else 'none'} | {fisher} | {f['sampler']} |"
    )
lines += ["", "### Accuracy against scipy, the independent oracle and quadrature", "",
          f"Largest error over each family's scipy cases ({evidence['scipy_grid_cases']} cases in all). "
          "*nll* is the negative log-density/mass; *left*, *right* and *interval* the censored contributions "
          "`-ln P(Y < lloq)`, `-ln P(Y > uloq)` and `-ln P(lloq < Y < uloq)`; "
          "*AD dk* the exact AD derivative of order k with respect to the prediction against "
          "Richardson-extrapolated stencils of the oracle; *norm.* is `|integral - 1|`; *Fisher* the closed-form "
          "weight against `E[score^2]` by quadrature; *sampler* the goodness-of-fit statistic divided by its "
          f"pass limit ({evidence['sampler_draws']:,} draws; below 1 passes).", "",
          "| family | nll vs scipy | nll vs oracle | left vs scipy | right vs scipy | interval vs scipy | mean vs scipy | AD d1 | AD d2 | AD d3 | AD d4 | norm. | Fisher | sampler |",
          "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
for f in families:
    ad = f["ad_error"] or [None] * 5
    lines.append(
        f"| `{f['family']}` | {sci(f['nll_vs_scipy'])} | {sci(f['nll_vs_reference'])} | {sci(f['censored_vs_scipy'])} | "
        f"{sci(f['right_vs_scipy'])} | {sci(f['interval_vs_scipy'])} | {sci(f['mean_vs_scipy'])} | {sci(ad[1])} | {sci(ad[2])} | {sci(ad[3])} | {sci(ad[4])} | "
        f"{sci(f['normalisation'])} | {sci(f['fisher']['max_relative_error'])} | "
        f"{f['sampler_statistic'] / f['sampler_limit']:.2f} |"
    )
lines += ["", "### Parameter recovery through the production optimizers", "",
          f"Each row simulates {rec[0]['fits']} independent datasets "
          f"({rec[0]['subjects']} subjects, {rec[0]['observations']} observations each) from the exact family sampler at the "
          "true parameters, then refits from the perturbed start with the named optimizer. *Converged* counts fits "
          "meeting the strict `1e-5` gradient certificate; every fit ended below a gradient norm of "
          f"`{max(r['max_final_gradient_norm'] for r in rec):.0e}` (the flat Student-t and beta likelihoods do not always "
          "meet the strict certificate within the iteration budget; those fits stay in the median).", "",
          "| scenario | parameter | optimizer | truth | start | median estimate | IQR | converged |",
          "|---|---|---|--:|--:|--:|---|:-:|"]
for r in rec:
    lines.append(
        f"| {r['scenario']} | `{r['parameter']}` | {r['optimizer']} | {r['truth']:g} | {r['start']:g} | "
        f"{r['median']:.3g} ({100 * (r['median'] / r['truth'] - 1):+.1f}%) | {r['q25']:.3g} to {r['q75']:.3g} | "
        f"{r['converged']}/{r['fits']} |"
    )
image = lambda stem: f"assets/{evidence_tier.asset_name(stem, 'png', args.mode)}"
lines += ["", "### Figures", "",
          f"![Production density against scipy]({image('likelihood-library-densities')})", "",
          f"![Error heat map]({image('likelihood-library-errors')})", "",
          f"![Sampler histograms]({image('likelihood-library-samplers')})", "",
          f"![Parameter recovery]({image('likelihood-library-recovery')})"]

evidence_tier.splice_readme_blocks(
    DIR, args.mode, {"evidence": "\n".join(lines)},
    title="Built-in distribution library", full_recipe="likelihood-library-evidence-full",
)
worst_ad = max(e for f in families if f["ad_error"] for e in f["ad_error"][1:4])
print(f"wrote figures and README evidence ({len(families)} families, worst AD d1-d3 error {worst_ad:.1e})")
