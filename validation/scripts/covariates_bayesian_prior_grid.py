#!/usr/bin/env python3
"""The prior predictive sparsity of the two shrinkage priors over a grid of their hyperparameters
(issue #379), by NumPy alone, after Pourzanjani and Davis's section 2.1 and Figure 2.

For each setting: 2000 draws of 17 sets of 100 coefficients from the prior; in each set the share
of coefficients larger than 0.1 in absolute value; across the 17 sets its 5%, 50% and 95%
quantiles; and across the 2000 draws the median and the 5% and 95% quantiles of each of those.
The paper's 17 real datasets had shares whose quantiles were 0%, 10% and 49%, and it chose
`tau0 = 0.032`.

- Regularized horseshoe: `tau ~ C+(0, tau0)`, `lambda_j ~ C+(0, 1)`, `c^2 ~ InvGamma(nu/2, nu
  s^2/2)` with `nu = 3`, `s = 0.5`, `theta_j ~ N(0, tau^2 c^2 lambda_j^2 / (c^2 + tau^2
  lambda_j^2))`, over `tau0`.
- Bayesian group LASSO, groups of one coefficient with weight one: `lambda^2 ~ Gamma(1, rate)`,
  `tau_j^2 ~ Gamma(1, lambda^2 / 2)`, `theta_j ~ N(0, tau_j^2)` (marginally Laplace of scale `1 /
  lambda`), over the prior mean of `lambda^2`.

Writes `validation/covariates_bayesian/reports/prior_grid.json` and its figure. It has one tier:
it runs in a few seconds on every commit and reads nothing of MANTRA.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

LAYER = "validation/covariates_bayesian"
DRAWS, SETS, COEFFICIENTS, THRESHOLD = 2000, 17, 100, 0.1
OBSERVED = {"q05": 0.0, "q50": 0.10, "q95": 0.49}
TAU0 = [0.001, 0.00316, 0.01, 0.032, 0.1, 0.316, 1.0, 3.16, 10.0]
LAMBDA2_MEAN = [1.0, 3.16, 10.0, 31.6, 100.0, 316.0, 1000.0, 3160.0]
NU, SLAB = 3.0, 0.5


def horseshoe(rng, tau0):
    tau = np.abs(tau0 * rng.standard_cauchy((DRAWS, SETS, 1)))
    lam = np.abs(rng.standard_cauchy((DRAWS, SETS, COEFFICIENTS)))
    c2 = (NU * SLAB * SLAB / 2.0) / rng.gamma(NU / 2.0, 1.0, (DRAWS, SETS, 1))
    scale2 = c2 * lam ** 2 / (c2 + tau ** 2 * lam ** 2)
    return rng.standard_normal((DRAWS, SETS, COEFFICIENTS)) * tau * np.sqrt(scale2)


def group_lasso(rng, mean):
    lam2 = rng.gamma(1.0, mean, (DRAWS, SETS, 1))
    tau2 = rng.gamma(1.0, 2.0 / lam2, (DRAWS, SETS, COEFFICIENTS))
    return rng.standard_normal((DRAWS, SETS, COEFFICIENTS)) * np.sqrt(tau2)


def summarize(theta):
    share = np.mean(np.abs(theta) > THRESHOLD, axis=2)          # draws x sets
    across_sets = np.quantile(share, [0.05, 0.5, 0.95], axis=1)  # 3 x draws
    return {name: {"median": float(np.median(row)), "q05": float(np.quantile(row, 0.05)),
                   "q95": float(np.quantile(row, 0.95))}
            for name, row in zip(("q05", "q50", "q95"), across_sets)} | {"mean_share": float(np.mean(share))}


def figure(report, path):
    import matplotlib.pyplot as plt
    import dashboard_style as style
    style.use()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    colours = {"q05": style.SERIES[1], "q50": style.SERIES[0], "q95": style.SERIES[4]}
    labels = {"q05": "5% quantile over 17 sets", "q50": "median over 17 sets", "q95": "95% quantile over 17 sets"}
    for axis, key, x_label, chosen in (
            (axes[0], "regularized_horseshoe", "global scale tau0", report["chosen"]["tau0"]),
            (axes[1], "bayesian_group_lasso", "prior mean of lambda^2", report["chosen"]["lambda2_mean"])):
        rows = report[key]
        x = [row["setting"] for row in rows]
        for name in ("q05", "q50", "q95"):
            axis.fill_between(x, [row[name]["q05"] for row in rows], [row[name]["q95"] for row in rows],
                              color=colours[name], alpha=0.15, linewidth=0)
            axis.plot(x, [row[name]["median"] for row in rows], color=colours[name], linewidth=1.6,
                      label=labels[name])
            axis.axhline(OBSERVED[name], color=colours[name], linestyle="--", linewidth=1.0)
        axis.axvline(chosen, color=style.TEXT_MUTED, linestyle=":", linewidth=1.2)
        axis.set_xscale("log")
        axis.set_xlabel(x_label)
        axis.set_title(key.replace("_", " "))
    axes[0].set_ylabel("share of |coefficient| > 0.1")
    handles, names = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    handles += [Line2D([], [], color=style.TEXT_MUTED, linestyle="--", label="the paper's 17 datasets"),
                Line2D([], [], color=style.TEXT_MUTED, linestyle=":", label="setting used")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    layer = root / LAYER
    (layer / "reports").mkdir(parents=True, exist_ok=True)
    (layer / "assets").mkdir(parents=True, exist_ok=True)
    report = {"issue": 379, "draws": DRAWS, "sets": SETS, "coefficients": COEFFICIENTS, "threshold": THRESHOLD,
              "observed": OBSERVED, "slab": {"df": NU, "scale": SLAB},
              "regularized_horseshoe": [], "bayesian_group_lasso": []}
    for k, tau0 in enumerate(TAU0):
        report["regularized_horseshoe"].append(
            {"setting": tau0, **summarize(horseshoe(np.random.default_rng([379, 1, k]), tau0))})
    for k, mean in enumerate(LAMBDA2_MEAN):
        report["bayesian_group_lasso"].append(
            {"setting": mean, **summarize(group_lasso(np.random.default_rng([379, 2, k]), mean))})
    # The group LASSO's setting: the grid point whose median share is nearest the observed 10%.
    nearest = min(report["bayesian_group_lasso"], key=lambda row: abs(row["q50"]["median"] - OBSERVED["q50"]))
    report["chosen"] = {"tau0": 0.032, "lambda2_mean": nearest["setting"],
                        "lambda2_gamma": {"shape": 1.0, "rate": 1.0 / nearest["setting"]}}
    path = layer / "reports" / "prior_grid.json"
    path.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    figure(report, layer / "assets" / "prior_grid.png")
    print(f"wrote {path.relative_to(root)}")


if __name__ == "__main__":
    main()
